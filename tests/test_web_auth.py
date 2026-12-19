"""网页登录认证层单元测试（原生 pytest，共享道）：web_store、web_auth、限速器与配置回落。"""

import logging
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.infra.web_store import WebStore
from app.services import web_auth

OWNER_OID = "OWNEROPENID00001"
MEMBER_A_OID = "MEMBEROPENID0001"
MEMBER_B_OID = "MEMBEROPENID0002"
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """隔离的 WebStore 与 SessionStore，退出时关闭并还原单例。"""
    w = WebStore(str(tmp_path / "web.db"))
    s = SessionStore(str(tmp_path / "sessions.db"))
    web_store.set_web_store(w)
    session_store.set_store(s)
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))
    try:
        yield w, s
    finally:
        web_store.set_web_store(None)
        session_store.set_store(None)
        w.close()
        s.close()


def _dump_db_bytes(db_path: str) -> bytes:
    """读取主库与可能存在的 WAL/SHM 文件原始字节，确认不含明文凭证。"""
    chunks = []
    for suffix in ("", "-wal", "-shm"):
        p = Path(db_path + suffix)
        if p.exists():
            chunks.append(p.read_bytes())
    return b"".join(chunks)


def test_code_format_and_normalization(stores):
    code_display = web_auth.issue_login_code(MEMBER_A_OID, now=1000.0)
    assert len(code_display) == 9 and code_display[4] == "-"
    raw = code_display.replace("-", "")
    assert all(ch in web_auth.CODE_ALPHABET for ch in raw)
    assert not any(ch in raw for ch in "ILOU")

    # 忽略大小写、连字符与空白
    variant = f"  {raw[:2].lower()} - {raw[2:5].lower()} {raw[5:].lower()} \t"
    res = web_auth.redeem_login_code(variant, now=1010.0)
    assert res is not None and res.role == "member" and res.max_age == web_auth.SESSION_TTL_SECONDS
    assert web_auth.normalize_code("1234-567") is None
    assert web_auth.normalize_code("1234-567I") is None
    assert web_auth.normalize_code("1234-567O") is None
    assert web_auth.normalize_code("1234-567L") is None
    assert web_auth.normalize_code("1234-567U") is None


def test_code_no_plaintext_in_db(stores):
    w, _ = stores
    code_display = web_auth.issue_login_code(MEMBER_A_OID, now=1000.0)
    raw_code = code_display.replace("-", "")
    res = web_auth.redeem_login_code(code_display, now=1005.0)
    assert res is not None
    raw_token = res.token

    # 检查 SQLite 全表文本
    with sqlite3.connect(w.path) as conn:
        rows = conn.execute("SELECT * FROM login_codes").fetchall()
        rows += conn.execute("SELECT * FROM web_sessions").fetchall()
    joined = repr(rows)
    for secret in (code_display, raw_code, raw_token):
        assert secret not in joined

    # 顺便检查磁盘原始字节
    blob = _dump_db_bytes(w.path)
    for secret in (code_display, raw_code, raw_token):
        assert secret.encode("utf-8") not in blob


def test_code_single_use_and_expiry_and_replacement(stores):
    # 1. 新码作废旧码
    old_code = web_auth.issue_login_code(MEMBER_A_OID, now=1000.0)
    new_code = web_auth.issue_login_code(MEMBER_A_OID, now=1010.0)
    assert old_code != new_code
    assert web_auth.redeem_login_code(old_code, now=1015.0) is None

    # 2. 单次使用
    first = web_auth.redeem_login_code(new_code, now=1020.0)
    assert first is not None
    assert web_auth.redeem_login_code(new_code, now=1021.0) is None

    # 3. 过期（恰等于 expires_at 视为过期）
    exp_code = web_auth.issue_login_code(MEMBER_A_OID, now=2000.0)
    assert web_auth.redeem_login_code(exp_code, now=2000.0 + web_auth.CODE_TTL_SECONDS) is None

    # 4. 其它用户签发不影响 A 的有效码
    a_code = web_auth.issue_login_code(MEMBER_A_OID, now=3000.0)
    b_code = web_auth.issue_login_code(MEMBER_B_OID, now=3001.0)
    assert web_auth.redeem_login_code(a_code, now=3005.0) is not None
    assert web_auth.redeem_login_code(b_code, now=3005.0) is not None


def test_code_concurrent_redeem_only_one_succeeds(stores):
    code = web_auth.issue_login_code(MEMBER_A_OID, now=5000.0)
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    results: list[web_auth.LoginResult | None] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        r = web_auth.redeem_login_code(code, now=5005.0)
        with lock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert len(results) == n_threads
    assert sum(1 for r in results if r is not None) == 1


def test_issue_rejects_cli_and_invalid_ids(stores):
    for bad in ("cli", "cli-alice", "short", "bad-id-12345", "OWNEROPENID00001\n"):
        with pytest.raises(ValueError):
            web_auth.issue_login_code(bad)


def test_session_lifecycle_and_invalidations(stores, monkeypatch):
    w, s = stores
    t0 = 10_000.0

    # owner 登录
    owner_code = web_auth.issue_login_code(OWNER_OID, now=t0)
    owner_login = web_auth.redeem_login_code(owner_code, now=t0 + 1)
    assert owner_login is not None and owner_login.role == "owner"
    assert web_auth.authenticate_session(owner_login.token, now=t0 + 10) == web_auth.SessionAuth("ok", "owner")

    # owner 被移出 OWNER_USER_IDS -> 下一请求立即降级为 member
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset())
    assert web_auth.authenticate_session(owner_login.token, now=t0 + 11) == web_auth.SessionAuth("ok", "member")
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))

    # 固定 30 天过期（不滑动续期）
    half = t0 + 1 + web_auth.SESSION_TTL_SECONDS / 2
    assert web_auth.authenticate_session(owner_login.token, now=half) == web_auth.SessionAuth("ok", "owner")
    expire_at = t0 + 1 + web_auth.SESSION_TTL_SECONDS
    assert web_auth.authenticate_session(owner_login.token, now=expire_at) == web_auth.SessionAuth("unauthorized")
    assert w.get_session(web_auth.hash_secret(owner_login.token)) is None

    # member 被封禁 -> 403；登录时兑换 -> 统一拒绝（None）
    s.touch_user(MEMBER_A_OID)
    m_code = web_auth.issue_login_code(MEMBER_A_OID, now=t0)
    m_login = web_auth.redeem_login_code(m_code, now=t0 + 1)
    assert m_login is not None
    s.set_user_blocked(MEMBER_A_OID, True)
    assert web_auth.authenticate_session(m_login.token, now=t0 + 5) == web_auth.SessionAuth("forbidden")
    blocked_code = web_auth.issue_login_code(MEMBER_A_OID, now=t0 + 6)
    assert web_auth.redeem_login_code(blocked_code, now=t0 + 7) is None

    # platform 非 "qq" -> 拒绝（401）
    bad_plat_token = "tok-non-qq-platform"
    w.create_session(
        web_auth.hash_secret(bad_plat_token),
        "wx",
        MEMBER_B_OID,
        created_at=t0,
        expires_at=t0 + 3600,
    )
    assert web_auth.authenticate_session(bad_plat_token, now=t0 + 1) == web_auth.SessionAuth("unauthorized")

    # raw_id 非法 -> 删会话并返回 401
    bad_id_token = "tok-invalid-raw-id"
    w.create_session(
        web_auth.hash_secret(bad_id_token),
        "qq",
        "cli-spoof",
        created_at=t0,
        expires_at=t0 + 3600,
    )
    assert web_auth.authenticate_session(bad_id_token, now=t0 + 1) == web_auth.SessionAuth("unauthorized")
    assert w.get_session(web_auth.hash_secret(bad_id_token)) is None

    # logout 幂等
    web_auth.logout_session(None)
    web_auth.logout_session("non-existent-token")
    b_code = web_auth.issue_login_code(MEMBER_B_OID, now=t0)
    b_login = web_auth.redeem_login_code(b_code, now=t0 + 1)
    assert b_login is not None
    web_auth.logout_session(b_login.token)
    web_auth.logout_session(b_login.token)
    assert web_auth.authenticate_session(b_login.token, now=t0 + 2) == web_auth.SessionAuth("unauthorized")


def test_revoke_user_sessions_and_purge_expired(stores):
    w, _ = stores
    t0 = 20_000.0
    a1 = web_auth.redeem_login_code(web_auth.issue_login_code(MEMBER_A_OID, now=t0), now=t0 + 1)
    a2 = web_auth.redeem_login_code(web_auth.issue_login_code(MEMBER_A_OID, now=t0), now=t0 + 2)
    b1 = web_auth.redeem_login_code(web_auth.issue_login_code(MEMBER_B_OID, now=t0), now=t0 + 3)
    assert a1 is not None and a2 is not None and b1 is not None

    assert web_auth.revoke_user_sessions(MEMBER_A_OID) == 2
    assert web_auth.authenticate_session(a1.token, now=t0 + 10).status == "unauthorized"
    assert web_auth.authenticate_session(a2.token, now=t0 + 10).status == "unauthorized"
    assert web_auth.authenticate_session(b1.token, now=t0 + 10) == web_auth.SessionAuth("ok", "member")

    # 过期清理：签发 A 的未用码，加上 B 之前已兑换但同样到达过期时间的码，共 2 条过期登录码
    web_auth.issue_login_code(MEMBER_A_OID, now=t0)
    codes_del, sess_del = web_auth.purge_expired(now=t0 + web_auth.CODE_TTL_SECONDS + 1)
    assert codes_del == 2 and sess_del == 0
    codes_del, sess_del = web_auth.purge_expired(now=t0 + web_auth.SESSION_TTL_SECONDS + 10)
    assert codes_del == 0 and sess_del == 1
    assert w.get_session(web_auth.hash_secret(b1.token)) is None


def test_rate_limiter_ip_and_global():
    limiter = web_auth.LoginRateLimiter(
        window_seconds=600,
        max_ip_failures=5,
        max_global_failures=8,
        cooldown_seconds=600,
    )
    # 单 IP 5 次触发冷却，其它 IP 仍放行
    for i in range(4):
        limiter.record_failure("1.2.3.4", now=100 + i)
        assert limiter.check("1.2.3.4", now=100 + i) is None
    limiter.record_failure("1.2.3.4", now=104)
    retry = limiter.check("1.2.3.4", now=105)
    assert retry is not None and retry > 0
    assert limiter.check("5.6.7.8", now=105) is None

    # 成功只清该 IP，不清全局
    limiter.record_success("1.2.3.4")
    assert limiter.check("1.2.3.4", now=106) is None

    # 全局再累计 3 次达到 8 次 -> 全部 IP 进入冷却
    for i in range(3):
        limiter.record_failure(f"10.0.0.{i}", now=110 + i)
    assert limiter.check("9.9.9.9", now=113) is not None
    assert limiter.check("9.9.9.9", now=113 + 600) is None


def test_logs_only_contain_id8(stores):
    records: list[logging.LogRecord] = []

    class _H(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    lg = logging.getLogger(web_auth.__name__)
    h = _H()
    old_level = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        code = web_auth.issue_login_code(MEMBER_A_OID)
        res = web_auth.redeem_login_code(code)
        assert res is not None
        web_auth.revoke_user_sessions(MEMBER_A_OID)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old_level)

    text = "\n".join(r.getMessage() for r in records)
    assert MEMBER_A_OID[:8] in text
    for secret in (MEMBER_A_OID, code, code.replace("-", ""), res.token):
        assert secret not in text


def test_config_defaults_and_invalid_values():
    probe = (
        "import app.config as c\n"
        "print(c.WEB_ENABLED, c.WEB_COOKIE_SECURE, c.WEB_TRUST_PROXY, "
        "c.WEB_DB_PATH.replace(chr(92), '/').endswith('storage/web.db'))\n"
    )
    # 置空串而不是 pop：避免子进程里的 load_dotenv() 从本机 .env 补回
    base_env = dict(os.environ)
    base_env.update(
        {
            "WEB_ENABLED": "",
            "WEB_DB_PATH": "",
            "WEB_COOKIE_SECURE": "",
            "WEB_TRUST_PROXY": "",
        }
    )
    r_default = subprocess.run(
        [sys.executable, "-c", probe], env=base_env, cwd=str(ROOT), capture_output=True, text=True
    )
    assert r_default.returncode == 0, r_default.stderr
    assert r_default.stdout.strip() == "False True False True"

    bad_env = dict(base_env)
    bad_env.update(
        {
            "WEB_ENABLED": "maybe",
            "WEB_COOKIE_SECURE": "not-a-bool",
            "WEB_TRUST_PROXY": "2",
        }
    )
    r_bad = subprocess.run([sys.executable, "-c", probe], env=bad_env, cwd=str(ROOT), capture_output=True, text=True)
    assert r_bad.returncode == 0, r_bad.stderr
    assert r_bad.stdout.strip() == "False True False True"


def test_authenticate_identity_and_global_rate_limit(stores, monkeypatch):
    from app.utils.identity import OWNER_USER_ID, Identity

    assert web_auth.RATE_MAX_GLOBAL_FAILURES == 300
    limiter = web_auth.LoginRateLimiter()
    for i in range(299):
        limiter.record_failure(f"10.1.{i // 250}.{i % 250}", now=1000.0)
    assert limiter.check("192.0.2.1", now=1000.0) is None
    limiter.record_failure("192.0.2.2", now=1000.0)
    assert limiter.check("192.0.2.1", now=1000.0) is not None

    w, s = stores
    t0 = 30_000.0
    assert web_auth.authenticate_identity(None, now=t0) == (web_auth.SessionAuth("unauthorized"), None)
    assert web_auth.authenticate_identity("", now=t0) == (web_auth.SessionAuth("unauthorized"), None)

    owner_login = web_auth.redeem_login_code(web_auth.issue_login_code(OWNER_OID, now=t0), now=t0 + 1)
    assert owner_login is not None
    assert web_auth.authenticate_identity(owner_login.token, now=t0 + 2) == (
        web_auth.SessionAuth("ok", "owner"),
        Identity(user_id=OWNER_USER_ID, is_owner=True, raw_id=OWNER_OID),
    )

    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset())
    assert web_auth.authenticate_identity(owner_login.token, now=t0 + 3) == (
        web_auth.SessionAuth("ok", "member"),
        Identity(user_id=OWNER_OID, is_owner=False, raw_id=OWNER_OID),
    )
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))

    # 过期 -> 删除会话并返回 (unauthorized, None)
    assert web_auth.authenticate_identity(owner_login.token, now=t0 + 1 + web_auth.SESSION_TTL_SECONDS) == (
        web_auth.SessionAuth("unauthorized"),
        None,
    )
    assert w.get_session(web_auth.hash_secret(owner_login.token)) is None

    # member 正常 -> 封禁后返回 (forbidden, None)
    member_login = web_auth.redeem_login_code(web_auth.issue_login_code(MEMBER_A_OID, now=t0), now=t0 + 1)
    assert member_login is not None
    assert web_auth.authenticate_identity(member_login.token, now=t0 + 2) == (
        web_auth.SessionAuth("ok", "member"),
        Identity(user_id=MEMBER_A_OID, is_owner=False, raw_id=MEMBER_A_OID),
    )
    s.touch_user(MEMBER_A_OID)
    s.set_user_blocked(MEMBER_A_OID, True)
    assert web_auth.authenticate_identity(member_login.token, now=t0 + 3) == (web_auth.SessionAuth("forbidden"), None)

    # 非 qq / 非法 raw_id
    wx_tok = "tok-wx-identity"
    w.create_session(web_auth.hash_secret(wx_tok), "wx", MEMBER_B_OID, created_at=t0, expires_at=t0 + 3600)
    assert web_auth.authenticate_identity(wx_tok, now=t0 + 1) == (web_auth.SessionAuth("unauthorized"), None)
    bad_tok = "tok-bad-identity"
    w.create_session(web_auth.hash_secret(bad_tok), "qq", "cli-bad", created_at=t0, expires_at=t0 + 3600)
    assert web_auth.authenticate_identity(bad_tok, now=t0 + 1) == (web_auth.SessionAuth("unauthorized"), None)
    assert w.get_session(web_auth.hash_secret(bad_tok)) is None
