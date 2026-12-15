"""
tests/smoke_session_archive.py

会话归档 /archive 与对话记录导出 /export 的离线冒烟测试（不需要 API Key / Docker / MCP / 网络 / 真实 QQ / 真实 Modal）。
  A 存储层：schema v1/v2 -> v3 迁移（幂等 / 原子）、归档后聊天链路里全部不可见、archive_session 语义、运维接口
  B 渲染层：session_log 的 /export 渲染（各事件类型 / 不泄露路径 / 业务时区 / 围栏补齐 / 文件名 / 跨页取全）
自成一体：夹具照抄自 smoke_session.py / smoke_multiuser.py / smoke_cloud_service.py，不 import 其他 smoke 模块。
"""

import asyncio
import contextlib
import io
import json
import operator
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import types
from typing import Annotated

from typing_extensions import TypedDict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

for _k in (
    "GEMINI_API_KEY",
    "SILICON_FLOW_API_KEY",
    "HUGGINGFACEHUB_API_TOKEN",
    "AMAP_API_KEY",
    "MAGPIE_API_KEY",
    "TAVILY_API_KEY",
):
    os.environ[_k] = "dummy"  # 占位值：本测试绝不应使用真实 key
# 本机 .env 里可能有真实的 Modal 令牌 / 定时任务开关 / DEPLOY_MODE=cloud：load_dotenv 不覆盖已有的环境变量，所以下面几行能压过它。
# 云端场景由 _Svc 临时 monkeypatch config.DEPLOY_MODE；Modal 与 Docker 沙箱的入口都换成记账的替身。
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DEPLOY_MODE"] = "desktop"

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

# ── 桩模块：必须在 import app.services.chat_service 之前安装，避免 import 时需要 API Key / Milvus ──
import app  # noqa: E402
import app.agents  # noqa: E402
import app.memory  # noqa: E402
import app.services  # noqa: E402


def _stub(pkg, name, **attrs):
    m = types.ModuleType(f"{pkg.__name__}.{name}")
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[m.__name__] = m
    setattr(pkg, name, m)
    return m


async def _fake_extract_memory(user_text, *, user_id):
    return None


_stub(app.agents, "orchestrator", build_main_agents=None)
_stub(
    app.memory,
    "injector",
    build_initial_messages=lambda user_query, history_messages=None, *, user_id: [
        HumanMessage(content=user_query, name="user")
    ],
)
_stub(app.memory, "extractor", extract_and_store_memory=_fake_extract_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from app import config  # noqa: E402
from app.infra import checkpointer, modal_sandbox, session_store  # noqa: E402
from app.infra import sandbox as docker_sandbox  # noqa: E402
from app.infra.session_store import SessionEvent, SessionInfo, SessionStore  # noqa: E402
from app.runtime import hitl  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.services import file_staging, session_log  # noqa: E402
from app.tools import session_tools  # noqa: E402
from app.utils.files import IncomingFile  # noqa: E402
from app.utils.identity import owner_identity, resolve_platform_user  # noqa: E402

OWNER = "owner"
A_USER = "memberaaa1"
B_USER = "memberbbb2"

# 改造前（v1）的表结构：冻结的副本，不要引用 session_store 里的常量（它以后还会变）
_V1_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    processed_seq INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts REAL NOT NULL,
    type TEXT NOT NULL,
    payload TEXT NOT NULL,
    search_text TEXT NOT NULL DEFAULT '',
    event_key TEXT,
    UNIQUE(session_id, seq),
    UNIQUE(session_id, event_key)
);
CREATE INDEX IF NOT EXISTS idx_events_session_type ON events(session_id, type, seq);
CREATE TABLE IF NOT EXISTS turn_state (
    session_id TEXT PRIMARY KEY,
    user_text TEXT,
    outbox TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""
_DECOY_INDEX = "idx_sessions_user_active_updated"  # v3 要建的索引名：在库里放一张同名的表，就能让 v3 迁移在中途失败


class _Dir:
    """临时目录；退出时清掉全局 store 并删除目录（Windows 要求先关连接，所以各场景自己负责 close）。"""

    def __enter__(self):
        self.path = tempfile.mkdtemp(prefix="arch_")
        return self

    def __exit__(self, *exc):
        session_store.set_store(None)
        shutil.rmtree(self.path, ignore_errors=True)


def _raw(path: str, sql: str, args=()):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def _exec(path: str, *statements: str) -> None:
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        for sql in statements:
            conn.execute(sql)
    finally:
        conn.close()


def _make_v1_db(path: str, sessions=("s1", "s2"), active="s2") -> None:
    """用改造前的 schema 造一个 v1 库：含会话、事件、活动指针与挂起态。"""
    conn = sqlite3.connect(path, isolation_level=None)
    conn.executescript(_V1_SCHEMA)
    conn.execute("PRAGMA user_version=1")
    for i, sid in enumerate(sessions, 1):
        conn.execute(
            "INSERT INTO sessions(id, title, created_at, updated_at, processed_seq) VALUES (?,?,?,?,?)",
            (sid, f"旧会话{i}", 100.0 + i, 200.0 + i, 1),
        )
        conn.execute(
            "INSERT INTO events(session_id, seq, ts, type, payload, search_text) VALUES (?,?,?,?,?,?)",
            (
                sid,
                1,
                100.0 + i,
                "user_message",
                json.dumps({"text": f"旧消息{i} 北京"}, ensure_ascii=False),
                f"旧消息{i} 北京",
            ),
        )
    if sessions:
        conn.execute(
            "INSERT INTO turn_state(session_id, user_text, outbox, updated_at) VALUES (?,?,?,?)",
            (sessions[0], "挂起前的原话", "[]", 1.0),
        )
    conn.execute("INSERT INTO meta(key, value) VALUES ('active_session_id', ?)", (active,))
    conn.close()


def _make_v2_db(path: str) -> None:
    """v2 库（多用户，还没有 archived_at）：在 v1 库上补 user_id 列、users 表、旧索引与 user_version=2。"""
    _make_v1_db(path)
    _exec(
        path,
        "ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT 'owner'",
        "CREATE INDEX idx_sessions_user_updated ON sessions(user_id, updated_at DESC)",
        "CREATE TABLE users (user_id TEXT PRIMARY KEY, label TEXT NOT NULL DEFAULT '', blocked INTEGER NOT NULL DEFAULT 0,"
        " first_seen REAL NOT NULL, last_seen REAL NOT NULL)",
        "UPDATE meta SET key='active_session_id:owner' WHERE key='active_session_id'",
        "PRAGMA user_version=2",
    )


def _columns(path: str) -> list:
    return [r[1] for r in _raw(path, "PRAGMA table_info(sessions)")]


def _indexes(path: str) -> set:
    return {r[0] for r in _raw(path, "SELECT name FROM sqlite_master WHERE type='index'")}


def _version(path: str) -> int:
    return _raw(path, "PRAGMA user_version")[0][0]


def _mk(store, user_id, title, *texts, ts=None):
    """建一个会话并写入若干 user_message（每条一个“轮”）；ts 给了就把 updated_at 固定成它（避免时钟分辨率让排序不确定）。"""
    info = store.create_session(title, activate=False, user_id=user_id)
    for text in texts:
        store.emit_event(info.id, "user_message", {"text": text, "processed_text": text, "has_image": False})
    if ts is not None:
        store._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (ts, info.id))
    return info


# ══════════════════════════════════════════════════════════════════════════════
# A 存储层
# ══════════════════════════════════════════════════════════════════════════════


def test_a1_migrate_v1_to_v3():
    """v1 库用新代码打开：一路迁移到 v3，数据原样保留，archived_at 为空；再次打开幂等。"""
    with _Dir() as d:
        path = os.path.join(d.path, "sessions.db")
        _make_v1_db(path)
        assert _version(path) == 1 and "archived_at" not in _columns(path)
        s = SessionStore(path)
        try:
            assert _version(path) == 3
            assert "archived_at" in _columns(path) and "user_id" in _columns(path)
            assert {"idx_sessions_user_updated", _DECOY_INDEX, "idx_events_session_type"} <= _indexes(path), _indexes(
                path
            )
            assert _raw(path, "SELECT COUNT(*) FROM sessions WHERE archived_at IS NOT NULL")[0][0] == 0
            infos = s.list_sessions(10, user_id=OWNER)
            assert [i.id for i in infos] == ["s2", "s1"] and all(
                i.archived_at is None and not i.is_archived for i in infos
            )
            assert s.get_active_session_id(user_id=OWNER) == "s2"
            assert s.load_turn_state("s1").user_text == "挂起前的原话"
            assert len(s.search_events("北京", user_id=OWNER)) == 2
        finally:
            s.close()
        before = (
            _raw(path, "SELECT id, user_id, title, processed_seq, archived_at FROM sessions ORDER BY id"),
            _raw(path, "SELECT key, value FROM meta ORDER BY key"),
            sorted(_indexes(path)),
        )
        s = SessionStore(path)
        s.close()
        after = (
            _raw(path, "SELECT id, user_id, title, processed_seq, archived_at FROM sessions ORDER BY id"),
            _raw(path, "SELECT key, value FROM meta ORDER BY key"),
            sorted(_indexes(path)),
        )
        assert before == after and _version(path) == 3


def test_a2_migrate_v2_to_v3():
    """v2 库（已有多用户、没有 archived_at）打开：只补 v3 的列与索引，v2 的数据与旧索引不动。"""
    with _Dir() as d:
        path = os.path.join(d.path, "sessions.db")
        _make_v2_db(path)
        assert _version(path) == 2 and "archived_at" not in _columns(path)
        rows_before = _raw(
            path, "SELECT id, user_id, title, created_at, updated_at, processed_seq FROM sessions ORDER BY id"
        )
        s = SessionStore(path)
        try:
            assert _version(path) == 3 and "archived_at" in _columns(path)
            assert {"idx_sessions_user_updated", _DECOY_INDEX} <= _indexes(path)
            assert (
                _raw(path, "SELECT id, user_id, title, created_at, updated_at, processed_seq FROM sessions ORDER BY id")
                == rows_before
            )
            assert s.get_active_session_id(user_id=OWNER) == "s2"
        finally:
            s.close()
        # 全新库与旧库走同一条路径：得到同样的 schema
        fresh = os.path.join(d.path, "fresh.db")
        SessionStore(fresh).close()
        assert _columns(fresh) == _columns(path) and _indexes(fresh) == _indexes(path) and _version(fresh) == 3


def test_a3_migration_is_atomic_and_v2_marker_is_literal():
    """v3 迁移中途失败整体回滚（列没加、版本号停在 2），修好后再开能完成；v2 迁移只把版本写成 2，不会让 v1 库跳过 v3。"""
    with _Dir() as d:
        # 1) v1 库 + 一张和 v3 索引同名的表：v2 迁移成功（版本 2），v3 在建索引时失败 -> ALTER TABLE 也要回滚
        path = os.path.join(d.path, "sessions.db")
        _make_v1_db(path)
        _exec(path, f"CREATE TABLE {_DECOY_INDEX}(x)")
        try:
            SessionStore(path)
            raise AssertionError("v3 迁移失败应向上抛")
        except sqlite3.OperationalError:
            pass
        assert _version(path) == 2, f"v3 失败后版本应停在 2，实际 {_version(path)}"
        assert "archived_at" not in _columns(path), "v3 失败应连 ALTER TABLE 一起回滚"
        _exec(path, f"DROP TABLE {_DECOY_INDEX}")
        s = SessionStore(path)
        try:
            assert _version(path) == 3 and "archived_at" in _columns(path) and _DECOY_INDEX in _indexes(path)
            assert [i.id for i in s.list_sessions(10, user_id=OWNER)] == ["s2", "s1"]
        finally:
            s.close()

        # 2) 把 _migrate_v3 换成空操作：v1 库只能被标成 2（_migrate_v2 末尾不能写 _SCHEMA_VERSION）
        path2 = os.path.join(d.path, "v1_only.db")
        _make_v1_db(path2)
        orig = SessionStore._migrate_v3
        SessionStore._migrate_v3 = lambda self: None
        try:
            SessionStore(path2).close()
        finally:
            SessionStore._migrate_v3 = orig
        assert _version(path2) == 2, f"v2 迁移必须把版本写成字面量 2，实际 {_version(path2)}"
        SessionStore(path2).close()  # 之后用真实代码再开，v3 照常补上
        assert _version(path2) == 3 and "archived_at" in _columns(path2)


def test_a4_future_version_rejected():
    """版本号高于代码支持的版本（v4）仍拒绝打开，错误信息保持原样。"""
    with _Dir() as d:
        path = os.path.join(d.path, "future.db")
        _make_v1_db(path)
        _exec(path, "PRAGMA user_version=4")
        try:
            SessionStore(path)
            raise AssertionError("版本过高应拒绝打开")
        except RuntimeError as e:
            assert "高于当前代码支持" in str(e), e
        assert _version(path) == 4, "拒绝打开时不能动版本号"


class _Env:
    """临时目录里的 SessionStore；退出时先关连接再删目录。"""

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="arch_store_")
        self.store = SessionStore(os.path.join(self.dir, "sessions.db"))
        session_store.set_store(self.store)
        return self

    def __exit__(self, *exc):
        session_store.close_store()
        self.store.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def test_a5_archived_session_is_invisible():
    """归档后聊天链路里的全部读写入口都当它不存在；前缀解析不会因为它产生假歧义。"""
    with _Env() as env:
        s = env.store
        old = _mk(s, A_USER, "最旧", "旧话题 苹果", ts=100.0)
        mid = _mk(s, A_USER, "中间", "中间话题 苹果", ts=200.0)
        new = _mk(s, A_USER, "最新", "新话题 苹果", ts=300.0)
        other = _mk(s, B_USER, "别人", "别人的话题 苹果", ts=250.0)
        s.set_active_session(new.id, user_id=A_USER)
        s.emit_event(new.id, "user_message", {"text": "未处理的入站"})  # 让 new 有待处理事件
        assert new.id in s.sessions_with_pending()

        assert s.archive_session(new.id, user_id=A_USER) is True
        # 读取入口
        assert new.id not in [i.id for i in s.list_sessions(10, user_id=A_USER)]
        assert [i.id for i in s.list_sessions(10, user_id=A_USER)] == [mid.id, old.id]
        assert s.get_session(new.id) is None and s.get_session(new.id, user_id=A_USER) is None, (
            "不带 user_id 也查不到（wake 唤不醒它）"
        )
        got = s.get_session(new.id, user_id=A_USER, include_archived=True)
        assert got is not None and got.is_archived and got.archived_at is not None
        assert (
            s.resolve_session(new.id, user_id=A_USER) is None and s.resolve_session(new.id[:8], user_id=A_USER) is None
        )
        assert new.id not in s.sessions_with_pending(), "已归档的会话不能再被启动恢复 / wake 选中"
        # 搜索
        hits = {e.session_id for e in s.search_events("苹果", user_id=A_USER)}
        assert hits == {mid.id, old.id}, hits
        assert s.search_events("未处理的入站", user_id=A_USER) == []
        assert s.search_events("苹果", user_id=A_USER, session_id=new.id) == [], "显式指定已归档会话也搜不到"
        # 写入口：报错与“不存在”完全一致
        for call in (
            lambda: s.set_active_session(new.id, user_id=A_USER),
            lambda: s.rename_session(new.id, "改名", user_id=A_USER),
        ):
            try:
                call()
                raise AssertionError("归档会话不应能被操作")
            except ValueError as e:
                assert str(e) == f"会话不存在: {new.id}", e
        assert s._conn.execute("SELECT title FROM sessions WHERE id = ?", (new.id,)).fetchone()[0] == "最新", (
            "rename 不能改到它"
        )
        # 活动指针：指针被清，回落到最近更新的未归档会话（不是别人的）
        assert s.get_active_session_id(user_id=A_USER) == mid.id
        assert s.get_active_session_id(user_id=B_USER) == other.id, (
            "B 没有指针：回落到它自己最近的会话，不受 A 的归档影响"
        )

        # 全归档：回落不到任何会话 -> 新建默认会话（未归档、无标题、成为活动会话）
        assert s.archive_session(mid.id, user_id=A_USER) and s.archive_session(old.id, user_id=A_USER)
        fresh = s.get_active_session_id(user_id=A_USER)
        assert fresh not in (new.id, mid.id, old.id)
        info = s.get_session(fresh, user_id=A_USER)
        assert info is not None and info.title == "" and not info.is_archived
        assert [i.id for i in s.list_sessions(10, user_id=A_USER)] == [fresh]
        assert s.get_active_session_id(user_id=A_USER) == fresh, "新建的默认会话成为活动会话，且幂等"


def test_a6_prefix_has_no_false_ambiguity():
    """两个会话共享前缀、其中一个已归档：用这个前缀解析仍然唯一命中未归档的那个。"""
    with _Env() as env:
        s = env.store
        for sid, ts in (("ab01aaaa", 100.0), ("ab02bbbb", 200.0)):
            s._conn.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at, processed_seq, user_id) VALUES (?,?,?,?,0,?)",
                (sid, sid, ts, ts, A_USER),
            )
        try:
            s.resolve_session("ab", user_id=A_USER)
            raise AssertionError("两个未归档会话共享前缀应报多义")
        except ValueError as e:
            assert "匹配到 2 个会话" in str(e), e
        assert s.archive_session("ab01aaaa", user_id=A_USER)
        hit = s.resolve_session("ab", user_id=A_USER)
        assert hit is not None and hit.id == "ab02bbbb", hit
        assert s.resolve_session("ab01", user_id=A_USER) is None
        assert s.resolve_session("ab01aaaa", user_id=A_USER) is None
        # 运维视角（含已归档）：同一个前缀又是多义，能精确定位已归档的那个
        try:
            s.resolve_session_any("ab")
            raise AssertionError("运维解析含已归档会话，前缀 ab 应多义")
        except ValueError:
            pass
        assert s.resolve_session_any("ab01").id == "ab01aaaa"


def test_a7_archive_session_semantics():
    """archive_session：他人 / 不存在 / 已归档都返回 False 且不改任何东西；成功则清 turn_state、清指针、不动 events 与 updated_at。"""
    with _Env() as env:
        s = env.store
        mine = _mk(s, A_USER, "我的", "第一句", "第二句", ts=500.0)
        keep = _mk(s, A_USER, "另一个", "另一句", ts=400.0)
        theirs = _mk(s, B_USER, "别人的", "别人的话", ts=300.0)
        s.set_active_session(mine.id, user_id=A_USER)
        s.save_turn_state(mine.id, "挂起的原话", [{"x": 1}])
        s.save_turn_state(keep.id, "另一个的挂起", [])

        def snapshot(sid):
            return (
                tuple(
                    s._conn.execute(
                        "SELECT updated_at, processed_seq, archived_at, title FROM sessions WHERE id = ?", (sid,)
                    ).fetchone()
                ),
                [(e.seq, e.type, e.payload) for e in s.get_events(sid, limit=100)],
                s.load_turn_state(sid),
            )

        # 他人的会话（哪怕给了完整 id）/ 不存在的 id：False，且 B 的会话、指针、turn_state 都没变
        theirs_before, mine_before = snapshot(theirs.id), snapshot(mine.id)
        assert s.archive_session(theirs.id, user_id=A_USER) is False
        assert s.archive_session("不存在的id", user_id=A_USER) is False
        assert snapshot(theirs.id) == theirs_before and snapshot(mine.id) == mine_before
        assert s.get_active_session_id(user_id=A_USER) == mine.id

        events_before = [(e.seq, e.ts, e.type, e.payload) for e in s.get_events(mine.id, limit=100)]
        assert s.archive_session(mine.id, user_id=A_USER) is True
        row = s._conn.execute(
            "SELECT updated_at, processed_seq, archived_at FROM sessions WHERE id = ?", (mine.id,)
        ).fetchone()
        assert row["archived_at"] is not None and row["updated_at"] == 500.0, "不改 updated_at"
        assert row["processed_seq"] == mine_before[0][1]
        assert [(e.seq, e.ts, e.type, e.payload) for e in s.get_events(mine.id, limit=100)] == events_before, (
            "events 原样保留"
        )
        assert s.load_turn_state(mine.id) is None, "turn_state 在同一个事务里被清掉"
        assert s.load_turn_state(keep.id).user_text == "另一个的挂起", "别的会话的挂起态不受影响"
        assert (
            s._conn.execute("SELECT 1 FROM meta WHERE key = ?", (f"active_session_id:{A_USER}",)).fetchone() is None
        ), "活动指针被清"

        # 已归档：再归档一次是 False，archived_at 不被改写
        first_stamp = row["archived_at"]
        assert s.archive_session(mine.id, user_id=A_USER) is False
        assert s._conn.execute("SELECT archived_at FROM sessions WHERE id = ?", (mine.id,)).fetchone()[0] == first_stamp

        # 归档的不是活动会话：指针保持不动
        s.set_active_session(keep.id, user_id=A_USER)
        extra = _mk(s, A_USER, "要归档的", "x", ts=100.0)
        assert s.archive_session(extra.id, user_id=A_USER)
        assert s.get_active_session_id(user_id=A_USER) == keep.id
        assert (
            s._conn.execute("SELECT value FROM meta WHERE key = ?", (f"active_session_id:{A_USER}",)).fetchone()[0]
            == keep.id
        )

        # 事件级接口仍然能写进刚归档的会话（只影响日志）：归档不是锁
        assert s.emit_event(mine.id, "scheduled_push", {"title": "t", "text": "p"}) is not None
        try:
            s.archive_session("x", user_id="非法 id")
            raise AssertionError("非法 user_id 应报 ValueError")
        except ValueError:
            pass


def test_a8_ops_interfaces():
    """运维接口：*_any / count_sessions(archived=) / peek_active_session_id（只读）/ unarchive_session / delete_session。"""
    with _Env() as env:
        s = env.store
        a1 = _mk(s, A_USER, "A一", "话一", ts=100.0)
        a2 = _mk(s, A_USER, "A二", "话二", ts=200.0)
        b1 = _mk(s, B_USER, "B一", "话三", ts=300.0)
        s.set_active_session(a2.id, user_id=A_USER)
        s.archive_session(a1.id, user_id=A_USER)

        ids = lambda **kw: [i.id for i in s.list_sessions_any(50, **kw)]  # noqa: E731
        assert ids() == [b1.id, a2.id, a1.id], "archived=None 保持原有行为：含已归档"
        assert ids(archived=True) == [a1.id] and ids(archived=False) == [b1.id, a2.id]
        assert ids(user_id=A_USER) == [a2.id, a1.id] and ids(user_id=A_USER, archived=True) == [a1.id]
        assert s.list_sessions_any(50, archived=True)[0].is_archived
        assert (
            s.count_sessions() == 3 and s.count_sessions(archived=True) == 1 and s.count_sessions(archived=False) == 2
        )
        assert s.count_sessions(user_id=A_USER) == 2
        assert (
            s.count_sessions(user_id=A_USER, archived=False) == 1
            and s.count_sessions(user_id=B_USER, archived=True) == 0
        )
        assert s.resolve_session_any(a1.id[:10]).id == a1.id and s.resolve_session(a1.id, user_id=A_USER) is None

        # peek_active_session_id 只读：指针有效就返回；没有指针 / 指向已归档会话返回 None；绝不新建会话、不写库
        assert s.peek_active_session_id(user_id=A_USER) == a2.id
        assert s.peek_active_session_id(user_id=B_USER) is None, "B 没有指针：不回落、不新建"
        s.archive_session(a2.id, user_id=A_USER)  # 指针随归档被清
        assert s.peek_active_session_id(user_id=A_USER) is None
        s._conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (f"active_session_id:{B_USER}", a1.id),
        )  # 指针指向别人的、已归档的会话
        assert s.peek_active_session_id(user_id=B_USER) is None
        assert s.peek_active_session_id(user_id="含非法字符!") is None, "库里的脏 user_id 不抛"

        def state():
            return s.count_sessions(), [
                tuple(r) for r in s._conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall()
            ]

        before = state()
        for uid in (A_USER, B_USER, OWNER):
            s.peek_active_session_id(user_id=uid)
        assert state() == before and before[0] == 3, "peek 不写库、不建会话"

        # unarchive_session：恢复可见，但不会自动变成活动会话；events 与 updated_at 原样
        updated_before = s._conn.execute("SELECT updated_at FROM sessions WHERE id = ?", (a1.id,)).fetchone()[0]
        assert s.unarchive_session(a1.id) is True
        assert s.unarchive_session(a1.id) is False, "没归档的会话再恢复是 False"
        assert s.unarchive_session("不存在") is False
        got = s.get_session(a1.id, user_id=A_USER)
        assert got is not None and not got.is_archived and got.updated_at == updated_before and got.turns == 1
        assert s.resolve_session(a1.id[:8], user_id=A_USER).id == a1.id
        assert s.get_active_session_id(user_id=A_USER) == a1.id, (
            "没有指针时回落到最近的未归档会话（这里恰好是刚恢复的）"
        )
        # delete_session 对已归档会话同样可用（硬删：事件与会话行都没了）
        assert s.delete_session(a2.id) is True
        assert s.get_session(a2.id, include_archived=True) is None and s.get_events(a2.id) == []
        assert s.delete_session(a2.id) is False


# ══════════════════════════════════════════════════════════════════════════════
# B 渲染层（纯函数，离线）
# ══════════════════════════════════════════════════════════════════════════════

TS0 = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC = 2023-11-15 06:13:20 Asia/Shanghai（+8）


class _TZ:
    """临时切换业务时区 config.DEFAULT_TIMEZONE。"""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.old = config.DEFAULT_TIMEZONE
        config.DEFAULT_TIMEZONE = self.name

    def __exit__(self, *exc):
        config.DEFAULT_TIMEZONE = self.old


def _info(title="苹果的做法", turns=2, sid="a1b2c3d4e5f60718293a4b5c6d7e8f90", created=TS0, updated=TS0 + 90):
    return SessionInfo(
        id=sid, title=title, created_at=created, updated_at=updated, processed_seq=0, user_id=A_USER, turns=turns
    )


def _ev(seq, type_, ts=None, **payload):
    return SessionEvent(
        id=seq, session_id="x", seq=seq, ts=TS0 + seq if ts is None else ts, type=type_, payload=payload
    )


def test_b1_render_event_types():
    """头部信息与五类事件的渲染；has_exportable_content 的判定。"""
    events = [
        _ev(1, "user_message", text="你好\r\n第二行", processed_text="翻译后的文本", has_image=False),
        _ev(2, "user_message", text="看看这张图", processed_text="x", has_image=True),
        _ev(3, "assistant_message", text="这是回答", image_count=2),
        _ev(4, "scheduled_push", title="喝水提醒", text="该喝水了", mode="reminder", job_id="j1", run_id="r1"),
        _ev(
            5, "file_uploaded", name="报告.pdf", size=1536, path="/secret/inbox/abc/报告_1234.pdf", role="member", gen=1
        ),
        _ev(6, "session_reset"),
        _ev(7, "assistant_message", text="没有图片的回答", image_count=0),
    ]
    with _TZ("Asia/Shanghai"):
        md = session_log.render_session_markdown(_info(), events, exported_at=TS0 + 3600)
    lines = md.split("\n")
    assert lines[0] == "# 会话记录：苹果的做法", lines[0]
    assert "- 会话 ID：a1b2c3d4e5f60718293a4b5c6d7e8f90（简写 a1b2c3d4）" in md
    assert "- 创建时间：2023-11-15 06:13:20（Asia/Shanghai）" in md
    assert "- 最后活跃：2023-11-15 06:14:50（Asia/Shanghai）" in md
    assert "- 导出时间：2023-11-15 07:13:20（Asia/Shanghai）" in md
    assert "- 对话轮数：2" in md and "\n---\n" in md
    assert "## 用户 · 2023-11-15 06:13:21\n\n你好\n第二行\n" in md, "原文 text（不是 processed_text），换行统一成 \\n"
    assert "翻译后的文本" not in md and "\r" not in md
    assert "## 用户 · 2023-11-15 06:13:22\n\n看看这张图\n[附图片]\n" in md
    assert "## 助手 · 2023-11-15 06:13:23\n\n这是回答\n[随回复发出图片 2 张]\n" in md
    assert "## 定时推送 · 2023-11-15 06:13:24\n\n**喝水提醒**\n\n该喝水了\n" in md
    assert "\n> [上传文件] 报告.pdf（1.5 KB）\n" in md
    assert "\n> --- 上下文已重置（2023-11-15 06:13:26） ---\n" in md
    assert "没有图片的回答\n" in md and "[随回复发出图片 0 张]" not in md
    assert md.endswith("\n") and not md.endswith("\n\n\n")
    # 空标题
    assert session_log.render_session_markdown(_info(title=""), [], exported_at=TS0).startswith(
        "# 会话记录：（无标题）\n"
    )
    # 只有上传记录 / 重置标记（没有任何一句对话）不值得导出
    assert session_log.has_exportable_content(events)
    assert not session_log.has_exportable_content([])
    assert not session_log.has_exportable_content([_ev(1, "file_uploaded", name="a", size=1), _ev(2, "session_reset")])
    for t in ("user_message", "assistant_message", "scheduled_push"):
        assert session_log.has_exportable_content([_ev(1, t, text="x")]), t


def test_b2_no_path_leak_and_urls_kept():
    """file_uploaded 的 path 等其他字段绝不进导出；正文里的 URL 原样保留。"""
    url = "https://example.com/a/b?x=1&y=2 和 www.example.org/path"
    events = [
        _ev(
            1,
            "file_uploaded",
            name="a.txt",
            size=10,
            path=r"C:\Users\me\secret\a.txt",
            role="owner",
            gen=3,
            extra="机密附加字段",
        ),
        _ev(2, "file_uploaded", name="b\n换行.txt", size=2 * 1024 * 1024, path="/workspace/inbox/sid/b.txt"),
        _ev(3, "user_message", text=f"看这个 {url}"),
        _ev(4, "assistant_message", text=f"回复里也有 {url}"),
        _ev(5, "scheduled_push", title="带链接 https://t.example.com/x", text=f"正文 {url}"),
    ]
    md = session_log.render_session_markdown(_info(), events, exported_at=TS0)
    for leaked in ("secret", "inbox", "Users", "workspace", "机密附加字段"):
        assert leaked not in md, f"导出泄露了 {leaked!r}"
    assert "> [上传文件] a.txt（10 B）" in md
    assert "> [上传文件] b 换行.txt（2.0 MB）" in md, "文件名里的换行被压成空格，不能打断引用块"
    assert md.count(url) == 3, "URL 原样保留（不脱敏、不省略）"
    assert "**带链接 https://t.example.com/x**" in md


def test_b3_business_timezone():
    """所有时间按业务时区 config.DEFAULT_TIMEZONE 渲染，不是服务器本地时区。"""
    events = [_ev(1, "user_message", ts=TS0, text="hi")]
    with _TZ("Asia/Shanghai"):
        sh = session_log.render_session_markdown(_info(), events, exported_at=TS0)
    with _TZ("UTC"):
        utc = session_log.render_session_markdown(_info(), events, exported_at=TS0)
    with _TZ("America/New_York"):
        ny = session_log.render_session_markdown(_info(), events, exported_at=TS0)
    assert "## 用户 · 2023-11-15 06:13:20" in sh and "- 创建时间：2023-11-15 06:13:20（Asia/Shanghai）" in sh
    assert "## 用户 · 2023-11-14 22:13:20" in utc and "- 创建时间：2023-11-14 22:13:20（UTC）" in utc
    assert "## 用户 · 2023-11-14 17:13:20" in ny and "（America/New_York）" in ny
    assert sh != utc
    # 显式给 tz_name 时以它为准，不看配置
    with _TZ("UTC"):
        explicit = session_log.render_session_markdown(_info(), events, exported_at=TS0, tz_name="Asia/Shanghai")
    assert explicit == sh


def test_b4_unbalanced_code_fence_is_closed():
    """某段正文里 ``` 出现奇数次就在该段末尾补一个闭合围栏，后面的内容不会被渲染成代码块；偶数次不动。"""
    odd = "先看代码：\n```python\nprint(1)\n（输出被截断，没有结束围栏）"
    even = "完整代码：\n```\nx\n```\n结束"
    events = [
        _ev(1, "user_message", text=odd),
        _ev(2, "assistant_message", text=even),
        _ev(3, "assistant_message", text="最后一段普通文字", image_count=0),
        _ev(4, "scheduled_push", title="t", text="```未闭合"),
    ]
    md = session_log.render_session_markdown(_info(), events, exported_at=TS0)
    assert odd + "\n```\n" in md, "奇数围栏：段末补一个"
    assert md.count("```") == 2 + 2 + 2, md.count("```")  # 奇数段补成 2、偶数段原本 2、推送段补成 2
    seg = md.split("## 助手")[1]  # 第一个助手段（偶数围栏）
    assert even in seg and seg.count("```") == 2, "偶数围栏的段不补"
    # 每个二级标题段内围栏都是成对的：后面的段不会被前面的代码块吞掉
    for chunk in md.split("\n## ")[1:]:
        assert chunk.count("```") % 2 == 0, chunk


def test_b5_export_filename():
    """文件名：会话_<8位简写>[_<标题前16字>].md；只含结尾一个 .，不含 URL / 域名样片段；长标题截断；空标题省略。"""

    def mk(title, sid="a1b2c3d4e5f6"):
        return session_log.make_export_filename(_info(title=title, sid=sid))

    assert mk("苹果的做法") == "会话_a1b2c3d4_苹果的做法.md"
    assert mk("") == "会话_a1b2c3d4.md" and mk("   ") == "会话_a1b2c3d4.md"
    for title in (
        "看看 https://evil.example.com/x?a=1 这个",
        "访问 www.example.com 的页面",
        "v1.2.3 发布说明 notes.md",
        'a/b\\c:d*e?f"g<h>i|j',
        "....",
        "名字.bak.exe",
        "CON",
        "带\n换行\t制表",
    ):
        name = mk(title)
        assert name.endswith(".md") and name.count(".") == 1, (title, name)
        assert "http" not in name and "www" not in name and "example" not in name and "evil" not in name, (title, name)
        assert not any(ch in name for ch in '/\\:*?"<>|\n\t '), (title, name)
        assert name.startswith("会话_a1b2c3d4"), (title, name)
    assert mk("看看 https://evil.example.com/x?a=1 这个") == "会话_a1b2c3d4_看看_这个.md"
    assert mk("v1.2.3 发布说明") == "会话_a1b2c3d4_v1_2_3_发布说明.md"
    assert mk("....") == "会话_a1b2c3d4.md", "标题只剩分隔符时省略标题段"
    assert mk("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸") == "会话_a1b2c3d4_一二三四五六七八九十甲乙丙丁戊己.md", (
        "标题只取前 16 个字"
    )
    assert mk("a" * 100) == "会话_a1b2c3d4_" + "a" * 16 + ".md"
    assert mk("x", sid="ABCDEF123456").startswith("会话_ABCDEF12_")


def test_b6_collect_export_events_pages():
    """collect_export_events 跨页取全（>500 条）、按 seq 严格递增、只含可导出类型。"""
    with _Env() as env:
        s = env.store
        info = s.create_session("很长的会话", activate=False, user_id=A_USER)
        kinds = (
            "user_message",
            "tool_call",
            "assistant_message",
            "tool_result",
            "file_uploaded",
            "expert_report",
            "scheduled_push",
            "approval",
            "session_reset",
            "turn_failed",
        )
        expected = []
        for i in range(1300):
            kind = kinds[i % len(kinds)]
            seq = s.emit_event(info.id, kind, {"text": f"第{i}条", "name": f"f{i}", "size": i})
            if kind in session_log.EXPORT_EVENT_TYPES:
                expected.append(seq)
        got = session_log.collect_export_events(s, info.id)
        seqs = [e.seq for e in got]
        assert len(expected) == 650 and seqs == expected, (len(seqs), len(expected))
        assert seqs == sorted(set(seqs)), "按 seq 严格递增、没有重复"
        assert {e.type for e in got} == set(session_log.EXPORT_EVENT_TYPES)
        # 刚好整页（500 条可导出事件）也要正确结束，不死循环、不丢条
        one = s.create_session("整页", activate=False, user_id=A_USER)
        for i in range(500):
            s.emit_event(one.id, "user_message", {"text": str(i)})
        assert len(session_log.collect_export_events(s, one.id)) == 500
        empty = s.create_session("空", activate=False, user_id=A_USER)
        assert session_log.collect_export_events(s, empty.id) == []
        # 渲染大会话：直接出文本，不依赖 LLM 与网络
        md = session_log.render_session_markdown(s.get_session(info.id), got, exported_at=TS0)
        assert md.count("## 用户 ·") == 130 and md.count("## 助手 ·") == 130 and md.count("## 定时推送 ·") == 130


# ══════════════════════════════════════════════════════════════════════════════
# C 服务层：真实 AsyncSqliteSaver + SessionStore + 脚本化假主图（图里的“模型”调用次数可数）
# ══════════════════════════════════════════════════════════════════════════════

ID = owner_identity()
MEMBER = resolve_platform_user("MEMBERAAA0001")
MEMBER_B = resolve_platform_user("MEMBERBBB0002")
SLOW_SECONDS = 0.6
BUSY_PREFIX = "上一条消息还在处理中，请稍候再发。"
SWITCH_FOOTER = "用 /switch <序号或id前缀> 切换，/new [标题] 新建，/archive <id前缀> 归档，/export <id前缀> 导出记录。"
PERMANENT_NOTE = "归档后在聊天里无法再查看或恢复。"
MEMBER_NOTE = "记录不会被彻底删除，需要彻底删除请联系管理员。"
RESET_TEXT = "对话上下文已清空"


class _GS(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


def _build_agent(saver, calls):
    """最小的主图：每次“模型”调用记一条；文本含 NEEDAUTH 时挂起一个授权中断；含 SLOW 时慢 SLOW_SECONDS 秒。"""

    async def node(state):
        calls.append(1)
        text = str(getattr(state["messages"][-1], "content", ""))
        if "SLOW" in text:
            await asyncio.sleep(SLOW_SECONDS)
        if "NEEDAUTH" in text:
            decision = interrupt("🛡️ 需要授权，请回复 Y/N")
            return {"messages": [AIMessage(content=f"授权结果={decision}")]}
        return {"messages": [AIMessage(content=f"回复:{text}")]}

    g = StateGraph(_GS)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile(checkpointer=saver)


class _Svc:
    """异步上下文：临时目录里的真实 AsyncSqliteSaver + SessionStore + 假主图，装进 chat_service；
    Docker 沙箱 / Modal / 宿主机 inbox 的入口换成会记账的替身（self.log），退出时全部还原。
    fail 是 {"modal"/"inbox"/"checkpoint": True} 形式的故障注入开关。"""

    def __init__(self, *, cloud: bool = False, **cfg):
        self.cloud, self.cfg = cloud, cfg
        self.log: list = []
        self.fail: dict = {}
        self.model_calls: list = []

    async def __aenter__(self):
        self.base = tempfile.mkdtemp(prefix="arch_svc_")
        self.saver = await checkpointer.open_checkpointer(os.path.join(self.base, "db", "checkpoints.db"))
        self.store = SessionStore(os.path.join(self.base, "db", "sessions.db"))
        session_store.set_store(self.store)
        self.agent = _build_agent(self.saver, self.model_calls)
        self._patches: list = []
        overrides = {"DEPLOY_MODE": "cloud" if self.cloud else "desktop", **self.cfg}
        for k, v in overrides.items():
            self._patch(config, k, v)
        self._patch(docker_sandbox, "reset_sandbox", lambda: self.log.append(("docker.reset_sandbox",)))
        self._patch(file_staging, "clear_session_inbox", self._clear_inbox)
        self._patch(modal_sandbox, "reset_session", self._modal_reset)
        self._patch(
            modal_sandbox, "interrupt_session_nowait", lambda uid, sid: self.log.append(("modal.interrupt", uid, sid))
        )
        self._patch(modal_sandbox, "reset_user", lambda uid: self.log.append(("modal.reset_user", uid)) or 0)
        orig_delete = self.saver.adelete_thread

        async def adelete_thread(sid):
            self.log.append(("checkpoint.delete", sid, self._archived(sid)))
            if self.fail.get("checkpoint"):
                raise RuntimeError("boom-checkpoint")
            return await orig_delete(sid)

        self._patch(self.saver, "adelete_thread", adelete_thread)
        cs._reset_runtime_state()
        self._saved_cs = (cs.chat_state._initialized, cs.chat_state._agents, cs.chat_state._checkpointer)
        cs.chat_state._agents = {"owner": self.agent, "member": self.agent}
        cs.chat_state._initialized, cs.chat_state._checkpointer = True, self.saver
        return self

    async def __aexit__(self, *exc):
        cs._reset_runtime_state()
        cs.chat_state._initialized, cs.chat_state._agents, cs.chat_state._checkpointer = self._saved_cs
        for obj, attr, old in reversed(self._patches):
            setattr(obj, attr, old)
        await checkpointer.close_checkpointer(self.saver)
        session_store.close_store()
        self.store.close()
        shutil.rmtree(self.base, ignore_errors=True)
        return False

    def _patch(self, obj, attr, new):
        self._patches.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, new)

    def _archived(self, sid) -> bool:
        info = self.store.get_session(sid, include_archived=True)
        return bool(info is not None and info.is_archived)

    def _clear_inbox(self, sid):
        self.log.append(("inbox.clear", sid, threading.get_ident(), self._archived(sid)))
        if self.fail.get("inbox"):
            raise OSError("boom-inbox")

    def _modal_reset(self, uid, sid):
        self.log.append(("modal.reset_session", uid, sid, threading.get_ident(), self._archived(sid)))
        if self.fail.get("modal"):
            raise RuntimeError("boom-modal")

    def calls(self, name):
        return [e for e in self.log if e[0] == name]

    def set_updated(self, sid, ts):
        self.store._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (ts, sid))

    async def messages(self, sid):
        state = await self.agent.aget_state({"configurable": {"thread_id": sid}})
        return state.values.get("messages", [])

    async def pending(self, sid) -> bool:
        return hitl.has_pending_interrupts(await self.agent.aget_state({"configurable": {"thread_id": sid}}))

    def snapshot(self, sid):
        """会话的全部可观察状态：事件、updated_at、游标、归档标记。"""
        info = self.store.get_session(sid, include_archived=True)
        return (
            [(e.seq, e.ts, e.type, e.payload) for e in self.store.get_events(sid, limit=1000)],
            info.updated_at,
            info.processed_seq,
            info.archived_at,
        )


def _sid(user_id):
    return cs.get_active_session_id(user_id=user_id)


async def _say(identity, text, **kw):
    return await cs.process_message(text, identity=identity, **kw)


def _not_found(ref):
    return f"没有找到会话「{ref}」，用 /sessions 查看列表。"


def _run(coro_fn):
    return lambda: asyncio.run(coro_fn())


async def test_c1_archive_active_with_fallback():
    """/archive（无参数）归档活动会话：回落到最近的未归档会话；之后 /sessions 序号收缩，/switch /export /archive 都说没找到；
    checkpoint 被删、事件日志仍在；全程不调用模型。"""
    async with _Svc() as v:
        await _say(ID, "第一个会话的话题")
        s1 = _sid("owner")
        await _say(ID, "/new 第二会话")
        s2 = _sid("owner")
        await _say(ID, "第二会话的话题")
        v.set_updated(s1, 100.0)
        v.set_updated(s2, 200.0)
        assert s1 != s2 and len(await v.messages(s2)) == 2 and len(await v.messages(s1)) == 2
        events_before = v.snapshot(s2)[0]
        calls_before = len(v.model_calls)

        r = await _say(ID, "/archive")
        assert r.text == (
            f"已归档会话 {s2[:8]}「第二会话」（1轮）。已自动切换到会话 {s1[:8]}「第一个会话的话题」（1轮）。"
            + PERMANENT_NOTE
        ), r.text
        assert not r.awaiting_approval and r.files == [] and r.images == []
        assert RESET_TEXT not in r.text, "不能被当成 /reset（_handle_command 末尾的默认分支）"
        assert _sid("owner") == s1
        assert len(v.model_calls) == calls_before, "/archive 不调用模型"
        # 聊天链路里它不存在了
        r = await _say(ID, "/sessions")
        assert s2[:8] not in r.text and s1[:8] in r.text and r.text.splitlines()[1].startswith("1. [当前] "), r.text
        assert r.text.splitlines()[-1] == SWITCH_FOOTER
        for ref in (s2[:8], s2, s2[:12]):
            for cmd in ("/switch", "/export", "/archive"):
                assert (await _say(ID, f"{cmd} {ref}")).text == _not_found(ref), (cmd, ref)
        assert _sid("owner") == s1 and not v.store.get_session(s1).is_archived
        # checkpoint 被删（另一个会话的不受影响）；事件日志与会话行原样保留
        assert await v.messages(s2) == [] and len(await v.messages(s1)) == 2
        assert v.snapshot(s2)[0] == events_before
        archived = v.store.get_session(s2, include_archived=True)
        assert archived.is_archived and archived.title == "第二会话"
        assert [e[1:] for e in v.calls("checkpoint.delete")] == [(s2, True)], (
            "先归档（落库）再清理：删 checkpoint 时它已经是已归档"
        )
        assert len(v.model_calls) == calls_before


async def test_c2_archive_only_session_creates_default():
    """用户只有一个会话时归档它：自动新建一个空的默认会话并成为活动会话。"""
    async with _Svc() as v:
        await _say(ID, "唯一的会话")
        s = _sid("owner")
        r = await _say(ID, "/archive")
        new = _sid("owner")
        assert new != s
        assert r.text == f"已归档会话 {s[:8]}「唯一的会话」（1轮）。已自动新建空会话 {new[:8]}。" + PERMANENT_NOTE, (
            r.text
        )
        info = v.store.get_session(new, user_id="owner")
        assert info.title == "" and info.turns == 0 and not info.is_archived
        lines = (await _say(ID, "/sessions")).text.splitlines()
        assert len(lines) == 3 and lines[1].startswith("1. [当前] ") and new[:8] in lines[1], lines
        # 接着聊天：落在新会话里，旧会话的事件不再增加
        n_old = len(v.snapshot(s)[0])
        assert (await _say(ID, "新的开始")).text == "回复:新的开始"
        assert len(v.snapshot(s)[0]) == n_old and v.store.get_session(new).turns == 1


async def test_c3_archive_inactive_member_wording():
    """member 归档非活动会话（按序号 / 按完整 id）：活动会话不变；回复多一句“记录不会被彻底删除…”；owner 的回复里没有这一句。"""
    async with _Svc() as v:
        await _say(MEMBER, "m1话题")
        s1 = _sid(MEMBER.user_id)
        await _say(MEMBER, "/new X")
        s2 = _sid(MEMBER.user_id)
        await _say(MEMBER, "m2话题")
        await _say(MEMBER, "/new Y")
        s3 = _sid(MEMBER.user_id)
        await _say(MEMBER, "m3话题")
        for sid, ts in ((s1, 100.0), (s2, 200.0), (s3, 300.0)):
            v.set_updated(sid, ts)
        r = await _say(MEMBER, "/archive 3")  # /sessions 的第 3 个 = 最旧的 s1
        assert (
            r.text
            == f"已归档会话 {s1[:8]}「m1话题」（1轮）。当前仍在会话 {s3[:8]}「Y」里。" + PERMANENT_NOTE + MEMBER_NOTE
        ), r.text
        assert _sid(MEMBER.user_id) == s3 and v.store.get_session(s1, include_archived=True).is_archived
        r = await _say(MEMBER, f"/archive {s2}")  # 完整 id
        assert (
            r.text == f"已归档会话 {s2[:8]}「X」（1轮）。当前仍在会话 {s3[:8]}「Y」里。" + PERMANENT_NOTE + MEMBER_NOTE
        ), r.text
        assert [e[2] for e in v.calls("modal.reset_session")] == [s1, s2]
        # owner 的同类回复没有“联系管理员”那一句（C1 已逐字断言）；这里再确认一次措辞边界
        await _say(ID, "o1")
        await _say(ID, "/new o2")
        r = await _say(ID, "/archive 2")
        assert PERMANENT_NOTE in r.text and MEMBER_NOTE not in r.text and "联系管理员" not in r.text, r.text


async def test_c4_usage_for_extra_arguments():
    """多余参数回用法提示，且不归档、不导出任何东西。"""
    async with _Svc() as v:
        await _say(ID, "话题")
        s = _sid("owner")
        assert (await _say(ID, "/archive 1 2")).text == "用法：/archive [序号或id前缀]"
        assert (await _say(ID, "/archive abc def ghi")).text == "用法：/archive [序号或id前缀]"
        r = await _say(ID, "/export a b")
        assert r.text == "用法：/export [序号或id前缀]（仅支持导出 Markdown）" and r.files == []
        assert not v.store.get_session(s).is_archived and v.log == []
        assert len(await v.messages(s)) == 2


async def test_c5a_cleanup_desktop_owner():
    """desktop 下的 owner：只清该会话的宿主机 inbox，不重置 Docker 沙箱，不调 Modal。"""
    async with _Svc() as v:
        await _say(ID, "旧话题")
        s1 = _sid("owner")
        await _say(ID, "/new 新会话")
        s2 = _sid("owner")
        await _say(ID, "新话题")
        loop_thread = threading.get_ident()
        await _say(ID, f"/archive {s1[:8]}")
        inbox = v.calls("inbox.clear")
        assert len(inbox) == 1 and inbox[0][1] == s1 and inbox[0][2] != loop_thread and inbox[0][3] is True, inbox
        assert v.calls("docker.reset_sandbox") == [] and v.calls("modal.reset_session") == []
        assert [e[1:] for e in v.calls("checkpoint.delete")] == [(s1, True)]
        # 再归档活动会话：同样只清它自己的 inbox
        await _say(ID, "/archive")
        assert [e[1] for e in v.calls("inbox.clear")] == [s1, s2]
        assert v.calls("docker.reset_sandbox") == [] and v.calls("modal.reset_session") == []


async def test_c5b_cleanup_member():
    """member：只终止该 (用户, 会话) 的云端沙箱（恰好一次、不在事件循环线程里），不碰 Docker 与 inbox。"""
    async with _Svc() as v:
        await _say(MEMBER, "话题一")
        s1 = _sid(MEMBER.user_id)
        await _say(MEMBER, "/new 二")
        loop_thread = threading.get_ident()
        await _say(MEMBER, f"/archive {s1[:8]}")
        modal = v.calls("modal.reset_session")
        assert (
            len(modal) == 1
            and modal[0][1:3] == (MEMBER.user_id, s1)
            and modal[0][3] != loop_thread
            and modal[0][4] is True
        ), modal
        assert v.calls("docker.reset_sandbox") == [] and v.calls("inbox.clear") == []
        assert [e[1:] for e in v.calls("checkpoint.delete")] == [(s1, True)]


async def test_c5c_cleanup_cloud_owner():
    """cloud 下的 owner 与 member 同走云端沙箱：键是 ('owner', 会话)，不碰 Docker 与宿主机 inbox。"""
    async with _Svc(cloud=True) as v:
        await _say(ID, "话题一")
        s1 = _sid("owner")
        await _say(ID, "/new 二")
        loop_thread = threading.get_ident()
        await _say(ID, f"/archive {s1[:8]}")
        modal = v.calls("modal.reset_session")
        assert (
            len(modal) == 1 and modal[0][1:3] == ("owner", s1) and modal[0][3] != loop_thread and modal[0][4] is True
        ), modal
        assert v.calls("docker.reset_sandbox") == [] and v.calls("inbox.clear") == []


async def test_c5d_cleanup_failures_are_non_fatal():
    """清理的每一步独立 try/except：失败只打印警告，归档结果与回复不变。"""
    async with _Svc() as v:
        await _say(ID, "话题一")
        s1 = _sid("owner")
        await _say(ID, "/new 二")
        s2 = _sid("owner")
        v.fail.update(checkpoint=True, inbox=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = await _say(ID, f"/archive {s1[:8]}")
        out = buf.getvalue()
        assert r.text == f"已归档会话 {s1[:8]}「话题一」（1轮）。当前仍在会话 {s2[:8]}「二」里。" + PERMANENT_NOTE, (
            r.text
        )
        assert "⚠️ 警告：清理会话 checkpoint 失败 (非致命)" in out and "⚠️ 警告：清理会话 inbox 失败 (非致命)" in out, out
        assert v.store.get_session(s1, include_archived=True).is_archived
        assert len(v.calls("checkpoint.delete")) == 1 and len(v.calls("inbox.clear")) == 1, "一步失败不影响后一步"
    async with _Svc() as v:
        await _say(MEMBER, "话题一")
        s1 = _sid(MEMBER.user_id)
        v.fail["modal"] = True
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = await _say(MEMBER, "/archive")
        assert "⚠️ 警告：云端沙箱重置失败 (非致命)" in buf.getvalue()
        assert r.text.startswith(f"已归档会话 {s1[:8]}「话题一」（1轮）。已自动新建空会话 ") and r.text.endswith(
            MEMBER_NOTE
        ), r.text
        assert v.store.get_session(s1, include_archived=True).is_archived


async def test_c6_pending_approval():
    """被归档会话自己有待授权操作：说明“已随归档丢弃”；自动回落到的会话有待授权操作：附授权提示并 awaiting=True，回复 Y 照常恢复。"""
    async with _Svc() as v:
        # a) 归档带着待授权的活动会话
        r = await _say(ID, "NEEDAUTH 第一件事")
        assert r.awaiting_approval and "需要授权" in r.text
        s_a = _sid("owner")
        assert await v.pending(s_a) and v.store.load_turn_state(s_a) is not None
        await _say(ID, "/new 普通会话")
        s_b = _sid("owner")
        await _say(ID, "普通话题")
        v.set_updated(s_a, 100.0)
        v.set_updated(s_b, 200.0)
        r = await _say(ID, f"/switch {s_a[:8]}")
        assert r.awaiting_approval and "待授权" in r.text
        r = await _say(ID, "/archive")
        assert "该会话有未处理的授权请求，已随归档丢弃。" in r.text, r.text
        assert not r.awaiting_approval and "需要授权" not in r.text.split("已随归档丢弃")[1], r.text
        assert not await v.pending(s_a) and await v.messages(s_a) == [] and v.store.load_turn_state(s_a) is None
        assert _sid("owner") == s_b
        assert (await _say(ID, "你好")).text == "回复:你好", (
            "回落到的会话没有待授权操作：下一条普通消息不被“请回复 Y/N”拦住"
        )
        assert (await _say(ID, "你好")).awaiting_approval is False

    async with _Svc() as v:
        # b) 回落到有待授权操作的会话
        await _say(ID, "NEEDAUTH 另一件事")
        s_x = _sid("owner")
        await _say(ID, "/new Y会话")
        s_y = _sid("owner")
        await _say(ID, "普通话题")
        v.set_updated(s_x, 100.0)
        v.set_updated(s_y, 200.0)
        r = await _say(ID, "/archive")
        assert r.text.startswith(f"已归档会话 {s_y[:8]}「Y会话」（1轮）。已自动切换到会话 {s_x[:8]}"), r.text
        assert r.awaiting_approval is True and "\n该会话有待授权的操作：\n\n" in r.text and "需要授权" in r.text, r.text
        assert "已随归档丢弃" not in r.text
        r = await _say(ID, "Y")  # 下一条回复 Y 照常恢复被回落到的会话
        assert r.text == "授权结果=Y" and not r.awaiting_approval, r.text


async def test_c7_export():
    """/export：空会话 / 正常会话 / 超过上限 / 非活动会话；纯读（不写事件、不改 updated_at、不动活动会话）；全程不调用模型。"""
    async with _Svc() as v:
        r = await _say(ID, "/export")
        s0 = _sid("owner")
        assert r.text == f"会话 {s0[:8]} 暂无可导出的对话记录。" and r.files == [], r.text

        await _say(ID, "苹果怎么做")
        await _say(ID, "还有别的做法吗 https://example.com/apple")
        s1 = _sid("owner")
        await _say(ID, "/new 另一个")
        s2 = _sid("owner")
        await _say(ID, "香蕉话题")
        v.set_updated(s1, 100.0)
        v.set_updated(s2, 200.0)
        snap1, snap2 = v.snapshot(s1), v.snapshot(s2)
        calls_before = len(v.model_calls)

        r = await _say(ID, f"/export {s1[:8]}")  # 导出非活动会话
        info = v.store.get_session(s1)
        assert r.text == f"已导出会话 {s1[:8]}「苹果怎么做」（共 2 轮），正在发送文件。", r.text
        assert ".md" not in r.text and "会话_" not in r.text, "文字里不放文件名"
        assert len(r.files) == 1 and isinstance(r.files[0], cs.OutgoingFile)
        f = r.files[0]
        assert f.filename == session_log.make_export_filename(info) == f"会话_{s1[:8]}_苹果怎么做.md"
        assert f.mime == "text/markdown; charset=utf-8" and isinstance(f.data, bytes)
        md = f.data.decode("utf-8")
        assert md.startswith("# 会话记录：苹果怎么做\n") and f"（简写 {s1[:8]}）" in md and "- 对话轮数：2" in md
        for needle in (
            "苹果怎么做",
            "回复:苹果怎么做",
            "还有别的做法吗 https://example.com/apple",
            "回复:还有别的做法吗",
        ):
            assert needle in md, needle
        assert md.index("## 用户") < md.index("## 助手") and "香蕉话题" not in md
        # 纯读：什么都没变，活动会话还是 s2，没调用模型
        assert v.snapshot(s1) == snap1 and v.snapshot(s2) == snap2 and _sid("owner") == s2
        assert len(v.model_calls) == calls_before and v.log == []

        # 当前会话（无参数）与按序号
        r = await _say(ID, "/export")
        assert r.files and r.files[0].filename == f"会话_{s2[:8]}_另一个.md"
        r = await _say(ID, "/export 2")
        assert r.files and r.files[0].filename == f"会话_{s1[:8]}_苹果怎么做.md"
        assert v.snapshot(s1) == snap1 and v.snapshot(s2) == snap2 and _sid("owner") == s2

        # 超过上限：说明实际大小与上限，不发文件（owner 多一句调大的提示）
        old = config.SESSION_EXPORT_MAX_BYTES
        config.SESSION_EXPORT_MAX_BYTES = 200
        try:
            r = await _say(ID, f"/export {s1[:8]}")
            assert r.files == [] and re.fullmatch(
                rf"会话 {s1[:8]} 的导出内容有 [\d.]+ (B|KB)，超过 200 B 的上限，没有发送。可调大 SESSION_EXPORT_MAX_BYTES。",
                r.text,
            ), r.text
            r = await _say(MEMBER, "/export")
            assert r.files == [] and "暂无可导出的对话记录" in r.text
            await _say(MEMBER, "成员的话题 " + "很长" * 200)
            r = await _say(MEMBER, "/export")
            assert (
                r.files == [] and "SESSION_EXPORT_MAX_BYTES" not in r.text and "超过 200 B 的上限，没有发送。" in r.text
            ), r.text
        finally:
            config.SESSION_EXPORT_MAX_BYTES = old


async def test_c8_isolation_between_users():
    """member A 用序号 / 前缀 / 完整 id 都归档、导出不了 B 或 owner 的会话；回复与“不存在”逐字一致（除去回显）。"""
    async with _Svc() as v:
        await _say(MEMBER, "A的话题")
        await _say(MEMBER_B, "B的机密话题")
        await _say(ID, "owner的机密话题")
        sa, sb, so = _sid(MEMBER.user_id), _sid(MEMBER_B.user_id), _sid("owner")
        assert len({sa, sb, so}) == 3
        fake = "deadbeef" + "0" * 24
        base = {
            cmd: (await _say(MEMBER, f"{cmd} {fake}")).text.replace(fake, "<ref>") for cmd in ("/archive", "/export")
        }
        assert all("没有找到" in t for t in base.values()), base
        for ref in (sb, sb[:8], sb[:12], so, so[:8], so[:12]):
            for cmd in ("/archive", "/export"):
                r = await _say(MEMBER, f"{cmd} {ref}")
                assert r.files == [] and r.text.replace(ref, "<ref>") == base[cmd], (cmd, ref, r.text)
        for idx in (n for n in ("2", "3", "4", "5", "6", "7", "8", "9") if not sa.startswith(n)):
            for cmd in ("/archive", "/export"):
                r = await _say(MEMBER, f"{cmd} {idx}")
                assert r.files == [] and r.text == _not_found(idx), (cmd, idx, r.text)
        assert not v.store.get_session(sb).is_archived and not v.store.get_session(so).is_archived
        assert not v.store.get_session(sa).is_archived and _sid(MEMBER.user_id) == sa
        assert len(await v.messages(sb)) == 2 and len(await v.messages(so)) == 2
        assert v.log == [], "越权尝试没有触发任何清理"
        # 反过来：owner 也只能处理自己的
        assert (await _say(ID, f"/archive {sa}")).text == _not_found(sa)
        assert (await _say(ID, f"/export {sa[:8]}")).text == _not_found(sa[:8])
        # 自己的会话照常可以
        assert (await _say(MEMBER, "/export")).files
        assert (
            PERMANENT_NOTE in (await _say(MEMBER, "/archive")).text
            and v.store.get_session(sa, include_archived=True).is_archived
        )


async def _wait_running(uid):
    for _ in range(100):
        if uid in cs._current_turns:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("在途的那一轮没有按预期开始")


async def test_c9a_busy_lock_held():
    """用户锁被占用时 /archive、/export 回忙提示，没有任何副作用。"""
    async with _Svc() as v:
        await _say(ID, "话题")
        s = _sid("owner")
        snap, calls_before = v.snapshot(s), len(v.model_calls)
        lock = cs._user_lock("owner")
        await lock.acquire()
        try:
            for cmd in ("/archive", "/archive 1", "/export", "/export 1"):
                r = await _say(ID, cmd)
                assert r.text.startswith(BUSY_PREFIX) and r.text.endswith("如需中止请发送 /stop") and r.files == [], (
                    cmd,
                    r.text,
                )
        finally:
            lock.release()
        assert (
            v.snapshot(s) == snap
            and len(await v.messages(s)) == 2
            and len(v.model_calls) == calls_before
            and v.log == []
        )
        assert PERMANENT_NOTE in (await _say(ID, "/archive")).text, "锁释放后照常执行"


async def test_c9b_busy_in_flight_turn_unaffected():
    """有一轮在途时 /archive、/export 回忙提示（不走 /reset 的“先强杀在途任务”），在途那一轮照常完成。"""
    async with _Svc() as v:
        await _say(ID, "先聊一句")
        s = _sid("owner")
        task = asyncio.create_task(_say(ID, "SLOW 慢任务"))
        await _wait_running("owner")
        for cmd in ("/archive", "/export", f"/archive {s[:8]}"):
            r = await _say(ID, cmd)
            assert r.text.startswith(BUSY_PREFIX) and "（已运行 " in r.text and r.files == [], (cmd, r.text)
        assert "owner" in cs._current_turns and not cs._current_turns["owner"].stop_requested, "在途任务没有被中止"
        reply = await task
        assert reply.text == "回复:SLOW 慢任务" and not reply.awaiting_approval, reply.text
        assert not v.store.get_session(s).is_archived and len(await v.messages(s)) == 4
        assert v.log == []
        assert not any(e.type == "turn_failed" for e in v.store.get_events(s, limit=100))


async def test_c9c_busy_cloud_steering_does_not_queue():
    """cloud + steering 开启时，普通消息会站在锁外排队，而 /archive、/export 是斜杠命令：回忙提示，不进 _queue_followup。"""
    queued: list = []

    async def fake_queue(text, image_url, identity, lock):
        queued.append(text)
        return cs.ChatReply("已入队", [])

    async with _Svc(cloud=True, STEERING_ENABLED=True) as v:
        v._patch(cs, "_queue_followup", fake_queue)
        assert cs._steering_active()
        await _say(ID, "先聊一句")
        s = _sid("owner")
        task = asyncio.create_task(_say(ID, "SLOW 慢任务"))
        await _wait_running("owner")
        control = await _say(ID, "补充一句")  # 对照：普通消息确实会进队列（证明下面的断言有意义）
        assert control.text == "已入队" and queued == ["补充一句"]
        for cmd in ("/archive", "/export", "/archive 1"):
            r = await _say(ID, cmd)
            assert r.text.startswith(BUSY_PREFIX) and r.files == [], (cmd, r.text)
        assert queued == ["补充一句"], "斜杠命令不走 _queue_followup"
        assert cs._waiting_followups == {}
        reply = await task
        assert reply.text == "回复:SLOW 慢任务"
        assert not v.store.get_session(s).is_archived and v.log == []


async def test_c10a_reply_wrappers_keep_files():
    """ChatReply 经欢迎语前缀 / 文件门控说明前缀 / 文件错误前缀 / 忙时 /reset 前缀包装后，files 仍在（四处都用 dataclasses.replace）。"""
    payload = cs.OutgoingFile("x.md", b"# x\n")
    expected = [payload]

    async with _Svc(MEMBER_WELCOME_TEXT="欢迎使用测试机器人") as v:
        # 1) 欢迎语：新用户的第一条消息是 /export（会话与对话记录是直接写库预置的，没有走 touch_user）
        info = v.store.create_session("预置", activate=True, user_id=MEMBER.user_id)
        v.store.emit_event(
            info.id, "user_message", {"text": "预置问题", "processed_text": "预置问题", "has_image": False}
        )
        v.store.emit_event(info.id, "assistant_message", {"text": "预置回答", "image_count": 0})
        r = await _say(MEMBER, "/export")
        assert r.text.startswith("欢迎使用测试机器人\n\n已导出会话 ") and len(r.files) == 1, r.text
        assert "预置回答" in r.files[0].data.decode("utf-8")

        async def with_files(text, image_url, identity):
            return cs.ChatReply("正文", [], files=list(expected))

        real_unblocked = cs._process_unblocked
        v._patch(cs, "_process_unblocked", with_files)
        incoming = [IncomingFile(url="https://files.example.com/a?id=1", filename="a.pdf", size=0, content_type="file")]
        # 2) 文件门控关闭：说明放在回答前面
        v._patch(file_staging, "gate", lambda identity, *, member_code_enabled: (False, "文件功能已关闭"))
        r = await _say(ID, "看看这个", files=incoming)
        assert r.text == "文件功能已关闭\n\n正文" and r.files == expected, r

        # 3) 文件落地有失败：错误逐条放在回答前面
        async def stage(files, *, identity, session_id):
            return types.SimpleNamespace(staged=(), errors=("文件甲处理失败", "文件乙处理失败"))

        v._patch(file_staging, "gate", lambda identity, *, member_code_enabled: (True, ""))
        v._patch(file_staging, "stage_incoming", stage)
        r = await _say(ID, "看看这个", files=incoming)
        assert r.text == "文件甲处理失败\n文件乙处理失败\n\n正文" and r.files == expected, r

        # 4) 忙时 /reset：先中止在途任务，前缀“已先中止正在运行的任务。”
        async def fake_command(cmd, arg, turn_start, identity):
            return cs.ChatReply("已重置", [], files=list(expected))

        cs._process_unblocked = real_unblocked  # 前三处用的是桩；这一处要走真实的命令流程
        v._patch(cs, "_handle_command", fake_command)
        dummy = asyncio.create_task(asyncio.sleep(30))
        sid = _sid(MEMBER.user_id)
        cs._current_turns[MEMBER.user_id] = cs._TurnHandle(
            task=dummy, session_id=sid, user_id=MEMBER.user_id, started_at=time.monotonic()
        )
        try:
            r = await _say(MEMBER, "/reset")
        finally:
            cs._current_turns.pop(MEMBER.user_id, None)
            dummy.cancel()
        assert r.text == "已先中止正在运行的任务。已重置" and r.files == expected, r
        assert [e[:2] for e in v.calls("modal.interrupt")] == [("modal.interrupt", MEMBER.user_id)]


async def test_c10b_switch_output_unchanged():
    """/switch 重构成共用解析函数后，它的所有输出与改动前逐字一致。"""
    async with _Svc() as v:
        await _say(ID, "话一")
        s1 = _sid("owner")
        await _say(ID, "/new 话二")
        s2 = _sid("owner")
        await _say(ID, "话二的内容")
        v.set_updated(s1, 100.0)
        v.set_updated(s2, 200.0)
        assert (await _say(ID, "/switch")).text == "用法：/switch <序号或id前缀>（先用 /sessions 查看列表）。"
        assert (await _say(ID, "/switch nosuch")).text == "没有找到会话「nosuch」，用 /sessions 查看列表。"
        assert (
            (await _say(ID, "/switch 99")).text == _not_found("99") or s1.startswith("99") or s2.startswith("99")
        )  # 随机 uuid 偶尔以 99 开头
        assert (await _say(ID, f"/switch {s2[:8]}")).text == f"已经在会话 {s2[:8]}「话二」里了。"
        assert (await _say(ID, "/switch 2")).text == f"已切换到会话 {s1[:8]}「话一」（1轮）。"
        assert _sid("owner") == s1
        assert (await _say(ID, f"/switch {s2}")).text == f"已切换到会话 {s2[:8]}「话二」（1轮）。"
        # 多义前缀：文案与改动前一致（前缀匹配到 N 个会话: id 前 12 位，最近更新的在前）
        for sid, ts in (("ab01aaaa", 200.0), ("ab02bbbb", 300.0)):
            v.store._conn.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at, processed_seq, user_id) VALUES (?,?,?,?,0,'owner')",
                (sid, sid, ts, ts),
            )
        assert (
            await _say(ID, "/switch ab")
        ).text == "前缀 ab 匹配到 2 个会话: ab02bbbb, ab01aaaa，请多写几位 id 前缀。"
        assert (
            await _say(ID, "/archive ab")
        ).text == "前缀 ab 匹配到 2 个会话: ab02bbbb, ab01aaaa，请多写几位 id 前缀。", "三个命令共用同一份解析文案"
        assert (
            await _say(ID, "/export ab")
        ).text == "前缀 ab 匹配到 2 个会话: ab02bbbb, ab01aaaa，请多写几位 id 前缀。"
        # 序号路径：与 /sessions 同序
        listing = (await _say(ID, "/sessions")).text.splitlines()
        assert listing[0] == "最近的会话：" and listing[-1] == SWITCH_FOOTER, listing
        assert (await _say(ID, "/switch 1")).text == "已切换到会话 ab02bbbb「ab02bbbb」（0轮）。"


async def test_c10c_users_listing():
    """/users：没有已归档会话时输出与改动前逐字一致；有则按未归档计数并追加“（另有 N 个已归档）”（在 [已封禁] 之前）。"""
    async with _Svc() as v:
        await _say(ID, "owner话题")
        await _say(MEMBER, "member话题")
        r = await _say(ID, "/users")
        lines = r.text.splitlines()
        assert lines[0] == "用户列表：" and len(lines) == 4, r.text
        assert re.fullmatch(r"1\. （无备注） \| owner \| 最后活跃 .+ \| 1 个会话", lines[1]), lines[1]
        assert re.fullmatch(rf"2\. （无备注） \| {MEMBER.user_id[:8]} \| 最后活跃 .+ \| 1 个会话", lines[2]), lines[2]
        assert "已归档" not in r.text
        await _say(MEMBER, "/new 第二个")
        await _say(MEMBER, "/archive")
        await _say(ID, "/block 2")
        lines = (await _say(ID, "/users")).text.splitlines()
        assert re.fullmatch(
            rf"2\. （无备注） \| {MEMBER.user_id[:8]} \| 最后活跃 .+ \| 1 个会话（另有 1 个已归档） \[已封禁\]",
            lines[2],
        ), lines[2]
        assert "已归档" not in lines[1], "owner 没有归档过：这一行不变"


def test_c11_session_tools_do_not_see_archived():
    """会话回溯工具（get_session_events / search_session_history）对已归档会话视同不存在，包括显式给 session_id、不带关键词列概览。"""
    with _Env() as env:
        s = env.store
        arch = s.create_session("被归档的会话", activate=False, user_id=MEMBER.user_id)
        live = s.create_session("还在的会话", activate=True, user_id=MEMBER.user_id)
        s.emit_event(arch.id, "user_message", {"text": "归档里的秘密 榴莲"})
        s.emit_event(live.id, "user_message", {"text": "活着的会话 榴莲"})
        cfg = lambda thread=None: {
            "configurable": {"user_id": MEMBER.user_id, **({"thread_id": thread} if thread else {})}
        }  # noqa: E731
        g, f = session_tools.get_session_events, session_tools.search_session_history
        assert "归档里的秘密" in g.invoke({"session_id": arch.id}, config=cfg()), "归档前可见（对照）"
        assert "归档里的秘密" in f.invoke({"query": "榴莲"}, config=cfg())
        assert s.archive_session(arch.id, user_id=MEMBER.user_id)
        for ref in (arch.id, arch.id[:8]):
            assert "找不到会话" in g.invoke({"session_id": ref}, config=cfg()) and "归档里的秘密" not in g.invoke(
                {"session_id": ref}, config=cfg()
            )
            assert "找不到会话" in f.invoke({"query": "榴莲", "session_id": ref}, config=cfg())
        out = g.invoke({}, config=cfg(arch.id))  # RunnableConfig.thread_id 指向它
        assert out == "读取会话记录失败：LookupError: 找不到当前会话。", out
        out = g.invoke({}, config=cfg())  # 不带任何会话：回落到活动会话（它还是 live）
        assert "活着的会话" in out and "归档里的秘密" not in out
        out = f.invoke({"query": "榴莲"}, config=cfg())
        assert "活着的会话" in out and "归档里的秘密" not in out and arch.id[:8] not in out
        out = f.invoke({"query": ""}, config=cfg())  # 不带关键词：会话概览
        assert "还在的会话" in out and "被归档的会话" not in out and arch.id[:8] not in out, out
        assert "没有找到" in f.invoke({"query": "归档里的秘密"}, config=cfg())


# ══════════════════════════════════════════════════════════════════════════════
# D QQ 插件：导出文件的发送流程（假 bot / 假 matcher / 假 event，不连真实 QQ）
# ══════════════════════════════════════════════════════════════════════════════

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
OPENID = "OPENIDAAAA00001234"
EXPORT_TEXT = "已导出会话 abcd1234「标题」（共 2 轮），正在发送文件。"
EXPORT_FAILED = "导出文件发送失败，请稍后重试。"


def _load_chat_plugin():
    """不启动 NoneBot：把 on_message / get_driver 换成桩后，按文件路径加载 plugins/chat.py，拿到真实的 handle_chat（同 smoke_multiuser）。"""
    import importlib.util

    import nonebot

    class _Driver:
        def on_startup(self, func):
            return func

        def on_shutdown(self, func):
            return func

    class _MatcherFactory:
        def handle(self):
            return lambda func: func

    orig = (nonebot.on_message, nonebot.get_driver)
    nonebot.on_message = lambda *a, **k: _MatcherFactory()
    nonebot.get_driver = lambda: _Driver()
    try:
        spec = importlib.util.spec_from_file_location("chat_plugin_archive_under_test", ROOT / "plugins" / "chat.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        nonebot.on_message, nonebot.get_driver = orig
    return mod


class _PluginEnv:
    """装好插件模块、假 process_message，并提供假 bot / matcher / event 的工厂。log 是它们共用的调用记录（用来核对先后顺序）。"""

    def __init__(self, files=(), text=EXPORT_TEXT):
        from nonebot.adapters.qq import Bot as QQBot
        from nonebot.adapters.qq import exception as qq_exc
        from nonebot.adapters.qq.event import C2CMessageCreateEvent
        from nonebot.adapters.qq.message import Message, MessageSegment
        from nonebot.adapters.qq.models import FriendAuthor
        from nonebot.drivers import URL, Response
        from nonebot.exception import FinishedException

        self.QQBot, self.qq_exc, self.Response, self.URL = QQBot, qq_exc, Response, URL
        self.FinishedException, self.Message, self.MessageSegment = FinishedException, Message, MessageSegment
        self.C2C, self.FriendAuthor = C2CMessageCreateEvent, FriendAuthor
        self.mod = _load_chat_plugin()
        self.log: list = []
        self.reply = cs.ChatReply(text, [], files=list(files))

    def event(self, openid=OPENID, text="/export"):
        sub = type("C2CEvt", (self.C2C,), {"get_message": lambda s: self.Message([self.MessageSegment.text(text)])})
        return sub.model_construct(id="evt-1", author=self.FriendAuthor.model_construct(id=openid, user_openid=openid))

    def matcher(self, event):
        env = self

        class FakeMatcher:
            async def send(self, message=None):
                event._reply_seq += 1  # 模拟适配器 Bot.send 对 C2C 事件的做法
                env.log.append(
                    (
                        "send",
                        event._reply_seq,
                        message.extract_plain_text() if hasattr(message, "extract_plain_text") else message,
                    )
                )

            async def finish(self, message=None):
                if message is not None:
                    event._reply_seq += 1
                env.log.append(
                    (
                        "finish",
                        event._reply_seq,
                        message.extract_plain_text() if hasattr(message, "extract_plain_text") else message,
                    )
                )
                raise env.FinishedException()

        return FakeMatcher()

    def bot(self, *, upload_fail_at=None, send_fail_at=None, upload_error=None):
        env = self

        class FakeBot(self.QQBot):
            async def _request(self, request):
                env.log.append(("upload", request))
                n = sum(1 for e in env.log if e[0] == "upload")
                if upload_fail_at == n:
                    raise upload_error or env.qq_exc.ActionFailed(
                        env.Response(
                            400,
                            content=json.dumps({"code": 40034105, "message": f"拒绝 {OPENID} 的上传"}).encode("utf-8"),
                        )
                    )
                return {"file_uuid": f"u{n}", "file_info": f"FILE-INFO-{n}", "ttl": 0}

            async def post_c2c_messages(self, **kwargs):
                env.log.append(("post_c2c", kwargs))
                n = sum(1 for e in env.log if e[0] == "post_c2c")
                if send_fail_at == n:
                    raise env.qq_exc.ActionFailed(
                        env.Response(500, content=json.dumps({"code": 1, "message": "发送失败"}).encode("utf-8"))
                    )
                return {"id": f"m{n}"}

        bot = FakeBot.__new__(FakeBot)
        bot.adapter = types.SimpleNamespace(get_api_base=lambda: self.URL("https://api.sgroup.qq.com"))
        bot.secret_token_for_test = "SECRET-TOKEN-XYZ"
        return bot

    async def run(self, bot=None, event=None, *, positional_bot=False):
        """跑一次 handle_chat，返回 (event, 是否 finish, 标准输出)。"""
        event = event or self.event()
        matcher = self.matcher(event)
        out = io.StringIO()

        async def fake_process(text, image_url=None, *, identity):
            return self.reply

        orig = (self.mod.chat_service.process_message, self.mod.chat_service.is_initialized)
        self.mod.chat_service.process_message = fake_process
        self.mod.chat_service.is_initialized = lambda: True
        finished = False
        try:
            with contextlib.redirect_stdout(out):
                try:
                    if positional_bot:
                        await self.mod.handle_chat(matcher, event, bot)
                    else:
                        await self.mod.handle_chat(matcher, event, bot=bot)
                except self.FinishedException:
                    finished = True
        finally:
            self.mod.chat_service.process_message, self.mod.chat_service.is_initialized = orig
        return event, finished, out.getvalue()


def _export_files(n=1):
    return [
        cs.OutgoingFile(f"会话_abcd1234_标题{i}.md", f"# 记录{i}\n用户：你好 https://example.com/{i}\n".encode())
        for i in range(1, n + 1)
    ]


def test_d1_files_uploaded_then_text_then_media():
    """reply.files 非空：先上传，再 send 文字（msg_seq 1），再以 msg_type=7 发文件，msg_seq 依次接着往下走；上传请求的字段不变。"""
    import base64

    files = _export_files(2)
    env = _PluginEnv(files)
    bot = env.bot()
    event, finished, out = asyncio.run(env.run(bot))
    kinds = [e[0] for e in env.log]
    assert finished and kinds == ["upload", "upload", "send", "post_c2c", "post_c2c", "finish"], kinds
    # 上传请求：POST {api_base}/v2/users/{openid}/files，字段 file_type / file_data / file_name / srv_send_msg
    for (_, request), f in zip([e for e in env.log if e[0] == "upload"], files):
        assert request.method == "POST" and str(request.url) == f"https://api.sgroup.qq.com/v2/users/{OPENID}/files", (
            request.url
        )
        assert request.json == {
            "file_type": 4,
            "file_data": base64.b64encode(f.data).decode("ascii"),
            "file_name": f.filename,
            "srv_send_msg": False,
        }
        assert request.timeout and request.timeout > 0
    # 文字先发，占 msg_seq 1；文件接着发，msg_seq 2、3，都是 msg_type=7
    assert env.log[2] == ("send", 1, EXPORT_TEXT)
    posts = [e[1] for e in env.log if e[0] == "post_c2c"]
    assert [p["msg_seq"] for p in posts] == [2, 3], posts
    assert all(p["msg_type"] == 7 and p["openid"] == OPENID and p["msg_id"] == "evt-1" for p in posts)
    assert [p["media"].file_info for p in posts] == ["FILE-INFO-1", "FILE-INFO-2"]
    assert env.log[-1] == ("finish", 3, None), "收尾的 finish 不带消息（文字已经发过了）"
    assert event._reply_seq == 3
    # 日志卫生：完整 openid / 令牌 / base64 / 文件正文都不出现
    assert (
        OPENID not in out
        and "SECRET-TOKEN" not in out
        and base64.b64encode(files[0].data).decode() not in out
        and "记录1" not in out
    ), out


def test_d2_upload_failure_sends_only_failure_notice():
    """任一上传失败：只发一条失败提示，不发“已导出”的文字，也不发任何文件；日志里 openid 只显示前 8 位。"""
    files = _export_files(2)
    for fail_at in (1, 2):
        env = _PluginEnv(files)
        bot = env.bot(upload_fail_at=fail_at)
        event, finished, out = asyncio.run(env.run(bot))
        sends = [e for e in env.log if e[0] == "send"]
        assert finished and [(e[1], e[2]) for e in sends] == [(1, EXPORT_FAILED)], env.log
        assert not any(e[0] == "post_c2c" for e in env.log), "一个都不发"
        assert EXPORT_TEXT not in str(env.log) and env.log[-1] == ("finish", 1, None)
        assert OPENID not in out and OPENID[:8] in out and "SECRET-TOKEN" not in out, out
        assert "code=40034105" in out
        assert sum(1 for e in env.log if e[0] == "upload") == fail_at, "失败后不再继续上传后面的文件"
    # 非 ActionFailed 的异常（超时 / 断线）：同样只发失败提示，日志只记类型名
    env = _PluginEnv(files)
    bot = env.bot(upload_fail_at=1, upload_error=env.qq_exc.NetworkError("API request failed 带着 " + OPENID))
    _, finished, out = asyncio.run(env.run(bot))
    assert finished and [e[2] for e in env.log if e[0] == "send"] == [EXPORT_FAILED]
    assert "NetworkError" in out and OPENID not in out, out
    # 响应里没有 file_info：同样算失败
    env = _PluginEnv(files)
    bot = env.bot()

    async def no_file_info(request):
        env.log.append(("upload", request))
        return {"file_uuid": "u1"}

    bot._request = no_file_info
    _, finished, out = asyncio.run(env.run(bot))
    assert finished and [e[2] for e in env.log if e[0] == "send"] == [EXPORT_FAILED] and "RuntimeError" in out


def test_d3_send_failure_degrades_per_file():
    """上传都成功但某个文件发送异常：先已发出文字，再对失败的那个文件发一条失败提示，其余文件照发。"""
    files = _export_files(2)
    env = _PluginEnv(files)
    bot = env.bot(send_fail_at=1)
    _, finished, out = asyncio.run(env.run(bot))
    kinds = [(e[0], e[1] if e[0] == "send" else None) for e in env.log]
    assert finished and [e[0] for e in env.log] == [
        "upload",
        "upload",
        "send",
        "post_c2c",
        "send",
        "post_c2c",
        "finish",
    ], kinds
    sends = [(e[1], e[2]) for e in env.log if e[0] == "send"]
    assert sends == [(1, EXPORT_TEXT), (3, EXPORT_FAILED)], sends  # 失败的那次发送也占了 msg_seq 2，提示文字接着是 3
    assert [e[1]["msg_seq"] for e in env.log if e[0] == "post_c2c"] == [2, 4]
    assert OPENID not in out and "发送失败" in out and "code=1" in out, out


def test_d4_no_bot_counts_as_upload_failure():
    """bot 取不到（None）视为全部上传失败：只发失败提示。"""
    env = _PluginEnv(_export_files(1))
    _, finished, out = asyncio.run(env.run(None))
    assert finished and [(e[0], e[2] if e[0] == "send" else None) for e in env.log] == [
        ("send", EXPORT_FAILED),
        ("finish", None),
    ], env.log
    assert OPENID not in out
    env = _PluginEnv(_export_files(1))
    _, finished, _ = asyncio.run(
        env.run(env.bot(), positional_bot=True)
    )  # bot 也可以按位置传（NoneBot 依赖注入按参数名 / 类型识别）
    assert finished and [e[0] for e in env.log][:2] == ["upload", "send"]


def test_d5_no_files_path_unchanged():
    """reply.files 为空：与改动前一致——一次 finish(out_msg)，不碰 bot，不调用任何上传 / 媒体接口。"""
    env = _PluginEnv([], text="普通回复 https://example.com/x")
    bot = env.bot()
    event, finished, _ = asyncio.run(env.run(bot))
    assert finished and len(env.log) == 1 and env.log[0][0] == "finish", env.log
    assert env.log[0][2] == "普通回复 （链接已省略）", env.log[0]  # 文字照旧过 _strip_urls
    assert env.log[0][1] == 1 and event._reply_seq == 1
    # 不传 bot 也一样（两个旧测试里的 handle_chat(matcher, event) 直调不会坏）
    env = _PluginEnv([], text="普通回复")
    _, finished, _ = asyncio.run(env.run(None))
    assert finished and [e[0] for e in env.log] == ["finish"]


def test_d6_adapter_contract():
    """适配器契约：发文件依赖的内部接口都在，行为没变。升级 nonebot-adapter-qq 时这条会第一个变红。"""
    import inspect

    from nonebot.adapters.qq import Adapter
    from nonebot.adapters.qq import Bot as QQBot
    from nonebot.adapters.qq.event import C2CMessageCreateEvent
    from nonebot.adapters.qq.message import Message, MessageSegment
    from nonebot.adapters.qq.models import FriendAuthor, Media

    assert inspect.iscoroutinefunction(QQBot._request) and inspect.iscoroutinefunction(QQBot.get_authorization_header)
    assert callable(Adapter.get_api_base)
    assert Media(file_info="x").file_info == "x"
    # post_c2c_messages 的签名里有我们用到的全部关键字参数
    # （这两个方法被适配器的 API 描述符包着，类上取到的是 API 对象，真正的函数在 .func 里）
    params = inspect.signature(QQBot.post_c2c_messages.func).parameters
    assert {"openid", "msg_type", "media", "msg_id", "msg_seq"} <= set(params), params
    # post_c2c_files 的签名里仍然没有 file_name（这就是我们自己发上传请求的原因）：它哪天有了，可以考虑改用官方接口
    assert "file_name" not in inspect.signature(QQBot.post_c2c_files.func).parameters
    # C2C 事件的 _reply_seq 默认 0
    event = C2CMessageCreateEvent.model_construct(
        id="evt-1", author=FriendAuthor.model_construct(id=OPENID, user_openid=OPENID)
    )
    assert event._reply_seq == 0
    # Bot.send 对 C2C 事件：每次先 +1 再把它作为 msg_seq（实测：打桩 send_to_c2c）
    sent = []

    class ProbeBot(QQBot):
        async def send_to_c2c(self, openid, message, msg_id=None, msg_seq=None, event_id=None):
            sent.append({"openid": openid, "msg_id": msg_id, "msg_seq": msg_seq})

    bot = ProbeBot.__new__(ProbeBot)

    async def go():
        await bot.send(event, Message([MessageSegment.text("a")]))
        await bot.send(event, Message([MessageSegment.text("b")]))

    asyncio.run(go())
    assert [s["msg_seq"] for s in sent] == [1, 2] and event._reply_seq == 2, sent
    assert all(s["openid"] == OPENID and s["msg_id"] == "evt-1" for s in sent)
    src = inspect.getsource(QQBot.send)
    assert src.index("event._reply_seq += 1") < src.index("msg_seq=event._reply_seq"), "源码里仍是先 +1 再用"
    # 插件自己的 _next_reply_seq 与它同一个计数：接着往下走，缺属性按 0 起算
    mod = _load_chat_plugin()
    assert mod._next_reply_seq(event) == 3 and event._reply_seq == 3
    bare = types.SimpleNamespace()
    assert mod._next_reply_seq(bare) == 1 and bare._reply_seq == 1


# ══════════════════════════════════════════════════════════════════════════════
# E CLI 落盘
# ══════════════════════════════════════════════════════════════════════════════


def test_e1_cli_save_files_stays_in_outbox():
    """CLI 的 save_files 把文件写进 OUTBOX_DEBUG_DIR 并打印路径；文件名含 ../ 或盘符也只落在这个目录里。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("cli_main_archive_under_test", ROOT / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tmp = tempfile.mkdtemp(prefix="arch_cli_")
    old = config.OUTBOX_DEBUG_DIR
    try:
        outbox = os.path.join(tmp, "outbox")
        config.OUTBOX_DEBUG_DIR = outbox
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.save_files([])
        assert not os.path.exists(outbox), "没有文件时不创建目录"
        files = [
            cs.OutgoingFile("会话_abcd1234_标题.md", "正常内容\n".encode()),
            cs.OutgoingFile("../../escape.md", b"x"),
            cs.OutgoingFile("..\\..\\escape2.md", b"y"),
            cs.OutgoingFile("C:\\Windows\\win.md", b"z"),
            cs.OutgoingFile("..", b"dots"),
            cs.OutgoingFile("", b"empty"),
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.save_files(files)
        out = buf.getvalue()
        assert sorted(os.listdir(tmp)) == ["outbox"], f"没有任何文件逃出 OUTBOX_DEBUG_DIR：{os.listdir(tmp)}"
        written = sorted(os.listdir(outbox))
        assert (
            "会话_abcd1234_标题.md" in written
            and "escape.md" in written
            and "escape2.md" in written
            and "win.md" in written
        ), written
        assert "file" in written and len(written) == 5, (
            written
        )  # ".." 与空名都被清洗成 file（后写的覆盖先写的），其余各自一个文件
        assert all(os.sep not in n and n not in ("", ".", "..") for n in written), written
        with open(os.path.join(outbox, "会话_abcd1234_标题.md"), "rb") as fh:
            assert fh.read() == "正常内容\n".encode()
        assert out.count("[文件已保存]") == 6 and "[文件保存失败]" not in out and outbox in out and "字节" in out, out
        # _print_reply：有 files 时打印“收到 N 个文件”并落盘；没有时不打印
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod._print_reply(cs.ChatReply("已导出", [], files=[files[0]]))
        assert "收到 1 个文件" in buf.getvalue() and "[文件已保存]" in buf.getvalue()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod._print_reply(cs.ChatReply("普通", []))
        assert "收到" not in buf.getvalue() and "[文件已保存]" not in buf.getvalue()
    finally:
        config.OUTBOX_DEBUG_DIR = old
        shutil.rmtree(tmp, ignore_errors=True)


def _load_manage_sessions():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "manage_sessions_archive_under_test", ROOT / "scripts" / "manage_sessions.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _capture(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*args, **kwargs)
    return rc, buf.getvalue()


def test_e2_manage_sessions_script():
    """运维脚本：list 不会为“只有归档会话”的用户新建会话；[已归档] 标记 / 总数行 / --archived；show；unarchive；delete 对已归档会话同样可用。"""
    mod = _load_manage_sessions()
    with _Env() as env:
        s = env.store
        old_ckpt = config.CHECKPOINT_DB_PATH
        config.CHECKPOINT_DB_PATH = os.path.join(
            env.dir, "ckpt.db"
        )  # delete 会去这里删 checkpoint 线程：不能碰真实的 storage/
        try:
            for uid in (OWNER, A_USER, B_USER):
                s.touch_user(uid)  # --user 靠 users 表解析
            o_live = _mk(s, OWNER, "owner活着", "o话题", ts=300.0)
            o_arch = _mk(s, OWNER, "owner归档", "o旧话题", ts=100.0)
            a_arch = _mk(s, A_USER, "A只剩归档", "a话题", ts=200.0)
            b_live = _mk(s, B_USER, "B活着", "b话题", ts=250.0)
            b_arch = _mk(s, B_USER, "B归档", "b旧话题", ts=150.0)
            s.set_active_session(o_live.id, user_id=OWNER)
            s.set_active_session(b_live.id, user_id=B_USER)
            s.set_active_session(a_arch.id, user_id=A_USER)
            for info in (o_arch, a_arch, b_arch):
                assert s.archive_session(info.id, user_id=info.user_id)
            n_sessions = s.count_sessions()
            meta_before = sorted(tuple(r) for r in s._conn.execute("SELECT key, value FROM meta").fetchall())
            assert n_sessions == 5 and s.count_sessions(user_id=A_USER) == 1

            # list（默认含已归档）：[已归档] 标记 + 归档时间；“共 N 个（含 M 个已归档）”；[活动] 只标未归档的有效指针
            rc, out = _capture(mod.list_sessions, s, 50)
            assert rc == 0 and "共 5 个（含 3 个已归档）" in out, out
            lines = out.splitlines()
            head = {
                sid: ln
                for ln in lines
                for sid in (o_live.id, o_arch.id, a_arch.id, b_live.id, b_arch.id)
                if ln.startswith(sid)
            }
            assert set(head) == {o_live.id, o_arch.id, a_arch.id, b_live.id, b_arch.id}, out
            for info in (o_arch, a_arch, b_arch):
                assert "[已归档]" in head[info.id] and "[活动]" not in head[info.id], head[info.id]
            for info in (o_live, b_live):
                assert "[活动]" in head[info.id] and "[已归档]" not in head[info.id], head[info.id]
            assert out.count("归档于:") == 3, out
            # 只读：没有为只剩归档会话的用户新建会话，指针 / 会话数都没变
            assert s.count_sessions() == n_sessions and s.count_sessions(user_id=A_USER) == 1
            assert sorted(tuple(r) for r in s._conn.execute("SELECT key, value FROM meta").fetchall()) == meta_before

            # --user 过滤、--archived
            rc, out = _capture(mod.list_sessions, s, 50, A_USER)
            assert rc == 0 and a_arch.id in out and o_live.id not in out and "共 1 个（含 1 个已归档）" in out, out
            assert s.count_sessions(user_id=A_USER) == 1
            rc, out = _capture(mod.list_sessions, s, 50, "", True)
            assert rc == 0 and "已归档会话列表" in out and "共 3 个已归档" in out, out
            assert (
                all(i.id in out for i in (o_arch, a_arch, b_arch)) and o_live.id not in out and b_live.id not in out
            ), out

            # show：已归档会话照常可看，标题行标明已归档
            rc, out = _capture(mod.show_session, s, o_arch.id[:8], 1, 50, "")
            assert rc == 0 and "[已归档 " in out.splitlines()[0] and "o旧话题" in out, out

            # unarchive：恢复可见，提示 checkpoint 已清除；不会自动变成活动会话；未归档 / 不存在 → 非 0
            rc, out = _capture(mod.unarchive_session, s, o_arch.id[:8])
            assert (
                rc == 0
                and "已恢复会话" in out
                and "checkpoint 已清除" in out
                and "/switch" in out
                and "上下文是空的" in out
            ), out
            assert (
                s.get_session(o_arch.id, user_id=OWNER) is not None
                and s.get_active_session_id(user_id=OWNER) == o_live.id
            )
            assert o_arch.id in [i.id for i in s.list_sessions(10, user_id=OWNER)]
            rc, out = _capture(mod.unarchive_session, s, o_arch.id[:8])
            assert rc == 1 and "没有被归档" in out, out
            rc, out = _capture(mod.unarchive_session, s, "不存在的前缀")
            assert rc == 1 and "没有找到会话" in out, out

            # delete：对已归档会话同样可用，且不会为这个用户新建会话（只用只读的 peek 判断“是不是活动会话”）
            rc, out = _capture(mod.delete_session, s, a_arch.id[:8], True)
            assert rc == 0 and "已删除会话" in out and "它是活动会话" not in out and "（已归档）" in out, out
            assert s.get_session(a_arch.id, include_archived=True) is None and s.get_events(a_arch.id) == []
            assert s.count_sessions(user_id=A_USER) == 0, "删除不能顺手给 A 新建一个会话"
            rc, out = _capture(mod.delete_session, s, o_live.id[:8], True)  # 删活动会话：照旧提示，也不新建
            assert rc == 0 and "它是活动会话" in out and s.count_sessions(user_id=OWNER) == 1, out

            # main() 的子命令接线：list --archived / unarchive
            for argv, expect in (
                (["manage_sessions.py", "list", "--archived"], "已归档会话列表"),
                (["manage_sessions.py", "unarchive", b_arch.id[:8]], "已恢复会话"),
            ):
                session_store.set_store(s)
                old_argv, sys.argv = sys.argv, argv
                try:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = mod.main()
                finally:
                    sys.argv = old_argv
                assert rc == 0 and expect in buf.getvalue(), (argv, buf.getvalue())
                s = SessionStore(env.store.path)  # main() 的 finally 关掉了全局 store（即 env.store）：重开一个继续用
                env.store = s
        finally:
            config.CHECKPOINT_DB_PATH = old_ckpt


SCENARIOS = [
    ("A1 v1 库迁移到 v3（数据保留、幂等）", test_a1_migrate_v1_to_v3),
    ("A2 v2 库迁移到 v3（旧索引不动、与全新库同 schema）", test_a2_migrate_v2_to_v3),
    ("A3 迁移原子性；v2 迁移只写字面量 2", test_a3_migration_is_atomic_and_v2_marker_is_literal),
    ("A4 版本过高（v4）拒绝打开", test_a4_future_version_rejected),
    ("A5 归档后全部入口不可见；指针回落 / 全归档新建", test_a5_archived_session_is_invisible),
    ("A6 前缀解析不产生假歧义", test_a6_prefix_has_no_false_ambiguity),
    ("A7 archive_session 语义", test_a7_archive_session_semantics),
    ("A8 运维接口 / peek / unarchive / delete", test_a8_ops_interfaces),
    ("B1 渲染：头部与各事件类型", test_b1_render_event_types),
    ("B2 渲染：不泄露路径、URL 原样保留", test_b2_no_path_leak_and_urls_kept),
    ("B3 渲染：业务时区", test_b3_business_timezone),
    ("B4 渲染：奇数围栏补齐", test_b4_unbalanced_code_fence_is_closed),
    ("B5 导出文件名", test_b5_export_filename),
    ("B6 跨页取全可导出事件", test_b6_collect_export_events_pages),
    ("C1 /archive 活动会话：回落、不可见、checkpoint 被删、事件保留", _run(test_c1_archive_active_with_fallback)),
    ("C2 /archive 唯一会话：自动新建默认会话", _run(test_c2_archive_only_session_creates_default)),
    ("C3 /archive 非活动会话（序号 / 完整 id）与 member 措辞", _run(test_c3_archive_inactive_member_wording)),
    ("C4 多余参数回用法提示", _run(test_c4_usage_for_extra_arguments)),
    ("C5a 清理钩子：desktop owner 只清 inbox", _run(test_c5a_cleanup_desktop_owner)),
    ("C5b 清理钩子：member 只终止云端沙箱", _run(test_c5b_cleanup_member)),
    ("C5c 清理钩子：cloud 下的 owner 同 member", _run(test_c5c_cleanup_cloud_owner)),
    ("C5d 清理钩子：失败不改变归档结果", _run(test_c5d_cleanup_failures_are_non_fatal)),
    ("C6 待授权：被归档会话丢弃、回落会话附提示", _run(test_c6_pending_approval)),
    ("C7 /export：空会话 / 正常 / 超上限 / 纯读 / 不调模型", _run(test_c7_export)),
    ("C8 多用户隔离：越权与“不存在”逐字一致", _run(test_c8_isolation_between_users)),
    ("C9a 忙时：锁被占用回忙提示、无副作用", _run(test_c9a_busy_lock_held)),
    ("C9b 忙时：在途任务不受影响", _run(test_c9b_busy_in_flight_turn_unaffected)),
    ("C9c 忙时：cloud + steering 不走 _queue_followup", _run(test_c9c_busy_cloud_steering_does_not_queue)),
    ("C10a 回复包装后 files 仍在（欢迎语 / 门控 / 错误 / 忙时 /reset）", _run(test_c10a_reply_wrappers_keep_files)),
    ("C10b /switch 输出逐字不变", _run(test_c10b_switch_output_unchanged)),
    ("C10c /users 输出", _run(test_c10c_users_listing)),
    ("C11 会话回溯工具看不到已归档会话", test_c11_session_tools_do_not_see_archived),
    ("D1 插件：先上传、再发文字、再以 msg_type=7 发文件（msg_seq 依次）", test_d1_files_uploaded_then_text_then_media),
    ("D2 插件：上传失败只发一条失败提示", test_d2_upload_failure_sends_only_failure_notice),
    ("D3 插件：某个文件发送失败降级", test_d3_send_failure_degrades_per_file),
    ("D4 插件：取不到 bot 视为上传失败", test_d4_no_bot_counts_as_upload_failure),
    ("D5 插件：无文件时行为不变", test_d5_no_files_path_unchanged),
    ("D6 适配器契约（_request / _reply_seq / get_api_base）", test_d6_adapter_contract),
    ("E1 CLI save_files 只落在 OUTBOX_DEBUG_DIR", test_e1_cli_save_files_stays_in_outbox),
    ("E2 manage_sessions：list / show / unarchive / delete", test_e2_manage_sessions_script),
]


def main():
    print("=" * 70)
    print("开始运行会话归档与导出离线冒烟测试...")
    print("=" * 70)
    passed = failed = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e!r}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
