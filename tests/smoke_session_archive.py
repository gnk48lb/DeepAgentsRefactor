"""
tests/smoke_session_archive.py

会话归档 /archive 与对话记录导出 /export 的离线冒烟测试（不需要 API Key / Docker / MCP / 网络 / 真实 QQ / 真实 Modal）。
  A 存储层：schema v1/v2 -> v3 迁移（幂等 / 原子）、归档后聊天链路里全部不可见、archive_session 语义、运维接口
自成一体：夹具照抄自 smoke_session.py / smoke_multiuser.py / smoke_cloud_service.py，不 import 其他 smoke 模块。
"""
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import traceback

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from app.infra import session_store  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402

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
_DECOY_INDEX = "idx_sessions_user_active_updated"      # v3 要建的索引名：在库里放一张同名的表，就能让 v3 迁移在中途失败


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
            (sid, 1, 100.0 + i, "user_message", json.dumps({"text": f"旧消息{i} 北京"}, ensure_ascii=False), f"旧消息{i} 北京"),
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
            assert {"idx_sessions_user_updated", _DECOY_INDEX, "idx_events_session_type"} <= _indexes(path), _indexes(path)
            assert _raw(path, "SELECT COUNT(*) FROM sessions WHERE archived_at IS NOT NULL")[0][0] == 0
            infos = s.list_sessions(10, user_id=OWNER)
            assert [i.id for i in infos] == ["s2", "s1"] and all(i.archived_at is None and not i.is_archived for i in infos)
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
        rows_before = _raw(path, "SELECT id, user_id, title, created_at, updated_at, processed_seq FROM sessions ORDER BY id")
        s = SessionStore(path)
        try:
            assert _version(path) == 3 and "archived_at" in _columns(path)
            assert {"idx_sessions_user_updated", _DECOY_INDEX} <= _indexes(path)
            assert _raw(path, "SELECT id, user_id, title, created_at, updated_at, processed_seq FROM sessions ORDER BY id") == rows_before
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
        SessionStore(path2).close()                 # 之后用真实代码再开，v3 照常补上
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
        s.emit_event(new.id, "user_message", {"text": "未处理的入站"})       # 让 new 有待处理事件
        assert new.id in s.sessions_with_pending()

        assert s.archive_session(new.id, user_id=A_USER) is True
        # 读取入口
        assert new.id not in [i.id for i in s.list_sessions(10, user_id=A_USER)]
        assert [i.id for i in s.list_sessions(10, user_id=A_USER)] == [mid.id, old.id]
        assert s.get_session(new.id) is None and s.get_session(new.id, user_id=A_USER) is None, "不带 user_id 也查不到（wake 唤不醒它）"
        got = s.get_session(new.id, user_id=A_USER, include_archived=True)
        assert got is not None and got.is_archived and got.archived_at is not None
        assert s.resolve_session(new.id, user_id=A_USER) is None and s.resolve_session(new.id[:8], user_id=A_USER) is None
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
        assert s._conn.execute("SELECT title FROM sessions WHERE id = ?", (new.id,)).fetchone()[0] == "最新", "rename 不能改到它"
        # 活动指针：指针被清，回落到最近更新的未归档会话（不是别人的）
        assert s.get_active_session_id(user_id=A_USER) == mid.id
        assert s.get_active_session_id(user_id=B_USER) == other.id, "B 没有指针：回落到它自己最近的会话，不受 A 的归档影响"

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
                tuple(s._conn.execute("SELECT updated_at, processed_seq, archived_at, title FROM sessions WHERE id = ?", (sid,)).fetchone()),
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
        row = s._conn.execute("SELECT updated_at, processed_seq, archived_at FROM sessions WHERE id = ?", (mine.id,)).fetchone()
        assert row["archived_at"] is not None and row["updated_at"] == 500.0, "不改 updated_at"
        assert row["processed_seq"] == mine_before[0][1]
        assert [(e.seq, e.ts, e.type, e.payload) for e in s.get_events(mine.id, limit=100)] == events_before, "events 原样保留"
        assert s.load_turn_state(mine.id) is None, "turn_state 在同一个事务里被清掉"
        assert s.load_turn_state(keep.id).user_text == "另一个的挂起", "别的会话的挂起态不受影响"
        assert s._conn.execute("SELECT 1 FROM meta WHERE key = ?", (f"active_session_id:{A_USER}",)).fetchone() is None, "活动指针被清"

        # 已归档：再归档一次是 False，archived_at 不被改写
        first_stamp = row["archived_at"]
        assert s.archive_session(mine.id, user_id=A_USER) is False
        assert s._conn.execute("SELECT archived_at FROM sessions WHERE id = ?", (mine.id,)).fetchone()[0] == first_stamp

        # 归档的不是活动会话：指针保持不动
        s.set_active_session(keep.id, user_id=A_USER)
        extra = _mk(s, A_USER, "要归档的", "x", ts=100.0)
        assert s.archive_session(extra.id, user_id=A_USER)
        assert s.get_active_session_id(user_id=A_USER) == keep.id
        assert s._conn.execute("SELECT value FROM meta WHERE key = ?", (f"active_session_id:{A_USER}",)).fetchone()[0] == keep.id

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

        ids = lambda **kw: [i.id for i in s.list_sessions_any(50, **kw)]     # noqa: E731
        assert ids() == [b1.id, a2.id, a1.id], "archived=None 保持原有行为：含已归档"
        assert ids(archived=True) == [a1.id] and ids(archived=False) == [b1.id, a2.id]
        assert ids(user_id=A_USER) == [a2.id, a1.id] and ids(user_id=A_USER, archived=True) == [a1.id]
        assert s.list_sessions_any(50, archived=True)[0].is_archived
        assert s.count_sessions() == 3 and s.count_sessions(archived=True) == 1 and s.count_sessions(archived=False) == 2
        assert s.count_sessions(user_id=A_USER) == 2
        assert s.count_sessions(user_id=A_USER, archived=False) == 1 and s.count_sessions(user_id=B_USER, archived=True) == 0
        assert s.resolve_session_any(a1.id[:10]).id == a1.id and s.resolve_session(a1.id, user_id=A_USER) is None

        # peek_active_session_id 只读：指针有效就返回；没有指针 / 指向已归档会话返回 None；绝不新建会话、不写库
        assert s.peek_active_session_id(user_id=A_USER) == a2.id
        assert s.peek_active_session_id(user_id=B_USER) is None, "B 没有指针：不回落、不新建"
        s.archive_session(a2.id, user_id=A_USER)                                 # 指针随归档被清
        assert s.peek_active_session_id(user_id=A_USER) is None
        s._conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (f"active_session_id:{B_USER}", a1.id))                  # 指针指向别人的、已归档的会话
        assert s.peek_active_session_id(user_id=B_USER) is None
        assert s.peek_active_session_id(user_id="含非法字符!") is None, "库里的脏 user_id 不抛"
        def state():
            return s.count_sessions(), [tuple(r) for r in s._conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall()]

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
        assert s.get_active_session_id(user_id=A_USER) == a1.id, "没有指针时回落到最近的未归档会话（这里恰好是刚恢复的）"
        # delete_session 对已归档会话同样可用（硬删：事件与会话行都没了）
        assert s.delete_session(a2.id) is True
        assert s.get_session(a2.id, include_archived=True) is None and s.get_events(a2.id) == []
        assert s.delete_session(a2.id) is False


SCENARIOS = [
    ("A1 v1 库迁移到 v3（数据保留、幂等）", test_a1_migrate_v1_to_v3),
    ("A2 v2 库迁移到 v3（旧索引不动、与全新库同 schema）", test_a2_migrate_v2_to_v3),
    ("A3 迁移原子性；v2 迁移只写字面量 2", test_a3_migration_is_atomic_and_v2_marker_is_literal),
    ("A4 版本过高（v4）拒绝打开", test_a4_future_version_rejected),
    ("A5 归档后全部入口不可见；指针回落 / 全归档新建", test_a5_archived_session_is_invisible),
    ("A6 前缀解析不产生假歧义", test_a6_prefix_has_no_false_ambiguity),
    ("A7 archive_session 语义", test_a7_archive_session_semantics),
    ("A8 运维接口 / peek / unarchive / delete", test_a8_ops_interfaces),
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
