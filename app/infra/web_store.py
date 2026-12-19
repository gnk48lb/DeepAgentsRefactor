"""网页登录存储：login_codes / web_sessions / meta (所在层: L1)

独立的 SQLite 文件（config.WEB_DB_PATH，默认 storage/web.db），继承 SqliteStore：
单连接 + RLock、WAL、BEGIN IMMEDIATE 写事务。风格同 schedule_store.py。

安全约束：
- 库里只存登录码与会话 token 的 SHA-256 哈希，不存任何明文凭证；
- 只存 (platform, raw_id)，不新增 user_id 格式；platform 列不加 CHECK 约束，便于应用层与测试严格拒绝非 "qq" 行；
- 兑换登录码使用原子 UPDATE（used_at IS NULL AND expires_at > now），保证单次使用与并发安全；
- 日志与错误信息不记录登录码、token、哈希或完整 raw_id。
"""

import sqlite3
import threading
from dataclasses import dataclass

from app import config
from app.infra.sqlite_base import SqliteStore

_SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS login_codes (
    code_hash TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL
);
CREATE INDEX IF NOT EXISTS idx_login_codes_identity ON login_codes(platform, raw_id);
CREATE INDEX IF NOT EXISTS idx_login_codes_expires ON login_codes(expires_at);
CREATE TABLE IF NOT EXISTS web_sessions (
    token_hash TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_web_sessions_identity ON web_sessions(platform, raw_id);
CREATE INDEX IF NOT EXISTS idx_web_sessions_expires ON web_sessions(expires_at);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


@dataclass(frozen=True)
class WebSession:
    token_hash: str
    platform: str
    raw_id: str
    created_at: float
    expires_at: float


def _session_from_row(row: sqlite3.Row) -> WebSession:
    return WebSession(
        token_hash=str(row["token_hash"]),
        platform=str(row["platform"]),
        raw_id=str(row["raw_id"]),
        created_at=float(row["created_at"]),
        expires_at=float(row["expires_at"]),
    )


class WebStore(SqliteStore):
    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                with self._tx() as c:
                    c.execute(
                        "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                        (str(_SCHEMA_VERSION),),
                    )
            elif int(row["value"]) > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"web.db 的 schema 版本 {row['value']} 高于当前代码支持的 {_SCHEMA_VERSION}，请升级代码后再打开"
                )

    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        return int(row["value"]) if row else 0

    def create_login_code(
        self,
        code_hash: str,
        platform: str,
        raw_id: str,
        *,
        created_at: float,
        expires_at: float,
    ) -> None:
        """在同一事务内作废该身份旧的登录码并写入新码（同一身份只保留一个有效码）。"""
        with self._tx() as c:
            c.execute("DELETE FROM login_codes WHERE platform = ? AND raw_id = ?", (platform, raw_id))
            c.execute(
                "INSERT INTO login_codes(code_hash, platform, raw_id, created_at, expires_at, used_at)"
                " VALUES (?, ?, ?, ?, ?, NULL)",
                (code_hash, platform, raw_id, float(created_at), float(expires_at)),
            )

    def consume_login_code(self, code_hash: str, *, now: float) -> tuple[str, str] | None:
        """原子兑换登录码：仅当未过期且未使用时标记 used_at 并返回 (platform, raw_id)，否则返回 None。"""
        ts = float(now)
        with self._tx() as c:
            cur = c.execute(
                "UPDATE login_codes SET used_at = ? WHERE code_hash = ? AND used_at IS NULL AND expires_at > ?",
                (ts, code_hash, ts),
            )
            if cur.rowcount != 1:
                return None
            row = c.execute("SELECT platform, raw_id FROM login_codes WHERE code_hash = ?", (code_hash,)).fetchone()
            if row is None:
                return None
            return str(row["platform"]), str(row["raw_id"])

    def create_session(
        self,
        token_hash: str,
        platform: str,
        raw_id: str,
        *,
        created_at: float,
        expires_at: float,
    ) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO web_sessions(token_hash, platform, raw_id, created_at, expires_at) VALUES (?, ?, ?, ?, ?)",
                (token_hash, platform, raw_id, float(created_at), float(expires_at)),
            )

    def get_session(self, token_hash: str) -> WebSession | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM web_sessions WHERE token_hash = ?", (token_hash,)).fetchone()
        return _session_from_row(row) if row is not None else None

    def delete_session(self, token_hash: str) -> bool:
        with self._tx() as c:
            cur = c.execute("DELETE FROM web_sessions WHERE token_hash = ?", (token_hash,))
            return cur.rowcount > 0

    def delete_sessions_for_identity(self, platform: str, raw_id: str) -> int:
        with self._tx() as c:
            cur = c.execute("DELETE FROM web_sessions WHERE platform = ? AND raw_id = ?", (platform, raw_id))
            return int(cur.rowcount)

    def purge_expired(self, now: float) -> tuple[int, int]:
        """清理已过期的登录码与会话行，返回 (删除的登录码数, 删除的会话数)。"""
        ts = float(now)
        with self._tx() as c:
            codes_deleted = int(c.execute("DELETE FROM login_codes WHERE expires_at <= ?", (ts,)).rowcount)
            sessions_deleted = int(c.execute("DELETE FROM web_sessions WHERE expires_at <= ?", (ts,)).rowcount)
        return codes_deleted, sessions_deleted


# ── 模块级单例（惰性创建；测试用 set_web_store 注入，风格同 schedule_store.py）──

_store: WebStore | None = None
_store_lock = threading.Lock()


def get_web_store() -> WebStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = WebStore(config.WEB_DB_PATH)
        return _store


def set_web_store(store: WebStore | None) -> None:
    global _store
    with _store_lock:
        _store = store


def close_web_store() -> None:
    global _store
    with _store_lock:
        store, _store = _store, None
    if store is not None:
        store.close()
