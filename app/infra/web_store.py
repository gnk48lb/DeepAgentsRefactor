"""网页登录与产物存储：login_codes / web_sessions / web_artifacts / meta (所在层: L1)

独立的 SQLite 文件（config.WEB_DB_PATH，默认 storage/web.db），继承 SqliteStore：
单连接 + RLock、WAL、BEGIN IMMEDIATE 写事务。风格同 schedule_store.py。
网页助手产物实体文件落在 <web.db 所在目录>/web_artifacts/（生产为 storage/web_artifacts/），
以不透明 uuid4().hex 命名（无扩展名），杜绝路径穿越。

安全约束：
- 库里只存登录码与会话 token 的 SHA-256 哈希，不存任何明文凭证；
- 只存 (platform, raw_id)，不新增 user_id 格式；platform 列不加 CHECK 约束，便于应用层与测试严格拒绝非 "qq" 行；
- 兑换登录码使用原子 UPDATE（used_at IS NULL AND expires_at > now），保证单次使用与并发安全；
- 产物读写均校验 artifact_id 格式、非符号链接/junction 及 realpath 边界，失败即关闭；
- 日志与错误信息不记录登录码、token、哈希、完整 raw_id 或宿主机路径。
"""

import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app import config
from app.infra.sqlite_base import SqliteStore
from app.utils.files import sanitize_filename

_SCHEMA_VERSION = 2
ARTIFACT_TTL_SECONDS = 7 * 86400
ARTIFACT_MAX_TOTAL_BYTES = 1024 * 1024 * 1024  # 1 GiB
_TMP_ORPHAN_MIN_AGE_SECONDS = 3600.0
_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{32}$")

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

_ARTIFACTS_DDL = (
    """
    CREATE TABLE IF NOT EXISTS web_artifacts (
        artifact_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        event_seq INTEGER,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        mime TEXT NOT NULL,
        size INTEGER NOT NULL,
        created_at REAL NOT NULL,
        last_accessed_at REAL NOT NULL,
        expires_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_web_artifacts_session_seq ON web_artifacts(session_id, event_seq)",
    "CREATE INDEX IF NOT EXISTS idx_web_artifacts_user ON web_artifacts(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_web_artifacts_expires ON web_artifacts(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_web_artifacts_lru ON web_artifacts(last_accessed_at ASC, created_at ASC)",
)


@dataclass(frozen=True)
class WebSession:
    token_hash: str
    platform: str
    raw_id: str
    created_at: float
    expires_at: float


@dataclass(frozen=True)
class WebArtifact:
    artifact_id: str
    user_id: str
    session_id: str
    event_seq: int | None
    kind: Literal["image", "file"]
    name: str
    mime: str
    size: int
    created_at: float
    last_accessed_at: float
    expires_at: float


def is_valid_artifact_id(artifact_id: str) -> bool:
    return isinstance(artifact_id, str) and _ARTIFACT_ID_RE.fullmatch(artifact_id) is not None


def _is_link(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction()) if is_junction is not None else False
    except OSError:
        return True  # 查不清就按链接处理：失败即关闭


def _within(child: Path, parent: Path) -> bool:
    child_real = os.path.normcase(os.path.realpath(str(child)))
    parent_real = os.path.normcase(os.path.realpath(str(parent)))
    return child_real == parent_real or child_real.startswith(parent_real.rstrip("\\/") + os.sep)


def _unlink_quiet(path: Path) -> bool:
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def _session_from_row(row: sqlite3.Row) -> WebSession:
    return WebSession(
        token_hash=str(row["token_hash"]),
        platform=str(row["platform"]),
        raw_id=str(row["raw_id"]),
        created_at=float(row["created_at"]),
        expires_at=float(row["expires_at"]),
    )


def _artifact_from_row(row: sqlite3.Row) -> WebArtifact:
    raw_kind = str(row["kind"])
    kind: Literal["image", "file"] = "image" if raw_kind == "image" else "file"
    raw_seq = row["event_seq"]
    return WebArtifact(
        artifact_id=str(row["artifact_id"]),
        user_id=str(row["user_id"]),
        session_id=str(row["session_id"]),
        event_seq=int(raw_seq) if raw_seq is not None else None,
        kind=kind,
        name=str(row["name"]),
        mime=str(row["mime"]),
        size=int(row["size"]),
        created_at=float(row["created_at"]),
        last_accessed_at=float(row["last_accessed_at"]),
        expires_at=float(row["expires_at"]),
    )


class WebStore(SqliteStore):
    def __init__(self, path: str, *, artifacts_dir: str | Path | None = None):
        self._artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir is not None else Path(os.path.abspath(path)).parent / "web_artifacts"
        )
        super().__init__(path)

    @property
    def artifacts_dir(self) -> Path:
        return self._artifacts_dir

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                with self._tx() as c:
                    c.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', '1')")
                version = 1
            else:
                version = int(row["value"])
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"web.db 的 schema 版本 {version} 高于当前代码支持的 {_SCHEMA_VERSION}，请升级代码后再打开"
                )
            if version < 2:
                self._migrate_v2()

    def _migrate_v2(self) -> None:
        """v1 -> v2：新增 web_artifacts 表与索引（幂等事务）。"""
        with self._tx() as c:
            for stmt in _ARTIFACTS_DDL:
                c.execute(stmt)
            c.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', '2') ON CONFLICT(key) DO UPDATE SET value = '2'"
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

    # ── 网页助手产物存储（storage/web_artifacts/，7 天 TTL + 1 GiB LRU）──

    def _prepare_artifacts_dir(self) -> Path:
        root = self._artifacts_dir
        if _is_link(root):
            raise OSError("产物目录不得为符号链接")
        root.mkdir(parents=True, exist_ok=True)
        if _is_link(root):
            raise OSError("产物目录不得为符号链接")
        return root

    def _safe_artifact_path(self, artifact_id: str) -> Path | None:
        if not is_valid_artifact_id(artifact_id):
            return None
        root = self._artifacts_dir
        if not root.is_dir() or _is_link(root):
            return None
        target = root / artifact_id
        if _is_link(target) or not _within(target, root):
            return None
        return target

    def save_artifact(
        self,
        *,
        user_id: str,
        session_id: str,
        kind: Literal["image", "file"],
        name: str,
        mime: str,
        data: bytes,
        event_seq: int | None = None,
        now: float | None = None,
        ttl_seconds: float = ARTIFACT_TTL_SECONDS,
    ) -> WebArtifact:
        """原子写入产物实体文件与元数据行（使用不透明 uuid4().hex 文件名，无扩展名）。"""
        if kind not in ("image", "file"):
            raise ValueError("不支持的产物类型")
        artifact_id = uuid.uuid4().hex
        clean_name = sanitize_filename(name)
        ts = time.time() if now is None else float(now)
        expires_at = ts + max(0.0, float(ttl_seconds))
        size = len(data)
        root = self._prepare_artifacts_dir()
        tmp = root / f".tmp_{uuid.uuid4().hex}"
        final = root / artifact_id
        moved = False
        try:
            with open(tmp, "xb") as out:
                out.write(data)
            with self._tx() as c:
                if _is_link(root) or _is_link(final) or not _within(final, root):
                    raise OSError("产物目标路径不安全")
                os.replace(tmp, final)
                moved = True
                c.execute(
                    "INSERT INTO web_artifacts("
                    "artifact_id, user_id, session_id, event_seq, kind, name, mime, size,"
                    " created_at, last_accessed_at, expires_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        artifact_id,
                        user_id,
                        session_id,
                        event_seq,
                        kind,
                        clean_name,
                        mime,
                        size,
                        ts,
                        ts,
                        expires_at,
                    ),
                )
        except BaseException:
            if moved:
                _unlink_quiet(final)
            raise
        finally:
            if tmp.exists():
                _unlink_quiet(tmp)
        return WebArtifact(
            artifact_id=artifact_id,
            user_id=user_id,
            session_id=session_id,
            event_seq=event_seq,
            kind=kind,
            name=clean_name,
            mime=mime,
            size=size,
            created_at=ts,
            last_accessed_at=ts,
            expires_at=expires_at,
        )

    def get_artifact(self, artifact_id: str) -> WebArtifact | None:
        if not is_valid_artifact_id(artifact_id):
            return None
        with self._lock:
            row = self._conn.execute("SELECT * FROM web_artifacts WHERE artifact_id = ?", (artifact_id,)).fetchone()
        return _artifact_from_row(row) if row is not None else None

    def get_artifacts_for_events(
        self,
        session_id: str,
        event_seqs: Sequence[int],
        *,
        now: float | None = None,
    ) -> dict[int, list[WebArtifact]]:
        """按 (session_id, event_seqs) 批量查询未过期且磁盘存在的产物（单次 SQL，按 event_seq 升序分组）。"""
        seqs = sorted({int(s) for s in event_seqs if int(s) > 0})
        if not seqs:
            return {}
        ts = time.time() if now is None else float(now)
        placeholders = ",".join("?" for _ in seqs)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM web_artifacts"
                f" WHERE session_id = ? AND event_seq IN ({placeholders}) AND expires_at > ?"
                f" ORDER BY event_seq ASC, created_at ASC, rowid ASC",
                [session_id, *seqs, ts],
            ).fetchall()
        grouped: dict[int, list[WebArtifact]] = {}
        for row in rows:
            art = _artifact_from_row(row)
            if art.event_seq is None:
                continue
            target = self._safe_artifact_path(art.artifact_id)
            if target is None or not target.is_file():
                continue
            grouped.setdefault(art.event_seq, []).append(art)
        return grouped

    def read_artifact_bytes(self, artifact_id: str) -> bytes | None:
        target = self._safe_artifact_path(artifact_id)
        if target is None or not target.is_file():
            return None
        try:
            return target.read_bytes()
        except OSError:
            return None

    def bind_artifact_event_seq(self, artifact_ids: Sequence[str], event_seq: int) -> int:
        ids = [aid for aid in artifact_ids if is_valid_artifact_id(aid)]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._tx() as c:
            cur = c.execute(
                f"UPDATE web_artifacts SET event_seq = ? WHERE artifact_id IN ({placeholders})",
                (int(event_seq), *ids),
            )
            return int(cur.rowcount)

    def touch_artifact_access(self, artifact_id: str, *, now: float | None = None) -> bool:
        if not is_valid_artifact_id(artifact_id):
            return False
        ts = time.time() if now is None else float(now)
        with self._tx() as c:
            cur = c.execute(
                "UPDATE web_artifacts SET last_accessed_at = ? WHERE artifact_id = ?",
                (ts, artifact_id),
            )
            return cur.rowcount > 0

    def artifact_quota_state(self, *, now: float | None = None) -> tuple[int, int]:
        """返回 (已过期条数, 当前总字节数)，用于写入后按需触发清理。"""
        ts = time.time() if now is None else float(now)
        with self._lock:
            expired = int(
                self._conn.execute("SELECT COUNT(*) FROM web_artifacts WHERE expires_at <= ?", (ts,)).fetchone()[0]
            )
            total = int(self._conn.execute("SELECT COALESCE(SUM(size), 0) FROM web_artifacts").fetchone()[0])
        return expired, total

    def cleanup_artifacts(
        self,
        *,
        now: float | None = None,
        max_total_bytes: int = ARTIFACT_MAX_TOTAL_BYTES,
        tmp_max_age_seconds: float = _TMP_ORPHAN_MIN_AGE_SECONDS,
    ) -> tuple[int, int, int]:
        """先清过期，再清孤儿记录/孤儿文件，最后按 LRU 淘汰至配额内。

        返回 (expired_removed, lru_removed, orphan_removed)。
        全程持 self._lock，避免与 save_artifact 的原子落盘+入库产生竞态误删。
        """
        ts = time.time() if now is None else float(now)
        quota = max(0, int(max_total_bytes))
        expired_removed = 0
        lru_removed = 0
        orphan_removed = 0
        root = self._artifacts_dir

        with self._lock:
            # 1. 先清理已过期记录与实体文件
            expired_ids = [
                str(r["artifact_id"])
                for r in self._conn.execute("SELECT artifact_id FROM web_artifacts WHERE expires_at <= ?", (ts,))
            ]
            if expired_ids:
                with self._tx() as c:
                    placeholders = ",".join("?" for _ in expired_ids)
                    expired_removed = int(
                        c.execute(
                            f"DELETE FROM web_artifacts WHERE artifact_id IN ({placeholders})", expired_ids
                        ).rowcount
                    )
                for aid in expired_ids:
                    target = self._safe_artifact_path(aid)
                    if target is not None:
                        _unlink_quiet(target)

            # 2. 清理实体文件缺失（或非法路径/链接）的孤儿 DB 记录
            rows = self._conn.execute(
                "SELECT artifact_id, size FROM web_artifacts"
                " ORDER BY last_accessed_at ASC, created_at ASC, artifact_id ASC"
            ).fetchall()
            live: list[tuple[str, int]] = []
            orphan_ids: list[str] = []
            for row in rows:
                aid = str(row["artifact_id"])
                target = self._safe_artifact_path(aid)
                if target is None or not target.is_file():
                    orphan_ids.append(aid)
                else:
                    live.append((aid, max(0, int(row["size"]))))
            if orphan_ids:
                with self._tx() as c:
                    placeholders = ",".join("?" for _ in orphan_ids)
                    orphan_removed += int(
                        c.execute(
                            f"DELETE FROM web_artifacts WHERE artifact_id IN ({placeholders})", orphan_ids
                        ).rowcount
                    )

            # 3. 清理磁盘上未被 DB 引用的孤儿产物文件（以及超过阈值的陈旧 .tmp_*）
            live_ids = {aid for aid, _ in live}
            if root.is_dir() and not _is_link(root):
                try:
                    with os.scandir(root) as it:
                        entries = list(it)
                except OSError:
                    entries = []
                for entry in entries:
                    try:
                        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                            continue
                        is_junction = getattr(entry, "is_junction", None)
                        if is_junction is not None and is_junction():
                            continue
                        path = Path(entry.path)
                        if not _within(path, root):
                            continue
                        name = entry.name
                        if is_valid_artifact_id(name) and name not in live_ids:
                            if _unlink_quiet(path):
                                orphan_removed += 1
                        elif name.startswith(".tmp_"):
                            st = entry.stat(follow_symlinks=False)
                            if ts - st.st_mtime >= tmp_max_age_seconds and _unlink_quiet(path):
                                orphan_removed += 1
                    except OSError:
                        continue

            # 4. 按 LRU 淘汰至配额内
            total_bytes = sum(size for _, size in live)
            evict_ids: list[str] = []
            for aid, size in live:
                if total_bytes <= quota:
                    break
                evict_ids.append(aid)
                total_bytes -= size
            if evict_ids:
                with self._tx() as c:
                    placeholders = ",".join("?" for _ in evict_ids)
                    lru_removed = int(
                        c.execute(
                            f"DELETE FROM web_artifacts WHERE artifact_id IN ({placeholders})", evict_ids
                        ).rowcount
                    )
                for aid in evict_ids:
                    target = self._safe_artifact_path(aid)
                    if target is not None:
                        _unlink_quiet(target)

        return expired_removed, lru_removed, orphan_removed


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
