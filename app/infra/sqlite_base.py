"""SQLite 存储的公共骨架：单连接 + RLock、WAL、BEGIN IMMEDIATE 写事务 (所在层: L1)

session_store.SessionStore 与 schedule_store.ScheduleStore 共用；子类只实现 _init_schema（建表与迁移），
其余（连接参数、PRAGMA、close、_tx）两边原本逐字相同，收到这里。
"""

import os
import sqlite3
import threading
from contextlib import contextmanager


class SqliteStore:
    def __init__(self, path: str):
        self._path = path
        self._lock = threading.RLock()
        self._closed = False
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        # isolation_level=None：自动提交模式，多语句事务由 _tx() 显式 BEGIN IMMEDIATE / COMMIT
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._init_schema()
        except Exception:
            self._conn.close()
            raise

    @property
    def path(self) -> str:
        return self._path

    def _init_schema(self) -> None:
        raise NotImplementedError  # pragma: no cover  子类必须实现

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except Exception:
                pass

    @contextmanager
    def _tx(self):
        """持锁的写事务：BEGIN IMMEDIATE ... COMMIT，异常 ROLLBACK。"""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")
