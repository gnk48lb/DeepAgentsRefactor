"""日志上下文字段：这条日志属于哪个会话 / 哪个用户 / 哪一次入站消息 (所在层: L0，只用标准库)

只服务日志：logging_config 里挂在每个 handler 上的 Filter 用 current_fields() 给记录补 sid / uid / turn。
和 app.utils.context 的 RequestContext 是两回事：RequestContext 是 require_owner() 的权限门控，失败即关闭，
不能为了日志去提前设置它；这里的 log_scope 只改日志字段，不影响任何权限判断。

基于 contextvars：asyncio 任务（create_task 在创建时复制 context）、asyncio.to_thread、LangChain 线程池里的同步回调
（copy_context）都会继承。裸 threading.Thread 不继承，那里的日志字段留空。
"""

import contextvars
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

from app.utils import context as _request_context

_session_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("log_session_id", default=None)
_user_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("log_user_id", default=None)
_turn: contextvars.ContextVar[str | None] = contextvars.ContextVar("log_turn", default=None)


class LogFields(NamedTuple):
    """当前上下文里的日志字段；取不到的是 None（显示为 "-" 由 logging_config 负责）。"""

    session_id: str | None
    user_id: str | None
    turn: str | None


def new_turn_id() -> str:
    """一条入站消息一个 turn 号：6 位随机十六进制。"""
    return secrets.token_hex(3)


@contextmanager
def log_scope(*, session_id: str | None = None, user_id: str | None = None, turn: str | None = None) -> Iterator[None]:
    """在 with 块内绑定日志字段，退出时还原。只覆盖显式传入（非 None）的字段，其余沿用外层。"""
    tokens: list[tuple[contextvars.ContextVar[str | None], contextvars.Token[str | None]]] = []
    for var, value in ((_session_id, session_id), (_user_id, user_id), (_turn, turn)):
        if value is not None:
            tokens.append((var, var.set(value)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            try:
                var.reset(token)
            except ValueError:  # token 不是在当前 context 里创建的（跨 context 误用）；日志字段丢了不能影响业务
                pass


def current_turn() -> str | None:
    """当前 turn 号；process_message 用它判断外层（插件）是否已经分配过，没有才新建。"""
    return _turn.get()


def current_fields() -> LogFields:
    """取当前字段。优先级：log_scope 绑定的值 -> 只读 RequestContext（只补 session_id / user_id）-> None。"""
    session_id = _session_id.get()
    user_id = _user_id.get()
    if session_id is None or user_id is None:
        ctx = _request_context.get_request_context()  # 只读；绝不 set
        if ctx is not None:
            session_id = session_id or ctx.session_id or None
            user_id = user_id or ctx.user_id or None
    return LogFields(session_id, user_id, _turn.get())
