"""网页聊天进程内 SSE 广播 Hub（所在层: L5）。

管理每用户、每会话的 SSE 订阅连接：
- 单用户最多 MAX_CONNECTIONS_PER_USER（4）条并发连接，超限时驱逐最早连接并投递 None 哨兵；
- 每条连接使用有界 asyncio.Queue（满时丢弃最旧元素，绝不阻塞 Hub 或回合执行）；
- 广播范围严格按 docs/web_api_v1.md §5.9，并通过 web_contract 模型校验载荷（杜绝 notice.level / turn_end.outcome）。
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Literal

from app.services.web_contract import (
    ActiveSessionEvent,
    ArtifactEvent,
    AuthRevokedEvent,
    Message,
    NoticeEvent,
    ProgressEvent,
    SessionGoneEvent,
    TurnEndEvent,
    TurnSource,
    TurnStartEvent,
)

MAX_CONNECTIONS_PER_USER = 4
MAX_QUEUE_SIZE = 64


@dataclass(frozen=True)
class HubEvent:
    """单条待发送的 SSE 事件信封。"""

    event: str
    data: dict[str, Any]
    event_id: int | None = None


@dataclass
class Subscription:
    """单条 SSE 连接的订阅句柄。"""

    user_id: str
    session_id: str
    queue: asyncio.Queue[HubEvent | None]
    closed: bool = field(default=False, init=False)
    evicted: bool = field(default=False, init=False)

    def push(self, item: HubEvent) -> None:
        if self.closed:
            return
        while self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def close(self, *, evicted: bool = False) -> None:
        if self.closed:
            if evicted:
                self.evicted = True
            return
        self.closed = True
        self.evicted = evicted
        while self.queue.full():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            pass


class WebHub:
    """进程内每用户/每会话 SSE 订阅与广播中心（单事件循环使用）。"""

    def __init__(
        self,
        *,
        max_connections_per_user: int = MAX_CONNECTIONS_PER_USER,
        max_queue_size: int = MAX_QUEUE_SIZE,
    ) -> None:
        self._max_per_user = max(1, int(max_connections_per_user))
        self._max_queue = max(1, int(max_queue_size))
        self._by_user: dict[str, list[Subscription]] = {}

    def subscribe(self, user_id: str, session_id: str) -> Subscription:
        sub = Subscription(user_id=user_id, session_id=session_id, queue=asyncio.Queue(maxsize=self._max_queue))
        subs = self._by_user.setdefault(user_id, [])
        subs.append(sub)
        while len(subs) > self._max_per_user:
            oldest = subs.pop(0)
            oldest.close(evicted=True)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        sub.closed = True
        subs = self._by_user.get(sub.user_id)
        if not subs:
            return
        try:
            subs.remove(sub)
        except ValueError:
            pass
        if not subs:
            self._by_user.pop(sub.user_id, None)

    def connection_count(self, user_id: str) -> int:
        return len(self._by_user.get(user_id, ()))

    def broadcast_user(self, user_id: str, event: HubEvent) -> None:
        for sub in list(self._by_user.get(user_id, ())):
            sub.push(event)

    def broadcast_session(self, user_id: str, session_id: str, event: HubEvent) -> None:
        for sub in list(self._by_user.get(user_id, ())):
            if sub.session_id == session_id:
                sub.push(event)

    def emit_active_session(self, user_id: str, active_session_id: str | None) -> None:
        payload = ActiveSessionEvent(active_session_id=active_session_id).model_dump(mode="json")
        self.broadcast_user(user_id, HubEvent(event="active_session", data=payload))

    def emit_auth_revoked(self, user_id: str, reason: Literal["unauthorized", "forbidden"]) -> None:
        payload = AuthRevokedEvent(reason=reason).model_dump(mode="json")
        self.broadcast_user(user_id, HubEvent(event="auth_revoked", data=payload))

    def emit_progress(self, user_id: str, session_id: str, text: str) -> None:
        payload = ProgressEvent(session_id=session_id, text=text).model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="progress", data=payload))

    def emit_notice(self, user_id: str, session_id: str, text: str, *, client_msg_id: str | None = None) -> None:
        payload = NoticeEvent(session_id=session_id, client_msg_id=client_msg_id, text=text).model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="notice", data=payload))

    def emit_artifact(
        self,
        user_id: str,
        session_id: str,
        *,
        artifact_id: str,
        kind: Literal["image", "file"],
        name: str,
        mime: str | None,
        size: int,
    ) -> None:
        payload = ArtifactEvent(
            session_id=session_id,
            artifact_id=artifact_id,
            kind=kind,
            name=name,
            mime=mime,
            size=size,
        ).model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="artifact", data=payload))

    def emit_message(self, user_id: str, session_id: str, message: Message) -> None:
        payload = message.model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="message", data=payload, event_id=message.seq))

    def emit_turn_start(self, user_id: str, session_id: str, source: TurnSource) -> None:
        payload = TurnStartEvent(session_id=session_id, source=source).model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="turn_start", data=payload))

    def emit_turn_end(self, user_id: str, session_id: str, latest_seq: int) -> None:
        payload = TurnEndEvent(session_id=session_id, latest_seq=latest_seq).model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="turn_end", data=payload))

    def emit_session_gone(
        self, user_id: str, session_id: str, reason: Literal["archived", "not_found"] = "archived"
    ) -> None:
        payload = SessionGoneEvent(session_id=session_id, reason=reason).model_dump(mode="json")
        self.broadcast_session(user_id, session_id, HubEvent(event="session_gone", data=payload))

    def reset(self) -> None:
        for subs in list(self._by_user.values()):
            for sub in subs:
                sub.close(evicted=False)
        self._by_user.clear()


_hub = WebHub()


def get_hub() -> WebHub:
    return _hub


def reset_hub() -> None:
    _hub.reset()
