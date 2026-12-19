"""网页聊天业务服务 (所在层: L5)

封装 GET /api/state、/api/sessions、/api/sessions/{sid}/messages、/api/sessions/{sid}/export
及 POST /api/sessions、/api/sessions/{sid}/activate、/api/stop、/api/messages 的业务逻辑，
严格产出 app.services.web_contract 中的冻结模型。
不 import nonebot 或 plugins，不暴露 raw_id / user_id / archived_at / detail / path / started_at。
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from app import config
from app.infra import session_store
from app.infra.session_store import SessionEvent, SessionInfo
from app.services import chat_commands, chat_service, session_log, web_hub
from app.services.web_contract import (
    DISPLAY_EVENT_TYPES,
    TURN_FAILED_FALLBACK_TEXT,
    TURN_FAILED_REASONS,
    TURN_FAILED_TEXT_MAP,
    ActivateSessionResponse,
    CreateSessionResponse,
    FilePart,
    HelloEvent,
    ImagePart,
    Message,
    MessageListResponse,
    MessageOrigin,
    MessagePart,
    RunningTurn,
    SendMessageRequest,
    SendMessageResponse,
    SessionListResponse,
    SessionSummary,
    StopResponse,
    TextPart,
    TurnFailedReason,
    WebStateResponse,
)
from app.utils.identity import Identity

logger = logging.getLogger(__name__)

DEFAULT_SESSIONS_LIMIT = 50
MAX_SESSIONS_LIMIT = 100
DEFAULT_MESSAGES_LIMIT = 50
MAX_MESSAGES_LIMIT = 200
EXPORT_CONTENT_TYPE = "text/markdown; charset=utf-8"
DEFAULT_SSE_POLL_INTERVAL = 0.5
DEFAULT_SSE_PING_INTERVAL = 15.0
_SSE_EVENT_PAGE_SIZE = 100
DEDUP_TTL_SECONDS = 10 * 60.0
_DEDUP_MAX_ENTRIES = 10_000
_COMMAND_NOT_ALLOWED_TEXT = "该命令请在 QQ 使用"
_SESSION_CHANGED_NOTICE_TEXT = "当前活动会话已切换，消息未发送。"
_INTERNAL_ERROR_NOTICE_TEXT = "处理时出了点问题，请稍后再试"

_VALID_ORIGINS: dict[str, MessageOrigin] = {
    "web": "web",
    "qq": "qq",
    "scheduled": "scheduled",
    "system": "system",
}
_VALID_REASONS: dict[str, TurnFailedReason] = {r: r for r in TURN_FAILED_REASONS}


class WebChatError(Exception):
    """可映射为 HTTP 响应的网页聊天业务错误。"""

    def __init__(
        self,
        status_code: int,
        error: str,
        message: str | None = None,
        extra: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message or error)
        self.status_code = status_code
        self.error = error
        self.message = message
        self.extra = extra


class SessionNotFoundError(WebChatError):
    """会话不存在、已归档、不属于当前用户或暂无可导出内容（统一 404）。"""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(status_code=404, error="not_found", message=message)


class ExportTooLargeError(WebChatError):
    """导出的 Markdown 字节数超过 config.SESSION_EXPORT_MAX_BYTES。"""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(status_code=413, error="payload_too_large", message=message)


class BusyError(WebChatError):
    """用户锁已被占用（HTTP 409 busy）。"""

    def __init__(self, running: RunningTurn | None = None, message: str | None = None) -> None:
        super().__init__(
            status_code=409,
            error="busy",
            message=message,
            extra={"running": running.model_dump(mode="json") if running is not None else None},
        )


class SessionChangedError(WebChatError):
    """请求的目标会话已不再是当前活动会话（HTTP 409 session_changed）。"""

    def __init__(self, active_session_id: str | None, message: str | None = None) -> None:
        super().__init__(
            status_code=409,
            error="session_changed",
            message=message,
            extra={"active_session_id": active_session_id},
        )


class CommandNotAllowedError(WebChatError):
    """网页端拦截已注册的斜杠命令（HTTP 422 command_not_allowed）。"""

    def __init__(self) -> None:
        super().__init__(status_code=422, error="command_not_allowed", message=_COMMAND_NOT_ALLOWED_TEXT)


class ValidationChatError(WebChatError):
    """业务参数校验失败（HTTP 422 validation_error）。"""

    def __init__(self, message: str) -> None:
        super().__init__(status_code=422, error="validation_error", message=message)


@dataclass(frozen=True)
class _DedupEntry:
    session_id: str
    client_msg_id: str
    base_seq: int
    expires_at: float


_dedup_entries: dict[tuple[str, str], _DedupEntry] = {}
_background_tasks: set[asyncio.Task[None]] = set()


def _prune_dedup(now: float) -> None:
    expired = [key for key, entry in _dedup_entries.items() if entry.expires_at <= now]
    for key in expired:
        _dedup_entries.pop(key, None)


def _dedup_get(key: tuple[str, str], now: float) -> _DedupEntry | None:
    _prune_dedup(now)
    return _dedup_entries.get(key)


def _dedup_put(key: tuple[str, str], entry: _DedupEntry, now: float) -> None:
    _prune_dedup(now)
    if key not in _dedup_entries and len(_dedup_entries) >= _DEDUP_MAX_ENTRIES:
        oldest_key = next(iter(_dedup_entries))
        _dedup_entries.pop(oldest_key, None)
    _dedup_entries[key] = entry


def _dedup_remove(key: tuple[str, str]) -> None:
    _dedup_entries.pop(key, None)


def reset_runtime_state() -> None:
    """清理进程内去重缓存、后台任务引用与 Hub 状态（供单元测试隔离使用）。"""
    _dedup_entries.clear()
    _background_tasks.clear()
    web_hub.reset_hub()


def current_running_turn(uid: str) -> RunningTurn | None:
    """将 chat_service.running_turn(uid) 转换为冻结契约模型（不含 started_at）。"""
    rt = chat_service.running_turn(uid)
    if rt is None:
        return None
    return RunningTurn(session_id=rt.session_id, elapsed_seconds=rt.elapsed_seconds, source=rt.source)


@dataclass(frozen=True)
class ExportedSession:
    filename: str
    data: bytes
    content_type: str = EXPORT_CONTENT_TYPE


def _clamp_limit(limit: int, *, maximum: int) -> int:
    return min(max(1, int(limit)), maximum)


def _safe_origin(value: Any) -> MessageOrigin | None:
    if isinstance(value, str):
        return _VALID_ORIGINS.get(value)
    return None


def _safe_int(value: Any, *, default: int, minimum: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, parsed)


def _safe_optional_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _turn_failed_display(raw_reason: Any) -> tuple[str, TurnFailedReason | None]:
    if raw_reason == "timeout":
        minutes = max(1, config.AGENT_TURN_TIMEOUT_SECONDS // 60)
        return (
            f"这次处理超过 {minutes} 分钟还没完成，我先停下了，可以换个说法或拆成几步再试。",
            "timeout",
        )
    if isinstance(raw_reason, str):
        typed_reason = _VALID_REASONS.get(raw_reason)
        if typed_reason is not None:
            return TURN_FAILED_TEXT_MAP[typed_reason], typed_reason
    return TURN_FAILED_FALLBACK_TEXT, None


def _to_session_summary(info: SessionInfo, *, active_session_id: str | None) -> SessionSummary:
    return SessionSummary(
        id=info.id,
        short_id=info.short_id,
        title=info.title,
        created_at=info.created_at,
        updated_at=info.updated_at,
        turns=info.turns,
        events=info.events,
        is_active=(info.id == active_session_id),
    )


def map_event_to_message(ev: SessionEvent) -> Message:
    """将单条展示白名单内的事件映射为脱敏 Message（供历史分页与后续 SSE 复用）。"""
    payload = ev.payload if isinstance(ev.payload, dict) else {}

    if ev.type == "user_message":
        text = str(payload.get("text") or "")
        parts: list[MessagePart] = []
        if text:
            parts.append(TextPart(text=text, format="plain"))
        if payload.get("has_image"):
            count = _safe_int(payload.get("image_count"), default=1, minimum=1)
            parts.append(ImagePart(artifact_id=None, count=count, qq_only=False, alt="用户上传图片"))
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="user_message",
            role="user",
            parts=parts,
            origin=_safe_origin(payload.get("origin")),
        )

    if ev.type == "assistant_message":
        text = str(payload.get("text") or "")
        parts = []
        if text:
            parts.append(TextPart(text=text, format="markdown"))
        image_count = _safe_int(payload.get("image_count"), default=0, minimum=0)
        if image_count > 0:
            # v1 只读历史步尚未落盘网页助手产物，按契约用 qq_only 占位
            parts.append(ImagePart(artifact_id=None, count=image_count, qq_only=True, alt="仅 QQ 可见"))
        raw_files = payload.get("file_names")
        if isinstance(raw_files, (list, tuple)):
            for raw_name in raw_files:
                name = str(raw_name or "").strip()
                if name:
                    parts.append(
                        FilePart(
                            name=name,
                            size=None,
                            mime=None,
                            artifact_id=None,
                            qq_only=True,
                            direction="download",
                        )
                    )
        if not parts:
            parts.append(TextPart(text="", format="markdown"))
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="assistant_message",
            role="assistant",
            parts=parts,
            origin=_safe_origin(payload.get("origin")),
        )

    if ev.type == "scheduled_push":
        title = str(payload.get("title") or "").strip() or None
        text = str(payload.get("text") or "")
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="scheduled_push",
            role="assistant",
            parts=[TextPart(text=text, format="markdown")],
            origin="scheduled",
            title=title,
        )

    if ev.type == "turn_failed":
        text, reason = _turn_failed_display(payload.get("reason"))
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="turn_failed",
            role="system",
            parts=[TextPart(text=text, format="plain")],
            origin="system",
            reason=reason,
        )

    if ev.type == "session_reset":
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="session_reset",
            role="system",
            parts=[TextPart(text="上下文已重置", format="plain")],
            origin="system",
        )

    if ev.type == "file_uploaded":
        # 绝不输出 payload.path（宿主机或沙箱路径）
        name = str(payload.get("name") or "").strip() or "未命名文件"
        size = _safe_optional_nonneg_int(payload.get("size"))
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="file_uploaded",
            role="user",
            parts=[FilePart(name=name, size=size, mime=None, artifact_id=None, qq_only=False, direction="upload")],
            origin=_safe_origin(payload.get("origin")),
        )

    if ev.type == "approval_request":
        text = str(payload.get("text") or "")
        return Message(
            seq=ev.seq,
            ts=ev.ts,
            type="approval_request",
            role="system",
            parts=[TextPart(text=text, format="markdown")],
            origin="system",
        )

    raise ValueError(f"不支持的展示事件类型: {ev.type}")


async def get_state(uid: str) -> WebStateResponse:
    """只读查询活动会话指针与运行中回合（cloud 无 HITL，不含 awaiting_approval）。"""
    store = session_store.get_store()
    active_sid = await asyncio.to_thread(store.peek_active_session_id, user_id=uid)
    return WebStateResponse(active_session_id=active_sid, running=current_running_turn(uid))


async def list_sessions(uid: str, limit: int = DEFAULT_SESSIONS_LIMIT) -> SessionListResponse:
    """只读列出当前用户的未归档会话（limit 夹紧至 [1, 100]）。"""
    safe_limit = _clamp_limit(limit, maximum=MAX_SESSIONS_LIMIT)

    def _query() -> tuple[list[SessionInfo], str | None]:
        store = session_store.get_store()
        rows = store.list_sessions(limit=safe_limit, user_id=uid)
        active = store.peek_active_session_id(user_id=uid)
        return rows, active

    rows, active_sid = await asyncio.to_thread(_query)
    summaries = [_to_session_summary(info, active_session_id=active_sid) for info in rows]
    return SessionListResponse(sessions=summaries, active_session_id=active_sid)


async def get_messages(
    uid: str,
    session_id: str,
    before_seq: int | None = None,
    limit: int = DEFAULT_MESSAGES_LIMIT,
) -> MessageListResponse:
    """按 before_seq 向前分页读取展示白名单事件（limit 夹紧至 [1, 200]）。"""
    safe_limit = _clamp_limit(limit, maximum=MAX_MESSAGES_LIMIT)

    def _query() -> session_store.EventPage | None:
        store = session_store.get_store()
        if store.get_session(session_id, user_id=uid) is None:
            return None
        return store.get_events_before(session_id, before_seq=before_seq, limit=safe_limit, types=DISPLAY_EVENT_TYPES)

    page = await asyncio.to_thread(_query)
    if page is None:
        raise SessionNotFoundError()
    messages = [map_event_to_message(ev) for ev in page.events]
    next_before_seq = page.events[0].seq if page.has_more and page.events else None
    return MessageListResponse(
        session_id=session_id,
        messages=messages,
        has_more=page.has_more,
        next_before_seq=next_before_seq,
    )


async def export_session(uid: str, session_id: str) -> ExportedSession:
    """只读导出会话 Markdown（无权限/不存在/已归档/无内容返回 404，超限返回 413）。"""

    def _build() -> ExportedSession:
        store = session_store.get_store()
        info = store.get_session(session_id, user_id=uid)
        if info is None:
            raise SessionNotFoundError()
        events = session_log.collect_export_events(store, info.id)
        if not session_log.has_exportable_content(events):
            raise SessionNotFoundError("暂无可导出的对话记录")
        data = session_log.render_session_markdown(info, events).encode("utf-8")
        if len(data) > config.SESSION_EXPORT_MAX_BYTES:
            raise ExportTooLargeError("导出内容超过大小上限")
        filename = session_log.make_export_filename(info)
        return ExportedSession(filename=filename, data=data)

    return await asyncio.to_thread(_build)


async def create_session(uid: str, title: str = "") -> CreateSessionResponse:
    """在用户锁内创建并激活新会话（锁忙抛 409 busy），成功后向该用户全部 SSE 连接广播 active_session。"""
    try:
        info = await chat_service.new_session(uid, title)
    except chat_service.UserBusyError as exc:
        raise BusyError(current_running_turn(uid)) from exc
    web_hub.get_hub().emit_active_session(uid, info.id)
    summary = _to_session_summary(info, active_session_id=info.id)
    return CreateSessionResponse(session=summary, active_session_id=info.id)


async def activate_session(uid: str, session_id: str) -> ActivateSessionResponse:
    """在用户锁内切换活动会话（锁忙抛 409 busy，不存在/归档/越权抛 404），成功后广播 active_session。"""
    try:
        info = await chat_service.switch_session(uid, session_id)
    except chat_service.UserBusyError as exc:
        raise BusyError(current_running_turn(uid)) from exc
    if info is None:
        raise SessionNotFoundError()
    web_hub.get_hub().emit_active_session(uid, info.id)
    return ActivateSessionResponse(active_session_id=info.id)


async def stop_session_turn(uid: str, session_id: str) -> StopResponse:
    """仅当 running.session_id == session_id 时才中止回合，否则返回 idle。"""
    status = await chat_service.stop_turn(uid, session_id=session_id)
    return StopResponse(status=status)


async def _run_web_message(identity: Identity, req: SendMessageRequest, dedup_key: tuple[str, str]) -> None:
    """后台执行网页消息：调用 process_message 紧邻前同步二次 peek，finally 必重置 sink 与 source。"""
    uid = identity.user_id
    hub = web_hub.get_hub()
    # 同步二次 peek 与 bind / 进入 process_message 之间不得有 await
    active_sid = session_store.get_store().peek_active_session_id(user_id=uid)
    if active_sid != req.session_id:
        _dedup_remove(dedup_key)
        hub.emit_notice(uid, req.session_id, _SESSION_CHANGED_NOTICE_TEXT, client_msg_id=req.client_msg_id)
        return

    async def _progress_sink(text: str) -> None:
        hub.emit_progress(uid, req.session_id, text)

    progress_token = chat_service.bind_progress_sink(_progress_sink)
    source_token = chat_service.bind_turn_source("web")
    try:
        reply = await chat_service.process_message(req.text, None, identity=identity)
        if reply is not None and not reply.persisted:
            hub.emit_notice(uid, req.session_id, reply.text, client_msg_id=req.client_msg_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"⚠️ [web_chat] 后台处理消息失败: {type(exc).__name__}", exc_info=True)
        hub.emit_notice(uid, req.session_id, _INTERNAL_ERROR_NOTICE_TEXT, client_msg_id=req.client_msg_id)
    finally:
        chat_service.reset_turn_source(source_token)
        chat_service.reset_progress_sink(progress_token)


async def submit_message(identity: Identity, req: SendMessageRequest) -> SendMessageResponse:
    """受理网页消息（去重查表位于鉴权+CSRF 之后、404/409 之前），并返回 202。"""
    uid = identity.user_id
    dedup_key = (uid, req.client_msg_id)
    existing = _dedup_get(dedup_key, time.monotonic())
    if existing is not None:
        return SendMessageResponse(
            session_id=existing.session_id,
            client_msg_id=existing.client_msg_id,
            base_seq=existing.base_seq,
            duplicate=True,
        )

    if chat_commands.is_slash_command(req.text):
        raise CommandNotAllowedError()
    if not req.text.strip():
        raise ValidationChatError("消息内容不能为空")

    def _check_session() -> tuple[str, str | None, int]:
        store = session_store.get_store()
        if store.get_session(req.session_id, user_id=uid) is None:
            return "not_found", None, 0
        active_sid = store.peek_active_session_id(user_id=uid)
        if active_sid != req.session_id:
            return "session_changed", active_sid, 0
        return "ok", active_sid, store.last_seq(req.session_id)

    status, active_sid, base_seq = await asyncio.to_thread(_check_session)

    # to_thread 让出事件循环后复查一次去重表，确保并发同 client_msg_id 只派发一次
    existing = _dedup_get(dedup_key, time.monotonic())
    if existing is not None:
        return SendMessageResponse(
            session_id=existing.session_id,
            client_msg_id=existing.client_msg_id,
            base_seq=existing.base_seq,
            duplicate=True,
        )

    if status == "not_found":
        raise SessionNotFoundError()
    if status == "session_changed":
        raise SessionChangedError(active_sid)
    if chat_service.is_user_busy(uid):
        raise BusyError(current_running_turn(uid))

    now = time.monotonic()
    _dedup_put(
        dedup_key,
        _DedupEntry(
            session_id=req.session_id,
            client_msg_id=req.client_msg_id,
            base_seq=base_seq,
            expires_at=now + DEDUP_TTL_SECONDS,
        ),
        now,
    )
    task = asyncio.create_task(_run_web_message(identity, req, dedup_key), name="web-chat-turn")
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return SendMessageResponse(
        session_id=req.session_id,
        client_msg_id=req.client_msg_id,
        base_seq=base_seq,
        duplicate=False,
    )


async def check_session_exists(uid: str, session_id: str) -> bool:
    """只读检查会话是否存在、未归档且归属当前用户。"""
    return await asyncio.to_thread(lambda: session_store.get_store().get_session(session_id, user_id=uid) is not None)


async def get_last_seq(session_id: str) -> int:
    """只读获取会话当前最大原始事件 seq。"""
    return await asyncio.to_thread(session_store.get_store().last_seq, session_id)


async def build_hello_event(uid: str, session_id: str) -> HelloEvent:
    """构造 SSE 首帧 hello（running 与 GET /api/state.running 共用 current_running_turn）。"""

    def _query() -> tuple[int, str | None]:
        store = session_store.get_store()
        return store.last_seq(session_id), store.peek_active_session_id(user_id=uid)

    latest_seq, active_sid = await asyncio.to_thread(_query)
    return HelloEvent(
        session_id=session_id,
        latest_seq=latest_seq,
        active_session_id=active_sid,
        running=current_running_turn(uid),
    )


async def read_new_display_events(session_id: str, after_seq: int) -> list[Message]:
    """按 DISPLAY_EVENT_TYPES 白名单分页拉取 seq > after_seq 的全部新展示事件（升序）。"""

    def _query() -> list[SessionEvent]:
        store = session_store.get_store()
        collected: list[SessionEvent] = []
        start_seq = max(1, int(after_seq) + 1)
        while True:
            page = store.get_events(
                session_id,
                start_seq=start_seq,
                limit=_SSE_EVENT_PAGE_SIZE,
                types=DISPLAY_EVENT_TYPES,
            )
            collected.extend(page)
            if len(page) < _SSE_EVENT_PAGE_SIZE:
                return collected
            start_seq = page[-1].seq + 1

    events = await asyncio.to_thread(_query)
    return [map_event_to_message(ev) for ev in events]
