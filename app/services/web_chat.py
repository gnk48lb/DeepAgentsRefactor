"""网页聊天只读业务服务 (所在层: L5)

封装 GET /api/state、/api/sessions、/api/sessions/{sid}/messages、/api/sessions/{sid}/export
的业务逻辑，严格产出 app.services.web_contract 中的冻结模型。
不 import nonebot 或 plugins，不暴露 raw_id / user_id / archived_at / detail / path / started_at。
"""

import asyncio
from dataclasses import dataclass
from typing import Any

from app import config
from app.infra import session_store
from app.infra.session_store import SessionEvent, SessionInfo
from app.services import chat_service, session_log
from app.services.web_contract import (
    DISPLAY_EVENT_TYPES,
    TURN_FAILED_FALLBACK_TEXT,
    TURN_FAILED_REASONS,
    TURN_FAILED_TEXT_MAP,
    FilePart,
    ImagePart,
    Message,
    MessageListResponse,
    MessageOrigin,
    MessagePart,
    RunningTurn,
    SessionListResponse,
    SessionSummary,
    TextPart,
    TurnFailedReason,
    WebStateResponse,
)

DEFAULT_SESSIONS_LIMIT = 50
MAX_SESSIONS_LIMIT = 100
DEFAULT_MESSAGES_LIMIT = 50
MAX_MESSAGES_LIMIT = 200
EXPORT_CONTENT_TYPE = "text/markdown; charset=utf-8"

_VALID_ORIGINS: dict[str, MessageOrigin] = {
    "web": "web",
    "qq": "qq",
    "scheduled": "scheduled",
    "system": "system",
}
_VALID_REASONS: dict[str, TurnFailedReason] = {r: r for r in TURN_FAILED_REASONS}


class WebChatError(Exception):
    """可映射为 HTTP 响应的网页聊天业务错误。"""

    def __init__(self, status_code: int, error: str, message: str | None = None) -> None:
        super().__init__(message or error)
        self.status_code = status_code
        self.error = error
        self.message = message


class SessionNotFoundError(WebChatError):
    """会话不存在、已归档、不属于当前用户或暂无可导出内容（统一 404）。"""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(status_code=404, error="not_found", message=message)


class ExportTooLargeError(WebChatError):
    """导出的 Markdown 字节数超过 config.SESSION_EXPORT_MAX_BYTES。"""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(status_code=413, error="payload_too_large", message=message)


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
    rt = chat_service.running_turn(uid)
    running = (
        RunningTurn(session_id=rt.session_id, elapsed_seconds=rt.elapsed_seconds, source=rt.source)
        if rt is not None
        else None
    )
    return WebStateResponse(active_session_id=active_sid, running=running)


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
