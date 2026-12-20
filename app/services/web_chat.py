"""网页聊天业务服务 (所在层: L5)

封装 GET /api/state、/api/sessions、/api/sessions/{sid}/messages、/api/sessions/{sid}/export
及 POST /api/sessions、/api/sessions/{sid}/activate、/api/stop、/api/messages 的业务逻辑，
严格产出 app.services.web_contract 中的冻结模型。
不 import nonebot 或 plugins，不暴露 raw_id / user_id / archived_at / detail / path / started_at。
"""

import asyncio
import base64
import binascii
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionEvent, SessionInfo
from app.services import chat_commands, chat_service, file_staging, session_log, web_hub
from app.services.chat_types import ChatReply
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
from app.utils.files import sanitize_filename
from app.utils.identity import Identity
from app.utils.images import sniff_safe_image_mime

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
_DATA_URI_RE = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,(.*)$", re.DOTALL | re.IGNORECASE)
_IMAGE_EXT_BY_MIME: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
}
_MAX_OUTBOX_IMAGE_BYTES = 20 * 1024 * 1024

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


class UnsupportedMediaTypeError(WebChatError):
    """媒体类型或文件魔数不符合要求（HTTP 415 unsupported_media_type）。"""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(status_code=415, error="unsupported_media_type", message=message)


class PayloadTooLargeError(WebChatError):
    """上传内容超过大小上限（HTTP 413 payload_too_large）。"""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(status_code=413, error="payload_too_large", message=message)


@dataclass(frozen=True)
class UploadedImage:
    """流式解析后待校验的网页上传图片（字节不进入去重缓存）。"""

    filename: str
    data: bytes


@dataclass(frozen=True)
class UploadedSessionFileInput:
    """流式解析后待暂存的网页上传文件（字节仅在内存中流转，绝不返回 path）。"""

    filename: str
    data: bytes


@dataclass(frozen=True)
class UploadedSessionFile:
    """返回给前端的脱敏文件暂存结果（严禁包含服务器/沙箱路径）。"""

    name: str
    size: int
    seq: int


@dataclass(frozen=True)
class DownloadArtifact:
    """经鉴权与真实魔数校验后的安全下载产物。"""

    filename: str
    data: bytes
    media_type: str
    inline: bool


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


def map_event_to_message(
    ev: SessionEvent,
    *,
    external_artifacts: Sequence[dict[str, Any]] | None = None,
) -> Message:
    """将单条展示白名单内的事件映射为脱敏 Message（供历史分页与后续 SSE 复用）。"""
    payload = ev.payload if isinstance(ev.payload, dict) else {}

    if ev.type == "user_message":
        text = str(payload.get("text") or "")
        parts: list[MessagePart] = []
        if text:
            parts.append(TextPart(text=text, format="plain"))
        art_parts: list[ImagePart] = []
        raw_artifacts = payload.get("artifacts")
        if isinstance(raw_artifacts, (list, tuple)):
            for item in raw_artifacts:
                if not isinstance(item, dict):
                    continue
                aid = item.get("artifact_id")
                kind = item.get("kind")
                if not isinstance(aid, str) or not aid or kind != "image":
                    continue
                art_name = sanitize_filename(item.get("name") or "用户上传图片")
                art_parts.append(ImagePart(artifact_id=aid, count=1, qq_only=False, alt=art_name))
        parts.extend(art_parts)
        has_image = bool(payload.get("has_image"))
        if has_image or art_parts:
            default_count = max(1, len(art_parts)) if has_image else len(art_parts)
            image_count = _safe_int(payload.get("image_count"), default=default_count, minimum=0)
            remaining = image_count - len(art_parts)
            if remaining > 0:
                parts.append(ImagePart(artifact_id=None, count=remaining, qq_only=False, alt="用户上传图片"))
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
        origin = _safe_origin(payload.get("origin"))
        parts = []
        if text:
            parts.append(TextPart(text=text, format="markdown"))
        raw_artifacts = payload.get("artifacts")
        has_inline_artifacts = isinstance(raw_artifacts, (list, tuple)) and len(raw_artifacts) > 0
        source_artifacts = raw_artifacts if has_inline_artifacts else (external_artifacts or ())
        matched_images = 0
        matched_file_names: list[str] = []
        for item in source_artifacts:
            if not isinstance(item, dict):
                continue
            aid = item.get("artifact_id")
            kind = item.get("kind")
            if not isinstance(aid, str) or not aid or kind not in ("image", "file"):
                continue
            art_name = sanitize_filename(item.get("name") or ("image" if kind == "image" else "file"))
            if kind == "image":
                matched_images += 1
                parts.append(ImagePart(artifact_id=aid, count=1, qq_only=False, alt=art_name))
            else:
                matched_file_names.append(art_name)
                art_mime = item.get("mime")
                mime_str = art_mime if isinstance(art_mime, str) and art_mime else None
                art_size = _safe_optional_nonneg_int(item.get("size"))
                parts.append(
                    FilePart(
                        name=art_name,
                        size=art_size,
                        mime=mime_str,
                        artifact_id=aid,
                        qq_only=False,
                        direction="download",
                    )
                )
        if not has_inline_artifacts and origin != "web":
            # QQ 发起回合：无产物或仅部分未过期/存在时，剩余部分继续回退「仅 QQ 可见」占位
            image_count = _safe_int(payload.get("image_count"), default=0, minimum=0)
            remaining_images = image_count - matched_images
            if remaining_images > 0:
                parts.append(ImagePart(artifact_id=None, count=remaining_images, qq_only=True, alt="仅 QQ 可见"))
            raw_files = payload.get("file_names")
            if isinstance(raw_files, (list, tuple)):
                remaining_names = [sanitize_filename(n) for n in matched_file_names]
                for raw_name in raw_files:
                    name = str(raw_name or "").strip()
                    if not name:
                        continue
                    clean_raw = sanitize_filename(name)
                    if clean_raw in remaining_names:
                        remaining_names.remove(clean_raw)
                        continue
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
            origin=origin,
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


def _load_external_artifacts(session_id: str, events: Sequence[SessionEvent]) -> dict[int, list[dict[str, Any]]]:
    """为无内联 artifacts 且带图/文件的 QQ assistant_message 批量加载 web_artifacts 描述符。"""
    target_seqs: list[int] = []
    for ev in events:
        if ev.type != "assistant_message":
            continue
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        if payload.get("origin") == "web" or payload.get("artifacts"):
            continue
        if _safe_int(payload.get("image_count"), default=0, minimum=0) > 0 or bool(payload.get("file_names")):
            target_seqs.append(ev.seq)
    if not target_seqs:
        return {}
    try:
        grouped = web_store.get_web_store().get_artifacts_for_events(session_id, target_seqs)
    except Exception as exc:
        logger.warning(f"⚠️ [web_artifacts] 批量查询 QQ 产物失败（降级为占位）: {type(exc).__name__}")
        return {}
    return {seq: [_artifact_descriptor(art) for art in arts] for seq, arts in grouped.items()}


async def get_messages(
    uid: str,
    session_id: str,
    before_seq: int | None = None,
    limit: int = DEFAULT_MESSAGES_LIMIT,
) -> MessageListResponse:
    """按 before_seq 向前分页读取展示白名单事件（limit 夹紧至 [1, 200]）。"""
    safe_limit = _clamp_limit(limit, maximum=MAX_MESSAGES_LIMIT)

    def _query() -> tuple[session_store.EventPage, dict[int, list[dict[str, Any]]]] | None:
        store = session_store.get_store()
        if store.get_session(session_id, user_id=uid) is None:
            return None
        page = store.get_events_before(session_id, before_seq=before_seq, limit=safe_limit, types=DISPLAY_EVENT_TYPES)
        return page, _load_external_artifacts(session_id, page.events)

    result = await asyncio.to_thread(_query)
    if result is None:
        raise SessionNotFoundError()
    page, ext_map = result
    messages = [map_event_to_message(ev, external_artifacts=ext_map.get(ev.seq)) for ev in page.events]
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


def _decode_image_data_uri(url: str) -> tuple[bytes, str] | None:
    m = _DATA_URI_RE.match(url.strip())
    if m is None:
        return None
    payload = m.group(1)
    if len(payload) > _MAX_OUTBOX_IMAGE_BYTES // 3 * 4 + 8:
        return None
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not data or len(data) > _MAX_OUTBOX_IMAGE_BYTES:
        return None
    sniffed = sniff_safe_image_mime(data)
    return data, (sniffed if sniffed is not None else "application/octet-stream")


def _decode_outbox_image(item: Any) -> tuple[bytes, str] | None:
    if not isinstance(item, dict):
        return None
    image_obj = item.get("image_url")
    url = image_obj.get("url") if isinstance(image_obj, dict) else None
    if not isinstance(url, str):
        return None
    return _decode_image_data_uri(url)


def _cleanup_artifacts_if_needed(wstore: web_store.WebStore) -> None:
    try:
        expired_cnt, total_bytes = wstore.artifact_quota_state()
        if expired_cnt > 0 or total_bytes > web_store.ARTIFACT_MAX_TOTAL_BYTES:
            wstore.cleanup_artifacts()
    except Exception as exc:
        logger.warning(f"⚠️ [web_artifacts] 清理过期/超配额产物失败（非致命）: {type(exc).__name__}")


def _artifact_descriptor(art: web_store.WebArtifact) -> dict[str, Any]:
    return {
        "artifact_id": art.artifact_id,
        "kind": art.kind,
        "name": art.name,
        "mime": art.mime,
        "size": art.size,
    }


def _persist_output_items(
    session_id: str,
    user_id: str,
    round_images: Sequence[Any],
    round_files: Sequence[dict[str, Any]],
    *,
    event_seq: int | None = None,
) -> list[web_store.WebArtifact]:
    wstore = web_store.get_web_store()
    saved: list[web_store.WebArtifact] = []
    for idx, item in enumerate(round_images, start=1):
        decoded = _decode_outbox_image(item)
        if decoded is None:
            continue
        raw, mime = decoded
        ext = _IMAGE_EXT_BY_MIME.get(mime)
        kind: Literal["image", "file"] = "image" if ext is not None else "file"
        name = f"image_{idx}{ext}" if ext is not None else f"image_{idx}.bin"
        try:
            saved.append(
                wstore.save_artifact(
                    user_id=user_id,
                    session_id=session_id,
                    event_seq=event_seq,
                    kind=kind,
                    name=name,
                    mime=mime,
                    data=raw,
                )
            )
        except Exception as exc:
            logger.warning(f"⚠️ [web_artifacts] 保存助手图片失败（非致命）: {type(exc).__name__}")
    for file_item in round_files:
        if not isinstance(file_item, dict):
            continue
        raw_data = file_item.get("data")
        if not isinstance(raw_data, (bytes, bytearray)) or not raw_data:
            continue
        data = bytes(raw_data)
        clean_name = sanitize_filename(file_item.get("name"))
        sniffed = sniff_safe_image_mime(data)
        stored_mime = sniffed if sniffed is not None else "application/octet-stream"
        try:
            saved.append(
                wstore.save_artifact(
                    user_id=user_id,
                    session_id=session_id,
                    event_seq=event_seq,
                    kind="file",
                    name=clean_name,
                    mime=stored_mime,
                    data=data,
                )
            )
        except Exception as exc:
            logger.warning(f"⚠️ [web_artifacts] 保存助手文件失败（非致命）: {type(exc).__name__}")
    if saved:
        _cleanup_artifacts_if_needed(wstore)
    return saved


def _emit_and_describe_artifacts(
    user_id: str,
    session_id: str,
    saved_items: Sequence[web_store.WebArtifact],
) -> list[dict[str, Any]]:
    hub = web_hub.get_hub()
    descriptors: list[dict[str, Any]] = []
    for art in saved_items:
        hub.emit_artifact(
            user_id,
            session_id,
            artifact_id=art.artifact_id,
            kind=art.kind,
            name=art.name,
            mime=art.mime,
            size=art.size,
        )
        descriptors.append(_artifact_descriptor(art))
    return descriptors


async def persist_qq_reply_artifacts(user_id: str, reply: ChatReply) -> list[dict[str, Any]]:
    """QQ 回合结束后把已落盘 assistant_message 对应的助手图片/文件写入 web_artifacts 并广播 artifact 事件。

    不改动 assistant_message.payload 键集，仅通过 (session_id, event_seq) 关联；
    网页未开启、非 cloud、未落盘（如 /export）、等待审批或任何异常均安全跳过，绝不影响 QQ 回复。
    """
    if (
        not (config.WEB_ENABLED and config.is_cloud_mode())
        or not getattr(reply, "persisted", False)
        or getattr(reply, "awaiting_approval", False)
    ):
        return []
    images = list(getattr(reply, "images", None) or ())
    raw_files = list(getattr(reply, "files", None) or ())
    round_files = [
        {"name": str(f.filename), "data": f.data, "mime": str(getattr(f, "mime", "") or "")}
        for f in raw_files
        if getattr(f, "filename", None) and isinstance(getattr(f, "data", None), (bytes, bytearray))
    ]
    if not images and not round_files:
        return []

    def _save() -> tuple[str | None, list[web_store.WebArtifact]]:
        sstore = session_store.get_store()
        sid = sstore.peek_active_session_id(user_id=user_id)
        if not sid:
            return None, []
        events = sstore.get_last_events(sid, limit=1, types=("assistant_message",))
        if not events:
            return None, []
        ev = events[-1]
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        if payload.get("origin") == "web" or payload.get("artifacts"):
            return None, []
        if _safe_int(payload.get("image_count"), default=0, minimum=0) != len(images):
            return None, []
        if _safe_int(payload.get("file_count"), default=0, minimum=0) != len(round_files):
            return None, []
        raw_names = payload.get("file_names")
        ev_names = [str(n) for n in raw_names] if isinstance(raw_names, (list, tuple)) else []
        if ev_names != [item["name"] for item in round_files]:
            return None, []
        if web_store.get_web_store().get_artifacts_for_events(sid, [ev.seq]):
            return None, []
        return sid, _persist_output_items(sid, user_id, images, round_files, event_seq=ev.seq)

    try:
        sid, saved_items = await asyncio.to_thread(_save)
    except Exception as exc:
        logger.warning(f"⚠️ [web_artifacts] 持久化 QQ 回合助手产物失败（非致命）: {type(exc).__name__}")
        return []
    if not sid or not saved_items:
        return []
    return _emit_and_describe_artifacts(user_id, sid, saved_items)


class _WebArtifactSink:
    """绑定在网页回合上下文里的产物落盘钩子（QQ/定时回合不绑定）。"""

    def save_user_images(self, session_id: str, user_id: str, data_uris: Sequence[str]) -> list[dict[str, Any]]:
        """同步落盘经 image_intake 规范化（去 EXIF/GPS、重编码 JPEG）的用户上传图片，无需回填 event_seq。"""
        wstore = web_store.get_web_store()
        saved: list[web_store.WebArtifact] = []
        for idx, data_uri in enumerate(data_uris, start=1):
            if not isinstance(data_uri, str):
                continue
            decoded = _decode_image_data_uri(data_uri)
            if decoded is None:
                continue
            raw, mime = decoded
            ext = _IMAGE_EXT_BY_MIME.get(mime)
            if ext is None:
                continue
            try:
                saved.append(
                    wstore.save_artifact(
                        user_id=user_id,
                        session_id=session_id,
                        event_seq=None,
                        kind="image",
                        name=f"image_{idx}{ext}",
                        mime=mime,
                        data=raw,
                    )
                )
            except Exception as exc:
                logger.warning(f"⚠️ [web_artifacts] 保存用户上传图片失败（非致命）: {type(exc).__name__}")
        if saved:
            _cleanup_artifacts_if_needed(wstore)
        return [_artifact_descriptor(art) for art in saved]

    async def save_outputs(
        self,
        session_id: str,
        user_id: str,
        round_images: Sequence[Any],
        round_files: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        saved_items = await asyncio.to_thread(_persist_output_items, session_id, user_id, round_images, round_files)
        return _emit_and_describe_artifacts(user_id, session_id, saved_items)

    async def bind_seq(self, artifact_ids: Sequence[str], event_seq: int) -> None:
        await asyncio.to_thread(web_store.get_web_store().bind_artifact_event_seq, artifact_ids, event_seq)


async def get_download_artifact(uid: str, artifact_id: str) -> DownloadArtifact:
    """鉴权与魔数复检后返回安全下载载荷（非法 ID、跨用户、归档、过期、缺失统一 404）。"""
    if not web_store.is_valid_artifact_id(artifact_id):
        raise SessionNotFoundError()

    def _load() -> DownloadArtifact:
        now = time.time()
        wstore = web_store.get_web_store()
        art = wstore.get_artifact(artifact_id)
        if art is None or art.user_id != uid or art.expires_at <= now:
            raise SessionNotFoundError()
        if session_store.get_store().get_session(art.session_id, user_id=uid) is None:
            raise SessionNotFoundError()
        data = wstore.read_artifact_bytes(artifact_id)
        if data is None:
            raise SessionNotFoundError()
        try:
            wstore.touch_artifact_access(artifact_id, now=now)
        except Exception as exc:
            logger.warning(f"⚠️ [web_artifacts] 更新产物访问时间失败（非致命）: {type(exc).__name__}")
        # 下载时一律重新按真实魔数嗅探，不轻信数据库 MIME 或扩展名
        sniffed = sniff_safe_image_mime(data)
        if sniffed is not None:
            media_type = sniffed
            inline = True
        else:
            media_type = "application/octet-stream"
            inline = False
        return DownloadArtifact(
            filename=sanitize_filename(art.name),
            data=data,
            media_type=media_type,
            inline=inline,
        )

    return await asyncio.to_thread(_load)


async def _run_web_message(
    identity: Identity,
    req: SendMessageRequest,
    dedup_key: tuple[str, str],
    *,
    image_data_uris: tuple[str, ...] = (),
) -> None:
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
    artifact_token = chat_service.bind_artifact_sink(_WebArtifactSink())
    try:
        images_arg = list(image_data_uris) if image_data_uris else None
        reply = await chat_service.process_message(req.text, images_arg, identity=identity)
        if reply is not None and not reply.persisted:
            hub.emit_notice(uid, req.session_id, reply.text, client_msg_id=req.client_msg_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(f"⚠️ [web_chat] 后台处理消息失败: {type(exc).__name__}", exc_info=True)
        hub.emit_notice(uid, req.session_id, _INTERNAL_ERROR_NOTICE_TEXT, client_msg_id=req.client_msg_id)
    finally:
        chat_service.reset_artifact_sink(artifact_token)
        chat_service.reset_turn_source(source_token)
        chat_service.reset_progress_sink(progress_token)


def _validate_uploaded_images(
    images: Sequence[UploadedImage], *, max_image_bytes: int | None = None
) -> tuple[str, ...]:
    if not images:
        return ()
    max_count = config.QQ_IMAGE_MAX_PER_MESSAGE
    if len(images) > max_count:
        raise ValidationChatError(f"一次最多发送 {max_count} 张图片，请分开发送。")
    per_limit = (config.QQ_IMAGE_MAX_MB * 1024 * 1024) if max_image_bytes is None else max(1, int(max_image_bytes))
    data_uris: list[str] = []
    for img in images:
        if not img.data:
            raise UnsupportedMediaTypeError("图片内容为空或格式不支持")
        if len(img.data) > per_limit:
            raise PayloadTooLargeError("单张图片超过大小上限")
        mime = sniff_safe_image_mime(img.data)
        if mime is None:
            raise UnsupportedMediaTypeError("仅支持 PNG、JPEG、GIF、WEBP 图片")
        encoded = base64.b64encode(img.data).decode("ascii")
        data_uris.append(f"data:{mime};base64,{encoded}")
    return tuple(data_uris)


async def submit_message(
    identity: Identity,
    req: SendMessageRequest,
    *,
    images: Sequence[UploadedImage] = (),
    max_image_bytes: int | None = None,
) -> SendMessageResponse:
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
    if not req.text.strip() and not images:
        raise ValidationChatError("消息内容不能为空")
    image_data_uris = _validate_uploaded_images(images, max_image_bytes=max_image_bytes)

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
    task = asyncio.create_task(
        _run_web_message(identity, req, dedup_key, image_data_uris=image_data_uris),
        name="web-chat-turn",
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return SendMessageResponse(
        session_id=req.session_id,
        client_msg_id=req.client_msg_id,
        base_seq=base_seq,
        duplicate=False,
    )


async def upload_session_files(
    identity: Identity,
    session_id: str,
    files: Sequence[UploadedSessionFileInput],
    *,
    max_file_bytes: int | None = None,
) -> list[UploadedSessionFile]:
    """把网页上传的非图片文件经 file_staging 字节入口暂存到当前会话（返回脱敏清单，严禁含 path）。"""
    uid = identity.user_id
    if not await check_session_exists(uid, session_id):
        raise SessionNotFoundError()
    ok, why = file_staging.gate(identity, member_code_enabled=chat_service.is_member_code_enabled())
    if not ok:
        raise ValidationChatError(why)
    if not files:
        raise ValidationChatError("请选择要上传的文件")
    max_count = config.QQ_FILE_MAX_PER_MESSAGE
    if len(files) > max_count:
        raise ValidationChatError(f"一次最多上传 {max_count} 个文件，请分批上传。")
    limit_mb = config.QQ_FILE_MAX_MB_OWNER if identity.is_owner else config.QQ_FILE_MAX_MB_MEMBER
    limit = (limit_mb * 1024 * 1024) if max_file_bytes is None else max(1, int(max_file_bytes))
    for item in files:
        if not item.data:
            raise ValidationChatError(f"文件「{sanitize_filename(item.filename)}」是空的，请重新选择。")
        if len(item.data) > limit:
            raise PayloadTooLargeError("文件超过单文件大小上限")

    outcome = await file_staging.stage_uploaded_bytes(
        [(item.filename, item.data) for item in files],
        identity=identity,
        session_id=session_id,
        max_file_bytes=max_file_bytes,
    )
    results: list[UploadedSessionFile] = []
    for staged_item, seq in zip(outcome.staged, outcome.seqs, strict=False):
        if seq is not None:
            results.append(UploadedSessionFile(name=staged_item.display_name, size=staged_item.size, seq=seq))
    if not results:
        raise ValidationChatError(outcome.errors[0] if outcome.errors else "文件上传失败，请稍后重试。")
    return results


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

    def _query() -> tuple[list[SessionEvent], dict[int, list[dict[str, Any]]]]:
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
                break
            start_seq = page[-1].seq + 1
        return collected, _load_external_artifacts(session_id, collected)

    events, ext_map = await asyncio.to_thread(_query)
    return [map_event_to_message(ev, external_artifacts=ext_map.get(ev.seq)) for ev in events]
