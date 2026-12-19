"""网页聊天 API v1 冻结契约模型（纯 Pydantic v2 数据模块，所在层: L5）。

无运行期状态、无 I/O、不 import nonebot 或其他 app.* 模块，供后续第 2–7 步、
离线 JSON Schema 导出脚本（scripts/export_web_schema.py）与契约单测共用。
完整语义与安全边界见 docs/web_api_v1.md。
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION = "1.0"

# ── 枚举与白名单常量 ─────────────────────────────────────────

DisplayEventType = Literal[
    "user_message",
    "assistant_message",
    "scheduled_push",
    "turn_failed",
    "session_reset",
    "file_uploaded",
    "approval_request",
]

# 历史查询与 SSE 轮询共用的展示白名单（turn_abandoned v1 不展示）
DISPLAY_EVENT_TYPES: tuple[DisplayEventType, ...] = (
    "user_message",
    "assistant_message",
    "scheduled_push",
    "turn_failed",
    "session_reset",
    "file_uploaded",
    "approval_request",
)

TurnFailedReason = Literal[
    "user_stop",
    "cancelled",
    "recursion_limit",
    "timeout",
    "error",
    "no_pending_approval",
    "process_restart",
    "vision_rejected",
]

# 全部 8 个失败原因值（运行时另配 TURN_FAILED_FALLBACK_TEXT 处理未知/未来值）
TURN_FAILED_REASONS: tuple[TurnFailedReason, ...] = (
    "user_stop",
    "cancelled",
    "recursion_limit",
    "timeout",
    "error",
    "no_pending_approval",
    "process_restart",
    "vision_rejected",
)

TURN_FAILED_FALLBACK_TEXT = "处理时出了点问题，请稍后再试"

# 默认 10 分钟口径对应 AGENT_TURN_TIMEOUT_SECONDS=600；运行时按 max(1, timeout_s // 60) 动态计算
TURN_FAILED_TEXT_MAP: dict[TurnFailedReason, str] = {
    "user_stop": "已停止",
    "cancelled": "处理时出了点问题，请稍后再试",
    "recursion_limit": "这个任务步骤太多，我先停下了，可以拆成几步再试。",
    "timeout": "这次处理超过 10 分钟还没完成，我先停下了，可以换个说法或拆成几步再试。",
    "error": "处理时出了点问题，请稍后再试",
    "no_pending_approval": "当前没有待授权的操作。",
    "process_restart": "服务已重启，上一轮处理中断，请重新发送。",
    "vision_rejected": "当前模型无法处理这张图片，请换一张图片或用文字描述后再试。",
}

ApiErrorCode = Literal[
    "unauthorized",
    "forbidden",
    "not_found",
    "unsupported_media_type",
    "payload_too_large",
    "too_many_requests",
    "busy",
    "session_changed",
    "command_not_allowed",
    "validation_error",
    "internal_error",
]

API_ERROR_CODES: tuple[ApiErrorCode, ...] = (
    "unauthorized",
    "forbidden",
    "not_found",
    "unsupported_media_type",
    "payload_too_large",
    "too_many_requests",
    "busy",
    "session_changed",
    "command_not_allowed",
    "validation_error",
    "internal_error",
)

SseEventName = Literal[
    "hello",
    "message",
    "turn_start",
    "progress",
    "artifact",
    "turn_end",
    "notice",
    "active_session",
    "session_gone",
    "auth_revoked",
    "delta",
    "trace",
]

# 含持久事件 "message"、9 个 v1 临时事件及 2 个 v2 预留事件（"delta" / "trace"）
SSE_EVENT_NAMES: tuple[SseEventName, ...] = (
    "hello",
    "message",
    "turn_start",
    "progress",
    "artifact",
    "turn_end",
    "notice",
    "active_session",
    "session_gone",
    "auth_revoked",
    "delta",
    "trace",
)

V2_RESERVED_SSE_EVENTS: tuple[SseEventName, ...] = ("delta", "trace")

Role = Literal["owner", "member"]
TurnSource = Literal["web", "qq", "scheduled"]
MessageRole = Literal["user", "assistant", "system"]
MessageOrigin = Literal["web", "qq", "scheduled", "system"]
TextFormat = Literal["plain", "markdown"]
StopStatus = Literal["idle", "stopped", "timeout"]


# ── 模型基类 ─────────────────────────────────────────────────


class _ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── 运行态与状态接口 ─────────────────────────────────────────


class RunningTurn(_ContractModel):
    """正在运行的回合摘要。禁止暴露 time.monotonic() 的 started_at。"""

    session_id: str = Field(min_length=1)
    elapsed_seconds: float = Field(ge=0)
    source: TurnSource


class WebStateResponse(_ContractModel):
    """GET /api/state 响应体（cloud 无 HITL，不含 awaiting_approval）。"""

    active_session_id: str | None
    running: RunningTurn | None


# ── 错误响应模型 ─────────────────────────────────────────────


class ErrorResponse(_ContractModel):
    error: ApiErrorCode
    message: str | None = None


class SessionChangedErrorResponse(_ContractModel):
    error: Literal["session_changed"] = "session_changed"
    active_session_id: str | None
    message: str | None = None


class BusyErrorResponse(_ContractModel):
    error: Literal["busy"] = "busy"
    running: RunningTurn | None = None
    message: str | None = None


# ── 会话模型 ─────────────────────────────────────────────────


class SessionSummary(_ContractModel):
    """面向前端的会话摘要（脱敏：不含 user_id / archived_at）。"""

    id: str = Field(min_length=1)
    short_id: str = Field(min_length=1)
    title: str
    created_at: float
    updated_at: float
    turns: int = Field(ge=0)
    events: int = Field(ge=0)
    is_active: bool = False


class SessionListResponse(_ContractModel):
    sessions: list[SessionSummary]
    active_session_id: str | None


class CreateSessionRequest(_ContractModel):
    title: str = Field(default="", max_length=200)


class CreateSessionResponse(_ContractModel):
    """POST /api/sessions 201 响应体。"""

    session: SessionSummary
    active_session_id: str = Field(min_length=1)


class ActivateSessionResponse(_ContractModel):
    """POST /api/sessions/{sid}/activate 200 响应体。"""

    active_session_id: str = Field(min_length=1)


# ── 消息片段与历史消息模型 ───────────────────────────────────


class TextPart(_ContractModel):
    type: Literal["text"] = "text"
    text: str
    format: TextFormat = "plain"


class ImagePart(_ContractModel):
    type: Literal["image"] = "image"
    artifact_id: str | None = None
    count: int = Field(default=1, ge=1)
    qq_only: bool = False
    alt: str = ""


class FilePart(_ContractModel):
    type: Literal["file"] = "file"
    name: str = Field(min_length=1)
    size: int | None = Field(default=None, ge=0)
    mime: str | None = None
    artifact_id: str | None = None
    qq_only: bool = False
    direction: Literal["upload", "download"] = "download"


class ProgressPart(_ContractModel):
    type: Literal["progress"] = "progress"
    text: str


class TracePart(_ContractModel):
    """v2 预留：工具调用 / 专家委派轨迹片段。"""

    type: Literal["trace"] = "trace"
    name: str
    status: Literal["running", "ok", "error"] = "running"
    summary: str = ""


MessagePart = Annotated[
    TextPart | ImagePart | FilePart | ProgressPart | TracePart,
    Field(discriminator="type"),
]


class Message(_ContractModel):
    """单条展示消息（由事件日志映射，绝不含 detail / path / raw_id / user_id）。"""

    seq: int = Field(ge=1)
    ts: float
    type: DisplayEventType
    role: MessageRole
    parts: list[MessagePart]
    origin: MessageOrigin | None = None
    title: str | None = None
    reason: TurnFailedReason | None = None


class MessageListResponse(_ContractModel):
    session_id: str = Field(min_length=1)
    messages: list[Message]
    has_more: bool
    next_before_seq: int | None = Field(default=None, ge=1)


# ── 发送与停止模型 ───────────────────────────────────────────


class SendMessageRequest(_ContractModel):
    session_id: str = Field(min_length=1)
    client_msg_id: str = Field(min_length=1, max_length=128)
    text: str = ""


class SendMessageResponse(_ContractModel):
    """POST /api/messages 202 响应体。"""

    status: Literal["accepted"] = "accepted"
    session_id: str = Field(min_length=1)
    client_msg_id: str = Field(min_length=1, max_length=128)
    base_seq: int = Field(ge=0)
    duplicate: bool


class StopRequest(_ContractModel):
    session_id: str = Field(min_length=1)


class StopResponse(_ContractModel):
    status: StopStatus


# ── SSE 临时事件 payload 模型 ────────────────────────────────


class HelloEvent(_ContractModel):
    """SSE 首帧：running 与 GET /api/state.running 统一为 RunningTurn | None。"""

    session_id: str = Field(min_length=1)
    latest_seq: int = Field(ge=0)
    active_session_id: str | None
    running: RunningTurn | None


class TurnStartEvent(_ContractModel):
    session_id: str = Field(min_length=1)
    source: TurnSource


class TurnEndEvent(_ContractModel):
    """回合结束事件（不带 outcome）。"""

    session_id: str = Field(min_length=1)
    latest_seq: int = Field(ge=0)


class ProgressEvent(_ContractModel):
    session_id: str = Field(min_length=1)
    text: str


class NoticeEvent(_ContractModel):
    """非持久化提示（固定三字段，不含 level）。"""

    session_id: str = Field(min_length=1)
    client_msg_id: str | None = None
    text: str


class ArtifactEvent(_ContractModel):
    session_id: str = Field(min_length=1)
    artifact_id: str = Field(min_length=1)
    kind: Literal["image", "file"]
    name: str = Field(min_length=1)
    mime: str | None = None
    size: int = Field(ge=0)


class ActiveSessionEvent(_ContractModel):
    active_session_id: str | None


class SessionGoneEvent(_ContractModel):
    session_id: str = Field(min_length=1)
    reason: Literal["archived", "not_found"] = "archived"


class AuthRevokedEvent(_ContractModel):
    reason: Literal["unauthorized", "forbidden"]


class DeltaEvent(_ContractModel):
    """v2 预留：token 级增量文本事件。"""

    session_id: str = Field(min_length=1)
    turn_id: str | None = None
    text: str


class TraceEvent(_ContractModel):
    """v2 预留：工具/专家执行轨迹事件。"""

    session_id: str = Field(min_length=1)
    name: str
    status: Literal["running", "ok", "error"]
    summary: str = ""


# 导出离线 JSON Schema 时注册的模型清单
CONTRACT_MODELS: tuple[type[BaseModel], ...] = (
    ErrorResponse,
    SessionChangedErrorResponse,
    BusyErrorResponse,
    RunningTurn,
    WebStateResponse,
    SessionSummary,
    SessionListResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    ActivateSessionResponse,
    TextPart,
    ImagePart,
    FilePart,
    ProgressPart,
    TracePart,
    Message,
    MessageListResponse,
    SendMessageRequest,
    SendMessageResponse,
    StopRequest,
    StopResponse,
    HelloEvent,
    TurnStartEvent,
    TurnEndEvent,
    ProgressEvent,
    NoticeEvent,
    ArtifactEvent,
    ActiveSessionEvent,
    SessionGoneEvent,
    AuthRevokedEvent,
    DeltaEvent,
    TraceEvent,
)
