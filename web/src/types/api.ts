// 严格对齐 docs/web_api_v1.md 与 app/services/web_contract.py

export type Role = "owner" | "member";
export type TurnSource = "web" | "qq" | "scheduled";
export type MessageRole = "user" | "assistant" | "system";
export type MessageOrigin = "web" | "qq" | "scheduled" | "system";
export type TextFormat = "plain" | "markdown";
export type StopStatus = "idle" | "stopped" | "timeout";

export type DisplayEventType =
  | "user_message"
  | "assistant_message"
  | "scheduled_push"
  | "turn_failed"
  | "session_reset"
  | "file_uploaded"
  | "approval_request";

export type TurnFailedReason =
  | "user_stop"
  | "cancelled"
  | "recursion_limit"
  | "timeout"
  | "error"
  | "no_pending_approval"
  | "process_restart"
  | "vision_rejected";

export type ApiErrorCode =
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "unsupported_media_type"
  | "payload_too_large"
  | "too_many_requests"
  | "busy"
  | "session_changed"
  | "command_not_allowed"
  | "validation_error"
  | "internal_error"
  | "not_ready";

export interface MeResponse {
  role: Role;
}

export interface RunningTurn {
  session_id: string;
  elapsed_seconds: number;
  source: TurnSource;
}

export interface WebStateResponse {
  active_session_id: string | null;
  running: RunningTurn | null;
}

export interface SessionSummary {
  id: string;
  short_id: string;
  title: string;
  created_at: number;
  updated_at: number;
  turns: number;
  events: number;
  is_active: boolean;
}

export interface SessionListResponse {
  sessions: SessionSummary[];
  active_session_id: string | null;
}

export interface CreateSessionRequest {
  title?: string;
}

export interface CreateSessionResponse {
  session: SessionSummary;
  active_session_id: string;
}

export interface ActivateSessionResponse {
  active_session_id: string;
}

export interface TextPart {
  type: "text";
  text: string;
  format: TextFormat;
}

export interface ImagePart {
  type: "image";
  artifact_id: string | null;
  count: number;
  qq_only: boolean;
  alt: string;
}

export interface FilePart {
  type: "file";
  name: string;
  size: number | null;
  mime: string | null;
  artifact_id: string | null;
  qq_only: boolean;
  direction: "upload" | "download";
}

export interface ProgressPart {
  type: "progress";
  text: string;
}

export interface TracePart {
  type: "trace";
  name: string;
  status: "running" | "ok" | "error";
  summary: string;
}

export type MessagePart = TextPart | ImagePart | FilePart | ProgressPart | TracePart;

export interface Message {
  seq: number;
  ts: number;
  type: DisplayEventType;
  role: MessageRole;
  parts: MessagePart[];
  origin?: MessageOrigin | null;
  title?: string | null;
  reason?: TurnFailedReason | null;
}

export interface MessageListResponse {
  session_id: string;
  messages: Message[];
  has_more: boolean;
  next_before_seq: number | null;
}

export interface SendMessageRequest {
  session_id: string;
  client_msg_id: string;
  text: string;
}

export interface SendMessageResponse {
  status: "accepted";
  session_id: string;
  client_msg_id: string;
  base_seq: number;
  duplicate: boolean;
}

export interface StopRequest {
  session_id: string;
}

export interface StopResponse {
  status: StopStatus;
}

export interface UploadedFileItem {
  name: string;
  size: number;
  seq: number;
}

export interface UploadSessionFilesResponse {
  files: UploadedFileItem[];
}

export interface HelloEvent {
  session_id: string;
  latest_seq: number;
  active_session_id: string | null;
  running: RunningTurn | null;
}

export interface TurnStartEvent {
  session_id: string;
  source: TurnSource;
}

export interface TurnEndEvent {
  session_id: string;
  latest_seq: number;
}

export interface ProgressEvent {
  session_id: string;
  text: string;
}

export interface NoticeEvent {
  session_id: string;
  client_msg_id?: string | null;
  text: string;
}

export interface ArtifactEvent {
  session_id: string;
  artifact_id: string;
  kind: "image" | "file";
  name: string;
  mime: string | null;
  size: number;
}

export interface ActiveSessionEvent {
  active_session_id: string | null;
}

export interface SessionGoneEvent {
  session_id: string;
  reason: "archived" | "not_found";
}

export interface AuthRevokedEvent {
  reason: "unauthorized" | "forbidden";
}
