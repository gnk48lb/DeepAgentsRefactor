import type {
  ActivateSessionResponse,
  CreateSessionResponse,
  MeResponse,
  MessageListResponse,
  RunningTurn,
  SendMessageRequest,
  SendMessageResponse,
  SessionListResponse,
  StopResponse,
  UploadSessionFilesResponse,
  WebStateResponse,
} from "@/types/api";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryAfter: number | null;
  readonly activeSessionId: string | null;
  readonly running: RunningTurn | null;

  constructor(options: {
    status: number;
    code: string;
    message: string;
    retryAfter?: number | null;
    activeSessionId?: string | null;
    running?: RunningTurn | null;
  }) {
    super(options.message);
    this.name = "ApiError";
    this.status = options.status;
    this.code = options.code;
    this.retryAfter = options.retryAfter ?? null;
    this.activeSessionId = options.activeSessionId ?? null;
    this.running = options.running ?? null;
  }
}

async function parseError(resp: Response): Promise<ApiError> {
  const retryHeader = resp.headers.get("retry-after");
  const retryAfter = retryHeader && /^\d+$/.test(retryHeader.trim()) ? Number(retryHeader.trim()) : null;
  let data: Record<string, unknown> = {};
  try {
    const parsed: unknown = await resp.json();
    if (parsed && typeof parsed === "object") {
      data = parsed as Record<string, unknown>;
    }
  } catch {
    // non-JSON fallback
  }
  const code = typeof data.error === "string" ? data.error : `http_${resp.status}`;
  const message =
    typeof data.message === "string" && data.message.trim()
      ? data.message
      : defaultErrorMessage(resp.status, code, retryAfter);
  const activeSessionId = typeof data.active_session_id === "string" ? data.active_session_id : null;
  const running =
    data.running && typeof data.running === "object" ? (data.running as RunningTurn) : null;
  return new ApiError({ status: resp.status, code, message, retryAfter, activeSessionId, running });
}

function defaultErrorMessage(status: number, code: string, retryAfter: number | null): string {
  if (code === "not_ready" || status === 503) return "服务正在启动中，请稍候再试。";
  if (code === "too_many_requests" || status === 429) {
    return retryAfter ? `尝试次数过多，请 ${retryAfter} 秒后再试。` : "尝试次数过多，请稍后再试。";
  }
  if (code === "busy") return "当前有任务正在处理中，请稍候或先停止后再试。";
  if (code === "session_changed") return "当前活动会话已切换，请刷新后重试。";
  if (code === "command_not_allowed") return "该命令请在 QQ 使用。";
  if (code === "payload_too_large" || status === 413) return "文件或图片体积超过上限，请压缩或拆分后重试。";
  if (code === "unsupported_media_type" || status === 415) return "不支持的媒体类型（图片仅支持 PNG/JPEG/GIF/WEBP）。";
  if (code === "forbidden" || status === 403) return "当前账号无权限访问或请求来源被拒绝。";
  if (code === "unauthorized" || status === 401) return "登录已失效，请重新登录。";
  if (code === "not_found" || status === 404) return "会话或资源不存在，或已被归档。";
  return `请求失败（${status}）`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    credentials: "same-origin",
    ...init,
  });
  if (!resp.ok) {
    throw await parseError(resp);
  }
  return (await resp.json()) as T;
}

function jsonPost(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export const api = {
  me(): Promise<MeResponse> {
    return requestJson<MeResponse>("/api/me");
  },
  login(code: string): Promise<MeResponse> {
    return requestJson<MeResponse>("/api/login", jsonPost({ code }));
  },
  logout(): Promise<{ ok: boolean }> {
    return requestJson<{ ok: boolean }>("/api/logout", jsonPost({}));
  },
  getState(): Promise<WebStateResponse> {
    return requestJson<WebStateResponse>("/api/state");
  },
  listSessions(limit = 50): Promise<SessionListResponse> {
    return requestJson<SessionListResponse>(`/api/sessions?limit=${encodeURIComponent(limit)}`);
  },
  createSession(title = ""): Promise<CreateSessionResponse> {
    return requestJson<CreateSessionResponse>("/api/sessions", jsonPost({ title }));
  },
  activateSession(sessionId: string): Promise<ActivateSessionResponse> {
    return requestJson<ActivateSessionResponse>(
      `/api/sessions/${encodeURIComponent(sessionId)}/activate`,
      jsonPost({}),
    );
  },
  getMessages(sessionId: string, options?: { beforeSeq?: number | null; limit?: number }): Promise<MessageListResponse> {
    const params = new URLSearchParams();
    params.set("limit", String(options?.limit ?? 50));
    if (options?.beforeSeq != null) {
      params.set("before_seq", String(options.beforeSeq));
    }
    return requestJson<MessageListResponse>(
      `/api/sessions/${encodeURIComponent(sessionId)}/messages?${params.toString()}`,
    );
  },
  exportSessionUrl(sessionId: string): string {
    return `/api/sessions/${encodeURIComponent(sessionId)}/export`;
  },
  artifactUrl(artifactId: string): string {
    return `/api/files/${encodeURIComponent(artifactId)}`;
  },
  streamUrl(sessionId: string, afterSeq?: number | null): string {
    const base = `/api/sessions/${encodeURIComponent(sessionId)}/stream`;
    if (afterSeq != null && afterSeq >= 0) {
      return `${base}?after_seq=${encodeURIComponent(afterSeq)}`;
    }
    return base;
  },
  sendJsonMessage(req: SendMessageRequest): Promise<SendMessageResponse> {
    return requestJson<SendMessageResponse>("/api/messages", jsonPost(req));
  },
  sendMultipartMessage(req: SendMessageRequest, images: File[]): Promise<SendMessageResponse> {
    const form = new FormData();
    form.append("session_id", req.session_id);
    form.append("client_msg_id", req.client_msg_id);
    form.append("text", req.text);
    for (const file of images) {
      form.append("images", file, file.name);
    }
    return requestJson<SendMessageResponse>("/api/messages", {
      method: "POST",
      body: form,
    });
  },
  uploadSessionFiles(sessionId: string, files: File[]): Promise<UploadSessionFilesResponse> {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file, file.name);
    }
    return requestJson<UploadSessionFilesResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/files`, {
      method: "POST",
      body: form,
    });
  },
  stopTurn(sessionId: string): Promise<StopResponse> {
    return requestJson<StopResponse>("/api/stop", jsonPost({ session_id: sessionId }));
  },
};
