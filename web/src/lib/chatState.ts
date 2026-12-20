import type { ArtifactEvent, Message, SessionSummary } from "@/types/api";

export interface PendingMessage {
  client_msg_id: string;
  session_id: string;
  text: string;
  imageCount: number;
  initialAfterSeq: number;
  baseSeq: number | null;
  createdAt: number;
  status: "sending" | "accepted";
  isFollowup: boolean;
}

export function mergeMessages(existing: Message[], incoming: Message[]): Message[] {
  const bySeq = new Map<number, Message>();
  for (const msg of existing) bySeq.set(msg.seq, msg);
  for (const msg of incoming) bySeq.set(msg.seq, msg);
  return Array.from(bySeq.values()).sort((a, b) => a.seq - b.seq);
}

export function advanceCursor(current: number | null, incomingSeq: number | null): number | null {
  if (incomingSeq == null || !Number.isFinite(incomingSeq) || incomingSeq < 0) {
    return current;
  }
  const normalized = Math.floor(incomingSeq);
  if (current == null || normalized > current) {
    return normalized;
  }
  return current;
}

export function latestMessageSeq(messages: Message[]): number {
  let max = 0;
  for (const msg of messages) {
    if (msg.seq > max) max = msg.seq;
  }
  return max;
}

export function createPendingMessage(input: {
  clientMsgId: string;
  sessionId: string;
  text: string;
  imageCount: number;
  initialAfterSeq: number;
  isFollowup: boolean;
  createdAt?: number;
}): PendingMessage {
  return {
    client_msg_id: input.clientMsgId,
    session_id: input.sessionId,
    text: input.text,
    imageCount: Math.max(0, Math.floor(input.imageCount)),
    initialAfterSeq: Math.max(0, Math.floor(input.initialAfterSeq)),
    baseSeq: null,
    createdAt: input.createdAt ?? Date.now() / 1000,
    status: "sending",
    isFollowup: input.isFollowup,
  };
}

export function markPendingAccepted(
  pending: PendingMessage[],
  clientMsgId: string,
  baseSeq: number,
): PendingMessage[] {
  return pending.map((item) =>
    item.client_msg_id === clientMsgId
      ? { ...item, baseSeq: Math.max(0, Math.floor(baseSeq)), status: "accepted" }
      : item,
  );
}

export function removePendingByClientId(pending: PendingMessage[], clientMsgId: string): PendingMessage[] {
  return pending.filter((item) => item.client_msg_id !== clientMsgId);
}

export function removePendingForSession(pending: PendingMessage[], sessionId: string): PendingMessage[] {
  return pending.filter((item) => item.session_id !== sessionId);
}

function extractUserText(msg: Message): string {
  let text = "";
  for (const part of msg.parts) {
    if (part.type === "text") {
      text += part.text;
    }
  }
  return text;
}

function extractUserImageCount(msg: Message): number {
  let count = 0;
  for (const part of msg.parts) {
    if (part.type === "image") {
      count += part.count;
    }
  }
  return count;
}

/**
 * 将本地 pending 气泡与已落盘的 user_message 做 FIFO 对账。
 * - 使用 baseSeq（若 202 尚未返回则用发送前的 initialAfterSeq）避免误匹配更早的同文历史消息；
 * - 排除 origin === "qq" 的跨端消息，避免误核销网页本地气泡；
 * - 每条持久消息最多核销一个 pending 气泡。
 */
export function reconcilePendingMessages(
  pending: PendingMessage[],
  messages: Message[],
  sessionId: string | null,
): PendingMessage[] {
  if (pending.length === 0 || !sessionId || messages.length === 0) {
    return pending;
  }

  const candidates = messages
    .filter((msg) => msg.type === "user_message" && msg.origin !== "qq")
    .sort((a, b) => a.seq - b.seq);
  if (candidates.length === 0) {
    return pending;
  }

  const usedSeqs = new Set<number>();
  const next = pending.filter((item) => {
    if (item.session_id !== sessionId) {
      return true;
    }
    const minSeq = item.baseSeq ?? item.initialAfterSeq;
    const match = candidates.find(
      (msg) =>
        !usedSeqs.has(msg.seq) &&
        msg.seq > minSeq &&
        extractUserText(msg) === item.text &&
        extractUserImageCount(msg) === item.imageCount,
    );
    if (match) {
      usedSeqs.add(match.seq);
      return false;
    }
    return true;
  });
  return next.length === pending.length ? pending : next;
}

export function applyActiveSession(
  sessions: SessionSummary[],
  activeSessionId: string | null,
  selectedSessionId: string | null,
): { sessions: SessionSummary[]; shouldNotifySwitch: boolean } {
  const updated = sessions.map((s) => ({ ...s, is_active: s.id === activeSessionId }));
  const shouldNotifySwitch = Boolean(activeSessionId && selectedSessionId && activeSessionId !== selectedSessionId);
  return { sessions: updated, shouldNotifySwitch };
}

export function resolveSessionChangedBanner(activeSessionId: string | null, selectedSessionId: string | null): string {
  if (activeSessionId && selectedSessionId && activeSessionId !== selectedSessionId) {
    return "活动会话已在其他端切换，正在同步最新状态…";
  }
  return "当前活动会话状态已变化，正在同步最新状态…";
}

/**
 * 收到 SSE artifact 事件后判断是否需要刷新最近消息列表以替换 QQ 回合的「仅 QQ 可见」占位：
 * - 若该 artifact_id 已存在于当前消息列表中，则无需刷新；
 * - 若存在非网页回合（origin !== "web"）的 assistant_message 且含同类型 qq_only 占位，则触发刷新按 seq 原地替换。
 */
export function needsArtifactRefresh(messages: Message[], event: ArtifactEvent): boolean {
  for (const msg of messages) {
    for (const part of msg.parts) {
      if ((part.type === "image" || part.type === "file") && part.artifact_id === event.artifact_id) {
        return false;
      }
    }
  }
  return messages.some(
    (msg) =>
      msg.type === "assistant_message" &&
      msg.origin !== "web" &&
      msg.parts.some((part) => part.type === event.kind && part.qq_only),
  );
}

const SUPPORTED_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);
const SUPPORTED_IMAGE_EXT_RE = /\.(png|jpe?g|gif|webp)$/i;

/**
 * 将拖拽或选择的文件分为聊天图片（PNG/JPEG/GIF/WEBP）与其他文件（CSV/PDF/文档等）。
 * 其他文件（含 SVG 等不适合直接走内联图片管线的文件）归入 otherFiles 交由文件暂存接口处理。
 */
export function splitIncomingFiles<T extends { name: string; type: string }>(
  files: Iterable<T>,
): { images: T[]; otherFiles: T[] } {
  const images: T[] = [];
  const otherFiles: T[] = [];
  for (const file of files) {
    const mime = (file.type || "").toLowerCase();
    const isImage = mime ? SUPPORTED_IMAGE_TYPES.has(mime) : SUPPORTED_IMAGE_EXT_RE.test(file.name || "");
    if (isImage) {
      images.push(file);
    } else {
      otherFiles.push(file);
    }
  }
  return { images, otherFiles };
}
