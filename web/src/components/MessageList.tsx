import { AlertCircle, ArrowDown, Bell, Loader2, ShieldAlert, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

import { MessageParts } from "@/components/MessageParts";
import { Button } from "@/components/ui/button";
import type { PendingMessage } from "@/lib/chatState";
import { formatMessageTime } from "@/lib/utils";
import type { Message, NoticeEvent } from "@/types/api";

interface PreviewPayload {
  src: string;
  alt: string;
  downloadUrl: string;
}

interface MessageListProps {
  sessionId: string | null;
  messages: Message[];
  pendingMessages: PendingMessage[];
  hasMore: boolean;
  loading: boolean;
  loadingMore: boolean;
  progressText: string | null;
  notices: NoticeEvent[];
  onDismissNotice: (index: number) => void;
  onLoadMore: () => Promise<void>;
  onPreviewImage: (preview: PreviewPayload) => void;
}

export function MessageList({
  sessionId,
  messages,
  pendingMessages,
  hasMore,
  loading,
  loadingMore,
  progressText,
  notices,
  onDismissNotice,
  onLoadMore,
  onPreviewImage,
}: MessageListProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const stickBottomRef = useRef(true);
  const prevScrollHeightRef = useRef<number | null>(null);
  const prevSessionRef = useRef<string | null>(null);
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  const handleScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = distance < 96;
    stickBottomRef.current = nearBottom;
    setShowScrollBottom(!nearBottom && messages.length > 0);
  }, [messages.length]);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = "smooth") => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior });
    stickBottomRef.current = true;
    setShowScrollBottom(false);
  }, []);

  // 加载更早消息后保持原滚动位置
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el || prevScrollHeightRef.current == null) return;
    const delta = el.scrollHeight - prevScrollHeightRef.current;
    if (delta > 0) {
      el.scrollTop += delta;
    }
    prevScrollHeightRef.current = null;
  }, [messages]);

  // 切换会话或新消息到达时按策略贴底
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    if (prevSessionRef.current !== sessionId) {
      prevSessionRef.current = sessionId;
      stickBottomRef.current = true;
      el.scrollTop = el.scrollHeight;
      setShowScrollBottom(false);
      return;
    }
    if (prevScrollHeightRef.current == null && stickBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [sessionId, messages.length, pendingMessages.length, progressText, notices.length]);

  const handleLoadMoreClick = async () => {
    const el = scrollRef.current;
    if (el) {
      prevScrollHeightRef.current = el.scrollHeight;
    }
    try {
      await onLoadMore();
    } catch {
      prevScrollHeightRef.current = null;
    }
  };

  return (
    <div className="relative min-h-0 flex-1">
      <div ref={scrollRef} onScroll={handleScroll} className="h-full overflow-y-auto px-3 py-4 sm:px-6">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-5">
          {hasMore ? (
            <div className="flex justify-center">
              <Button variant="outline" size="sm" onClick={handleLoadMoreClick} disabled={loadingMore} className="min-h-9">
                {loadingMore ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>加载中…</span>
                  </>
                ) : (
                  "加载更早消息"
                )}
              </Button>
            </div>
          ) : null}

          {loading ? (
            <div className="flex items-center justify-center py-16 text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              <span>正在加载历史记录…</span>
            </div>
          ) : messages.length === 0 && pendingMessages.length === 0 ? (
            <div className="flex flex-col items-center justify-center gap-2 py-20 text-center">
              <p className="text-base font-medium text-zinc-800">有什么可以帮你的？</p>
              <p className="text-sm text-muted-foreground">支持 Markdown、图片发送、文件下载与跨端 QQ 同步。</p>
            </div>
          ) : (
            messages.map((msg) => {
              if (msg.role === "system") {
                const isFailure = msg.type === "turn_failed";
                const isApproval = msg.type === "approval_request";
                return (
                  <div key={msg.seq} className="flex justify-center">
                    <div
                      className={
                        isFailure
                          ? "inline-flex max-w-lg items-center gap-1.5 rounded-full border border-zinc-200 bg-zinc-100 px-3.5 py-1.5 text-xs text-zinc-600"
                          : isApproval
                            ? "flex max-w-lg items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-800"
                            : "inline-flex items-center rounded-full bg-muted px-3 py-1 text-xs text-muted-foreground"
                      }
                    >
                      {isApproval ? <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" /> : null}
                      <MessageParts parts={msg.parts} isUser={false} onPreviewImage={onPreviewImage} />
                    </div>
                  </div>
                );
              }

              if (msg.role === "user") {
                return (
                  <article key={msg.seq} className="flex flex-col items-end gap-1">
                    <div className="max-w-[88%] rounded-2xl rounded-tr-sm bg-zinc-900 px-4 py-2.5 text-zinc-50 shadow-xs sm:max-w-[78%]">
                      <MessageParts parts={msg.parts} isUser onPreviewImage={onPreviewImage} />
                    </div>
                    <span className="px-1 text-[11px] text-muted-foreground">{formatMessageTime(msg.ts)}</span>
                  </article>
                );
              }

              const isScheduled = msg.type === "scheduled_push";
              return (
                <article key={msg.seq} className="flex flex-col items-start gap-1">
                  <div
                    className={
                      isScheduled
                        ? "w-full max-w-[94%] rounded-2xl border border-sky-200 bg-sky-50/50 px-4 py-3 text-zinc-900 sm:max-w-[88%]"
                        : "w-full max-w-[96%] text-zinc-900 sm:max-w-[92%]"
                    }
                  >
                    {isScheduled ? (
                      <div className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-sky-700">
                        <Bell className="h-3.5 w-3.5 shrink-0" />
                        <span>{msg.title || "定时提醒"}</span>
                      </div>
                    ) : null}
                    <MessageParts parts={msg.parts} isUser={false} onPreviewImage={onPreviewImage} />
                  </div>
                  <span className="px-0.5 text-[11px] text-muted-foreground">
                    {formatMessageTime(msg.ts)}
                    {msg.origin === "qq" ? " · 来自 QQ" : ""}
                  </span>
                </article>
              );
            })
          )}

          {pendingMessages.map((pending) => {
            const parts = [
              ...(pending.text ? [{ type: "text" as const, text: pending.text, format: "plain" as const }] : []),
              ...(pending.imageCount > 0
                ? [
                    {
                      type: "image" as const,
                      artifact_id: null,
                      count: pending.imageCount,
                      qq_only: false,
                      alt: "用户上传图片",
                    },
                  ]
                : []),
            ];
            const statusLabel =
              pending.status === "sending"
                ? pending.isFollowup
                  ? "补充发送中…"
                  : "发送中…"
                : pending.isFollowup
                  ? "已发送 · 等待并入"
                  : "已发送";
            return (
              <article key={pending.client_msg_id} className="flex flex-col items-end gap-1 opacity-80">
                <div className="max-w-[88%] rounded-2xl rounded-tr-sm bg-zinc-900 px-4 py-2.5 text-zinc-50 shadow-xs sm:max-w-[78%]">
                  <MessageParts parts={parts} isUser onPreviewImage={onPreviewImage} />
                </div>
                <span className="inline-flex items-center gap-1 px-1 text-[11px] text-muted-foreground">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  <span>{statusLabel}</span>
                </span>
              </article>
            );
          })}

          {progressText ? (
            <div className="flex items-center gap-2 self-start rounded-xl border bg-muted/60 px-3.5 py-2 text-xs text-muted-foreground">
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
              <span>{progressText}</span>
            </div>
          ) : null}

          {notices.map((notice, idx) => (
            <div
              key={`${notice.client_msg_id ?? "notice"}-${idx}`}
              role="status"
              className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-800"
            >
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span className="flex-1 whitespace-pre-wrap">{notice.text}</span>
              <button
                type="button"
                onClick={() => onDismissNotice(idx)}
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded hover:bg-amber-100 cursor-pointer"
                aria-label="关闭提示"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      </div>

      {showScrollBottom ? (
        <Button
          variant="outline"
          size="icon"
          onClick={() => scrollToBottom("smooth")}
          className="absolute right-4 bottom-3 h-10 w-10 rounded-full bg-background/95 shadow-md"
          aria-label="回到最新消息"
        >
          <ArrowDown className="h-4 w-4" />
        </Button>
      ) : null}
    </div>
  );
}
