import { AlertCircle, Loader2, Menu, PanelLeftOpen, Send, Square, WifiOff } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";

import { LoginView } from "@/components/LoginView";
import { Sidebar } from "@/components/Sidebar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useRunningTimer, useSessionStream } from "@/hooks/useSessionStream";
import { ApiError, api } from "@/lib/api";
import { formatElapsed, makeClientMsgId } from "@/lib/utils";
import type { Message, NoticeEvent, Role, RunningTurn, SessionSummary } from "@/types/api";

function mergeMessages(existing: Message[], incoming: Message[]): Message[] {
  const bySeq = new Map<number, Message>();
  for (const msg of existing) bySeq.set(msg.seq, msg);
  for (const msg of incoming) bySeq.set(msg.seq, msg);
  return Array.from(bySeq.values()).sort((a, b) => a.seq - b.seq);
}

export function App() {
  const [authState, setAuthState] = useState<"checking" | "unauth" | "auth">("checking");
  const [role, setRole] = useState<Role>("member");
  const [loginNotice, setLoginNotice] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);

  const [messages, setMessages] = useState<Message[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [nextBeforeSeq, setNextBeforeSeq] = useState<number | null>(null);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);

  const [running, setRunning] = useState<RunningTurn | null>(null);
  const [progressText, setProgressText] = useState<string | null>(null);
  const [notices, setNotices] = useState<NoticeEvent[]>([]);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState(false);
  const [sending, setSending] = useState(false);
  const [draft, setDraft] = useState("");

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [desktopSidebarOpen, setDesktopSidebarOpen] = useState(true);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const elapsedSeconds = useRunningTimer(running && running.session_id === selectedSessionId ? running : null);

  const forceLogout = useCallback((reason?: string) => {
    setAuthState("unauth");
    setSessions([]);
    setActiveSessionId(null);
    setSelectedSessionId(null);
    setMessages([]);
    setRunning(null);
    setProgressText(null);
    setNotices([]);
    setErrorBanner(null);
    setLoginNotice(reason ?? null);
  }, []);

  const refreshSessionsAndState = useCallback(async () => {
    const [stateRes, listRes] = await Promise.all([api.getState(), api.listSessions(50)]);
    setActiveSessionId(stateRes.active_session_id);
    setRunning(stateRes.running);
    setSessions(listRes.sessions);
    return { stateRes, listRes };
  }, []);

  const loadSessionMessages = useCallback(
    async (sid: string) => {
      setLoadingMessages(true);
      setErrorBanner(null);
      setProgressText(null);
      setNotices([]);
      try {
        const res = await api.getMessages(sid, { limit: 50 });
        setMessages(res.messages);
        setHasMore(res.has_more);
        setNextBeforeSeq(res.next_before_seq);
        const lastSeq = res.messages.length > 0 ? res.messages[res.messages.length - 1].seq : null;
        streamSetLatestSeqRef.current(lastSeq);
      } catch (err) {
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          forceLogout(err.message);
        } else {
          setErrorBanner(err instanceof Error ? err.message : "加载消息失败");
        }
      } finally {
        setLoadingMessages(false);
      }
    },
    [forceLogout],
  );

  const streamSetLatestSeqRef = useRef<(seq: number | null) => void>(() => {});

  const { status: streamStatus, setLatestSeq } = useSessionStream({
    sessionId: selectedSessionId,
    enabled: authState === "auth" && selectedSessionId != null,
    onHello: (evt) => {
      setActiveSessionId(evt.active_session_id);
      setRunning(evt.running);
    },
    onMessage: (msg) => {
      setMessages((prev) => mergeMessages(prev, [msg]));
      if (msg.type === "assistant_message" || msg.type === "turn_failed") {
        setProgressText(null);
      }
    },
    onProgress: (text) => setProgressText(text),
    onNotice: (evt) => setNotices((prev) => [...prev.slice(-4), evt]),
    onTurnStart: (evt) => {
      setRunning({ session_id: evt.session_id, elapsed_seconds: 0, source: evt.source });
      setProgressText(null);
    },
    onTurnEnd: () => {
      setRunning((prev) => (prev?.session_id === selectedSessionId ? null : prev));
      setProgressText(null);
      void refreshSessionsAndState().catch(() => {});
    },
    onActiveSession: (aid) => {
      setActiveSessionId(aid);
      setSessions((prev) => prev.map((s) => ({ ...s, is_active: s.id === aid })));
    },
    onSessionGone: () => {
      setErrorBanner("当前会话已被归档或删除。");
      void refreshSessionsAndState()
        .then(({ stateRes, listRes }) => {
          const nextId = stateRes.active_session_id ?? listRes.sessions[0]?.id ?? null;
          setSelectedSessionId(nextId);
        })
        .catch(() => {});
    },
    onAuthRevoked: (evt) => {
      forceLogout(evt.reason === "forbidden" ? "账号已被限制访问。" : "登录已过期，请重新登录。");
    },
  });
  streamSetLatestSeqRef.current = setLatestSeq;

  // 初始化鉴权检查
  useEffect(() => {
    let cancelled = false;
    api
      .me()
      .then((me) => {
        if (cancelled) return;
        setRole(me.role);
        setAuthState("auth");
      })
      .catch(() => {
        if (cancelled) return;
        setAuthState("unauth");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // 登录后拉取初始状态与会话列表
  useEffect(() => {
    if (authState !== "auth") return;
    let cancelled = false;
    refreshSessionsAndState()
      .then(({ stateRes, listRes }) => {
        if (cancelled) return;
        const target = stateRes.active_session_id ?? listRes.sessions[0]?.id ?? null;
        setSelectedSessionId(target);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          forceLogout(err.message);
        } else {
          setErrorBanner(err instanceof Error ? err.message : "初始化状态失败");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [authState, forceLogout, refreshSessionsAndState]);

  // 切换会话时加载历史消息
  useEffect(() => {
    if (authState !== "auth") return;
    if (!selectedSessionId) {
      setMessages([]);
      setHasMore(false);
      setNextBeforeSeq(null);
      return;
    }
    void loadSessionMessages(selectedSessionId);
  }, [authState, selectedSessionId, loadSessionMessages]);

  // 新消息贴底滚动
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [messages.length, progressText]);

  const handleLoginSuccess = (nextRole: Role) => {
    setRole(nextRole);
    setLoginNotice(null);
    setErrorBanner(null);
    setAuthState("auth");
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      // 忽略网络错误，本地直接退回登录页
    }
    forceLogout();
  };

  const handleNewSession = async () => {
    setBusyAction(true);
    setErrorBanner(null);
    try {
      const created = await api.createSession("");
      setActiveSessionId(created.active_session_id);
      setSelectedSessionId(created.active_session_id);
      setSessions((prev) => [
        created.session,
        ...prev.map((s) => ({ ...s, is_active: false })),
      ]);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        forceLogout(err.message);
      } else {
        setErrorBanner(err instanceof Error ? err.message : "新建会话失败");
      }
    } finally {
      setBusyAction(false);
    }
  };

  const handleSelectSession = async (sessionId: string) => {
    if (sessionId === selectedSessionId && sessionId === activeSessionId) return;
    setErrorBanner(null);
    setSelectedSessionId(sessionId);
    if (sessionId !== activeSessionId) {
      setBusyAction(true);
      try {
        const res = await api.activateSession(sessionId);
        setActiveSessionId(res.active_session_id);
        setSessions((prev) => prev.map((s) => ({ ...s, is_active: s.id === res.active_session_id })));
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) {
          setErrorBanner("当前有回合运行中，暂时仅切换查看历史（完成后再切换发送目标）。");
        } else if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          forceLogout(err.message);
        } else {
          setErrorBanner(err instanceof Error ? err.message : "切换活动会话失败");
        }
      } finally {
        setBusyAction(false);
      }
    }
  };

  const handleLoadMore = async () => {
    if (!selectedSessionId || nextBeforeSeq == null || loadingMore) return;
    setLoadingMore(true);
    try {
      const res = await api.getMessages(selectedSessionId, { beforeSeq: nextBeforeSeq, limit: 50 });
      setMessages((prev) => mergeMessages(res.messages, prev));
      setHasMore(res.has_more);
      setNextBeforeSeq(res.next_before_seq);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "加载更早消息失败");
    } finally {
      setLoadingMore(false);
    }
  };

  const handleStop = async () => {
    const targetSid = selectedSessionId ?? activeSessionId;
    if (!targetSid) return;
    try {
      await api.stopTurn(targetSid);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "停止失败");
    }
  };

  const handleSend = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const text = draft.trim();
    if (!text || sending) return;
    if (text === "/stop") {
      setDraft("");
      await handleStop();
      return;
    }
    setSending(true);
    setErrorBanner(null);
    try {
      let targetSid = activeSessionId;
      if (!targetSid) {
        const created = await api.createSession("");
        targetSid = created.active_session_id;
        setActiveSessionId(targetSid);
        setSelectedSessionId(targetSid);
        setSessions((prev) => [created.session, ...prev.map((s) => ({ ...s, is_active: false }))]);
      } else if (selectedSessionId && selectedSessionId !== activeSessionId) {
        const activated = await api.activateSession(selectedSessionId);
        targetSid = activated.active_session_id;
        setActiveSessionId(targetSid);
      }
      await api.sendJsonMessage({
        session_id: targetSid,
        client_msg_id: makeClientMsgId(),
        text,
      });
      setDraft("");
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        forceLogout(err.message);
      } else {
        setErrorBanner(err instanceof Error ? err.message : "发送失败");
      }
    } finally {
      setSending(false);
    }
  };

  if (authState === "checking") {
    return (
      <div className="flex h-dvh w-full items-center justify-center bg-background text-muted-foreground">
        <Loader2 className="h-5 w-5 animate-spin" />
      </div>
    );
  }

  if (authState === "unauth") {
    return <LoginView onSuccess={handleLoginSuccess} notice={loginNotice} />;
  }

  const currentSession = sessions.find((s) => s.id === selectedSessionId) ?? null;
  const isCurrentRunning = running != null && running.session_id === selectedSessionId;
  const headerTitle = currentSession ? currentSession.title.trim() || `会话 ${currentSession.short_id}` : "新对话";

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-background">
      <Sidebar
        role={role}
        sessions={sessions}
        selectedSessionId={selectedSessionId}
        activeSessionId={activeSessionId}
        busy={busyAction}
        mobileOpen={mobileMenuOpen}
        desktopOpen={desktopSidebarOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onToggleDesktop={() => setDesktopSidebarOpen((v) => !v)}
        onNewSession={handleNewSession}
        onSelectSession={handleSelectSession}
        onLogout={handleLogout}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-2 border-b bg-background px-3 safe-pt">
          <Button
            variant="ghost"
            size="icon"
            className="h-10 w-10 md:hidden"
            onClick={() => setMobileMenuOpen(true)}
            aria-label="打开侧边栏"
          >
            <Menu className="h-5 w-5" />
          </Button>
          {!desktopSidebarOpen ? (
            <Button
              variant="ghost"
              size="icon"
              className="hidden h-9 w-9 md:inline-flex"
              onClick={() => setDesktopSidebarOpen(true)}
              aria-label="展开侧边栏"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </Button>
          ) : null}

          <h1 className="truncate text-sm font-semibold text-zinc-900 sm:text-base">{headerTitle}</h1>

          <div className="ml-auto flex items-center gap-2">
            {isCurrentRunning ? (
              <Badge variant="secondary" className="gap-1.5">
                <Loader2 className="h-3 w-3 animate-spin" />
                <span>运行中 {formatElapsed(elapsedSeconds)}</span>
              </Badge>
            ) : null}
            {streamStatus === "reconnecting" ? (
              <Badge variant="destructive" className="gap-1">
                <WifiOff className="h-3 w-3" />
                <span>重连中</span>
              </Badge>
            ) : null}
          </div>
        </header>

        <div ref={scrollRef} className="flex-1 overflow-y-auto px-3 py-4 sm:px-6">
          <div className="mx-auto flex w-full max-w-3xl flex-col gap-4">
            {hasMore ? (
              <div className="flex justify-center">
                <Button variant="outline" size="sm" onClick={handleLoadMore} disabled={loadingMore}>
                  {loadingMore ? "加载中…" : "加载更早消息"}
                </Button>
              </div>
            ) : null}

            {loadingMessages ? (
              <div className="flex items-center justify-center py-12 text-sm text-muted-foreground">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                <span>正在加载历史记录…</span>
              </div>
            ) : messages.length === 0 ? (
              <div className="py-16 text-center text-sm text-muted-foreground">发送一条消息开始对话。</div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.seq}
                  className={
                    msg.role === "user"
                      ? "ml-auto max-w-[85%] rounded-2xl bg-zinc-900 px-4 py-2.5 text-sm text-zinc-50"
                      : msg.role === "system"
                        ? "mx-auto rounded-full bg-muted px-3 py-1 text-xs text-muted-foreground"
                        : "max-w-[92%] text-sm text-zinc-900"
                  }
                >
                  {msg.parts.map((part, idx) =>
                    part.type === "text" ? (
                      <div key={idx} className="whitespace-pre-wrap break-words">
                        {part.text}
                      </div>
                    ) : null,
                  )}
                </div>
              ))
            )}

            {progressText ? (
              <div className="flex items-center gap-2 rounded-xl border bg-muted/60 px-3.5 py-2 text-xs text-muted-foreground">
                <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
                <span>{progressText}</span>
              </div>
            ) : null}

            {notices.map((n, idx) => (
              <div
                key={`${n.client_msg_id ?? "notice"}-${idx}`}
                className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs text-amber-800"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span className="flex-1">{n.text}</span>
              </div>
            ))}
          </div>
        </div>

        <footer className="shrink-0 border-t bg-background px-3 pt-2.5 safe-pb sm:px-6">
          <form onSubmit={handleSend} className="mx-auto w-full max-w-3xl space-y-2">
            {errorBanner ? (
              <div
                role="alert"
                className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
              >
                <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                <span className="flex-1">{errorBanner}</span>
              </div>
            ) : null}
            <div className="flex items-end gap-2 rounded-2xl border bg-background p-2 shadow-xs">
              <Textarea
                rows={1}
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                placeholder="输入消息…（输入 /stop 停止当前回合）"
                className="max-h-40 min-h-10 px-2 py-2"
              />
              {isCurrentRunning ? (
                <Button type="button" variant="destructive" size="touch" onClick={handleStop} aria-label="停止">
                  <Square className="h-4 w-4 fill-current" />
                </Button>
              ) : (
                <Button type="submit" size="touch" disabled={!draft.trim() || sending} aria-label="发送">
                  <Send className="h-4 w-4" />
                </Button>
              )}
            </div>
          </form>
        </footer>
      </div>
    </div>
  );
}
