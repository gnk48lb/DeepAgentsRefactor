import { Loader2, Menu, PanelLeftOpen, WifiOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { Composer } from "@/components/Composer";
import { ImageLightbox } from "@/components/ImageLightbox";
import { LoginView } from "@/components/LoginView";
import { MessageList } from "@/components/MessageList";
import { Sidebar } from "@/components/Sidebar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useRunningTimer, useSessionStream } from "@/hooks/useSessionStream";
import { ApiError, api } from "@/lib/api";
import {
  type PendingMessage,
  applyActiveSession,
  createPendingMessage,
  latestMessageSeq,
  markPendingAccepted,
  mergeMessages,
  needsArtifactRefresh,
  reconcilePendingMessages,
  removePendingByClientId,
  removePendingForSession,
  resolveSessionChangedBanner,
} from "@/lib/chatState";
import { formatElapsed, makeClientMsgId } from "@/lib/utils";
import type { Message, NoticeEvent, Role, RunningTurn, SessionSummary } from "@/types/api";

interface PreviewPayload {
  src: string;
  alt: string;
  downloadUrl: string;
}

export function App() {
  const [authState, setAuthState] = useState<"checking" | "unauth" | "auth">("checking");
  const [role, setRole] = useState<Role>("member");
  const [loginNotice, setLoginNotice] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);

  const [messages, setMessages] = useState<Message[]>([]);
  const [pendingMessages, setPendingMessages] = useState<PendingMessage[]>([]);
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
  const [uploadingFiles, setUploadingFiles] = useState(false);
  const [preview, setPreview] = useState<PreviewPayload | null>(null);

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [desktopSidebarOpen, setDesktopSidebarOpen] = useState(true);

  const elapsedSeconds = useRunningTimer(running && running.session_id === selectedSessionId ? running : null);
  const streamSetLatestSeqRef = useRef<(seq: number | null) => void>(() => {});
  const messagesRef = useRef<Message[]>(messages);
  messagesRef.current = messages;
  const selectedSessionIdRef = useRef<string | null>(selectedSessionId);
  selectedSessionIdRef.current = selectedSessionId;
  const artifactRefreshTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (artifactRefreshTimerRef.current != null) {
        window.clearTimeout(artifactRefreshTimerRef.current);
        artifactRefreshTimerRef.current = null;
      }
    };
  }, [selectedSessionId]);

  // 每当持久消息或选中会话更新时，按 FIFO 核销对应的 pending 气泡（涵盖普通发送与运行中插话）
  useEffect(() => {
    setPendingMessages((prev) => reconcilePendingMessages(prev, messages, selectedSessionId));
  }, [messages, selectedSessionId]);

  const forceLogout = useCallback((reason?: string) => {
    setAuthState("unauth");
    setSessions([]);
    setActiveSessionId(null);
    setSelectedSessionId(null);
    setMessages([]);
    setPendingMessages([]);
    setRunning(null);
    setProgressText(null);
    setNotices([]);
    setErrorBanner(null);
    setPreview(null);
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
    onNotice: (evt) => {
      if (evt.client_msg_id) {
        const cid = evt.client_msg_id;
        setPendingMessages((prev) => removePendingByClientId(prev, cid));
      }
      setNotices((prev) => [...prev.slice(-4), evt]);
    },
    onArtifact: (evt) => {
      if (evt.session_id === selectedSessionIdRef.current && needsArtifactRefresh(messagesRef.current, evt)) {
        const targetSid = evt.session_id;
        if (artifactRefreshTimerRef.current != null) {
          window.clearTimeout(artifactRefreshTimerRef.current);
        }
        artifactRefreshTimerRef.current = window.setTimeout(() => {
          artifactRefreshTimerRef.current = null;
          if (selectedSessionIdRef.current !== targetSid) return;
          void api
            .getMessages(targetSid, { limit: 50 })
            .then((res) => {
              if (selectedSessionIdRef.current !== targetSid) return;
              setMessages((prev) => mergeMessages(prev, res.messages));
            })
            .catch(() => {});
        }, 120);
        return;
      }
      // 紧随其后的 assistant_message 会带完整 artifact_id；此处保持静默等待或触发状态提示
      setProgressText((prev) => prev ?? "正在保存生成结果…");
    },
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
      setSessions((prev) => applyActiveSession(prev, aid, selectedSessionId).sessions);
      if (applyActiveSession([], aid, selectedSessionId).shouldNotifySwitch) {
        setNotices((prev) => [
          ...prev.slice(-4),
          { session_id: selectedSessionId!, text: "活动会话已在其他端（如 QQ）切换，发送前将自动切换回当前会话。" },
        ]);
      }
    },
    onSessionGone: (evt) => {
      setPendingMessages((prev) => removePendingForSession(prev, evt.session_id));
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
      setSessions((prev) => [created.session, ...prev.map((s) => ({ ...s, is_active: false }))]);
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
          setErrorBanner("当前有任务运行中，暂仅查看历史；结束后可切换发送目标。");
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
      throw err;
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

  const handleUploadFiles = async (files: File[]): Promise<void> => {
    if (files.length === 0 || uploadingFiles) return;
    setUploadingFiles(true);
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
        setSessions((prev) => prev.map((s) => ({ ...s, is_active: s.id === targetSid })));
      }

      await api.uploadSessionFiles(targetSid, files);
      const res = await api.getMessages(targetSid, { limit: 50 });
      if (selectedSessionIdRef.current === targetSid) {
        setMessages((prev) => mergeMessages(prev, res.messages));
        const lastSeq = res.messages.length > 0 ? res.messages[res.messages.length - 1].seq : null;
        streamSetLatestSeqRef.current(lastSeq);
      }
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 401 || err.status === 403) {
          forceLogout(err.message);
        } else if (err.status === 413) {
          setErrorBanner(err.message || "文件体积超过上限，请压缩或拆分后重试。");
        } else if (err.status === 415) {
          setErrorBanner(err.message || "不支持该文件上传格式，请重试。");
        } else {
          setErrorBanner(err.message);
        }
      } else {
        setErrorBanner("文件上传失败，请稍后重试。");
      }
    } finally {
      setUploadingFiles(false);
    }
  };

  const handleSend = async (text: string, images: File[]): Promise<boolean> => {
    setSending(true);
    setErrorBanner(null);
    let clientMsgId: string | null = null;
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
        setSessions((prev) => prev.map((s) => ({ ...s, is_active: s.id === targetSid })));
      }

      clientMsgId = makeClientMsgId();
      const pending = createPendingMessage({
        clientMsgId,
        sessionId: targetSid,
        text,
        imageCount: images.length,
        initialAfterSeq: targetSid === selectedSessionId ? latestMessageSeq(messagesRef.current) : 0,
        isFollowup: running != null && running.session_id === targetSid,
      });
      setPendingMessages((prev) => [...prev, pending]);

      const payload = {
        session_id: targetSid,
        client_msg_id: clientMsgId,
        text,
      };
      const accepted =
        images.length > 0 ? await api.sendMultipartMessage(payload, images) : await api.sendJsonMessage(payload);
      const settledSid = targetSid;
      const settledClientId = clientMsgId;
      setPendingMessages((prev) =>
        reconcilePendingMessages(
          markPendingAccepted(prev, settledClientId, accepted.base_seq),
          messagesRef.current,
          settledSid,
        ),
      );
      return true;
    } catch (err) {
      if (clientMsgId) {
        const failedClientId = clientMsgId;
        setPendingMessages((prev) => removePendingByClientId(prev, failedClientId));
      }
      if (err instanceof ApiError) {
        if (err.status === 401 || err.status === 403) {
          forceLogout(err.message);
        } else if (err.code === "session_changed") {
          setErrorBanner(resolveSessionChangedBanner(err.activeSessionId, selectedSessionId));
          void refreshSessionsAndState().catch(() => {});
        } else if (err.code === "busy") {
          if (err.running) setRunning(err.running);
          setErrorBanner(err.message);
        } else {
          setErrorBanner(err.message);
        }
      } else {
        setErrorBanner("网络请求失败，请稍后重试。");
      }
      return false;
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

        <MessageList
          sessionId={selectedSessionId}
          messages={messages}
          pendingMessages={pendingMessages.filter((item) => item.session_id === selectedSessionId)}
          hasMore={hasMore}
          loading={loadingMessages}
          loadingMore={loadingMore}
          progressText={progressText}
          notices={notices}
          onDismissNotice={(index) => setNotices((prev) => prev.filter((_, i) => i !== index))}
          onLoadMore={handleLoadMore}
          onPreviewImage={setPreview}
        />

        <Composer
          running={isCurrentRunning}
          sending={sending}
          uploadingFiles={uploadingFiles}
          error={errorBanner}
          onDismissError={() => setErrorBanner(null)}
          onSend={handleSend}
          onUploadFiles={handleUploadFiles}
          onStop={handleStop}
          onValidationError={setErrorBanner}
        />
      </div>

      {preview ? (
        <ImageLightbox
          src={preview.src}
          alt={preview.alt}
          downloadUrl={preview.downloadUrl}
          onClose={() => setPreview(null)}
        />
      ) : null}
    </div>
  );
}
