import { useEffect, useRef, useState } from "react";

import { api } from "@/lib/api";
import { advanceCursor } from "@/lib/chatState";
import type {
  ActiveSessionEvent,
  ArtifactEvent,
  AuthRevokedEvent,
  HelloEvent,
  Message,
  NoticeEvent,
  ProgressEvent,
  RunningTurn,
  SessionGoneEvent,
  TurnEndEvent,
  TurnStartEvent,
} from "@/types/api";

export type StreamStatus = "idle" | "connecting" | "connected" | "reconnecting";

interface UseSessionStreamOptions {
  sessionId: string | null;
  enabled: boolean;
  onHello?: (event: HelloEvent) => void;
  onMessage: (message: Message) => void;
  onProgress: (text: string) => void;
  onNotice: (event: NoticeEvent) => void;
  onArtifact?: (event: ArtifactEvent) => void;
  onTurnStart: (event: TurnStartEvent) => void;
  onTurnEnd: (event: TurnEndEvent) => void;
  onActiveSession: (activeSessionId: string | null) => void;
  onSessionGone: (event: SessionGoneEvent) => void;
  onAuthRevoked: (event: AuthRevokedEvent) => void;
}

export function useSessionStream(options: UseSessionStreamOptions) {
  const { sessionId, enabled } = options;
  const [status, setStatus] = useState<StreamStatus>("idle");
  const latestSeqRef = useRef<number | null>(null);
  const callbacksRef = useRef(options);
  callbacksRef.current = options;

  const setLatestSeq = (seq: number | null) => {
    if (seq == null) {
      latestSeqRef.current = null;
      return;
    }
    latestSeqRef.current = advanceCursor(latestSeqRef.current, seq);
  };

  useEffect(() => {
    latestSeqRef.current = null;
  }, [sessionId]);

  useEffect(() => {
    if (!enabled || !sessionId) {
      setStatus("idle");
      return;
    }

    let closed = false;
    let source: EventSource | null = null;
    let hasConnectedOnce = false;

    const connect = () => {
      if (closed) return;
      setStatus(hasConnectedOnce ? "reconnecting" : "connecting");
      const url = api.streamUrl(sessionId, latestSeqRef.current);
      const es = new EventSource(url, { withCredentials: true });
      source = es;

      const parseJson = <T,>(raw: string): T | null => {
        try {
          return JSON.parse(raw) as T;
        } catch {
          return null;
        }
      };

      es.addEventListener("hello", (evt) => {
        const data = parseJson<HelloEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        hasConnectedOnce = true;
        setStatus("connected");
        setLatestSeq(data.latest_seq);
        callbacksRef.current.onHello?.(data);
      });

      es.addEventListener("message", (evt) => {
        const msgEvt = evt as MessageEvent<string>;
        const data = parseJson<Message>(msgEvt.data);
        if (!data) return;
        setLatestSeq(data.seq);
        callbacksRef.current.onMessage(data);
      });

      es.addEventListener("progress", (evt) => {
        const data = parseJson<ProgressEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        callbacksRef.current.onProgress(data.text);
      });

      es.addEventListener("notice", (evt) => {
        const data = parseJson<NoticeEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        callbacksRef.current.onNotice(data);
      });

      es.addEventListener("artifact", (evt) => {
        const data = parseJson<ArtifactEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        callbacksRef.current.onArtifact?.(data);
      });

      es.addEventListener("turn_start", (evt) => {
        const data = parseJson<TurnStartEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        callbacksRef.current.onTurnStart(data);
      });

      es.addEventListener("turn_end", (evt) => {
        const data = parseJson<TurnEndEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        setLatestSeq(data.latest_seq);
        callbacksRef.current.onTurnEnd(data);
      });

      es.addEventListener("active_session", (evt) => {
        const data = parseJson<ActiveSessionEvent>((evt as MessageEvent<string>).data);
        if (!data) return;
        callbacksRef.current.onActiveSession(data.active_session_id);
      });

      es.addEventListener("session_gone", (evt) => {
        const data = parseJson<SessionGoneEvent>((evt as MessageEvent<string>).data);
        closed = true;
        es.close();
        if (data) callbacksRef.current.onSessionGone(data);
      });

      es.addEventListener("auth_revoked", (evt) => {
        const data = parseJson<AuthRevokedEvent>((evt as MessageEvent<string>).data);
        closed = true;
        es.close();
        if (data) callbacksRef.current.onAuthRevoked(data);
      });

      es.onerror = () => {
        if (closed) return;
        setStatus("reconnecting");
      };
    };

    connect();

    return () => {
      closed = true;
      source?.close();
    };
  }, [sessionId, enabled]);

  return { status, setLatestSeq };
}

export function useRunningTimer(running: RunningTurn | null): number {
  const [elapsed, setElapsed] = useState<number>(running?.elapsed_seconds ?? 0);
  const anchorRef = useRef<{ startedPerf: number; baseSeconds: number } | null>(null);

  useEffect(() => {
    if (!running) {
      anchorRef.current = null;
      setElapsed(0);
      return;
    }
    anchorRef.current = { startedPerf: performance.now(), baseSeconds: Math.max(0, running.elapsed_seconds) };
    setElapsed(Math.max(0, running.elapsed_seconds));
    const timer = window.setInterval(() => {
      const anchor = anchorRef.current;
      if (!anchor) return;
      setElapsed(anchor.baseSeconds + (performance.now() - anchor.startedPerf) / 1000);
    }, 500);
    return () => window.clearInterval(timer);
  }, [running?.session_id, running?.elapsed_seconds, running?.source]);

  return elapsed;
}
