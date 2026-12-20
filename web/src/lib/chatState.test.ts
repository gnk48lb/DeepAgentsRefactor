import { describe, expect, it } from "vitest";

import {
  advanceCursor,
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
  splitIncomingFiles,
} from "@/lib/chatState";
import type { Message, SessionSummary } from "@/types/api";

function makeUserMessage(
  seq: number,
  text: string,
  options?: { origin?: "web" | "qq"; imageCount?: number },
): Message {
  const parts: Message["parts"] = [];
  if (text) {
    parts.push({ type: "text", text, format: "plain" });
  }
  if (options?.imageCount && options.imageCount > 0) {
    parts.push({
      type: "image",
      artifact_id: null,
      count: options.imageCount,
      qq_only: false,
      alt: "用户上传图片",
    });
  }
  return {
    seq,
    ts: 1700000000 + seq,
    type: "user_message",
    role: "user",
    parts,
    origin: options?.origin ?? "web",
  };
}

function makeAssistantMessage(seq: number, text: string): Message {
  return {
    seq,
    ts: 1700000000 + seq,
    type: "assistant_message",
    role: "assistant",
    parts: [{ type: "text", text, format: "markdown" }],
    origin: "web",
  };
}

function makeSession(id: string, isActive: boolean): SessionSummary {
  return {
    id,
    short_id: id.slice(0, 6),
    title: `会话 ${id}`,
    created_at: 1700000000,
    updated_at: 1700000100,
    turns: 1,
    events: 2,
    is_active: isActive,
  };
}

describe("mergeMessages", () => {
  it("deduplicates by seq, keeps incoming update, and sorts ascending", () => {
    const existing = [makeUserMessage(3, "third"), makeUserMessage(1, "first")];
    const incoming = [makeAssistantMessage(2, "second"), makeUserMessage(3, "third-updated")];
    const merged = mergeMessages(existing, incoming);
    expect(merged.map((m) => m.seq)).toEqual([1, 2, 3]);
    expect(merged[2].parts[0]).toEqual({ type: "text", text: "third-updated", format: "plain" });
  });

  it("merges paginated older messages with overlapping boundary without duplicates", () => {
    const current = [makeUserMessage(4, "m4"), makeAssistantMessage(5, "m5")];
    const olderPage = [makeUserMessage(2, "m2"), makeAssistantMessage(3, "m3"), makeUserMessage(4, "m4")];
    const merged = mergeMessages(olderPage, current);
    expect(merged.map((m) => m.seq)).toEqual([2, 3, 4, 5]);
  });
});

describe("advanceCursor & latestMessageSeq", () => {
  it("advances monotonically and ignores invalid or older values", () => {
    expect(advanceCursor(null, null)).toBeNull();
    expect(advanceCursor(null, -1)).toBeNull();
    expect(advanceCursor(null, 0)).toBe(0);
    expect(advanceCursor(5, 3)).toBe(5);
    expect(advanceCursor(5, 5)).toBe(5);
    expect(advanceCursor(5, 8.9)).toBe(8);
    expect(advanceCursor(8, Number.NaN)).toBe(8);
  });

  it("computes highest seq from messages list", () => {
    expect(latestMessageSeq([])).toBe(0);
    expect(latestMessageSeq([makeUserMessage(9, "a"), makeAssistantMessage(4, "b")])).toBe(9);
  });
});

describe("pending bubble reconciliation", () => {
  it("reconciles normal send after 202 accepted and ignores older identical text", () => {
    const history = [makeUserMessage(2, "继续")];
    let pending = [
      createPendingMessage({
        clientMsgId: "c1",
        sessionId: "s1",
        text: "继续",
        imageCount: 0,
        initialAfterSeq: 2,
        isFollowup: false,
      }),
    ];
    pending = markPendingAccepted(pending, "c1", 2);
    // 历史 seq=2 不能误核销新消息
    expect(reconcilePendingMessages(pending, history, "s1")).toHaveLength(1);
    // SSE 返回新消息 seq=3 后精准核销
    const updated = mergeMessages(history, [makeUserMessage(3, "继续", { origin: "web" })]);
    expect(reconcilePendingMessages(pending, updated, "s1")).toEqual([]);
  });

  it("reconciles multiple steering follow-ups FIFO without leaving duplicates", () => {
    let pending = [
      createPendingMessage({
        clientMsgId: "f1",
        sessionId: "s1",
        text: "补充点",
        imageCount: 0,
        initialAfterSeq: 10,
        isFollowup: true,
      }),
      createPendingMessage({
        clientMsgId: "f2",
        sessionId: "s1",
        text: "补充点",
        imageCount: 0,
        initialAfterSeq: 10,
        isFollowup: true,
      }),
    ];
    pending = markPendingAccepted(pending, "f1", 10);
    pending = markPendingAccepted(pending, "f2", 10);

    // 只到达第一条时，只核销 f1，保留 f2
    const afterOne = reconcilePendingMessages(pending, [makeUserMessage(11, "补充点", { origin: "web" })], "s1");
    expect(afterOne.map((p) => p.client_msg_id)).toEqual(["f2"]);

    // 两条都到达后全部核销
    const afterTwo = reconcilePendingMessages(
      pending,
      [makeUserMessage(12, "补充点", { origin: "web" }), makeUserMessage(11, "补充点", { origin: "web" })],
      "s1",
    );
    expect(afterTwo).toEqual([]);
  });

  it("handles SSE arriving before HTTP 202 using initialAfterSeq", () => {
    const pending = [
      createPendingMessage({
        clientMsgId: "race-1",
        sessionId: "s1",
        text: "快消息",
        imageCount: 0,
        initialAfterSeq: 5,
        isFollowup: true,
      }),
    ];
    expect(pending[0].baseSeq).toBeNull();
    const afterSse = reconcilePendingMessages(pending, [makeUserMessage(6, "快消息", { origin: "web" })], "s1");
    expect(afterSse).toEqual([]);
  });

  it("does not reconcile against QQ-origin messages or mismatched image counts", () => {
    const pending = [
      createPendingMessage({
        clientMsgId: "web-img-1",
        sessionId: "s1",
        text: "看这张图",
        imageCount: 2,
        initialAfterSeq: 1,
        isFollowup: false,
      }),
    ];
    const qqMsg = makeUserMessage(2, "看这张图", { origin: "qq", imageCount: 2 });
    const wrongCount = makeUserMessage(3, "看这张图", { origin: "web", imageCount: 1 });
    expect(reconcilePendingMessages(pending, [qqMsg, wrongCount], "s1")).toHaveLength(1);

    const exact = makeUserMessage(4, "看这张图", { origin: "web", imageCount: 2 });
    expect(reconcilePendingMessages(pending, [qqMsg, wrongCount, exact], "s1")).toEqual([]);
  });

  it("reconciles single, multi-artifact, partial-fallback, and steering image messages by summed image count", () => {
    const singlePending = [
      createPendingMessage({
        clientMsgId: "img-single",
        sessionId: "s1",
        text: "单图",
        imageCount: 1,
        initialAfterSeq: 1,
        isFollowup: false,
      }),
    ];
    const singleServer: Message = {
      seq: 2,
      ts: 1700000002,
      type: "user_message",
      role: "user",
      origin: "web",
      parts: [
        { type: "text", text: "单图", format: "plain" },
        { type: "image", artifact_id: "a".repeat(32), count: 1, qq_only: false, alt: "image_1.jpg" },
      ],
    };
    expect(reconcilePendingMessages(singlePending, [singleServer], "s1")).toEqual([]);

    const multiPending = [
      createPendingMessage({
        clientMsgId: "img-multi-1",
        sessionId: "s1",
        text: "两张图",
        imageCount: 2,
        initialAfterSeq: 2,
        isFollowup: true,
      }),
      createPendingMessage({
        clientMsgId: "img-multi-2",
        sessionId: "s1",
        text: "两张图",
        imageCount: 2,
        initialAfterSeq: 2,
        isFollowup: true,
      }),
    ];
    const multiArtifactServer: Message = {
      seq: 3,
      ts: 1700000003,
      type: "user_message",
      role: "user",
      origin: "web",
      parts: [
        { type: "text", text: "两张图", format: "plain" },
        { type: "image", artifact_id: "b".repeat(32), count: 1, qq_only: false, alt: "image_1.jpg" },
        { type: "image", artifact_id: "c".repeat(32), count: 1, qq_only: false, alt: "image_2.jpg" },
      ],
    };
    // 第一条到达（两张独立 ImagePart），FIFO 只核销 img-multi-1
    const afterFirst = reconcilePendingMessages(multiPending, [multiArtifactServer], "s1");
    expect(afterFirst.map((p) => p.client_msg_id)).toEqual(["img-multi-2"]);

    // 第二条部分落盘失败（1 张真实 artifact + 1 张占位），总 count 仍为 2，准确核销 img-multi-2
    const partialFallbackServer: Message = {
      seq: 4,
      ts: 1700000004,
      type: "user_message",
      role: "user",
      origin: "web",
      parts: [
        { type: "text", text: "两张图", format: "plain" },
        { type: "image", artifact_id: "d".repeat(32), count: 1, qq_only: false, alt: "image_1.jpg" },
        { type: "image", artifact_id: null, count: 1, qq_only: false, alt: "用户上传图片" },
      ],
    };
    expect(reconcilePendingMessages(multiPending, [multiArtifactServer, partialFallbackServer], "s1")).toEqual([]);
  });

  it("keeps other sessions' pending bubbles and supports removal by client_msg_id or session_id", () => {
    const p1 = createPendingMessage({
      clientMsgId: "c-s1",
      sessionId: "s1",
      text: "hello",
      imageCount: 0,
      initialAfterSeq: 0,
      isFollowup: false,
    });
    const p2 = createPendingMessage({
      clientMsgId: "c-s2",
      sessionId: "s2",
      text: "hello",
      imageCount: 0,
      initialAfterSeq: 0,
      isFollowup: false,
    });
    const unchanged = reconcilePendingMessages([p1, p2], [makeUserMessage(1, "hello", { origin: "web" })], "s1");
    expect(unchanged.map((p) => p.client_msg_id)).toEqual(["c-s2"]);

    expect(removePendingByClientId([p1, p2], "c-s1").map((p) => p.client_msg_id)).toEqual(["c-s2"]);
    expect(removePendingForSession([p1, p2], "s2").map((p) => p.client_msg_id)).toEqual(["c-s1"]);
  });

  it("returns the exact same array reference when nothing reconciles", () => {
    const pending = [
      createPendingMessage({
        clientMsgId: "same-ref",
        sessionId: "s1",
        text: "pending",
        imageCount: 0,
        initialAfterSeq: 3,
        isFollowup: false,
      }),
    ];
    expect(reconcilePendingMessages(pending, [makeAssistantMessage(4, "other")], "s1")).toBe(pending);
  });
});

describe("active_session & session_changed state helpers", () => {
  it("updates is_active flags and notifies only when another session becomes active", () => {
    const sessions = [makeSession("s1", true), makeSession("s2", false)];

    const same = applyActiveSession(sessions, "s1", "s1");
    expect(same.shouldNotifySwitch).toBe(false);
    expect(same.sessions.map((s) => s.is_active)).toEqual([true, false]);

    const switched = applyActiveSession(sessions, "s2", "s1");
    expect(switched.shouldNotifySwitch).toBe(true);
    expect(switched.sessions.map((s) => s.is_active)).toEqual([false, true]);

    const cleared = applyActiveSession(sessions, null, "s1");
    expect(cleared.shouldNotifySwitch).toBe(false);
    expect(cleared.sessions.map((s) => s.is_active)).toEqual([false, false]);
  });

  it("returns clear banner copy for session_changed conflicts", () => {
    expect(resolveSessionChangedBanner("s2", "s1")).toContain("其他端切换");
    expect(resolveSessionChangedBanner("s1", "s1")).toContain("状态已变化");
    expect(resolveSessionChangedBanner(null, "s1")).toContain("状态已变化");
  });
});

describe("splitIncomingFiles", () => {
  it("routes supported image types to images and documents/svg to otherFiles", () => {
    const inputs = [
      { name: "photo.png", type: "image/png" },
      { name: "shot.JPG", type: "" },
      { name: "anim.webp", type: "image/webp" },
      { name: "vector.svg", type: "image/svg+xml" },
      { name: "sales.csv", type: "text/csv" },
      { name: "report.pdf", type: "application/pdf" },
      { name: "notes.txt", type: "" },
    ];
    const { images, otherFiles } = splitIncomingFiles(inputs);
    expect(images.map((f) => f.name)).toEqual(["photo.png", "shot.JPG", "anim.webp"]);
    expect(otherFiles.map((f) => f.name)).toEqual(["vector.svg", "sales.csv", "report.pdf", "notes.txt"]);
  });
});

describe("needsArtifactRefresh", () => {
  const sampleEvent = {
    session_id: "s1",
    artifact_id: "f".repeat(32),
    kind: "image" as const,
    name: "image_1.png",
    mime: "image/png",
    size: 128,
  };

  it("requests refresh only for QQ-origin messages with matching qq_only placeholders", () => {
    const qqPlaceholder: Message = {
      seq: 5,
      ts: 1700000005,
      type: "assistant_message",
      role: "assistant",
      origin: null,
      parts: [
        { type: "text", text: "图片已生成", format: "markdown" },
        { type: "image", artifact_id: null, count: 1, qq_only: true, alt: "仅 QQ 可见" },
      ],
    };
    expect(needsArtifactRefresh([qqPlaceholder], sampleEvent)).toBe(true);
    expect(needsArtifactRefresh([qqPlaceholder], { ...sampleEvent, kind: "file", name: "a.pdf" })).toBe(false);

    // 若已存在同 artifact_id，则无需重复刷新
    const alreadyLoaded: Message = {
      ...qqPlaceholder,
      parts: [
        { type: "text", text: "图片已生成", format: "markdown" },
        { type: "image", artifact_id: sampleEvent.artifact_id, count: 1, qq_only: false, alt: "image_1.png" },
      ],
    };
    expect(needsArtifactRefresh([alreadyLoaded], sampleEvent)).toBe(false);

    // 网页回合不触发 QQ 占位刷新
    const webMsg: Message = { ...qqPlaceholder, origin: "web" };
    expect(needsArtifactRefresh([webMsg], sampleEvent)).toBe(false);

    // mergeMessages 按 seq 原地替换 qq_only 占位且不产生重复条目
    const replaced = mergeMessages([qqPlaceholder], [alreadyLoaded]);
    expect(replaced).toHaveLength(1);
    expect(replaced[0].parts[1]).toEqual(alreadyLoaded.parts[1]);
  });
});
