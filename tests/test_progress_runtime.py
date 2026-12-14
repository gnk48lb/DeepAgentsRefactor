"""阶段性进度汇报的运行时单元测试（app/runtime/progress.py）：sanitize / 模板 / ProgressChannel / 中间件 / 真实主图集成 / 配置。

原生 pytest：不需要 API Key / Docker / MCP / 网络 / Modal。Channel 的时间相关用例用确定性假时钟（不靠真实 sleep 对时序）；
真实主图的集成用例用很小的真实时间（亚秒级），余量取得很宽，Windows 上冷启动慢也不会抖。
"""
import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.middleware import AgentMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError

from app import config
from app.runtime import progress

ROOT = Path(__file__).resolve().parent.parent


# ══════════════════════════════════════════════════════════════════════════════
# 夹具
# ══════════════════════════════════════════════════════════════════════════════

class FakeClock:
    """确定性时钟：sleep(d) 挂起，直到 advance() 越过截止时间。advance 要跳过已被取消的 future（任务被撤销后它还留在 waiters 里）。"""

    def __init__(self):
        self.t = 0.0
        self.waiters: list = []

    def __call__(self) -> float:
        return self.t

    async def sleep(self, d: float) -> None:
        fut = asyncio.get_running_loop().create_future()
        self.waiters.append((self.t + d, fut))
        await fut

    async def advance(self, d: float) -> None:
        self.t += d
        for item in list(self.waiters):
            if item[0] <= self.t + 1e-9:
                self.waiters.remove(item)
                if not item[1].done():
                    item[1].set_result(None)
        for _ in range(8):                      # 让被唤醒的任务跑到下一个挂起点
            await asyncio.sleep(0)


def make_channel(clock: FakeClock, sent: list, **kw) -> progress.ProgressChannel:
    async def sink(text: str) -> None:
        sent.append((clock.t, text))

    params = dict(delay=8.0, min_interval=20.0, max_per_turn=2, max_chars=60)
    params.update(kw)
    return progress.ProgressChannel(sink, clock=clock, sleep=clock.sleep, **params)


# ══════════════════════════════════════════════════════════════════════════════
# sanitize / 模板
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("raw, want", [
    ("我先查一下资料，稍等。", "我先查一下资料，稍等。"),
    ("**我先查一下资料**，稍等。", "我先查一下资料，稍等。"),
    ("- 我先查一下资料，稍等。\n然后再整理成表格", "我先查一下资料，稍等。"),            # 只取首行
    ("1. 我先查一下资料，稍等。", "我先查一下资料，稍等。"),
    ("  我先   查一下   资料  ", "我先 查一下 资料"),                                  # 压缩空白
    ("我先查一下 AI Agent 的最新评测，稍等。", "我先查一下 AI Agent 的最新评测，稍等。"),  # 普通单词 agent 不是内部名
    ("我先查一下 3.14 的含义，稍等。", "我先查一下 3.14 的含义，稍等。"),               # 数字里的点号不算文件名
])
def test_sanitize_ok(raw, want):
    assert progress.sanitize(raw, 60) == want


@pytest.mark.parametrize("raw", [
    "", "   ", "好", "我先写\n```python\nprint(1)\n```",                              # 空 / 太短 / 代码围栏
    "我先看一下 https://example.com 的内容，稍等。", "我先看一下 www.abc.cn 的内容",   # URL
    "我先打开 report.docx 看看，稍等。", "我先看一下 Node.js 的资料，稍等。",            # 像文件名 / 域名
    "我先去 /work/outputs 里找一下", "我先读一下 /skills/x 里的说明",                  # 沙箱路径
    "我先让 KnowledgeAgent 查一下", "我先让 mapagent 查一下", "我先调用 task 工具", "我让 subagent 去查",  # 内部名
    "我先查一下资料，" * 20,                                                         # 超过 max_chars×2：模型跑偏
])
def test_sanitize_rejects(raw):
    assert progress.sanitize(raw, 60) is None


def test_sanitize_truncates_at_sentence_end_or_hard_cut():
    raw = "我先把你给的数据整理一遍，再按月份汇总出结果。接着画一张折线图，最后写成一份简短的说明"
    out = progress.sanitize(raw, 30)
    assert out == "我先把你给的数据整理一遍，再按月份汇总出结果。"                          # 在 30 字内最后一个全角句号处截断
    hard = progress.sanitize("我先把你给的数据整理一遍再按月份汇总出结果接着画一张折线图最后写成说明", 30)
    assert hard is not None and hard.endswith("…") and len(hard) == 30
    assert progress.sanitize("先查！" + "资料" * 14, 30) is not None                      # 句末标点位置 < 8：硬截而不是只剩两个字
    assert progress.sanitize("我先把你给的数据整理一遍！再按月份汇总出结果接着画一张折线图最后写成说明", 18) == "我先把你给的数据整理一遍！"   # 全角叹号也算句末


def test_fallback_text():
    call = lambda kind: {"name": "task", "args": {"description": "d", "subagent_type": kind}, "id": "x"}
    assert progress.fallback_text([call("KnowledgeAgent")]) == "我先查一下资料，稍等。"
    assert progress.fallback_text([call("CodeAgent")]) == "我在云端处理一下数据，可能要一会儿。"
    assert progress.fallback_text([call("MapAgent")]) == "我先查一下地图和天气相关的信息，稍等。"
    assert progress.fallback_text([call("MediaAgent")]) == "我先检索一下资料库，稍等。"
    assert progress.fallback_text([call("MapAgent"), call("KnowledgeAgent")]) == progress.FALLBACK_MULTI
    assert progress.fallback_text([call("KnowledgeAgent"), call("KnowledgeAgent")]) == "我先查一下资料，稍等。"
    assert progress.fallback_text([call("Whatever")]) == progress.FALLBACK_DEFAULT
    assert progress.fallback_text([{"name": "task", "args": None}]) == progress.FALLBACK_DEFAULT
    for text in (*progress.FALLBACK_TEXTS.values(), progress.FALLBACK_MULTI, progress.FALLBACK_DEFAULT):   # 模板自己必须能通过 sanitize
        assert progress.sanitize(text, 60) == text


# ══════════════════════════════════════════════════════════════════════════════
# ProgressChannel
# ══════════════════════════════════════════════════════════════════════════════

async def test_fast_task_is_silent():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    ch.set_delegating(True)
    assert ch.offer("我先查一下资料，稍等。")
    await c.advance(5)                                        # 还没到期
    await ch.aclose()                                         # 委派 5 秒就结束
    await c.advance(10)
    assert sent == []


async def test_slow_task_sends_one_at_due_time():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    ch.set_delegating(True)
    ch.offer("我先查一下资料，稍等。")
    await c.advance(8)
    assert sent == [(8.0, "我先查一下资料，稍等。")]
    await ch.aclose()


async def test_override_replaces_text_without_extending_due():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(5)
    assert ch.offer("B说明")                                   # 覆盖待发槽
    await c.advance(3)                                         # 距第一次 offer 满 8 秒
    assert sent == [(8.0, "B说明")], sent
    await ch.aclose()


async def test_cap_interval_and_dedupe():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent, max_per_turn=2)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    assert not ch.offer("A说明")                                # 与上一条已发相同
    assert ch.offer("B说明")                                    # due = max(8+8, 8+20) = 28
    await c.advance(15)
    assert len(sent) == 1
    await c.advance(5)
    assert [t for _, t in sent] == ["A说明", "B说明"] and sent[1][0] == 28.0
    assert not ch.offer("C说明")                                # 单轮上限
    await ch.aclose()


async def test_max_per_turn_zero_means_off():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent, max_per_turn=0)
    assert not ch.offer("我先查一下资料，稍等。")
    await ch.aclose()


async def test_gate_holds_until_delegation_starts():
    """门控：到期时主管在调模型（门关着）就扣着；这次模型调用返回新的委派 → 放行并发出最新文案。"""
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(2)
    ch.set_delegating(False)                                   # 委派结束，主管开始想下一步
    await c.advance(8)                                         # t=10，已过期，但门关着
    assert sent == []
    ch.offer("B说明")                                           # 下一步又是委派：换文案
    ch.set_delegating(True)
    await c.advance(0)
    assert sent == [(10.0, "B说明")], sent
    await ch.aclose()


async def test_stale_progress_is_cancelled_when_final_answer_follows():
    """工具 5 秒返回、最终回答写了 4 秒、延迟 8 秒：用户不会在答案前 1 秒收到一句过时的“我先查一下”。"""
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    ch.set_delegating(True)
    ch.offer("我先查一下资料，稍等。")
    await c.advance(5)
    ch.set_delegating(False)                                   # 工具返回，主管开始写最终回答
    await c.advance(4)                                         # t=9，早过了到期时间
    assert sent == []
    ch.cancel_pending()                                        # 中间件在最终回答返回时撤销
    await c.advance(10)
    assert sent == []
    await ch.aclose()


async def test_cancel_pending_allows_new_offers_later():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    ch.set_delegating(True)
    ch.offer("A说明")
    ch.cancel_pending()
    await c.advance(20)
    assert sent == []
    assert ch.offer("B说明")
    await c.advance(8)
    assert [t for _, t in sent] == ["B说明"]
    await ch.aclose()


async def test_sink_exception_is_swallowed_and_breaks_the_turn(capsys):
    c = FakeClock()
    calls = []

    class FakePushError(Exception):
        kind = "permanent"

    async def bad(text):
        calls.append(text)
        raise FakePushError("boom")

    ch = progress.ProgressChannel(bad, delay=8, min_interval=20, max_per_turn=2, max_chars=60, session_id="abcdef123456", clock=c, sleep=c.sleep)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    assert calls == ["A说明"]
    assert not ch.offer("B说明")                                 # 熔断：本轮不再尝试
    out = capsys.readouterr().out
    assert "FakePushError/permanent" in out and "abcdef12" in out and "A说明" not in out, out    # 日志带 kind 与会话前 8 位，不带正文
    await ch.aclose()


async def test_close_cancel_true_does_not_wait_for_inflight():
    c, sent = FakeClock(), []
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(text):
        started.set()
        await release.wait()
        sent.append(text)

    ch = progress.ProgressChannel(slow, delay=8, min_interval=20, max_per_turn=2, max_chars=60, clock=c, sleep=c.sleep)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    await started.wait()
    t0 = asyncio.get_running_loop().time()
    await ch.aclose(cancel=True)
    assert asyncio.get_running_loop().time() - t0 < 0.5
    await asyncio.sleep(0.05)
    assert sent == []


async def test_close_drains_inflight_so_progress_lands_before_final_reply():
    c, sent = FakeClock(), []
    started = asyncio.Event()

    async def slowish(text):
        started.set()
        await asyncio.sleep(0.1)
        sent.append(text)

    ch = progress.ProgressChannel(slowish, delay=8, min_interval=20, max_per_turn=2, max_chars=60, clock=c, sleep=c.sleep)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    await started.wait()
    await ch.aclose(cancel=False)
    assert sent == ["A说明"]


async def test_drain_timeout_cancels_hanging_push():
    c, sent = FakeClock(), []
    started = asyncio.Event()

    async def hang(text):
        started.set()
        await asyncio.sleep(10)
        sent.append(text)

    ch = progress.ProgressChannel(hang, delay=8, min_interval=20, max_per_turn=2, max_chars=60, drain_timeout=0.2, clock=c, sleep=c.sleep)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    await started.wait()
    t0 = asyncio.get_running_loop().time()
    await ch.aclose(cancel=False)
    assert 0.15 < asyncio.get_running_loop().time() - t0 < 1.5
    await asyncio.sleep(0.05)
    assert sent == []


async def test_closer_cancelled_during_drain_does_not_orphan_inflight():
    """aclose 正在等在途推送时，调用方被 /stop 取消：在途那条必须一起被取消，不能变成孤儿继续发出去。"""
    c, sent = FakeClock(), []
    started = asyncio.Event()

    async def slow(text):
        started.set()
        await asyncio.sleep(0.5)
        sent.append(text)

    ch = progress.ProgressChannel(slow, delay=8, min_interval=20, max_per_turn=2, max_chars=60, drain_timeout=3.0, clock=c, sleep=c.sleep)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    await started.wait()
    closer = asyncio.create_task(ch.aclose(cancel=False))
    await asyncio.sleep(0.05)
    closer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closer
    await asyncio.sleep(0.7)
    assert sent == []


async def test_offer_while_inflight_is_tracked_and_cancelled_on_close():
    """在途推送期间又 offer：新排的任务也要被 aclose 撤销，在途那条照样被等。"""
    c, sent = FakeClock(), []
    started = asyncio.Event()

    async def slowish(text):
        started.set()
        await asyncio.sleep(0.1)
        sent.append(text)

    ch = progress.ProgressChannel(slowish, delay=8, min_interval=20, max_per_turn=3, max_chars=60, clock=c, sleep=c.sleep)
    ch.set_delegating(True)
    ch.offer("A说明")
    await c.advance(8)
    await started.wait()
    assert ch.offer("B说明")                                      # 在途期间排上的第二条
    await ch.aclose(cancel=False)
    assert sent == ["A说明"]
    await c.advance(60)
    assert sent == ["A说明"]


async def test_close_inside_cancelled_task_is_safe():
    """模拟 wake 的 finally：外层 task 被 /stop 取消后，finally 里仍能安全 aclose(cancel=True)。"""
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)

    async def turn():
        try:
            ch.set_delegating(True)
            ch.offer("A说明")
            await asyncio.sleep(10)
        finally:
            await ch.aclose(cancel=True)

    t = asyncio.create_task(turn())
    await asyncio.sleep(0.01)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    await c.advance(20)
    assert sent == []


async def test_closed_channel_rejects_offers():
    c, sent = FakeClock(), []
    ch = make_channel(c, sent)
    await ch.aclose()
    assert not ch.offer("A说明")


# ══════════════════════════════════════════════════════════════════════════════
# contextvars
# ══════════════════════════════════════════════════════════════════════════════

async def test_begin_without_sink_is_noop_and_end_is_tolerant():
    assert progress.current_sink() is None
    assert progress.begin("sid") == (None, None)
    progress.end(None)                                          # 不抛
    assert progress.current() is None


async def test_begin_reads_config_at_call_time(monkeypatch):
    async def sink(text):
        pass

    token = progress.bind_sink(sink)
    try:
        monkeypatch.setattr(config, "PROGRESS_DELAY_SECONDS", 3)
        monkeypatch.setattr(config, "PROGRESS_MAX_PER_TURN", 1)
        ch, tok = progress.begin("abcdef123456")
        try:
            assert ch is progress.current() and ch.delay == 3.0 and ch.max_per_turn == 1 and ch.session_id == "abcdef123456"
        finally:
            await ch.aclose()
            progress.end(tok)
        assert progress.current() is None
    finally:
        progress.reset_sink(token)
    assert progress.current_sink() is None


async def test_sinks_do_not_leak_between_concurrent_tasks():
    seen = {}

    async def run(name):
        async def sink(text):
            pass
        token = progress.bind_sink(sink)
        try:
            await asyncio.sleep(0.01)
            seen[name] = progress.current_sink() is sink
        finally:
            progress.reset_sink(token)

    await asyncio.gather(run("a"), run("b"))
    assert seen == {"a": True, "b": True} and progress.current_sink() is None


# ══════════════════════════════════════════════════════════════════════════════
# 中间件（单元：假 handler）
# ══════════════════════════════════════════════════════════════════════════════

def _task_ai(text, kinds=("KnowledgeAgent",)):
    calls = [{"name": "task", "args": {"description": "d", "subagent_type": k}, "id": f"c{i}", "type": "tool_call"} for i, k in enumerate(kinds)]
    content = [{"type": "thinking", "thinking": "内部推理不该外泄", "signature": "x"}]
    if text:
        content.append({"type": "text", "text": text})
    return AIMessage(content=content, tool_calls=calls)


class _Resp:
    def __init__(self, *messages):
        self.result = list(messages)


async def _drive(mw, ai_or_resp, channel):
    """在已绑定 channel 的上下文里让中间件处理一次“模型响应”，返回 handler 的原始响应。"""
    resp = ai_or_resp if hasattr(ai_or_resp, "result") or isinstance(ai_or_resp, AIMessage) else _Resp(ai_or_resp)

    async def handler(request):
        return resp

    out = await mw.awrap_model_call(object(), handler)
    assert out is resp                                          # 永远原样返回
    return out


@pytest.fixture
def bound_channel(monkeypatch):
    """绑定一个假 sink 与 channel（假时钟）。返回 (channel, sent, clock)。"""
    clock, sent = FakeClock(), []
    ch = make_channel(clock, sent)
    token = progress._channel.set(ch)
    yield ch, sent, clock
    progress._channel.reset(token)


async def test_middleware_noop_without_channel():
    mw = progress.build_progress_middleware()
    assert progress.current() is None
    await _drive(mw, _task_ai("我先查一下资料，稍等。"), None)   # 不抛、原样返回


async def test_middleware_model_text_is_used(bound_channel):
    ch, sent, clock = bound_channel
    await _drive(progress.build_progress_middleware(), _task_ai("**我先查一下资料**，稍等。"), ch)
    assert ch._pending == ("我先查一下资料，稍等。", "model")           # thinking 块被忽略，Markdown 被去掉
    assert ch._delegating.is_set()
    await ch.aclose()


async def test_middleware_falls_back_to_template(bound_channel, monkeypatch):
    ch, sent, clock = bound_channel
    mw = progress.build_progress_middleware()
    await _drive(mw, _task_ai("", ("CodeAgent",)), ch)
    assert ch._pending == ("我在云端处理一下数据，可能要一会儿。", "fallback")
    ch.cancel_pending()
    await _drive(mw, _task_ai("我先让 KnowledgeAgent 去查", ("MapAgent",)), ch)       # 不合格 → 模板
    assert ch._pending == ("我先查一下地图和天气相关的信息，稍等。", "fallback")
    ch.cancel_pending()
    monkeypatch.setattr(config, "PROGRESS_FALLBACK_ENABLED", False)
    await _drive(mw, _task_ai("", ("CodeAgent",)), ch)
    assert ch._pending is None and ch._delegating.is_set()                            # 关了兜底：不发，但委派状态照常
    await ch.aclose()


async def test_middleware_ignores_non_task_tools(bound_channel):
    ch, sent, clock = bound_channel
    ai = AIMessage(content="我看看现在几点。", tool_calls=[{"name": "get_current_time", "args": {}, "id": "t1", "type": "tool_call"}])
    await _drive(progress.build_progress_middleware(), ai, ch)
    assert ch._pending is None and not ch._delegating.is_set()
    await ch.aclose()


async def test_middleware_closes_gate_before_each_model_call_and_cancels_on_final(bound_channel):
    ch, sent, clock = bound_channel
    mw = progress.build_progress_middleware()
    await _drive(mw, _task_ai("我先查一下资料，稍等。"), ch)
    assert ch._pending is not None and ch._delegating.is_set()
    seen_gate = []

    async def handler(request):                                  # 模型调用期间：门必须是关的
        seen_gate.append(ch._delegating.is_set())
        return _Resp(AIMessage(content="这是最终回答。"))

    await mw.awrap_model_call(object(), handler)
    assert seen_gate == [False]
    assert ch._pending is None                                   # 最终回答 → 撤销扣着的进度
    await ch.aclose()


async def test_middleware_without_new_text_drops_stale_pending(bound_channel, monkeypatch):
    ch, sent, clock = bound_channel
    mw = progress.build_progress_middleware()
    await _drive(mw, _task_ai("我先查一下资料，稍等。"), ch)
    monkeypatch.setattr(config, "PROGRESS_FALLBACK_ENABLED", False)
    await _drive(mw, _task_ai("", ("CodeAgent",)), ch)           # 第二次委派没写文案、也没有兜底
    assert ch._pending is None
    await ch.aclose()


async def test_middleware_handles_all_response_shapes(bound_channel):
    ch, sent, clock = bound_channel
    mw = progress.build_progress_middleware()

    class Extended:
        def __init__(self, inner):
            self.model_response = inner

    await _drive(mw, _task_ai("我先查一下资料，稍等。"), ch)                                  # ModelResponse 形状
    ch.cancel_pending()
    ai = _task_ai("我再查一下路线，稍等。")
    await mw.awrap_model_call(object(), _const(ai))                                          # 直接返回 AIMessage
    assert ch._pending == ("我再查一下路线，稍等。", "model")
    ch.cancel_pending()
    await mw.awrap_model_call(object(), _const(Extended(_Resp(_task_ai("我换个办法查，稍等。")))))   # ExtendedModelResponse 形状
    assert ch._pending == ("我换个办法查，稍等。", "model")
    await mw.awrap_model_call(object(), _const(object()))                                    # 认不出的形状：不抛
    await ch.aclose()


def _const(value):
    async def handler(request):
        return value
    return handler


async def test_middleware_never_raises_into_the_graph(bound_channel, monkeypatch):
    ch, sent, clock = bound_channel
    monkeypatch.setattr(progress, "_observe", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    resp = _Resp(_task_ai("我先查一下资料，稍等。"))
    out = await progress.build_progress_middleware().awrap_model_call(object(), _const(resp))
    assert out is resp
    await ch.aclose()


def test_middleware_only_defines_awrap_model_call():
    """不实现 before_model / after_model（会给主图每次循环多加图节点、吃递归步数）；也不需要同步版本。"""
    cls = progress.ProgressMiddleware
    for hook in ("before_model", "abefore_model", "after_model", "aafter_model", "wrap_model_call"):
        assert getattr(cls, hook) is getattr(AgentMiddleware, hook), f"{hook} 不应被覆写"
    assert cls.awrap_model_call is not AgentMiddleware.awrap_model_call


# ══════════════════════════════════════════════════════════════════════════════
# 真实 create_deep_agent 主图 + 脚本化假模型
# ══════════════════════════════════════════════════════════════════════════════

register_harness_profile(
    "progressscriptedmodel",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_tools=frozenset({"write_file", "edit_file", "delete", "execute", "ls", "glob", "grep"}),
    ),
)


class ProgressScriptedModel(BaseChatModel):
    """steps 依次返回（AIMessage 或 str）；pauses[i] 是第 i 次调用前先睡多久（秒）。只用 ainvoke，所以只实现 _agenerate。"""
    steps: list[Any] = []
    pauses: list[float] = []
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "progress-scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *a, **k):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        i, self.idx = self.idx, self.idx + 1
        if i < len(self.pauses) and self.pauses[i]:
            await asyncio.sleep(self.pauses[i])
        step = self.steps[i]
        if isinstance(step, str):
            step = AIMessage(content=step)
        return ChatResult(generations=[ChatGeneration(message=step)])


def _task_step(i, text="", kind="KnowledgeAgent"):
    content = ([{"type": "text", "text": text}] if text else []) + [
        {"type": "tool_use", "id": f"c{i}", "name": "task", "input": {"description": f"d{i}", "subagent_type": kind}}]
    return AIMessage(content=content, tool_calls=[{"name": "task", "args": {"description": f"d{i}", "subagent_type": kind}, "id": f"c{i}", "type": "tool_call"}])


def _graph(main_steps, main_pauses, sub_pause, extra_middleware, n_sub_calls=None):
    sub_model = ProgressScriptedModel(steps=["子专家汇报"] * (n_sub_calls or len(main_steps)), pauses=[sub_pause] * (n_sub_calls or len(main_steps)))
    sub = {"name": "KnowledgeAgent", "description": "查资料", "system_prompt": "x", "tools": [], "model": sub_model}
    main = ProgressScriptedModel(steps=main_steps, pauses=main_pauses)
    mws = [ToolCallLimitMiddleware(tool_name="task", run_limit=12, exit_behavior="continue"), *extra_middleware]
    return create_deep_agent(model=main, tools=[], system_prompt="x", subagents=[sub], middleware=mws)


async def _run_turn(main_steps, main_pauses, sub_pause, *, delay=0.3, min_interval=5, fallback=True, monkeypatch=None):
    """真实图 + 真实时间的一轮：返回 [(事件, 相对秒数, 文本)…]。"""
    import time
    log, t0 = [], time.monotonic()

    async def sink(text):
        log.append(("progress", round(time.monotonic() - t0, 2), text))

    if monkeypatch is not None:
        monkeypatch.setattr(config, "PROGRESS_FALLBACK_ENABLED", fallback)
    token = progress.bind_sink(sink)
    try:
        ch = progress.ProgressChannel(sink, delay=delay, min_interval=min_interval, max_per_turn=3, max_chars=60)
        ctok = progress._channel.set(ch)
        try:
            agent = _graph(main_steps, main_pauses, sub_pause, [progress.build_progress_middleware()])
            await agent.ainvoke({"messages": [HumanMessage(content="查X", name="user")]})
        finally:
            await ch.aclose()
            progress._channel.reset(ctok)
    finally:
        progress.reset_sink(token)
    log.append(("final", round(time.monotonic() - t0, 2), ""))
    return log


async def test_graph_fast_delegation_sends_nothing(monkeypatch):
    log = await _run_turn([_task_step(0, "我先查一下资料，稍等。"), "最终回答。"], [0, 0], sub_pause=0.05, delay=1.5, monkeypatch=monkeypatch)
    assert [e[0] for e in log] == ["final"], log


async def test_graph_slow_delegation_sends_one_before_final(monkeypatch):
    log = await _run_turn([_task_step(0, "我先查一下资料，稍等。"), "最终回答。"], [0, 0], sub_pause=1.0, delay=0.3, monkeypatch=monkeypatch)
    assert [e[0] for e in log] == ["progress", "final"], log
    assert log[0][2] == "我先查一下资料，稍等。" and log[0][1] < log[1][1]


async def test_graph_template_fallback_when_model_wrote_nothing(monkeypatch):
    log = await _run_turn([_task_step(0, ""), "最终回答。"], [0, 0], sub_pause=1.0, delay=0.3, monkeypatch=monkeypatch)
    assert [e[0] for e in log] == ["progress", "final"] and log[0][2] == "我先查一下资料，稍等。", log
    log = await _run_turn([_task_step(0, ""), "最终回答。"], [0, 0], sub_pause=1.0, delay=0.3, fallback=False, monkeypatch=monkeypatch)
    assert [e[0] for e in log] == ["final"], log


async def test_graph_no_stale_progress_while_final_answer_is_being_written(monkeypatch):
    """委派很快结束、最终回答写了 1.2 秒、延迟 0.6 秒：没有门控的话进度会在写回答期间（0.6 秒）冒出来。"""
    log = await _run_turn([_task_step(0, "我先查一下资料，稍等。"), "最终回答。"], [0, 1.2], sub_pause=0.05, delay=0.6, monkeypatch=monkeypatch)
    assert [e[0] for e in log] == ["final"], log


async def test_graph_chain_of_short_tasks_still_gets_one_message(monkeypatch):
    """连续两个各 0.8 秒的委派（每个都短于 1.2 秒的延迟）：整轮 1.6 秒以上，用户应当听到一声，而且是第二次委派的文案。"""
    steps = [_task_step(0, "先查资料，稍等。"), _task_step(1, "再查路线，稍等。"), "最终回答。"]
    log = await _run_turn(steps, [0, 0.1, 0], sub_pause=0.8, delay=1.2, monkeypatch=monkeypatch)
    kinds = [e[0] for e in log]
    assert kinds == ["progress", "final"], log
    assert log[0][2] == "再查路线，稍等。", log


async def test_graph_never_adds_nodes_or_recursion_steps():
    """回归：进度中间件不得给主图增加节点 / 步数（before_model + after_model 会让每次委派 4 步变 6 步，撞上 AGENT_RECURSION_LIMIT=60）。"""
    base = _graph(["最终"], [0], 0, [], n_sub_calls=1)
    with_progress = _graph(["最终"], [0], 0, [progress.build_progress_middleware()], n_sub_calls=1)
    assert set(with_progress.get_graph().nodes) == set(base.get_graph().nodes)
    assert not [n for n in with_progress.get_graph().nodes if n.startswith("ProgressMiddleware")]

    async def min_limit(extra, n_tasks):
        for lim in range(3, 120):
            steps = [_task_step(i) for i in range(n_tasks)] + ["最终"]
            agent = _graph(steps, [0] * len(steps), 0, extra, n_sub_calls=n_tasks)
            try:
                await agent.ainvoke({"messages": [HumanMessage(content="q", name="user")]}, {"recursion_limit": lim})
                return lim
            except GraphRecursionError:
                continue
        raise AssertionError("找不到最小 recursion_limit")

    for n in (1, 4):
        assert await min_limit([progress.build_progress_middleware()], n) == await min_limit([], n)


# ══════════════════════════════════════════════════════════════════════════════
# 配置：默认值 / 夹紧 / 回落（子进程里把变量置成空串而不是 pop：子进程里的 load_dotenv 会把缺失的变量从 .env 补回来）
# ══════════════════════════════════════════════════════════════════════════════

_NAMES = ("PROGRESS_ENABLED", "PROGRESS_FALLBACK_ENABLED", "PROGRESS_DELAY_SECONDS", "PROGRESS_MIN_INTERVAL_SECONDS",
          "PROGRESS_MAX_PER_TURN", "PROGRESS_MAX_CHARS")


def _config_in_subprocess(**overrides) -> dict:
    env = {**os.environ, "DEPLOY_MODE": "cloud", **{n: "" for n in _NAMES}, **overrides}
    code = ("import json; from app import config; "
            "print(json.dumps({n: getattr(config, n) for n in %r} | {'active': config.progress_active()}))" % (_NAMES,))
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=True)
    import json
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_config_defaults():
    got = _config_in_subprocess()
    assert got == {"PROGRESS_ENABLED": True, "PROGRESS_FALLBACK_ENABLED": True, "PROGRESS_DELAY_SECONDS": 8,
                   "PROGRESS_MIN_INTERVAL_SECONDS": 20, "PROGRESS_MAX_PER_TURN": 2, "PROGRESS_MAX_CHARS": 60, "active": True}


def test_config_clamps_and_falls_back():
    got = _config_in_subprocess(PROGRESS_DELAY_SECONDS="999", PROGRESS_MIN_INTERVAL_SECONDS="1", PROGRESS_MAX_PER_TURN="9",
                                PROGRESS_MAX_CHARS="abc", PROGRESS_ENABLED="false")
    assert got["PROGRESS_DELAY_SECONDS"] == 60 and got["PROGRESS_MIN_INTERVAL_SECONDS"] == 5
    assert got["PROGRESS_MAX_PER_TURN"] == 3 and got["PROGRESS_MAX_CHARS"] == 60            # 非法值回落默认
    assert got["PROGRESS_ENABLED"] is False and got["active"] is False
    assert _config_in_subprocess(PROGRESS_DELAY_SECONDS="-3")["PROGRESS_DELAY_SECONDS"] == 0
    assert _config_in_subprocess(PROGRESS_MAX_PER_TURN="-1")["PROGRESS_MAX_PER_TURN"] == 0


def test_progress_active_requires_cloud(monkeypatch):
    monkeypatch.setattr(config, "PROGRESS_ENABLED", True)
    monkeypatch.setattr(config, "DEPLOY_MODE", "desktop")
    assert config.progress_active() is False
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    assert config.progress_active() is True
    monkeypatch.setattr(config, "PROGRESS_ENABLED", False)
    assert config.progress_active() is False
