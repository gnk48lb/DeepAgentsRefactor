"""阶段性进度汇报与 chat_service 的接线（原生 pytest，隔离道）：真实 create_deep_agent + 脚本化假模型 + 生产同款的
AsyncSqliteSaver / SessionStore，驱动真实的 chat_service.process_message。不需要 API Key / Docker / MCP / 网络 / Modal。

  1  慢委派：进度先于最终回复到达，且只有 1 条；快委派：0 条
  2  desktop / 开关关闭 / 没绑定 sink：静默
  3  /stop：延迟期里的待发进度被撤销，不会在中止之后又冒出来
  4  sink 抛异常：最终回复照常，本轮熔断（只试一次）
  5  回归：最终回复为空时，带 tool_calls 的进度句不会被当成最终回复（_finalize_round / _final_text_of）
  6  两个用户并发：各用各的 sink，互不串
自成一体：夹具改写自 smoke_steering.py，不 import 其他 smoke 文件（它们在 import 时会改 sys.modules）。
本文件在 import 时用 sys.modules 桩替换 orchestrator / memory / startup，必须登记在 tests/_lanes.py 的 ISOLATED。
"""
import asyncio
import os
import shutil
import tempfile
import time
import types
from typing import Any

import pytest
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

# ── 桩模块：必须在 import app.services.chat_service 之前安装，避免 import 时需要 API Key / Milvus（同 smoke_steering）──
import app
import app.agents
import app.memory
import app.services


def _stub(pkg, name, **attrs):
    m = types.ModuleType(f"{pkg.__name__}.{name}")
    for k, v in attrs.items():
        setattr(m, k, v)
    import sys
    sys.modules[m.__name__] = m
    setattr(pkg, name, m)
    return m


async def _fake_extract_memory(user_text, *, user_id):
    return None


def _fake_build_initial_messages(user_query, history_messages=None, *, user_id, image_refs=()):
    return [HumanMessage(content=user_query, name="user")]


_stub(app.agents, "orchestrator", build_main_agents=None)
_stub(app.memory, "injector", build_initial_messages=_fake_build_initial_messages)
_stub(app.memory, "extractor", extract_and_store_memory=_fake_extract_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from app import config  # noqa: E402
from app.infra import checkpointer, modal_sandbox, sandbox, session_store  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402
from app.runtime import image_stash, progress, steering  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.utils.identity import owner_identity, resolve_platform_user  # noqa: E402

ID = owner_identity()
U1 = resolve_platform_user("MEMBERAAA0001")
U2 = resolve_platform_user("MEMBERBBB0002")

register_harness_profile(
    "progresschatmodel",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_tools=frozenset({"write_file", "edit_file", "delete", "execute", "ls", "glob", "grep"}),
    ),
)


class ProgressChatModel(BaseChatModel):
    """steps 依次返回（AIMessage / str）；handler(messages) 优先；pauses[i] 是第 i 次调用前先睡多久（秒）。"""
    steps: list[Any] = []
    pauses: list[float] = []
    handler: Any | None = None
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "progresschatmodel"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, *a, **k):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        n, self.idx = self.idx, self.idx + 1
        if n < len(self.pauses) and self.pauses[n]:
            await asyncio.sleep(self.pauses[n])
        out = self.handler(messages) if self.handler is not None else self.steps[min(n, len(self.steps) - 1)]
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        # 每次返回全新对象：同一脚本项复用时不能共用 id，否则 add_messages 会把它当成“替换”而不是“追加”
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy(deep=True, update={"id": None}))])


def task_step(text: str = "", kind: str = "KnowledgeAgent", id_: str = "c1") -> AIMessage:
    content = ([{"type": "text", "text": text}] if text else []) + [
        {"type": "tool_use", "id": id_, "name": "task", "input": {"description": "d", "subagent_type": kind}}]
    return AIMessage(content=content, tool_calls=[{"name": "task", "args": {"description": "d", "subagent_type": kind}, "id": id_, "type": "tool_call"}])


class _Env:
    def __init__(self):
        self.base = tempfile.mkdtemp(prefix="progress_chat_")
        self.saver = None
        self.store = None


@pytest.fixture
async def stack(monkeypatch):
    env = _Env()
    env.saver = await checkpointer.open_checkpointer(os.path.join(env.base, "db", "checkpoints.db"))
    env.store = SessionStore(os.path.join(env.base, "db", "sessions.db"))
    session_store.set_store(env.store)
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "PROGRESS_ENABLED", True)
    monkeypatch.setattr(config, "PROGRESS_DELAY_SECONDS", 0.3)
    monkeypatch.setattr(config, "PROGRESS_MIN_INTERVAL_SECONDS", 0.2)
    monkeypatch.setattr(config, "PROGRESS_MAX_PER_TURN", 2)
    monkeypatch.setattr(modal_sandbox, "interrupt_session_nowait", lambda *a, **k: None)
    monkeypatch.setattr(modal_sandbox, "reset_session", lambda *a, **k: None)
    monkeypatch.setattr(modal_sandbox, "reset_user", lambda *a, **k: 0)
    monkeypatch.setattr(sandbox, "reset_sandbox", lambda: None)
    yield env
    cs._agents, cs._initialized, cs._checkpointer = {}, False, None
    cs._reset_runtime_state()
    image_stash.reset_runtime_state()
    await checkpointer.close_checkpointer(env.saver)
    session_store.close_store()
    env.store.close()
    shutil.rmtree(env.base, ignore_errors=True)


def install(env, main_steps=None, *, main_pauses=(), handler=None, sub_pause=1.0) -> ProgressChatModel:
    """装配与生产 cloud 主图一致的中间件顺序：ToolCallLimit、VisionHydration、Steering、Progress。"""
    sub_model = ProgressChatModel(steps=["子专家汇报"], pauses=[sub_pause] * 8)
    sub = {"name": "KnowledgeAgent", "description": "查资料", "system_prompt": "x", "tools": [], "model": sub_model}
    main = ProgressChatModel(steps=list(main_steps or []), pauses=list(main_pauses), handler=handler)
    agent = create_deep_agent(
        model=main, tools=[], subagents=[sub], checkpointer=env.saver,
        middleware=[
            ToolCallLimitMiddleware(tool_name="task", run_limit=12, exit_behavior="continue"),
            image_stash.build_vision_hydration_middleware(),
            steering.build_steering_middleware(),
            progress.build_progress_middleware(),
        ],
    )
    cs._agents = {"owner": agent, "member": agent}
    cs._initialized, cs._checkpointer = True, env.saver
    return main


async def say(text, identity=ID, sink=None):
    """像接入层那样：绑定 sink → process_message → 解绑。返回 (reply, 返回时刻)。"""
    token = cs.bind_progress_sink(sink) if sink is not None else None
    try:
        reply = await cs.process_message(text, None, identity=identity)
    finally:
        if token is not None:
            cs.reset_progress_sink(token)
    return reply, time.monotonic()


def collector():
    got: list = []

    async def sink(text: str) -> None:
        got.append((time.monotonic(), text))

    return got, sink


async def test_slow_delegation_progress_arrives_before_final_reply(stack):
    install(stack, [task_step("我先查一下资料，稍等。"), "最终回答。"], sub_pause=1.0)
    got, sink = collector()
    reply, t_end = await say("帮我查X", sink=sink)
    assert reply.text == "最终回答。"
    assert [t for _, t in got] == ["我先查一下资料，稍等。"], got
    assert got[0][0] < t_end                                          # 进度先到；wake 返回前已收敛，没有拖到最终回复之后


async def test_template_fallback_when_model_wrote_nothing(stack):
    install(stack, [task_step(""), "最终回答。"], sub_pause=1.0)
    got, sink = collector()
    reply, _ = await say("帮我查X", sink=sink)
    assert reply.text == "最终回答。" and [t for _, t in got] == ["我先查一下资料，稍等。"], got


async def test_quick_delegation_sends_nothing(stack, monkeypatch):
    monkeypatch.setattr(config, "PROGRESS_DELAY_SECONDS", 1.2)
    install(stack, [task_step("我先查一下资料，稍等。"), "最终回答。"], sub_pause=0.05)
    got, sink = collector()
    reply, _ = await say("帮我查X", sink=sink)
    await asyncio.sleep(1.5)                                          # 越过原定到期时间：撤销必须是真的撤销
    assert reply.text == "最终回答。" and got == []


async def test_stale_progress_is_not_sent_while_final_answer_is_written(stack, monkeypatch):
    """委派很快结束、最终回答写了 1.5 秒、延迟 0.8 秒：没有门控的话进度会在写回答期间冒出来。"""
    monkeypatch.setattr(config, "PROGRESS_DELAY_SECONDS", 0.8)
    install(stack, [task_step("我先查一下资料，稍等。"), "最终回答。"], main_pauses=[0, 1.5], sub_pause=0.05)
    got, sink = collector()
    reply, _ = await say("帮我查X", sink=sink)
    assert reply.text == "最终回答。" and got == [], got


@pytest.mark.parametrize("variant", ["desktop", "switch_off", "no_sink"])
async def test_silent_when_inactive(stack, monkeypatch, variant):
    if variant == "desktop":
        monkeypatch.setattr(config, "DEPLOY_MODE", "desktop")
    elif variant == "switch_off":
        monkeypatch.setattr(config, "PROGRESS_ENABLED", False)
    install(stack, [task_step("我先查一下资料，稍等。"), "最终回答。"], sub_pause=1.0)
    got, sink = collector()
    reply, _ = await say("帮我查X", sink=None if variant == "no_sink" else sink)
    assert reply.text == "最终回答。" and got == []                      # 中间件已挂在图上，但 wake 没有创建 channel → 什么都不发


async def test_stop_cancels_pending_progress(stack, monkeypatch):
    monkeypatch.setattr(config, "PROGRESS_DELAY_SECONDS", 2.0)
    install(stack, [task_step("我先查一下资料，稍等。"), "最终回答。"], sub_pause=3.0)
    got, sink = collector()
    token = cs.bind_progress_sink(sink)
    try:
        turn = asyncio.create_task(cs.process_message("帮我查X", None, identity=ID))
    finally:
        cs.reset_progress_sink(token)
    await asyncio.sleep(0.6)                                          # 委派已开始，进度还在延迟期里
    await cs.process_message("/stop", None, identity=ID)
    await asyncio.wait_for(turn, 15)
    await asyncio.sleep(2.5)                                          # 越过原定到期时间
    assert got == [], got


async def test_sink_failure_is_harmless_and_breaks_the_turn(stack):
    install(stack, [task_step("先查资料，稍等。", id_="c1"), task_step("再查路线，稍等。", id_="c2"), "最终回答。"], sub_pause=0.8)
    calls: list = []

    async def bad_sink(text: str) -> None:
        calls.append(text)
        raise RuntimeError("boom")

    reply, _ = await say("帮我查X", sink=bad_sink)
    assert reply.text == "最终回答。"
    assert len(calls) == 1                                            # 熔断：第二次委派不再尝试


async def test_progress_text_is_never_the_final_reply(stack):
    """回归：最终 AIMessage 为空时，旧的取法会倒序找到那条带 tool_calls 的进度句，把它当最终回复发出去。"""
    install(stack, [task_step("我先查一下资料，稍等。"), AIMessage(content="")], sub_pause=0.05)
    reply, _ = await say("帮我查X")
    assert reply.text == "（没有生成回复）", reply.text


async def test_two_users_do_not_cross_talk(stack):
    def handler(messages):                                            # 看到工具结果就收尾，否则委派一次（两个并发的轮共用一个脚本）
        return AIMessage(content="最终回答。") if isinstance(messages[-1], ToolMessage) else task_step("我先查一下资料，稍等。")

    install(stack, handler=handler, sub_pause=1.0)
    got1, sink1 = collector()
    got2, sink2 = collector()
    (r1, _), (r2, _) = await asyncio.gather(say("问题一", identity=U1, sink=sink1), say("问题二", identity=U2, sink=sink2))
    assert r1.text.endswith("最终回答。") and r2.text.endswith("最终回答。")
    assert [t for _, t in got1] == ["我先查一下资料，稍等。"] and [t for _, t in got2] == ["我先查一下资料，稍等。"]
