"""失败回合如实承接（原生 pytest，隔离道）：真实 create_deep_agent + AsyncSqliteSaver + SessionStore + 假模型。

覆盖：
  1  单专家超时：下一轮收到 <previous_turn_status> + 带真实原因的 error ToolMessage（不含 another message came in），
     且补镜像进 sessions.db 的 expert_report status=error
  2  并行委派一完成一超时：已完成结果原样保留（含 id、不重复），未完成的补真实超时原因
  3  /stop：区分 user_stop 措辞（用户发送 /stop 主动中止，不是被本条新消息打断）
  4  超时期间插话、之后接管（cloud + STEERING_ENABLED）：followup seq < turn_failed seq 仍如实注入
  5  失败后 /reset 不注入
  6  成功回合之后不注入
  7  上一轮失败但无悬空 tool_calls（报错发生在模型阶段）：仍注入背景块且不泄露异常原文
  8  边界事件判定：process_restart 触发注入；非 process_restart 的 turn_abandoned 与 no_pending_approval 跳过
  9  内部异常降级：get_last_events / aget_state 抛错不挡住本轮
  10 文案映射全覆盖 + 多模态 list content 兼容性
本文件在 import 时用 sys.modules 桩替换 orchestrator / memory / startup，登记在 tests/_lanes.py 的 ISOLATED。
"""

import asyncio
import sys
import types
from typing import Any

import pytest
from deepagents import CompiledSubAgent, create_deep_agent
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

import app
import app.agents
import app.memory
import app.services


def _stub(pkg, name, **attrs):
    mod = types.ModuleType(f"{pkg.__name__}.{name}")
    mod.__dict__.update(attrs)
    sys.modules[mod.__name__] = mod
    setattr(pkg, name, mod)
    return mod


async def _no_memory(*_args, **_kwargs):
    return None


_stub(app.agents, "orchestrator", build_main_agents=None)
_stub(app.memory, "injector", build_initial_messages=lambda q, *a, **k: [HumanMessage(content=q)])
_stub(app.memory, "extractor", extract_and_store_memory=_no_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from app import config  # noqa: E402
from app.infra import checkpointer, modal_sandbox, session_store  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402
from app.services import chat_round  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.utils.identity import owner_identity  # noqa: E402

OWNER_ID = owner_identity()


class _ScriptedModel(BaseChatModel):
    script: list
    idx: int = 0
    seen: list[list[Any]] = []
    fail_with: BaseException | None = None
    fail_on_call: int | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        call_no = self.idx
        self.idx += 1
        self.seen.append(list(messages))
        if self.fail_with is not None and (self.fail_on_call is None or call_no == self.fail_on_call):
            raise self.fail_with
        msg = self.script[min(call_no, len(self.script) - 1)]
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _tc(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


@pytest.fixture
async def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AGENT_TURN_TIMEOUT_SECONDS", 2)
    monkeypatch.setattr(config, "DEPLOY_MODE", "desktop")
    monkeypatch.setattr(config, "STEERING_ENABLED", True)
    monkeypatch.setattr(config, "QQ_FILE_ENABLED", False)
    monkeypatch.setattr(config, "SCHEDULER_ENABLED", False)
    monkeypatch.setattr(modal_sandbox, "interrupt_session_nowait", lambda *_a, **_k: None)

    saver = await checkpointer.open_checkpointer(str(tmp_path / "checkpoints.db"))
    store = SessionStore(str(tmp_path / "sessions.db"))
    session_store.set_store(store)
    cs.chat_state._checkpointer = saver
    cs.chat_state._initialized = True
    try:
        yield types.SimpleNamespace(saver=saver, store=store)
    finally:
        cs.chat_state._agents = {}
        cs.chat_state._initialized = False
        cs.chat_state._checkpointer = None
        cs._reset_runtime_state()
        await checkpointer.close_checkpointer(saver)
        session_store.close_store()


def _install(env, supervisor: _ScriptedModel, subagents: list | None = None):
    agent = create_deep_agent(model=supervisor, checkpointer=env.saver, subagents=subagents or [])
    cs.chat_state._agents = {"owner": agent, "member": agent}
    return agent


def _make_expert(script: list, tools: list):
    return create_agent(_ScriptedModel(script=script, seen=[]), tools=tools)


def _msg_summary(messages: list[Any]) -> list[tuple[str, str, str, str]]:
    return [
        (
            m.type,
            str(getattr(m, "tool_call_id", "")),
            str(getattr(m, "status", "")),
            str(getattr(m, "content", "")),
        )
        for m in messages
        if m.type != "system"
    ]


async def test_single_expert_timeout_reports_real_reason_and_status(env):
    @tool
    async def slow_step() -> str:
        """slow"""
        await asyncio.sleep(30)
        return "unreachable"

    expert = _make_expert(
        [AIMessage(content="", tool_calls=[_tc("slow_step", {}, "s1")]), AIMessage(content="done")],
        [slow_step],
    )
    supervisor = _ScriptedModel(
        seen=[],
        script=[
            AIMessage(
                content="", tool_calls=[_tc("task", {"subagent_type": "FileAgent", "description": "转 md"}, "t1")]
            ),
            AIMessage(content="知道了"),
        ],
    )
    _install(env, supervisor, [CompiledSubAgent(name="FileAgent", description="f", runnable=expert)])

    first = await cs.process_message("把 a.pdf 转成 md", identity=OWNER_ID)
    assert first is not None and ("超时" in first.text or "分钟" in first.text)
    sid = cs.get_active_session_id(user_id="owner")

    second = await cs.process_message("刚才为什么没做完？", identity=OWNER_ID)
    assert second is not None and second.text == "知道了"

    seen_msgs = _msg_summary(supervisor.seen[-1])
    tool_msgs = [m for m in seen_msgs if m[0] == "tool" and m[1] == "t1"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0][2] == "error"
    assert "整轮超时被中止（超过 2 秒）" in tool_msgs[0][3]
    assert "another message came in" not in tool_msgs[0][3]

    last_human = [m for m in seen_msgs if m[0] == "human"][-1][3]
    assert "<previous_turn_status>" in last_human
    assert "整轮超时被中止（超过 2 秒）" in last_human
    assert "不是用户打断" in last_human
    assert "仅作背景" in last_human
    assert last_human.endswith("刚才为什么没做完？")

    reports = env.store.get_events(sid, types=["expert_report"])
    assert len(reports) == 1
    assert reports[0].payload["status"] == "error"
    assert "整轮超时被中止（超过 2 秒）" in reports[0].payload["text"]
    assert "another message came in" not in reports[0].payload["text"]


async def test_parallel_one_done_one_timeout_preserves_completed_result(env):
    done_event = asyncio.Event()

    @tool
    async def fast_tool() -> str:
        """fast"""
        done_event.set()
        return "FAST_EXPERT_RESULT_OK"

    @tool
    async def slow_tool() -> str:
        """slow"""
        await done_event.wait()
        await asyncio.sleep(30)
        return "unreachable"

    fast_expert = _make_expert(
        [AIMessage(content="", tool_calls=[_tc("fast_tool", {}, "f1")]), AIMessage(content="FAST_EXPERT_RESULT_OK")],
        [fast_tool],
    )
    slow_expert = _make_expert(
        [AIMessage(content="", tool_calls=[_tc("slow_tool", {}, "s1")]), AIMessage(content="unreachable")],
        [slow_tool],
    )
    supervisor = _ScriptedModel(
        seen=[],
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    _tc("task", {"subagent_type": "FastAgent", "description": "快任务"}, "t_fast"),
                    _tc("task", {"subagent_type": "SlowAgent", "description": "慢任务"}, "t_slow"),
                ],
            ),
            AIMessage(content="收到"),
        ],
    )
    _install(
        env,
        supervisor,
        [
            CompiledSubAgent(name="FastAgent", description="fast", runnable=fast_expert),
            CompiledSubAgent(name="SlowAgent", description="slow", runnable=slow_expert),
        ],
    )

    await cs.process_message("并行跑两个专家", identity=OWNER_ID)
    await cs.process_message("看看结果", identity=OWNER_ID)

    seen_msgs = _msg_summary(supervisor.seen[-1])
    tool_msgs = [m for m in seen_msgs if m[0] == "tool"]
    assert [m[1] for m in tool_msgs] == ["t_fast", "t_slow"]
    assert "FAST_EXPERT_RESULT_OK" in tool_msgs[0][3]
    assert tool_msgs[0][2] != "error"
    assert tool_msgs[1][2] == "error"
    assert "整轮超时被中止（超过 2 秒）" in tool_msgs[1][3]
    assert all("another message came in" not in m[3] for m in tool_msgs)


async def test_user_stop_wording_distinguishes_stop_command(env):
    started = asyncio.Event()

    @tool
    async def hang() -> str:
        """hang"""
        started.set()
        await asyncio.sleep(30)
        return "unreachable"

    expert = _make_expert(
        [AIMessage(content="", tool_calls=[_tc("hang", {}, "h1")]), AIMessage(content="unreachable")],
        [hang],
    )
    supervisor = _ScriptedModel(
        seen=[],
        script=[
            AIMessage(
                content="", tool_calls=[_tc("task", {"subagent_type": "WorkAgent", "description": "做事"}, "t1")]
            ),
            AIMessage(content="明白"),
        ],
    )
    _install(env, supervisor, [CompiledSubAgent(name="WorkAgent", description="w", runnable=expert)])

    turn = asyncio.create_task(cs.process_message("开始做事", identity=OWNER_ID))
    await asyncio.wait_for(started.wait(), timeout=5)
    stop_reply = await cs.process_message("/stop", identity=OWNER_ID)
    original = await turn
    assert original is None and stop_reply is not None and "已中止" in stop_reply.text

    await cs.process_message("继续", identity=OWNER_ID)
    seen_msgs = _msg_summary(supervisor.seen[-1])
    tool_msgs = [m for m in seen_msgs if m[0] == "tool" and m[1] == "t1"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0][2] == "error"
    assert "用户发送 /stop 中止" in tool_msgs[0][3]
    assert "another message came in" not in tool_msgs[0][3]

    last_human = [m for m in seen_msgs if m[0] == "human"][-1][3]
    assert "<previous_turn_status>" in last_human
    assert "由用户发送 /stop 主动中止，不是被本条新消息打断" in last_human


async def test_steering_followup_queued_before_timeout_gets_context(env, monkeypatch):
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "STEERING_ENABLED", True)
    started = asyncio.Event()

    @tool
    async def hang() -> str:
        """hang"""
        started.set()
        await asyncio.sleep(30)
        return "unreachable"

    expert = _make_expert(
        [AIMessage(content="", tool_calls=[_tc("hang", {}, "h1")]), AIMessage(content="unreachable")],
        [hang],
    )
    supervisor = _ScriptedModel(
        seen=[],
        script=[
            AIMessage(
                content="", tool_calls=[_tc("task", {"subagent_type": "WorkAgent", "description": "慢活"}, "t1")]
            ),
            AIMessage(content="接管完成"),
        ],
    )
    _install(env, supervisor, [CompiledSubAgent(name="WorkAgent", description="w", runnable=expert)])

    first_task = asyncio.create_task(cs.process_message("先做慢活", identity=OWNER_ID))
    await asyncio.wait_for(started.wait(), timeout=5)
    followup_task = asyncio.create_task(cs.process_message("补一句要求", identity=OWNER_ID))
    # 确保补充消息在超时前已经写入 user_message 事件（seq < turn_failed.seq）
    sid = cs.get_active_session_id(user_id="owner")
    for _ in range(50):
        if len(env.store.get_events(sid, types=["user_message"])) >= 2:
            break
        await asyncio.sleep(0.02)

    await first_task
    followup_reply = await followup_task
    assert followup_reply is not None and followup_reply.text == "接管完成"

    user_seqs = [e.seq for e in env.store.get_events(sid, types=["user_message"])]
    failed_seqs = [e.seq for e in env.store.get_events(sid, types=["turn_failed"])]
    assert len(user_seqs) == 2 and len(failed_seqs) == 1
    assert user_seqs[1] < failed_seqs[0]

    seen_msgs = _msg_summary(supervisor.seen[-1])
    tool_msgs = [m for m in seen_msgs if m[0] == "tool" and m[1] == "t1"]
    assert len(tool_msgs) == 1 and "整轮超时被中止（超过 2 秒）" in tool_msgs[0][3]
    last_human = [m for m in seen_msgs if m[0] == "human"][-1][3]
    assert "<previous_turn_status>" in last_human and last_human.endswith("补一句要求")


async def test_no_injection_after_reset_or_success(env):
    supervisor = _ScriptedModel(
        seen=[],
        script=[AIMessage(content="第一轮成功"), AIMessage(content="第二轮成功"), AIMessage(content="重置后成功")],
    )
    _install(env, supervisor)

    await cs.process_message("你好", identity=OWNER_ID)
    await cs.process_message("再来一句", identity=OWNER_ID)
    assert "<previous_turn_status>" not in _msg_summary(supervisor.seen[-1])[-1][3]

    sid = cs.get_active_session_id(user_id="owner")
    env.store.emit_event(sid, "turn_failed", {"reason": "timeout", "detail": "超过 2 秒"})
    await cs.process_message("/reset", identity=OWNER_ID)
    await cs.process_message("重置后首条", identity=OWNER_ID)
    assert "<previous_turn_status>" not in _msg_summary(supervisor.seen[-1])[-1][3]


async def test_failure_without_tool_calls_still_injects_without_leaking_exception(env):
    supervisor = _ScriptedModel(
        seen=[],
        script=[AIMessage(content="恢复了")],
        fail_with=RuntimeError("SECRET_DB_PASSWORD_XYZ"),
        fail_on_call=0,
    )
    _install(env, supervisor)

    first = await cs.process_message("第一句", identity=OWNER_ID)
    assert first is not None and "出了点问题" in first.text
    supervisor.fail_with = None
    second = await cs.process_message("第二句", identity=OWNER_ID)
    assert second is not None and second.text == "恢复了"

    seen_msgs = _msg_summary(supervisor.seen[-1])
    assert not any(m[0] == "tool" for m in seen_msgs)
    last_human = seen_msgs[-1][3]
    assert "<previous_turn_status>" in last_human
    assert "原因：内部出错。" in last_human
    assert "SECRET_DB_PASSWORD_XYZ" not in last_human


async def test_boundary_event_filtering_rules(env):
    sid = cs.get_active_session_id(user_id="owner")
    env.store.emit_event(sid, "assistant_message", {"text": "ok"})
    env.store.emit_event(sid, "turn_failed", {"reason": "no_pending_approval", "detail": "Y"})
    env.store.emit_event(sid, "turn_abandoned", {"reason": "earlier_event_failed", "event_seq": 1})
    assert chat_round._previous_turn_failure(sid) is None

    env.store.emit_event(sid, "turn_abandoned", {"reason": "process_restart", "event_seq": 2})
    ev = chat_round._previous_turn_failure(sid)
    assert ev is not None and ev.type == "turn_abandoned" and ev.payload["reason"] == "process_restart"


async def test_attach_previous_turn_context_degrades_on_error(env, monkeypatch):
    def _boom(*_a, **_k):
        raise RuntimeError("db error")

    monkeypatch.setattr(chat_round, "_previous_turn_failure", _boom)
    original = [HumanMessage(content="用户原话")]
    out = await chat_round._attach_previous_turn_context(original, "sid-x", object(), {})
    assert out == original


@pytest.mark.parametrize(
    ("reason", "detail", "expected"),
    [
        ("timeout", "超过 600 秒", "整轮超时被中止（超过 600 秒）"),
        ("timeout", "raw secret error", "整轮超时被中止"),
        ("user_stop", "用户发送 /stop 中止", "用户发送 /stop 中止"),
        ("recursion_limit", "Recursion limit of 60 reached", "步骤超过上限"),
        ("cancelled", "任务被取消", "任务被取消"),
        ("process_restart", "", "服务重启，没处理完"),
        ("error", "ValueError: secret", "内部出错"),
        ("unknown_code", "boom", "内部出错"),
    ],
)
def test_format_previous_turn_reason_uses_fixed_text(reason, detail, expected):
    assert chat_round._format_previous_turn_reason(reason, detail) == expected


async def test_attach_previous_turn_context_handles_multimodal_content(env):
    sid = cs.get_active_session_id(user_id="owner")
    env.store.emit_event(sid, "turn_failed", {"reason": "timeout", "detail": "超过 5 秒"})

    class _FakeState:
        values = {
            "messages": [
                HumanMessage(content="old"),
                AIMessage(content="", tool_calls=[_tc("task", {"subagent_type": "FileAgent"}, "t9")]),
            ]
        }

    class _FakeAgent:
        async def aget_state(self, _cfg):
            return _FakeState()

    original = [
        HumanMessage(
            content=[
                {"type": "text", "text": "看这张图"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ]
        )
    ]
    out = await chat_round._attach_previous_turn_context(original, sid, _FakeAgent(), {})
    assert len(out) == 2
    assert isinstance(out[0], ToolMessage) and out[0].tool_call_id == "t9" and out[0].status == "error"
    assert isinstance(out[1], HumanMessage) and isinstance(out[1].content, list)
    assert out[1].content[0]["type"] == "text" and "<previous_turn_status>" in out[1].content[0]["text"]
    assert out[1].content[1]["type"] == "text" and out[1].content[1]["text"] == "看这张图"
    assert out[1].content[2]["type"] == "image_url"
