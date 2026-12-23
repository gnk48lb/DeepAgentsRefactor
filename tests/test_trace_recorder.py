"""app/runtime/trace_recorder.py 结构化轨迹记录器（原生 pytest，共享道）。

覆盖：
  1  并行委派按 checkpoint_ns 精确归属（FileAgent#1 / CodeAgent#2），且记录 thinking 与派活正文（与 APP_LOG_THINKING 无关）
  2  超时回合：turn_end 带 outcome="timeout" 与 unended 未结束调用
  3  下一轮文件里能看到第 0 步补齐的 error ToolMessage（真实原因）与 <previous_turn_status>
  4  撞额度可见：ToolCallLimitMiddleware 拦截后，llm_end 有 tool_calls、无 tool_start、下一次 llm_start 有 error ToolMessage
  5  输入消息去重：有 id 按 id（写过只留 ref），无 id 系统提示按内容哈希去重
  6  脱敏与截断：base64 / sk-... / api_key=... / 锚定 openid 均被脱敏且每行仍是合法 JSON；超长字段保留头尾并注明原长度
  7  写盘失败不影响回合且只 WARNING 一次
  8  APP_TRACE=0 时不创建文件
  9  prune_traces：按保留天数与总量上限从最旧目录删起，永不删当天；日期切换时触发清理；异常被吞
  10 channel 归一（chat / web / scheduled）、end_turn 幂等、MemoryExtractor 归属、cfg["metadata"] 未被改动
"""

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from deepagents import CompiledSubAgent, create_deep_agent
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from app import config
from app.agents import budget
from app.infra import checkpointer, session_store
from app.infra.session_store import SessionStore
from app.memory import extractor, injector
from app.runtime import cli_logger, trace_recorder
from app.services import chat_round, chat_state
from app.utils import logctx


class _ScriptedModel(BaseChatModel):
    script: list
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-trace"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.script[min(self.idx, len(self.script) - 1)]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _tc(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


def _read_traces(log_dir: Path) -> list[Path]:
    root = log_dir / "traces"
    if not root.exists():
        return []
    return sorted(root.rglob("*.jsonl"))


def _load_events(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines
    return [json.loads(line) for line in lines]


@pytest.fixture
def trace_env(tmp_path, monkeypatch):
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(config, "APP_LOG_DIR", str(log_dir))
    monkeypatch.setattr(config, "APP_TRACE", True)
    monkeypatch.setattr(config, "APP_TRACE_RETENTION_DAYS", 30)
    monkeypatch.setattr(config, "APP_TRACE_MAX_TOTAL_MB", 500)
    monkeypatch.setattr(config, "APP_TRACE_FIELD_MAX_CHARS", 20000)
    monkeypatch.setattr(config, "APP_LOG_THINKING", False)
    monkeypatch.setattr(config, "QQ_FILE_ENABLED", False)
    monkeypatch.setattr(config, "SCHEDULER_ENABLED", False)
    monkeypatch.setattr(config, "AGENT_TURN_TIMEOUT_SECONDS", 2)
    monkeypatch.setattr(config, "CLI_METRICS", "0")
    trace_recorder._reset_for_tests()
    yield log_dir
    trace_recorder._reset_for_tests()


def test_parallel_delegation_attribution_and_thinking_and_dedup(trace_env):
    handler = trace_recorder.TraceCallbackHandler()
    with logctx.log_scope(session_id="sid-1234567890", user_id="owner", turn="aa0011"):
        cli_logger.log_turn_start("并行处理", channel="web")

        # 主管第 1 次调用：带系统提示 + 用户消息 + thinking + 派活正文 + 两个并行 task
        sys_msg = SystemMessage(content="你是主 Agent")
        user_msg = HumanMessage(content="并行处理", id="msg-u1")
        r_sup1 = uuid.uuid4()
        handler.on_chat_model_start(
            {"kwargs": {"model": "sup-model"}},
            [[sys_msg, user_msg]],
            run_id=r_sup1,
            metadata={"langgraph_checkpoint_ns": "model:1"},
        )
        sup1_ai = AIMessage(
            content=[
                {"type": "thinking", "thinking": "先并行派两个专家"},
                {"type": "text", "text": "PREAMBLE_派活顺带说的话"},
            ],
            tool_calls=[
                _tc("task", {"subagent_type": "FileAgent", "description": "读文件"}, "tc1"),
                _tc("task", {"subagent_type": "CodeAgent", "description": "跑代码"}, "tc2"),
            ],
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "input_token_details": {"cache_read": 10},
            },
            response_metadata={"stop_reason": "tool_use"},
        )
        handler.on_llm_end(ChatResult(generations=[ChatGeneration(message=sup1_ai)]), run_id=r_sup1)

        # 并行启动两个 task
        r_task1, r_task2 = uuid.uuid4(), uuid.uuid4()
        handler.on_tool_start(
            {"name": "task"},
            "",
            run_id=r_task1,
            metadata={"langgraph_checkpoint_ns": "tools:111"},
            inputs={"subagent_type": "FileAgent", "description": "读文件"},
            tool_call_id="tc1",
        )
        handler.on_tool_start(
            {"name": "task"},
            "",
            run_id=r_task2,
            metadata={"langgraph_checkpoint_ns": "tools:222"},
            inputs={"subagent_type": "CodeAgent", "description": "跑代码"},
            tool_call_id="tc2",
        )

        # 两个专家内部工具与 LLM 调用交错进行
        r_e1_llm, r_e2_llm = uuid.uuid4(), uuid.uuid4()
        handler.on_chat_model_start(
            {"kwargs": {"model": "exp-model"}},
            [[sys_msg, user_msg, HumanMessage(content="子任务1", id="msg-s1")]],
            run_id=r_e1_llm,
            metadata={"langgraph_checkpoint_ns": "tools:111|model:a"},
        )
        handler.on_chat_model_start(
            {"kwargs": {"model": "exp-model"}},
            [[sys_msg, HumanMessage(content="子任务2", id="msg-s2")]],
            run_id=r_e2_llm,
            metadata={"langgraph_checkpoint_ns": "tools:222|model:b"},
        )
        handler.on_llm_end(
            ChatResult(generations=[ChatGeneration(message=AIMessage(content="e1 done"))]), run_id=r_e1_llm
        )
        handler.on_llm_end(
            ChatResult(generations=[ChatGeneration(message=AIMessage(content="e2 done"))]), run_id=r_e2_llm
        )

        r_e1_tool, r_e2_tool = uuid.uuid4(), uuid.uuid4()
        handler.on_tool_start(
            {"name": "read_file"},
            "",
            run_id=r_e1_tool,
            metadata={"langgraph_checkpoint_ns": "tools:111|tools:t1"},
            inputs={"path": "a.txt"},
            tool_call_id="ec1",
        )
        handler.on_tool_start(
            {"name": "execute_python"},
            "",
            run_id=r_e2_tool,
            metadata={"langgraph_checkpoint_ns": "tools:222|tools:t2"},
            inputs={"code": "print(1)"},
            tool_call_id="ec2",
        )
        handler.on_tool_end("content-a", run_id=r_e1_tool)
        handler.on_tool_end("1", run_id=r_e2_tool)
        handler.on_tool_end(ToolMessage(content="file report", tool_call_id="tc1", status="success"), run_id=r_task1)
        handler.on_tool_end(ToolMessage(content="code report", tool_call_id="tc2", status="success"), run_id=r_task2)

        cli_logger.log_turn_end("完成", 0, False, 1.23, outcome="ok")

    (trace_file,) = _read_traces(trace_env)
    assert trace_file.name.endswith("-aa0011.jsonl")
    events = _load_events(trace_file)

    assert events[0]["event"] == "turn_start"
    assert events[0]["channel"] == "web" and events[0]["uid"] == "owner" and events[0]["turn"] == "aa0011"

    llm_ends = [e for e in events if e["event"] == "llm_end"]
    assert llm_ends[0]["agent"] == "主管"
    assert llm_ends[0]["thinking"] == ["先并行派两个专家"]
    assert "PREAMBLE_派活顺带说的话" in llm_ends[0]["content"]
    assert llm_ends[0]["stop_reason"] == "tool_use"
    assert llm_ends[0]["usage"]["cache_read"] == 10
    assert {e["agent"] for e in llm_ends[1:]} == {"FileAgent#1", "CodeAgent#2"}

    tool_starts = {e["name"]: e for e in events if e["event"] == "tool_start" and e["name"] != "task"}
    assert tool_starts["read_file"]["agent"] == "FileAgent#1"
    assert tool_starts["execute_python"]["agent"] == "CodeAgent#2"

    # 去重验证：第 2、3 次 llm_start 里的系统提示与 msg-u1 都只留 ref
    llm_starts = [e for e in events if e["event"] == "llm_start"]
    assert llm_starts[0]["new_messages"][0].get("ref") is None
    assert llm_starts[0]["new_messages"][1]["id"] == "msg-u1"
    assert llm_starts[1]["new_messages"][0]["ref"] is True and llm_starts[1]["new_messages"][0]["type"] == "system"
    assert llm_starts[1]["new_messages"][1] == {"type": "human", "id": "msg-u1", "ref": True}
    assert llm_starts[1]["new_messages"][2]["id"] == "msg-s1"
    assert llm_starts[2]["new_messages"][0]["ref"] is True

    assert events[-1]["event"] == "turn_end" and events[-1]["outcome"] == "ok" and events[-1]["unended"] == []


async def test_timeout_and_next_turn_repaired_tool_message_in_traces(trace_env, tmp_path, monkeypatch):
    async def _no_mem(*_a, **_k):
        return None

    monkeypatch.setattr(injector, "build_initial_messages", lambda q, *a, **k: [HumanMessage(content=q)])
    monkeypatch.setattr(extractor, "extract_and_store_memory", _no_mem)

    saver = await checkpointer.open_checkpointer(str(tmp_path / "cp.db"))
    store = SessionStore(str(tmp_path / "sess.db"))
    session_store.set_store(store)
    sid = store.get_active_session_id(user_id="owner")

    @tool
    async def slow_tool() -> str:
        """slow"""
        await asyncio.sleep(30)
        return "unreachable"

    expert = create_agent(
        _ScriptedModel(
            script=[
                AIMessage(content="", tool_calls=[_tc("slow_tool", {}, "s1")]),
                AIMessage(content="done"),
            ]
        ),
        tools=[slow_tool],
    )
    supervisor = _ScriptedModel(
        script=[
            AIMessage(
                content="我去问专家", tool_calls=[_tc("task", {"subagent_type": "FileAgent", "description": "d"}, "t1")]
            ),
            AIMessage(content="上一轮超时了"),
        ]
    )
    agent = create_deep_agent(
        model=supervisor,
        checkpointer=saver,
        subagents=[CompiledSubAgent(name="FileAgent", description="f", runnable=expert)],
    )
    try:
        # 第 1 轮：超时
        with logctx.log_scope(session_id=sid, user_id="owner", turn="t00001"):
            cfg = chat_state._run_config(sid, "owner")
            assert cfg["metadata"] == {"user_id": "owner"}
            cli_logger.log_turn_start("帮我转 pdf", channel="chat")
            seq1 = store.emit_event(sid, "user_message", {"text": "帮我转 pdf", "has_image": False})
            ev_obj1 = next(e for e in store.get_events(sid) if e.seq == seq1)
            with pytest.raises(asyncio.TimeoutError):
                await chat_round._run_user_message(sid, "owner", ev_obj1, agent, cfg, time.perf_counter())
            store.emit_event(sid, "turn_failed", {"reason": "timeout", "detail": "超过 2 秒"})
            cli_logger.log_turn_end("超时", 0, False, 2.0, outcome="timeout")

        # 第 2 轮：承接失败原因
        with logctx.log_scope(session_id=sid, user_id="owner", turn="t00002"):
            cfg2 = chat_state._run_config(sid, "owner")
            cli_logger.log_turn_start("刚才怎么了", channel="chat")
            seq2 = store.emit_event(sid, "user_message", {"text": "刚才怎么了", "has_image": False})
            ev_obj2 = next(e for e in store.get_events(sid) if e.seq == seq2)
            await chat_round._run_user_message(sid, "owner", ev_obj2, agent, cfg2, time.perf_counter())
    finally:
        await checkpointer.close_checkpointer(saver)
        session_store.close_store()

    files = _read_traces(trace_env)
    f1 = next(p for p in files if p.name.endswith("-t00001.jsonl"))
    f2 = next(p for p in files if p.name.endswith("-t00002.jsonl"))
    ev1_list = _load_events(f1)
    ev2_list = _load_events(f2)

    end1 = ev1_list[-1]
    assert end1["event"] == "turn_end" and end1["outcome"] == "timeout"
    unended_names = {item["name"] for item in end1["unended"]}
    assert "task" in unended_names and "slow_tool" in unended_names
    assert any(item["agent"] == "FileAgent#1" for item in end1["unended"])

    llm_starts_2 = [e for e in ev2_list if e["event"] == "llm_start"]
    msgs_2 = llm_starts_2[0]["new_messages"]
    tool_repaired = [m for m in msgs_2 if m.get("type") == "tool" and m.get("tool_call_id") == "t1"]
    assert len(tool_repaired) == 1
    assert tool_repaired[0]["status"] == "error"
    assert "整轮超时被中止（超过 2 秒）" in tool_repaired[0]["content"]
    assert any("<previous_turn_status>" in str(m.get("content", "")) for m in msgs_2 if m.get("type") == "human")


async def test_budget_limit_rejection_is_visible_in_trace(trace_env):
    calls = 0

    @tool
    def ping() -> str:
        """ping"""
        nonlocal calls
        calls += 1
        return f"pong-{calls}"

    model = _ScriptedModel(
        script=[
            AIMessage(content="", tool_calls=[_tc("ping", {}, "p1")]),
            AIMessage(content="", tool_calls=[_tc("ping", {}, "p2")]),
            AIMessage(content="达到上限，收尾"),
        ]
    )
    expert = create_agent(model, tools=[ping], middleware=budget.build_budget_middleware(1))
    with logctx.log_scope(session_id="sid-budget", user_id="owner", turn="b00001"):
        cli_logger.log_turn_start("连续 ping")
        await expert.ainvoke(
            {"messages": [HumanMessage(content="连续 ping")]},
            {"callbacks": [trace_recorder.TraceCallbackHandler()]},
        )
        cli_logger.log_turn_end("达到上限，收尾", 0, False, 0.5, outcome="ok")

    (trace_file,) = _read_traces(trace_env)
    events = _load_events(trace_file)
    requested_ids = [tc["id"] for e in events if e["event"] == "llm_end" for tc in e["tool_calls"]]
    started_ids = {e["tool_call_id"] for e in events if e["event"] == "tool_start"}
    assert requested_ids == ["p1", "p2"]
    assert started_ids == {"p1"}  # p2 被 ToolCallLimitMiddleware 拦截，没有 tool_start
    limit_msgs = [
        m
        for e in events
        if e["event"] == "llm_start"
        for m in e["new_messages"]
        if m.get("type") == "tool" and m.get("tool_call_id") == "p2"
    ]
    assert len(limit_msgs) == 1
    assert limit_msgs[0]["status"] == "error"
    assert "Tool call limit exceeded" in limit_msgs[0]["content"]


def test_redaction_keeps_valid_json_and_truncates_head_tail(trace_env, monkeypatch):
    monkeypatch.setattr(config, "APP_TRACE_FIELD_MAX_CHARS", 200)
    fake_sk = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2"
    openid = "0123456789ABCDEF0123456789ABCDEF"
    blob = "A" * 260
    long_text = "HEAD_" + ("x" * 500) + "_TAIL"

    handler = trace_recorder.TraceCallbackHandler()
    with logctx.log_scope(session_id="sid-redact", user_id=openid, turn="r00001"):
        cli_logger.log_turn_start(f"平台 ID：{openid} key={fake_sk} api_key=topsecret123")
        rid = uuid.uuid4()
        handler.on_chat_model_start(
            {"kwargs": {"model": "m"}},
            [
                [
                    HumanMessage(
                        id="h1",
                        content=[
                            {"type": "text", "text": f"看图 {long_text}"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                        ],
                    ),
                    HumanMessage(id="h2", content=blob),
                ]
            ],
            run_id=rid,
        )
        handler.on_llm_end(ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))]), run_id=rid)
        cli_logger.log_turn_end("ok", 0, False, 0.1, outcome="ok")

    (trace_file,) = _read_traces(trace_env)
    raw_text = trace_file.read_text(encoding="utf-8")
    events = [json.loads(line) for line in raw_text.splitlines()]  # 每行必须仍是合法 JSON

    assert fake_sk not in raw_text
    assert "topsecret123" not in raw_text
    assert openid not in raw_text
    assert "iVBORw0KGgo=" not in raw_text
    assert blob not in raw_text
    assert events[0]["uid"] == openid[:8]
    assert f"平台 ID：{openid[:8]}" in events[0]["user_text"]
    assert "sk-***" in events[0]["user_text"]
    assert "api_key=***" in events[0]["user_text"]
    first_text = events[1]["new_messages"][0]["content"][0]["text"]
    assert first_text.startswith("看图 HEAD_")
    assert first_text.endswith("_TAIL")
    assert "原长" in first_text
    assert events[1]["new_messages"][0]["content"][1]["image_url"]["url"] == "<Base64 Image>"
    assert events[1]["new_messages"][1]["content"] == f"<Base64 Data, len={len(blob)}>"


def test_write_failure_warns_once_and_never_raises(trace_env, monkeypatch):
    # 把 traces 指向一个普通文件，mkdir 必然失败
    blocker = trace_env / "traces"
    trace_env.mkdir(parents=True, exist_ok=True)
    blocker.write_text("not a dir", encoding="utf-8")

    records: list[logging.LogRecord] = []

    class _Cap(logging.Handler):
        def emit(self, record):
            records.append(record)

    lg = logging.getLogger("app.runtime.trace_recorder")
    cap = _Cap()
    lg.addHandler(cap)
    old_level = lg.level
    lg.setLevel(logging.WARNING)
    try:
        with logctx.log_scope(session_id="sid-fail", user_id="owner", turn="f00001"):
            cli_logger.log_turn_start("第一次")
            cli_logger.log_turn_end("ok", 0, False, 0.1)
        with logctx.log_scope(session_id="sid-fail", user_id="owner", turn="f00002"):
            cli_logger.log_turn_start("第二次")
            cli_logger.log_turn_end("ok", 0, False, 0.1)
    finally:
        lg.removeHandler(cap)
        lg.setLevel(old_level)

    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert "轨迹记录失败" in records[0].getMessage()


def test_app_trace_zero_writes_nothing(trace_env, monkeypatch):
    monkeypatch.setattr(config, "APP_TRACE", False)
    with logctx.log_scope(session_id="sid-off", user_id="owner", turn="o00001"):
        cli_logger.log_turn_start("hello")
        cli_logger.log_turn_end("world", 0, False, 0.1)
    assert _read_traces(trace_env) == []


def test_prune_traces_retention_and_size_and_never_today(trace_env):
    traces = trace_env / "traces"
    for day, mb in [("2026-01-01", 1), ("2026-12-10", 2), ("2026-12-20", 2), ("2026-12-23", 2)]:
        d = traces / day
        d.mkdir(parents=True)
        (d / "000000-abcdef.jsonl").write_bytes(b"x" * (mb * 1024 * 1024))
    unrelated = traces / "keep.txt"
    unrelated.write_text("stay", encoding="utf-8")

    # 保留 30 天（2026-01-01 过期删掉），总容量上限 4 MB（再删最旧的非当天 2026-12-10）
    removed = trace_recorder.prune_traces(str(traces), retention_days=30, max_total_mb=4, today="2026-12-23")
    assert removed == ["2026-01-01", "2026-12-10"]
    assert not (traces / "2026-01-01").exists()
    assert not (traces / "2026-12-10").exists()
    assert (traces / "2026-12-20").exists()
    assert (traces / "2026-12-23").exists()
    assert unrelated.exists()

    # 上限 0 MB：只剩当天目录留着
    removed2 = trace_recorder.prune_traces(str(traces), retention_days=30, max_total_mb=0, today="2026-12-23")
    assert removed2 == ["2026-12-20"]
    assert (traces / "2026-12-23").exists()

    # 不存在目录不报错
    assert trace_recorder.prune_traces(str(trace_env / "missing")) == []


def test_end_turn_is_idempotent_and_memory_extractor_attributed(trace_env):
    handler = trace_recorder.TraceCallbackHandler()
    with logctx.log_scope(session_id="sid-sched", user_id="owner", turn="s00001"):
        trace_recorder.start_turn("定时指令", channel="scheduled")
        rid = uuid.uuid4()
        handler.on_chat_model_start(
            {"kwargs": {"model": "ext-model"}},
            [[SystemMessage(content="你是个人隐私与偏好提取官")]],
            run_id=rid,
            metadata={},
        )
        handler.on_llm_end(ChatResult(generations=[ChatGeneration(message=AIMessage(content="{}"))]), run_id=rid)
        trace_recorder.end_turn(reply_text="done", outcome="ok", elapsed=0.2)
        trace_recorder.end_turn(reply_text="duplicate", outcome="user_stop", elapsed=0.3)

    (trace_file,) = _read_traces(trace_env)
    events = _load_events(trace_file)
    assert events[0]["channel"] == "scheduled"
    assert [e for e in events if e["event"] == "llm_end"][0]["agent"] == "MemoryExtractor"
    turn_ends = [e for e in events if e["event"] == "turn_end"]
    assert len(turn_ends) == 1
    assert turn_ends[0]["outcome"] == "ok" and turn_ends[0]["reply_text"] == "done"
