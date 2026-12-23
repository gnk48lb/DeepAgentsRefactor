"""app/runtime/cli_logger.py 的特征测试（原生 pytest，共享道）：用合成的 LangChain 回调事件驱动 CLIDebugCallbackHandler 与 log_* 函数，
断言每个信息项（agent 名、模型、耗时、tokens、思考、工具名与参数、返回、委派目标、HITL、记忆、最终回复……）都在输出里。

这是改造 cli_logger（print -> logging）的安全网：只断言"信息项的值"和稳定的标题片段，不断言框线、颜色与排版，
所以改造前（print 到 stdout）与改造后（项目 logger 经测试用 handler 落到 stdout）都应当通过，改造时本文件不改。
不放在这里的（改造后行为本来就变了，由 test_cli_logger_logging.py 管）：CLI_DEBUG=0 时终端静默、终端 600 / 300 / 400 / 500 字预览、
文件里的全文。测试用的 handler 只打印消息本身，既没有 CLI_DEBUG 开关也不做预览截断。

  1  新请求 / 回合收尾 / 记忆检索 / HITL：log_turn_start、log_turn_end、log_memory_status、log_hitl_status
  2  LLM 调用：开始（agent、model、消息条数）、结束（耗时、tokens、缓存命中）、思考、决定调用工具 / 委派、最终回复、空回复、异常
  3  工具与子专家：执行、返回（耗时）、进入 / 退出子专家、工具异常、挂起（HITL）
  4  脱敏：base64 图片不会被打印
  5  指标：storage/llm_metrics.jsonl 的写入不受 CLI_DEBUG 影响
  6  一整个回合：各阶段按顺序出现
"""

import json
import re
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.errors import GraphInterrupt

from app import config
from app.runtime import cli_logger

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ELAPSED = re.compile(r"\d+\.\d{2}s")

MAIN_SYSTEM = "你是一个多智能体系统的主 Agent，负责理解用户意图并委派专家。"
MAP_SYSTEM = "你是 MapAgent，地图与路线专家，只回答路线与地点相关的问题。"
MAIN_MD = {"langgraph_checkpoint_ns": "model:11", "thread_id": "t-char", "user_id": "owner"}
SUB_MD = {"langgraph_checkpoint_ns": "tools:22|model:33", "thread_id": "t-char", "user_id": "owner"}
USAGE = {"input_tokens": 1830, "output_tokens": 96, "total_tokens": 1926, "input_token_details": {"cache_read": 1536}}
MAIN = "MainAgent (Orchestrator)"


@pytest.fixture
def handler(monkeypatch):
    monkeypatch.setattr(config, "CLI_DEBUG", "1")
    monkeypatch.setattr(config, "CLI_DEBUG_MAX_CHARS", "600")
    monkeypatch.setattr(config, "CLI_METRICS", "0")
    return cli_logger.CLIDebugCallbackHandler()


def shown(capsys) -> str:
    """到目前为止输出的内容（去掉 ANSI），并清空缓冲，下一步只看自己这一步打出来的。"""
    return _ANSI.sub("", capsys.readouterr().out)


def has(text: str, *items: str) -> None:
    missing = [item for item in items if item not in text]
    assert not missing, f"缺少 {missing}\n--- 实际输出 ---\n{text}"


def result(content, *, tool_calls=None, usage=USAGE, **meta) -> LLMResult:
    msg = AIMessage(content=content, tool_calls=tool_calls or [], usage_metadata=usage, response_metadata=meta)
    return LLMResult(generations=[[ChatGeneration(message=msg)]])


def start_llm(handler, system=MAIN_SYSTEM, md=MAIN_MD, model="gpt-x", messages=2):
    run = uuid.uuid4()
    msgs = [SystemMessage(content=system), HumanMessage(content="用户的问题")][:messages]
    handler.on_chat_model_start({"kwargs": {"model": model}}, [msgs], run_id=run, metadata=md)
    return run


def call(name, args, call_id="c1"):
    return {"name": name, "args": args, "id": call_id}


# ── 1 新请求 / 回合收尾 / 记忆检索 / HITL ──


def test_turn_start_shows_the_user_text_and_image_count(capsys, handler):
    cli_logger.log_turn_start("帮我查一下明天台北的天气")
    out = shown(capsys)
    has(out, "[新请求]", "帮我查一下明天台北的天气", "否")
    cli_logger.log_turn_start("这张图是什么", ["https://img.example/1.png", "https://img.example/2.png"])
    out = shown(capsys)
    has(out, "[新请求]", "这张图是什么", "2 张")
    assert "img.example" not in out  # 日志里只显示张数，链接不打印


def test_turn_end_shows_elapsed_images_status_and_reply(capsys, handler):
    cli_logger.log_turn_end("明天台北多云时晴", 2, False, 12.34)
    out = shown(capsys)
    has(out, "[回合收尾]", "12.34s", "发件箱图片: 2 张", "正常结束", "明天台北多云时晴")
    cli_logger.log_turn_end("需要您授权运行代码", 0, True, 1.5)
    has(shown(capsys), "[回合收尾]", "1.50s", "等待人工授权", "需要您授权运行代码")


def test_memory_status_hit_shows_the_injected_text_and_miss_says_so(capsys, handler):
    cli_logger.log_memory_status(True, "用户常驻台北；喜欢简洁的回答")
    has(shown(capsys), "[长期记忆检索]", "命中", "用户常驻台北；喜欢简洁的回答")
    cli_logger.log_memory_status(False)
    has(shown(capsys), "[长期记忆检索]", "未命中")


def test_hitl_events(capsys, handler):
    cli_logger.log_hitl_status("SUSPEND", "即将执行：execute_python_code\ncode: print(18 + 24)")
    has(shown(capsys), "HITL", "等待人工授权", "即将执行：execute_python_code", "code: print(18 + 24)")
    cli_logger.log_hitl_status("AWAITING_APPROVAL", "删除 /tmp/demo")
    has(shown(capsys), "HITL", "删除 /tmp/demo")
    cli_logger.log_hitl_status("RESUMED", "y")
    has(shown(capsys), "[HITL 恢复执行]", "授权指令: Y")
    cli_logger.log_hitl_status("REMIND", "你好")
    has(shown(capsys), "[HITL 授权提醒]", "收到输入: 你好", "Y/N")


# ── 2 LLM 调用 ──


def test_llm_start_shows_agent_model_and_message_count(capsys, handler):
    start_llm(handler, MAIN_SYSTEM, MAIN_MD, model="gpt-x", messages=2)
    has(shown(capsys), "[LLM 调用开始]", MAIN, "model=gpt-x", "消息数=2")
    start_llm(handler, MAP_SYSTEM, SUB_MD, model="claude-x", messages=1)  # 子专家靠系统提示里的"你是 MapAgent"识别
    has(shown(capsys), "[LLM 调用开始]", "MapAgent", "model=claude-x", "消息数=1")


def test_llm_start_with_prompts_identifies_the_memory_extractor(capsys, handler):
    handler.on_llm_start(
        {"kwargs": {"model": "extractor-x"}},
        ["你是个人隐私与偏好提取官，从对话里提取长期记忆。"],
        run_id=uuid.uuid4(),
        metadata=MAIN_MD,
    )
    has(shown(capsys), "[LLM 调用开始]", "MemoryExtractor", "model=extractor-x", "Prompt 数=1")


def test_llm_end_shows_agent_elapsed_and_tokens(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    handler.on_llm_end(result("好的"), run_id=run)
    out = shown(capsys)
    has(out, "[LLM 调用结束]", MAIN, "耗时", "in=1830", "out=96", "total=1926", "cache_read=1536")
    assert _ELAPSED.search(out), out


def test_llm_end_with_a_tool_call_shows_thinking_and_the_decision(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    out_msg = result(
        [{"type": "thinking", "thinking": "先查天气，再回答"}, {"type": "text", "text": "我来查一下"}],
        tool_calls=[call("web_search", {"query": "台北 明天 天气"})],
    )
    handler.on_llm_end(out_msg, run_id=run)
    out = shown(capsys)
    has(out, "[LLM 调用结束]", "思考", "先查天气，再回答", "我来查一下")  # 伴随工具调用的说明文本也算思考
    has(out, "决定调用工具", "web_search", "工具名称: web_search", '"query": "台北 明天 天气"')


def test_llm_end_with_a_delegation_shows_target_and_instruction(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    task = call("task", {"subagent_type": "MapAgent", "description": "查询台北车站到桃园机场的路线"}, "c2")
    handler.on_llm_end(result("", tool_calls=[task]), run_id=run)
    out = shown(capsys)
    has(out, "委派子专家", "MapAgent", "目标专家: MapAgent", "任务指令: 查询台北车站到桃园机场的路线")


def test_llm_end_without_tool_calls_shows_the_reply(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    handler.on_llm_end(result("明天台北多云时晴，气温 18–24 度。"), run_id=run)
    out = shown(capsys)
    has(out, "输出回复", MAIN, "明天台北多云时晴，气温 18–24 度。", "in=1830")
    assert _ELAPSED.search(out), out


def test_llm_end_with_an_empty_reply_shows_the_finish_reason(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    handler.on_llm_end(result("", finish_reason="length"), run_id=run)
    has(shown(capsys), "未产生文本回复", "finish_reason=length", MAIN)


def test_llm_error_shows_type_detail_and_elapsed(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    handler.on_llm_error(TimeoutError("模型网关 60 秒未响应"), run_id=run)
    out = shown(capsys)
    has(out, "[LLM 调用异常]", MAIN, "TimeoutError", "模型网关 60 秒未响应")
    assert _ELAPSED.search(out), out


def test_llm_interrupt_is_a_suspend_not_an_error(capsys, handler):
    run = start_llm(handler)
    shown(capsys)
    handler.on_llm_error(GraphInterrupt(), run_id=run)
    out = shown(capsys)
    has(out, "[LLM 执行挂起]", MAIN)
    assert "异常" not in out and "❌" not in out, out


# ── 3 工具与子专家 ──


def test_tool_start_and_end_show_name_args_return_and_elapsed(capsys, handler):
    run = uuid.uuid4()
    handler.on_tool_start({"name": "web_search"}, "{}", run_id=run, inputs={"query": "台北 明天 天气"})
    has(shown(capsys), "[工具执行]", "web_search", "参数:", '"query": "台北 明天 天气"')
    handler.on_tool_end(ToolMessage(content="明天台北多云时晴", tool_call_id="c1"), run_id=run)
    out = shown(capsys)
    has(out, "[工具返回]", "web_search", "明天台北多云时晴")
    assert _ELAPSED.search(out), out


def test_tool_start_without_structured_inputs_falls_back_to_the_input_string(capsys, handler):
    handler.on_tool_start({"name": "read_file"}, "path=notes.md", run_id=uuid.uuid4())
    has(shown(capsys), "[工具执行]", "read_file", "path=notes.md")


def test_subagent_enter_and_exit_show_target_elapsed_and_report(capsys, handler):
    run = uuid.uuid4()
    args = {"subagent_type": "MapAgent", "description": "查询路线"}
    handler.on_tool_start({"name": "task"}, str(args), run_id=run, inputs=args)
    has(shown(capsys), "进入子专家执行", "MapAgent")
    handler.on_tool_end(ToolMessage(content="路线：机场捷运直达，约 38 分钟", tool_call_id="c2"), run_id=run)
    out = shown(capsys)
    has(out, "子专家执行完毕", "MapAgent", "子专家战报摘要", "路线：机场捷运直达，约 38 分钟")
    assert _ELAPSED.search(out), out


def test_tool_error_shows_type_detail_and_elapsed(capsys, handler):
    run = uuid.uuid4()
    handler.on_tool_start({"name": "read_file"}, "{}", run_id=run, inputs={"path": "x"})
    shown(capsys)
    handler.on_tool_error(ValueError("参数不合法"), run_id=run)
    out = shown(capsys)
    has(out, "[工具异常]", "read_file", "ValueError", "参数不合法")
    assert _ELAPSED.search(out), out


def test_tool_interrupt_is_a_hitl_suspend_not_an_error(capsys, handler):
    run = uuid.uuid4()
    handler.on_tool_start({"name": "execute_python_code"}, "{}", run_id=run, inputs={"code": "print(1)"})
    shown(capsys)
    handler.on_tool_error(GraphInterrupt(), run_id=run)
    out = shown(capsys)
    has(out, "[工具执行挂起]", "execute_python_code", "HITL")
    assert "[工具异常]" not in out and "❌" not in out, out


# ── 4 脱敏 ──


def test_base64_images_are_never_printed(capsys, handler):
    payload = "iVBORw0KGgo" + "A" * 400
    run = uuid.uuid4()
    handler.on_tool_start({"name": "read_image"}, "{}", run_id=run, inputs={"note": f"data:image/png;base64,{payload}"})
    handler.on_tool_end(f"图片内容 data:image/png;base64,{payload} 结束", run_id=run)
    out = shown(capsys)
    has(out, "<Base64 Image>", "图片内容", "结束")
    assert payload not in out and "iVBORw0KGgo" not in out, out[:400]


# ── 5 指标（storage/llm_metrics.jsonl）：独立于 CLI_DEBUG ──


@pytest.mark.parametrize("debug", ["1", "0"])
def test_metrics_are_written_with_or_without_debug_output(handler, monkeypatch, tmp_path, debug):
    path = tmp_path / "llm_metrics.jsonl"
    monkeypatch.setattr(config, "LLM_METRICS_PATH", str(path))
    monkeypatch.setattr(config, "CLI_METRICS", "1")
    monkeypatch.setattr(config, "CLI_DEBUG", debug)
    run = start_llm(handler, MAP_SYSTEM, SUB_MD)
    handler.on_llm_end(result("", tool_calls=[call("maps_direction", {"origin": "a"})]), run_id=run)
    cli_logger.log_turn_end("回复", 1, True, 3.21)
    llm, turn = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert llm["type"] == "llm" and llm["agent"] == "MapAgent" and llm["model"] == "gpt-x"
    assert llm["ns"] == "tools:22|model:33" and llm["thread"] == "t-char" and llm["user"] == "owner"
    assert llm["input_tokens"] == 1830 and llm["output_tokens"] == 96 and llm["cache_read"] == 1536
    assert llm["has_tool_calls"] is True and llm["tool_names"] == ["maps_direction"]
    assert turn["type"] == "turn" and turn["dur"] == 3.21 and turn["image_count"] == 1
    assert turn["awaiting_approval"] is True and turn["reply_chars"] == 2
    assert turn["outcome"] == "ok" and turn["sid"] == "" and turn["turn"] == ""
    assert llm["turn"] == ""


def test_metrics_include_sid_turn_and_outcome(handler, monkeypatch, tmp_path):
    from app.utils import logctx

    path = tmp_path / "llm_metrics.jsonl"
    monkeypatch.setattr(config, "LLM_METRICS_PATH", str(path))
    monkeypatch.setattr(config, "CLI_METRICS", "1")
    with logctx.log_scope(session_id="sess-full-1234", user_id="owner", turn="a1b2c3"):
        run = start_llm(handler, MAP_SYSTEM, SUB_MD)
    # 模拟 on_llm_end 在另一个 context 回调：turn 已在 start 阶段捕获
    handler.on_llm_end(result("done"), run_id=run)
    with logctx.log_scope(session_id="sess-full-1234", user_id="owner", turn="a1b2c3"):
        cli_logger.log_turn_end("超时", 0, False, 12.5, outcome="timeout")
    llm, turn = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert llm["turn"] == "a1b2c3"
    assert turn["outcome"] == "timeout" and turn["sid"] == "sess-full-1234" and turn["turn"] == "a1b2c3"


@pytest.mark.parametrize(
    ("outcome", "awaiting", "expected_status"),
    [
        ("ok", False, "状态: 正常结束"),
        ("timeout", False, "状态: 超时中止"),
        ("user_stop", False, "状态: 用户中止"),
        ("recursion_limit", False, "状态: 步骤超限"),
        ("error", False, "状态: 异常结束"),
        ("timeout", True, "状态: 等待人工授权"),
    ],
)
def test_log_turn_end_status_label_matches_outcome(capsys, outcome, awaiting, expected_status):
    cli_logger.log_turn_end("msg", 0, awaiting, 1.0, outcome=outcome)
    assert expected_status in shown(capsys)


# ── 6 一整个回合：各阶段按顺序出现 ──


def test_a_whole_turn_prints_every_stage_in_order(capsys, handler):
    cli_logger.log_turn_start("帮我查一下明天台北的天气")
    cli_logger.log_memory_status(True, "用户常驻台北")
    run = start_llm(handler)
    handler.on_llm_end(result("", tool_calls=[call("web_search", {"query": "台北 天气"})]), run_id=run)
    tool = uuid.uuid4()
    handler.on_tool_start({"name": "web_search"}, "{}", run_id=tool, inputs={"query": "台北 天气"})
    handler.on_tool_end("多云时晴", run_id=tool)
    run = start_llm(handler)
    handler.on_llm_end(result("明天台北多云时晴。"), run_id=run)
    cli_logger.log_turn_end("明天台北多云时晴。", 0, False, 5.0)
    out = shown(capsys)
    stages = [
        "[新请求]",
        "[长期记忆检索]",
        "[LLM 调用开始]",
        "决定调用工具",
        "[工具执行]",
        "[工具返回]",
        "输出回复",
        "[回合收尾]",
    ]
    positions = [out.index(stage) for stage in stages]
    assert positions == sorted(positions), dict(zip(stages, positions))
    assert out.count("[LLM 调用开始]") == 2 and out.count("[LLM 调用结束]") == 2
