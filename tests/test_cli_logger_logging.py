"""cli_logger 改道到 logging 之后的行为（原生 pytest，共享道）：装真的 setup_logging（终端 handler + 写到 tmp 的文件），
用合成的 LangChain 回调事件驱动 CLIDebugCallbackHandler 与 log_* 函数，断言文件里写了什么、终端上画了什么。
"信息项都在输出里"由 test_cli_logger_characterization.py 管（那份在改道前后都不改）；这里只管改道之后才有的行为。

  1  输入侧不写："LLM 调用开始"只记 agent / model / 消息条数，发给模型的 messages / prompt 内容哪里都没有（记录、文件、终端）
  2  文件是全文、终端是预览：工具返回 > 4000 字时文件完整、终端按 CLI_DEBUG_MAX_CHARS 截断；300 / 400 / 500 这几个专用上限；委派指令不截断
  3  文件格式：单行、无 ANSI、无框线字符；工具参数是紧凑 JSON、终端是缩进 JSON；base64 两边都没有
  4  思考：默认只上终端；APP_LOG_THINKING=1 才进文件；server 默认不产生；logger 名与 logging_config.THINKING_LOGGER 一致
  5  CLI_DEBUG=0：终端静默（INFO），文件照写；ERROR 的框仍上终端；工具耗时照常算
  6  级别与 logger 名：每类事件各自在哪个 app.trace.* 上、什么级别；ERROR 带 exc_info，文件里有栈
  7  一整个回合：督导 -> 子专家 -> 工具 -> HITL 挂起 -> 恢复 -> 回复，文件里按顺序、同一个 turn / sid / uid
  8  server 模式（systemd，非 TTY）：INFO 的执行脉络不上 stderr，ERROR 以纯文本进 journald
  9  子专家战报摘要：task 返回 Command 时只记最后一条 ToolMessage 的正文（content 不是 str 用 str() 兜底）；
     不是 Command / 没有 ToolMessage / 取值出错都原样；普通工具的返回不受影响；不改 output
"""

import logging
import re
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from app import config
from app import logging_config as lc
from app.runtime import cli_logger
from app.utils import logctx

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_RECORD_HEAD = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} [A-Z]+\s+\S+\s+sid=\S+ uid=\S+ turn=\S+ \| ")

MAIN_SYSTEM = "你是一个多智能体系统的主 Agent，负责理解用户意图并委派专家。"
MAP_SYSTEM = "你是 MapAgent，地图与路线专家，只回答路线与地点相关的问题。"
MAIN_MD = {"langgraph_checkpoint_ns": "model:11", "thread_id": "t-log", "user_id": "owner"}
SUB_MD = {"langgraph_checkpoint_ns": "tools:22|model:33", "thread_id": "t-log", "user_id": "owner"}
USAGE = {"input_tokens": 1830, "output_tokens": 96, "total_tokens": 1926, "input_token_details": {"cache_read": 1536}}
SID, TURN = "sess-abcdef12", "t-123456"


# ── 夹具 ──


class _Capture(logging.Handler):
    """挂在 app 上收记录本身（不经 formatter），用来断言 logger 名 / 级别 / ui / exc_info。"""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@dataclass
class Logs:
    path: Path
    capture: _Capture

    @property
    def text(self) -> str:
        return self.path.read_text(encoding="utf-8") if self.path.exists() else ""

    @property
    def lines(self) -> list[str]:
        return self.text.splitlines()

    @property
    def records(self) -> list[logging.LogRecord]:
        return self.capture.records


@pytest.fixture
def start_logging(monkeypatch, tmp_path):
    """装真的 setup_logging(mode)（文件写到 tmp）；返回 start(mode, thinking=, debug=) -> Logs。结束时还原 root / 项目 logger / 钩子。
    conftest 为了不让 import main.py 装真 handler，把 setup_logging 拦成了空操作，这里先摘掉哨兵（同 test_logging_config.log_dir）。"""
    root = logging.getLogger()
    saved_root = (root.level, list(root.handlers))
    saved = {}
    for name in (*lc.PROJECT_LOGGERS, lc.THINKING_LOGGER, "asyncio"):
        lg = logging.getLogger(name)
        saved[name] = (lg.level, lg.propagate, list(lg.handlers), lg.__dict__.pop("setLevel", None))
    saved_hooks = (sys.excepthook, threading.excepthook, logging.raiseExceptions)
    saved_state, lc._state = lc._state, None
    directory = tmp_path / "logs"
    monkeypatch.setattr(config, "APP_LOG_DIR", str(directory))
    for attr, value in {
        "APP_LOG_LEVEL": "",
        "APP_LOG_FILE": "auto",
        "APP_LOG_RETENTION_DAYS": 30,
        "APP_LOG_MAX_TOTAL_MB": 200,
        "APP_LOG_RECORD_MAX_CHARS": 200000,
        "APP_LOG_VERBOSE": (),
        "CLI_DEBUG_MAX_CHARS": "600",
        "CLI_METRICS": "0",
    }.items():
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(lc, "_git_short_sha", lambda: "abc1234")
    monkeypatch.setattr(lc, "_stdout_is_tty", lambda: False)
    for name in lc.PROJECT_LOGGERS:  # 测试支撑 handler 不参与：这里要精确断言真实的终端输出与文件
        logging.getLogger(name).handlers[:] = []

    def start(mode="cli", *, thinking=False, debug="1") -> Logs:
        monkeypatch.setattr(config, "APP_LOG_FILE", "1" if mode == "cli" else "auto")
        monkeypatch.setattr(config, "APP_LOG_THINKING", thinking)
        monkeypatch.setattr(config, "CLI_DEBUG", debug)
        lc.setup_logging(mode)
        capture = _Capture()
        logging.getLogger("app").addHandler(capture)
        return Logs(directory / ("cli.log" if mode == "cli" else "bot.log"), capture)

    yield start
    lc._reset_for_tests()
    lc._state = saved_state
    root.setLevel(saved_root[0])
    root.handlers[:] = saved_root[1]
    for name, (level, propagate, handlers, _set_level) in saved.items():
        lg = logging.getLogger(name)
        lg.__dict__.pop("setLevel", None)
        lg.setLevel(level)
        lg.propagate = propagate
        lg.handlers[:] = handlers
    sys.excepthook, threading.excepthook, logging.raiseExceptions = saved_hooks


@pytest.fixture
def handler():
    return cli_logger.CLIDebugCallbackHandler()


def out_of(capsys) -> str:
    return _ANSI.sub("", capsys.readouterr().out)


def result(content, *, tool_calls=None, usage=USAGE, **meta) -> LLMResult:
    msg = AIMessage(content=content, tool_calls=tool_calls or [], usage_metadata=usage, response_metadata=meta)
    return LLMResult(generations=[[ChatGeneration(message=msg)]])


def call(name, args, call_id="c1"):
    return {"name": name, "args": args, "id": call_id}


def start_llm(handler, system=MAIN_SYSTEM, md=MAIN_MD):
    run = uuid.uuid4()
    msgs = [SystemMessage(content=system), HumanMessage(content="用户的问题")]
    handler.on_chat_model_start({"kwargs": {"model": "gpt-x"}}, [msgs], run_id=run, metadata=md)
    return run


def numbered(n: int) -> str:
    """长度正好 n、每个位置都不同、含空格（不会被当成 base64 串）的文本：能精确断言截断在第几个字符。"""
    return "".join(f"字{i:04d} " for i in range(n))[:n]


def run_flow(h) -> None:
    """督导 -> 委派 -> 子专家 -> 工具 -> HITL 挂起 -> 恢复 -> 工具返回 -> 子专家结束 -> 回复 -> 回合收尾。"""
    with logctx.log_scope(session_id=SID, user_id="owner", turn=TURN):
        cli_logger.log_turn_start("帮我查台北到桃园机场的路线")
        cli_logger.log_memory_status(True, "用户常驻台北")
        main = start_llm(h, MAIN_SYSTEM, MAIN_MD)
        task_args = {"subagent_type": "MapAgent", "description": "查询台北车站到桃园机场的路线"}
        h.on_llm_end(result("", tool_calls=[call("task", task_args)]), run_id=main)
        task = uuid.uuid4()
        h.on_tool_start({"name": "task"}, str(task_args), run_id=task, inputs=task_args)
        sub = start_llm(h, MAP_SYSTEM, SUB_MD)
        h.on_llm_end(result("", tool_calls=[call("execute_python_code", {"code": "print(1)"})]), run_id=sub)
        tool = uuid.uuid4()
        h.on_tool_start({"name": "execute_python_code"}, "{}", run_id=tool, inputs={"code": "print(1)"})
        h.on_tool_error(GraphInterrupt(), run_id=tool)
        cli_logger.log_hitl_status("SUSPEND", "即将执行：execute_python_code")
        cli_logger.log_hitl_status("RESUMED", "y")
        tool2 = uuid.uuid4()
        h.on_tool_start({"name": "execute_python_code"}, "{}", run_id=tool2, inputs={"code": "print(1)"})
        h.on_tool_end("1", run_id=tool2)
        h.on_tool_end(ToolMessage(content="机场捷运直达，约 38 分钟", tool_call_id="c2"), run_id=task)
        final = start_llm(h, MAIN_SYSTEM, MAIN_MD)
        h.on_llm_end(result("坐机场捷运直达，约 38 分钟。"), run_id=final)
        cli_logger.log_turn_end("坐机场捷运直达，约 38 分钟。", 0, False, 6.5)


# ── 1 输入侧不写 ──

SECRET_SYS, SECRET_USER, SECRET_TOOL = "SECRET_SYS_a1b2", "SECRET_USER_c3d4", "SECRET_TOOLRET_e5f6"
SECRET_ARG, SECRET_META, SECRET_PROMPT = "SECRET_ARG_0a1b", "SECRET_META_2c3d", "SECRET_PROMPT_4e5f"
_SECRETS = (SECRET_SYS, SECRET_USER, SECRET_TOOL, SECRET_ARG, SECRET_META, SECRET_PROMPT)


def test_llm_start_records_only_agent_model_and_message_count(start_logging, handler, capsys):
    logs = start_logging("cli")
    messages = [
        [
            SystemMessage(content=MAIN_SYSTEM + SECRET_SYS),
            HumanMessage(content=f"问题 {SECRET_USER}"),
            AIMessage(content="", tool_calls=[call("web_search", {"query": SECRET_ARG})]),
            ToolMessage(content=f"返回 {SECRET_TOOL}", tool_call_id="c1"),
        ]
    ]
    handler.on_chat_model_start(
        {"kwargs": {"model": "gpt-x"}}, messages, run_id=uuid.uuid4(), metadata={**MAIN_MD, "note": SECRET_META}
    )
    handler.on_llm_start(
        {"kwargs": {"model": "gpt-x"}},
        [f"你是个人隐私与偏好提取官。{SECRET_PROMPT}"],
        run_id=uuid.uuid4(),
        metadata={**MAIN_MD, "note": SECRET_META},
    )
    starts = [r for r in logs.records if "[LLM 调用开始]" in r.getMessage()]
    assert [r.getMessage() for r in starts] == [
        "🤖 [LLM 调用开始] MainAgent (Orchestrator) (model=gpt-x, 消息数=4)",
        "🤖 [LLM 调用开始] MemoryExtractor (model=gpt-x, Prompt 数=1)",
    ]
    for record in starts:
        assert record.name == "app.trace.llm" and record.levelno == logging.INFO
        assert set(record.ui) == {"kind", "color", "bold", "gap"}  # 没有 body / lines / text：终端预览里也没有输入内容
        everything = " ".join(
            [
                record.getMessage(),
                str(record.__dict__),
                lc.ConsoleFormatter().format(record),
                lc.FileFormatter().format(record),
            ]
        )
        assert not [s for s in _SECRETS if s in everything], everything
    assert not [s for s in _SECRETS if s in logs.text], logs.text  # 真实写出的文件
    assert not [s for s in _SECRETS if s in out_of(capsys)]  # 真实的终端


# ── 2 文件是全文、终端是预览 ──


def test_long_tool_output_is_complete_in_the_file_and_clipped_on_the_terminal(start_logging, handler, capsys):
    logs = start_logging("cli")
    body = numbered(50_000)
    run = uuid.uuid4()
    handler.on_tool_start({"name": "read_file"}, "{}", run_id=run, inputs={"path": "a.txt"})
    handler.on_tool_end(ToolMessage(content=body, tool_call_id="c1"), run_id=run)
    assert "[工具返回] read_file" in logs.text and body in logs.text  # 全文，一个字符不少
    out = out_of(capsys)
    assert body[:600] in out and body[:601] not in out  # 终端 CLI_DEBUG_MAX_CHARS=600
    assert "共 50000 字符，已截断" in out


def test_terminal_previews_have_their_own_limits_and_the_file_has_everything(start_logging, handler, capsys):
    logs = start_logging("cli")
    text = numbered(1000)
    cli_logger.log_turn_start(text)  # 300
    cli_logger.log_turn_end(text, 0, False, 1.0)  # 400
    cli_logger.log_hitl_status("SUSPEND", text)  # 500
    cli_logger.log_memory_status(True, text)  # 600（CLI_DEBUG_MAX_CHARS）
    out = out_of(capsys)
    marks = [out.index(m) for m in ("用户输入: ", "回复内容: ", "HITL 敏感操作拦截", "长期记忆检索")]
    assert marks == sorted(marks)  # 与调用顺序一致
    sections = [out[a:b] for a, b in zip(marks, [*marks[1:], len(out)])]
    for section, limit in zip(sections, (300, 400, 500, 600)):
        assert text[:limit] in section and text[: limit + 1] not in section, limit
    assert out.count("已截断") == 4
    assert logs.text.count(text) == 4  # 文件里四条都是全文


def test_delegation_instruction_is_not_clipped_anywhere(start_logging, handler, capsys):
    logs = start_logging("cli")
    instruction = numbered(2000)
    run = start_llm(handler)
    task = call("task", {"subagent_type": "MapAgent", "description": instruction})
    handler.on_llm_end(result("", tool_calls=[task]), run_id=run)
    assert f"任务指令: {instruction}" in logs.text
    assert f"任务指令: {instruction}" in out_of(capsys)  # 和迁移前一样：委派指令终端上也不截断


def test_the_limit_is_read_per_call(start_logging, handler, capsys, monkeypatch):
    start_logging("cli")
    text = numbered(300)
    monkeypatch.setattr(config, "CLI_DEBUG_MAX_CHARS", "100")
    handler.on_tool_end(text, run_id=uuid.uuid4())  # 没登记过的 run：当作 Tool 返回
    out = out_of(capsys)
    assert text[:100] in out and text[:101] not in out and "共 300 字符，已截断" in out


# ── 3 文件格式 ──


def test_the_file_is_single_line_plain_text_in_order(start_logging, handler):
    logs = start_logging("cli")
    run_flow(handler)
    text = logs.text
    assert "\x1b" not in text
    assert not [ch for ch in text if "\u2500" <= ch <= "\u257f"], "文件里出现了框线 / 树形字符"
    lines = logs.lines
    assert "日志已启动" in lines[0]
    trace = [line for line in lines if " app.trace." in line]
    assert len(trace) == len([r for r in logs.records if r.name.startswith("app.trace.")])  # 一条记录一行
    assert all(_RECORD_HEAD.match(line) for line in trace), [line for line in trace if not _RECORD_HEAD.match(line)]
    assert not [line for line in lines[1:] if not _RECORD_HEAD.match(line)]  # 没有零散的续行
    order = [
        "[新请求]",
        "[长期记忆检索]",
        "委派子专家",
        "[进入子专家执行 -> MapAgent]",
        "决定调用工具",
        "[工具执行挂起]",
        "[HITL 敏感操作拦截]",
        "[HITL 恢复执行]",
        "[工具返回] execute_python_code",
        "[子专家执行完毕 (MapAgent)]",
        "输出回复",
        "[回合收尾]",
    ]
    positions = [text.index(marker) for marker in order]
    assert positions == sorted(positions), dict(zip(order, positions))


def test_arguments_are_compact_json_in_the_file_and_indented_on_the_terminal(start_logging, handler, capsys):
    logs = start_logging("cli")
    args = {"query": "台北 明天 天气", "n": 3}
    run = uuid.uuid4()
    handler.on_tool_start({"name": "web_search"}, "{}", run_id=run, inputs=args)
    assert '参数: {"query": "台北 明天 天气", "n": 3}' in logs.text
    assert '│    "query": "台北 明天 天气",' in out_of(capsys)  # 终端的框里是缩进的 JSON


def test_base64_is_in_neither_the_file_nor_the_terminal(start_logging, handler, capsys):
    logs = start_logging("cli")
    payload = "iVBORw0KGgo" + "A" * 400
    run = uuid.uuid4()
    handler.on_tool_start({"name": "read_image"}, "{}", run_id=run, inputs={"note": f"data:image/png;base64,{payload}"})
    handler.on_tool_end(f"图片 data:image/png;base64,{payload} 结束", run_id=run)
    out = out_of(capsys)
    for where in (logs.text, out):
        assert "<Base64 Image>" in where and "iVBORw0KGgo" not in where and payload not in where


# ── 4 思考 ──


def _think(handler, text="先查路线，再回答"):
    run = start_llm(handler)
    handler.on_llm_end(
        result([{"type": "thinking", "thinking": text}], tool_calls=[call("web_search", {"query": "x"})]), run_id=run
    )


def test_thinking_logger_name_matches_what_logging_config_gates():
    assert cli_logger._thinking_log.name == lc.THINKING_LOGGER


@pytest.mark.parametrize("switch", [False, True])
def test_thinking_is_on_the_terminal_and_only_in_the_file_with_the_switch(start_logging, handler, capsys, switch):
    logs = start_logging("cli", thinking=switch)
    _think(handler, "先查路线，再回答")
    assert "先查路线，再回答" in out_of(capsys)  # 终端照旧显示
    assert ("先查路线，再回答" in logs.text) is switch
    thinking = [r for r in logs.records if r.name == lc.THINKING_LOGGER]
    assert [r.levelname for r in thinking] == ["DEBUG"]
    if switch:
        assert any("app.trace.thinking" in line and "DEBUG" in line for line in logs.lines)


@pytest.mark.parametrize("switch", [False, True])
def test_server_mode_only_produces_thinking_with_the_switch(start_logging, handler, capsys, switch):
    logs = start_logging("server", thinking=switch)
    _think(handler, "先查路线，再回答")
    assert [r.name for r in logs.records if r.name == lc.THINKING_LOGGER] == ([lc.THINKING_LOGGER] if switch else [])
    assert ("先查路线，再回答" in logs.text) is switch
    assert "先查路线，再回答" not in out_of(capsys)  # server 非 TTY：终端本来就只有 WARNING+


# ── 5 CLI_DEBUG ──


def test_cli_debug_off_silences_the_terminal_but_not_the_file(start_logging, handler, capsys):
    logs = start_logging("cli", debug="0")
    run_flow(handler)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert "[新请求]" in logs.text and "[回合收尾]" in logs.text and "委派子专家" in logs.text


def test_errors_still_reach_the_terminal_when_cli_debug_is_off(start_logging, handler, capsys):
    logs = start_logging("cli", debug="0")
    run = uuid.uuid4()
    handler.on_tool_start({"name": "read_file"}, "{}", run_id=run, inputs={"path": "x"})
    try:
        raise ValueError("参数不合法")
    except ValueError as e:
        handler.on_tool_error(e, run_id=run)
    out = out_of(capsys)
    assert "[工具异常]" in out and "ValueError" in out and "参数不合法" in out and "╭─" in out
    assert "Traceback" not in out  # 终端的框不带栈
    assert "[工具异常]" in logs.text and "\tTraceback (most recent call last)" in logs.text  # 栈在文件里
    assert "\tValueError: 参数不合法" in logs.text


def test_tool_elapsed_is_still_computed_when_the_terminal_is_off(start_logging, handler):
    logs = start_logging("cli", debug="0")
    run = uuid.uuid4()
    handler.on_tool_start({"name": "web_search"}, "{}", run_id=run, inputs={"query": "x"})
    handler._tool_runs[run]["start"] -= 7.0  # 假装已经跑了 7 秒
    handler.on_tool_end("结果", run_id=run)
    assert re.search(r"\[工具返回\] web_search \(耗时 7\.\d\ds\)", logs.text), logs.text
    assert handler._tool_runs == {}  # 登记过的 run 一定被取走


def test_unfinished_tool_runs_are_popped_by_errors_too(start_logging, handler):
    start_logging("cli", debug="0")
    run = uuid.uuid4()
    handler.on_tool_start({"name": "web_search"}, "{}", run_id=run, inputs={"query": "x"})
    handler.on_tool_error(RuntimeError("boom"), run_id=run)
    assert handler._tool_runs == {}


# ── 6 级别与 logger 名 ──


def _levels(logs):
    return [(r.name.removeprefix("app.trace."), r.levelname) for r in logs.records]


def test_every_event_is_on_its_own_logger_at_its_own_level(start_logging, handler):
    logs = start_logging("cli")

    def seen(act):
        logs.records.clear()
        act()
        return _levels(logs)

    assert seen(lambda: cli_logger.log_turn_start("你好")) == [("turn", "INFO")]
    assert seen(lambda: cli_logger.log_turn_end("好", 0, False, 1.0)) == [("turn", "INFO")]
    assert seen(lambda: cli_logger.log_memory_status(True, "记忆")) == [("memory", "INFO")]
    assert seen(lambda: cli_logger.log_memory_status(False)) == [("memory", "INFO")]
    for kind in ("SUSPEND", "AWAITING_APPROVAL", "RESUMED", "REMIND"):
        assert seen(lambda kind=kind: cli_logger.log_hitl_status(kind, "y")) == [("hitl", "INFO")], kind
    assert seen(lambda: start_llm(handler)) == [("llm", "INFO")]
    assert seen(lambda: handler.on_llm_start({"kwargs": {"model": "m"}}, ["p"], run_id=uuid.uuid4())) == [
        ("llm", "INFO")
    ]

    run = start_llm(handler)
    assert seen(lambda: handler.on_llm_end(result("好的"), run_id=run)) == [
        ("llm", "INFO"),
        ("llm", "INFO"),
    ]  # 结束 + 回复
    run = start_llm(handler)
    both = result([{"type": "thinking", "thinking": "想"}], tool_calls=[call("web_search", {"query": "x"})])
    assert seen(lambda: handler.on_llm_end(both, run_id=run)) == [
        ("llm", "INFO"),
        ("thinking", "DEBUG"),
        ("tool", "INFO"),
    ]
    run = start_llm(handler)
    task = call("task", {"subagent_type": "MapAgent", "description": "查路线"})
    assert seen(lambda: handler.on_llm_end(result("", tool_calls=[task]), run_id=run)) == [
        ("llm", "INFO"),
        ("tool", "INFO"),
    ]
    run = start_llm(handler)
    empty = result("", finish_reason="length")
    assert seen(lambda: handler.on_llm_end(empty, run_id=run)) == [
        ("llm", "INFO"),
        ("llm", "INFO"),
    ]  # 空回复的 finish_reason 行是 INFO

    tool = uuid.uuid4()
    assert seen(lambda: handler.on_tool_start({"name": "web_search"}, "{}", run_id=tool, inputs={"q": "x"})) == [
        ("tool", "INFO")
    ]
    assert seen(lambda: handler.on_tool_end("结果", run_id=tool)) == [("tool", "INFO")]
    sub = uuid.uuid4()
    args = {"subagent_type": "MapAgent", "description": "查路线"}
    assert seen(lambda: handler.on_tool_start({"name": "task"}, "{}", run_id=sub, inputs=args)) == [("tool", "INFO")]
    assert seen(lambda: handler.on_tool_end("战报", run_id=sub)) == [
        ("tool", "INFO"),
        ("tool", "INFO"),
    ]  # 执行完毕 + 战报摘要

    # 中断（HITL 挂起）不是错误
    run = start_llm(handler)
    assert seen(lambda: handler.on_llm_error(GraphInterrupt(), run_id=run)) == [("hitl", "INFO")]
    tool = uuid.uuid4()
    handler.on_tool_start({"name": "execute_python_code"}, "{}", run_id=tool, inputs={"code": "1"})
    assert seen(lambda: handler.on_tool_error(GraphInterrupt(), run_id=tool)) == [("hitl", "INFO")]


def test_errors_are_error_level_and_carry_the_exception(start_logging, handler):
    logs = start_logging("cli")
    run = start_llm(handler)
    logs.records.clear()
    try:
        raise TimeoutError("模型网关 60 秒未响应")
    except TimeoutError as e:
        handler.on_llm_error(e, run_id=run)
    (record,) = logs.records
    assert (record.name, record.levelname) == ("app.trace.llm", "ERROR")
    assert record.exc_info and isinstance(record.exc_info[1], TimeoutError)
    assert "\tTraceback (most recent call last)" in logs.text and "\tTimeoutError: 模型网关 60 秒未响应" in logs.text
    assert "[LLM 调用异常] MainAgent (Orchestrator)" in logs.text

    tool = uuid.uuid4()
    handler.on_tool_start({"name": "read_file"}, "{}", run_id=tool, inputs={"path": "x"})
    logs.records.clear()
    handler.on_tool_error(ValueError("参数不合法"), run_id=tool)  # 没有被 raise 过的异常对象：也不能出错
    (record,) = logs.records
    assert (record.name, record.levelname) == ("app.trace.tool", "ERROR")
    assert "ValueError: 参数不合法" in logs.text


# ── 7 一整个回合：同一个 turn / sid / uid ──


def test_a_whole_turn_carries_the_same_turn_sid_and_uid(start_logging, handler):
    logs = start_logging("cli")
    run_flow(handler)
    trace = [line for line in logs.lines if " app.trace." in line]
    assert len(trace) >= 12
    assert all(f"sid={SID[:8]} uid=owner turn={TURN} |" in line for line in trace), trace
    names = {re.search(r" (app\.trace\.\w+) ", line).group(1) for line in trace}
    assert names == {"app.trace.turn", "app.trace.llm", "app.trace.tool", "app.trace.hitl", "app.trace.memory"}
    assert "app.trace.thinking" not in names  # 没有思考内容，且默认也不写文件


# ── 8 server 模式 ──


def test_server_mode_keeps_the_trace_in_the_file_and_off_stderr(start_logging, handler, capsys):
    logs = start_logging("server")
    run_flow(handler)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""  # INFO 的执行脉络不进 journald
    assert "[新请求]" in logs.text and "[回合收尾]" in logs.text

    run = uuid.uuid4()
    handler.on_tool_start({"name": "read_file"}, "{}", run_id=run, inputs={"path": "x"})
    handler.on_tool_error(ValueError("参数不合法"), run_id=run)
    err = capsys.readouterr().err
    assert "[工具异常] read_file" in err and "参数不合法" in err  # ERROR 以纯文本进 journald
    assert "╭" not in err and "\x1b" not in err


# ── 9 子专家战报摘要 ──


def _finish_subagent(handler, output) -> None:
    run = uuid.uuid4()
    args = {"subagent_type": "MapAgent", "description": "查路线"}
    handler.on_tool_start({"name": "task"}, str(args), run_id=run, inputs=args)
    handler.on_tool_end(output, run_id=run)


def _report_record(logs) -> logging.LogRecord:
    (rec,) = [r for r in logs.records if "子专家战报摘要" in r.getMessage()]
    return rec


def _report_line(logs) -> str:
    (line,) = [line for line in logs.lines if "子专家战报摘要" in line]
    return line


def test_subagent_report_of_a_command_is_only_the_last_tool_message(start_logging, handler, capsys):
    logs = start_logging("cli")
    messages = [
        ToolMessage(content="早先的汇报 FIRST_x1", tool_call_id="a"),
        AIMessage(content="中间的 AI 文本 MID_y2"),
        ToolMessage(content="【内部专家汇报】最终战报 LAST_z3", tool_call_id="b"),
    ]
    cmd = Command(update={"files": {}, "messages": messages})
    before = repr(cmd)
    out_of(capsys)
    _finish_subagent(handler, cmd)

    assert repr(cmd) == before and cmd.update["messages"] is messages and len(messages) == 3, "不能改业务返回值"
    assert _report_record(logs).getMessage().endswith(" | 【内部专家汇报】最终战报 LAST_z3")
    assert _report_line(logs).endswith(" | 【内部专家汇报】最终战报 LAST_z3")
    for absent in ("Command(", "FIRST_x1", "MID_y2"):
        assert absent not in logs.text, absent
    shown = out_of(capsys)
    assert "子专家战报摘要" in shown and "LAST_z3" in shown
    for absent in ("Command(", "FIRST_x1", "MID_y2"):
        assert absent not in shown, absent


def test_subagent_report_content_blocks_fall_back_to_str(start_logging, handler):
    logs = start_logging("cli")
    blocks = [{"type": "text", "text": "块状战报 BLOCK_q7"}]
    _finish_subagent(handler, Command(update={"messages": [ToolMessage(content=blocks, tool_call_id="b")]}))
    assert _report_record(logs).getMessage().endswith(" | " + str(blocks))
    assert "Command(" not in logs.text


class _BrokenUpdate(dict):
    def get(self, *a, **k):
        raise RuntimeError("broken update")


class _LooksLikeCommand:
    """有 update 字典、但不是 langgraph 的 Command：只认 Command，别的对象原样记录。"""

    def __init__(self, update):
        self.update = update

    def __repr__(self) -> str:
        return f"_LooksLikeCommand(update={self.update!r})"


@pytest.mark.parametrize(
    "output",
    [
        "路线：机场捷运直达",
        Command(update={"messages": [AIMessage(content="只有 AI 消息")]}),
        Command(goto="somewhere"),
        Command(update=_BrokenUpdate(messages=[ToolMessage(content="不该被取出", tool_call_id="b")])),
        _LooksLikeCommand(update={"messages": [ToolMessage(content="不是 Command 不该被取出", tool_call_id="b")]}),
    ],
    ids=[
        "plain-string",
        "command-without-tool-message",
        "command-without-update",
        "update-raises",
        "not-a-command-but-has-update",
    ],
)
def test_subagent_report_of_anything_else_is_recorded_as_before(start_logging, handler, output):
    logs = start_logging("cli")
    before = repr(output)
    _finish_subagent(handler, output)
    full, _shown = cli_logger._texts(output)
    assert _report_record(logs).getMessage().endswith(" | " + full)
    assert repr(output) == before


def test_plain_tool_returns_are_not_affected(start_logging, handler):
    logs = start_logging("cli")
    cmd = Command(update={"messages": [ToolMessage(content="写入完成 DONE_k9", tool_call_id="b")]})
    run = uuid.uuid4()
    handler.on_tool_start({"name": "write_file"}, "{}", run_id=run, inputs={"path": "x"})
    handler.on_tool_end(cmd, run_id=run)
    (rec,) = [r for r in logs.records if "[工具返回] write_file" in r.getMessage()]
    assert rec.getMessage().endswith(" | " + cli_logger._texts(cmd)[0]) and "Command(" in rec.getMessage()
