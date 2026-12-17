"""agents / runtime / utils 改成 logging 之后的级别与内容（原生 pytest，共享道；Phase 6 Commit C）。

不 import orchestrator / 专家（会拉起模型与 MCP 的装配）：日志调用的级别与是否带栈用源码 AST 钉住；
utils 的两个模块是纯函数，另做行为用例。记录直接用挂在 logger 上的 handler 收（不用 caplog，理由见 test_services_logging.py）。

  1  每一处日志调用的方法与是否带 exc_info（且不多不少）
  2  desktop_agent 不再有 ANSI；日志文本不以换行开头；这些文件里不再有 print
  3  images：解码失败是 ERROR + 栈，返回值不变；schedule_time：时区回落是 WARNING 不带栈，同名只记一次
"""

import ast
import logging
from pathlib import Path

import pytest

from app.utils import images, schedule_time

APP = Path(__file__).resolve().parent.parent / "app"
FILES = (
    "agents/orchestrator.py",
    "agents/experts/desktop_agent.py",
    "agents/experts/code_agent.py",
    "agents/experts/file_agent.py",
    "runtime/progress.py",
    "runtime/steering.py",
    "utils/images.py",
    "utils/schedule_time.py",
)

EXPECTED = [
    ("agents/orchestrator.py", "Failed to register harness profile", "warning", True),
    ("agents/orchestrator.py", "未获取到 convert_to_markdown 工具", "warning", False),
    ("agents/orchestrator.py", "MapAgent 没有任何高德工具", "warning", False),
    ("agents/experts/desktop_agent.py", "已拒绝工具", "warning", False),
    ("agents/experts/desktop_agent.py", "请求授权...", "info", False),
    ("agents/experts/desktop_agent.py", "用户已授权执行高危按键", "info", False),
    ("agents/experts/desktop_agent.py", "用户拒绝了高危按键", "info", False),
    # 每次工具调用一条，与 app.trace.tool 的回调记录重复：和 [Tool Call] 一样记 DEBUG（Phase 7 用户复核）
    ("agents/experts/desktop_agent.py", "正在执行操作", "debug", False),
    ("agents/experts/code_agent.py", "SandboxOutputsMiddleware warning", "warning", True),
    ("agents/experts/file_agent.py", "[run_host_command] 已拒绝", "warning", False),
    ("runtime/progress.py", "已发送第", "info", False),
    ("runtime/progress.py", "进度推送失败（非致命", "warning", False),
    ("runtime/progress.py", "解析模型响应失败", "warning", False),
    ("runtime/steering.py", "补全并入消息失败", "warning", False),
    ("runtime/steering.py", "[steering] 并入", "info", False),
    ("utils/images.py", "Error compressing image", "exception", False),
    ("utils/images.py", "Error encoding image bytes", "exception", False),
    ("utils/schedule_time.py", "回落到系统本地时区", "warning", False),
]


def _source(name: str) -> str:
    return (APP / name).read_text(encoding="utf-8")


def _logger_calls(name: str) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(ast.parse(_source(name)))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "logger"
        and n.args
    ]


@pytest.mark.parametrize(("name", "needle", "method", "exc"), EXPECTED, ids=[f"{e[0]}:{e[1]}" for e in EXPECTED])
def test_level_and_traceback_of_each_call(name, needle, method, exc):
    hits = [c for c in _logger_calls(name) if needle in ast.unparse(c.args[0])]
    assert len(hits) == 1, (name, needle, [ast.unparse(c) for c in hits])
    assert hits[0].func.attr == method, (needle, hits[0].func.attr)
    assert any(k.arg == "exc_info" for k in hits[0].keywords) == exc, needle


def test_every_logger_call_is_pinned():
    for name in FILES:
        assert len(_logger_calls(name)) == len([e for e in EXPECTED if e[0] == name]), name


@pytest.mark.parametrize("name", FILES)
def test_no_ansi_no_leading_newline_no_print(name):
    source = _source(name)
    assert "\\033[" not in source and "\x1b[" not in source, name
    for call in _logger_calls(name):
        first = call.args[0]
        head = first.values[0] if isinstance(first, ast.JoinedStr) and first.values else first
        if isinstance(head, ast.Constant) and isinstance(head.value, str):
            assert not head.value.startswith("\n"), (name, ast.unparse(call))
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "print" for n in calls), name


def test_desktop_hitl_text_without_ansi():
    unparsed = [ast.unparse(c.args[0]) for c in _logger_calls("agents/experts/desktop_agent.py")]
    assert any("🔴 [DesktopAgent HITL]: 危险工具 '{tool_name}' 请求授权..." in s for s in unparsed), unparsed
    assert any("🤖 [DesktopAgent] 正在执行操作: {tool_name}, 参数: {args}" in s for s in unparsed), unparsed


# ── 3 utils 的行为 ──


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def logs():
    handler = _ListHandler()
    target = logging.getLogger("app.utils")
    target.addHandler(handler)
    yield handler
    target.removeHandler(handler)


def test_compress_failure_is_an_error_with_traceback(logs, tmp_path):
    missing = tmp_path / "nope.png"
    assert images.compress_image_to_base64(str(missing)) == ""
    [rec] = logs.records
    assert rec.name == "app.utils.images" and rec.levelno == logging.ERROR and rec.exc_info
    assert rec.getMessage().startswith(f"Error compressing image {missing}: ")


def test_encode_failure_is_an_error_with_traceback(logs):
    assert images.encode_image_bytes(b"not-an-image", max_side=10, quality=80) is None
    [rec] = logs.records
    assert rec.levelno == logging.ERROR and rec.exc_info and rec.getMessage().startswith("Error encoding image bytes: ")


def test_timezone_fallback_is_a_plain_warning_once(logs):
    schedule_time.clear_tz_cache()
    try:
        schedule_time.get_tz("Not/AZone")
        schedule_time.get_tz("Not/AZone")
    finally:
        schedule_time.clear_tz_cache()
    [rec] = logs.records
    assert (rec.name, rec.levelno, rec.exc_info) == ("app.utils.schedule_time", logging.WARNING, None)
    assert (
        rec.getMessage() == "[WARN] schedule_time: 时区 'Not/AZone' 不可用（名字无效或缺少 tzdata），回落到系统本地时区"
    )
