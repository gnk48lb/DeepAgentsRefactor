"""基础设施层（app/infra）改成 logging 之后的级别与内容（原生 pytest，共享道；Phase 6 Commit D）。

不连 MCP / 浏览器 / Milvus / Docker / Modal：依赖换成假的。记录直接用挂在 app.infra 上的 handler 收（不用 caplog，理由见 test_services_logging.py）。

  1  每一处日志调用的方法与是否带 exc_info（AST 钉住，且不多不少）
  2  modal_support._console：先 _redact 再输出、WARNING、不带栈
  3  关闭失败（Milvus / 浏览器 / checkpointer）与嵌套 checkpoint 清理失败是 WARNING + 栈；
     schedule_store 监听器出错只打类型名；MCP 占位符缺失是 WARNING 不带栈
  4  这些文件里不再有 print / traceback，日志文本不以换行开头
"""

import ast
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.infra import browser_service, checkpointer, mcp_service, milvus_client, modal_support, schedule_store

INFRA = Path(__file__).resolve().parent.parent / "app" / "infra"
FILES = (
    "mcp_service.py",
    "browser_service.py",
    "checkpointer.py",
    "milvus_client.py",
    "schedule_store.py",
    "modal_box.py",
    "sandbox.py",
    "modal_support.py",
)
LEAK_MARK = "do-not-log-this-detail"

EXPECTED = [
    ("mcp_service.py", "未在 config 或环境变量中找到", "warning", False),
    ("mcp_service.py", "MCP 已初始化，跳过", "info", False),
    ("mcp_service.py", "加载 MCP 配置文件", "info", False),
    ("mcp_service.py", "个 MCP 服务：", "info", False),
    ("mcp_service.py", "正在连接 MCP 服务器", "info", False),
    ("mcp_service.py", "] 获取到 ", "info", False),
    ("mcp_service.py", "工具拉取失败", "warning", False),
    ("mcp_service.py", "MCP 工具初始化完成", "info", False),
    ("mcp_service.py", "个)：", "info", False),
    ("mcp_service.py", "正在关闭所有 MCP 服务", "info", False),
    ("mcp_service.py", "所有 MCP 服务已安全关闭", "info", False),
    ("browser_service.py", "正在启动可见模式浏览器", "info", False),
    ("browser_service.py", "数据目录", "info", False),
    ("browser_service.py", "浏览器进程启动成功", "info", False),
    ("browser_service.py", "浏览器启动失败", "warning", False),
    ("browser_service.py", "浏览器进程已关闭", "info", False),
    ("browser_service.py", "关闭浏览器失败", "warning", True),
    ("browser_service.py", "路径已全自动绝对化", "debug", False),
    ("browser_service.py", "[BrowserAgent Error]", "exception", False),
    ("checkpointer.py", "checkpointer 关闭失败", "warning", True),
    ("checkpointer.py", "嵌套 checkpoint 清理失败", "warning", True),
    ("milvus_client.py", "关闭客户端异常", "warning", True),
    ("schedule_store.py", "变更监听器出错", "warning", False),
    ("modal_box.py", "[Modal Run #", "info", False),
    ("sandbox.py", "[Sandbox Run #", "info", False),
    ("modal_support.py", "_redact(message)", "warning", False),
    ("modal_support.py", "json.dumps(record", "info", False),  # 审计日志自己的 logger（gnk48.modal_audit），原有，不动
]


def _source(name: str) -> str:
    return (INFRA / name).read_text(encoding="utf-8")


_LEVEL_METHODS = {"debug", "info", "warning", "error", "exception", "critical"}


def _logger_calls(name: str) -> list[ast.Call]:
    """只数写记录的调用：modal_support 的审计 logger 还有 setLevel / addHandler / removeHandler，那些不是日志记录。"""
    return [
        n
        for n in ast.walk(ast.parse(_source(name)))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "logger"
        and n.func.attr in _LEVEL_METHODS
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
def test_no_print_no_traceback_no_leading_newline(name):
    source = _source(name)
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "print" for n in calls), name
    assert "traceback" not in source, name
    for call in _logger_calls(name):
        first = call.args[0]
        head = first.values[0] if isinstance(first, ast.JoinedStr) and first.values else first
        if isinstance(head, ast.Constant) and isinstance(head.value, str):
            assert not head.value.startswith("\n"), (name, ast.unparse(call))


# ── 行为 ──


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def one(self, name: str) -> logging.LogRecord:
        [rec] = [r for r in self.records if r.name == name]
        return rec


@pytest.fixture
def logs():
    handler = _ListHandler()
    target = logging.getLogger("app.infra")
    target.addHandler(handler)
    yield handler
    target.removeHandler(handler)


def _boom(*a, **k):
    raise RuntimeError("boom")


async def _aboom(*a, **k):
    raise RuntimeError("boom")


def _warning_with_trace(rec: logging.LogRecord, message: str) -> None:
    assert rec.levelno == logging.WARNING and rec.exc_info and str(rec.exc_info[1]) == "boom", rec.getMessage()
    assert rec.getMessage() == message


def test_console_redacts_first_and_has_no_traceback(logs):
    try:
        raise RuntimeError("MODAL_TOKEN_ID=leakedvalue123")
    except RuntimeError as e:
        modal_support._console(f"⚠️ [modal] 创建云端沙箱失败（auth）: {e}")
    rec = logs.one("app.infra.modal_support")
    assert (rec.levelno, rec.exc_info) == (logging.WARNING, None), "栈里的异常正文不经过 _redact，不能带"
    assert "leakedvalue123" not in rec.getMessage() and "***" in rec.getMessage(), rec.getMessage()


def test_milvus_close_failure_is_a_warning_with_traceback(logs, monkeypatch):
    monkeypatch.setattr(milvus_client, "client", SimpleNamespace(close=_boom))
    milvus_client.close_client()
    assert milvus_client.client is None
    _warning_with_trace(logs.one("app.infra.milvus_client"), "[MilvusClient] ❌ 关闭客户端异常: boom")


async def test_browser_close_failure_is_a_warning_with_traceback(logs, monkeypatch):
    monkeypatch.setattr(browser_service, "_browser", SimpleNamespace(kill=_aboom))
    await browser_service.close_browser()
    assert browser_service._browser is None
    _warning_with_trace(logs.one("app.infra.browser_service"), "[BrowserService] ❌ 关闭浏览器失败: boom")


async def test_checkpointer_close_failure_is_a_warning_with_traceback(logs):
    await checkpointer.close_checkpointer(SimpleNamespace(conn=SimpleNamespace(close=_aboom)))
    _warning_with_trace(logs.one("app.infra.checkpointer"), "⚠️ 警告：checkpointer 关闭失败 (非致命): boom")


async def test_nested_prune_failure_is_a_warning_with_traceback_and_returns_zero(logs):
    assert await checkpointer.prune_nested_checkpoints(SimpleNamespace(), "t") == 0
    rec = logs.one("app.infra.checkpointer")
    assert rec.levelno == logging.WARNING and rec.exc_info is not None
    assert rec.getMessage().startswith("⚠️ 警告：嵌套 checkpoint 清理失败 (非致命): ")


def test_listener_failure_keeps_type_name_only(logs):
    store = schedule_store.ScheduleStore.__new__(schedule_store.ScheduleStore)
    store._listeners_lock = threading.Lock()
    called = []

    def bad():
        raise RuntimeError(LEAK_MARK)

    store._listeners = [bad, lambda: called.append(1)]
    store._notify()
    assert called == [1], "单个回调出错不影响其他回调"
    rec = logs.one("app.infra.schedule_store")
    assert (rec.levelno, rec.exc_info, rec.getMessage()) == (
        logging.WARNING,
        None,
        "[WARN] schedule_store: 变更监听器出错: RuntimeError",
    )


def test_missing_mcp_placeholder_is_a_plain_warning(logs, monkeypatch):
    monkeypatch.delenv("NO_SUCH_VAR_P6D", raising=False)
    assert mcp_service._resolve_placeholder("x ${NO_SUCH_VAR_P6D} y") == "x ${NO_SUCH_VAR_P6D} y"
    rec = logs.one("app.infra.mcp_service")
    assert (rec.levelno, rec.exc_info) == (logging.WARNING, None)
    assert "${NO_SUCH_VAR_P6D}" in rec.getMessage() and rec.getMessage().endswith("已保留原样。")
