"""QQ 插件（plugins/chat.py）与 CLI 入口（main.py）改成 logging 之后的级别与内容（原生 pytest，共享道；Phase 5 Commit C）。

不启动 NoneBot，加载方式同 test_progress_plugin。记录直接用挂在 logger 上的 handler 收（不用 caplog，理由见 test_services_logging.py）。

  1  顶层兜底带栈（任务说明第 5 节）：初始化 / 调度器启动 / 调度器停止 / 关闭失败、handle_chat 兜底都是 ERROR + exc_info；
     handle_chat 兜底的文案只有类型名，回复用户的兜底文案不变
  2  QQ 外部调用失败一律 WARNING、不带栈、openid 只显示前 8 位；被忽略的事件是 INFO；图片解码失败 WARNING 带栈
  3  logger 名固定是 plugins.chat（测试以别的模块名加载本文件，也不能落到项目 logger 根集合之外）
  4  main.py：「❌ 运行出错」的 print 保留，另记一条 cli logger 的 ERROR + 栈
  5  plugins/chat.py 里不再有 print / traceback
"""

import ast
import importlib.util
import logging
from pathlib import Path

import pytest
from nonebot.adapters.qq.event import C2CMessageCreateEvent
from nonebot.adapters.qq.message import Message, MessageSegment
from nonebot.adapters.qq.models import FriendAuthor
from nonebot.exception import FinishedException

from app import config

ROOT = Path(__file__).resolve().parent.parent
OPENID = "MEMBERAAA0001"
LEAK_MARK = "do-not-log-this-detail"


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _attach(name: str):
    handler = _ListHandler()
    target = logging.getLogger(name)
    target.addHandler(handler)
    return handler, target


@pytest.fixture
def logs():
    handler, target = _attach("plugins.chat")
    yield handler
    target.removeHandler(handler)


@pytest.fixture
def cli_logs():
    handler, target = _attach("cli")
    yield handler
    target.removeHandler(handler)


def _load_chat_plugin():
    import nonebot

    class _Driver:
        def on_startup(self, func):
            return func

        def on_shutdown(self, func):
            return func

    class _MatcherFactory:
        def handle(self):
            return lambda func: func

    orig = (nonebot.on_message, nonebot.get_driver)
    nonebot.on_message = lambda *a, **k: _MatcherFactory()
    nonebot.get_driver = lambda: _Driver()
    try:
        spec = importlib.util.spec_from_file_location("chat_plugin_logging_under_test", ROOT / "plugins" / "chat.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        nonebot.on_message, nonebot.get_driver = orig
    return mod


@pytest.fixture
def plugin():
    return _load_chat_plugin()


class FakeMatcher:
    def __init__(self):
        self.sent = []

    async def finish(self, message=None):
        self.sent.append(message)
        raise FinishedException()


def c2c_event(openid, text="帮我查X"):
    sub = type(
        "C2CMessageCreateEvent",
        (C2CMessageCreateEvent,),
        {"get_message": lambda self: Message([MessageSegment.text(text)])},
    )
    return sub.model_construct(author=FriendAuthor.model_construct(id="x", user_openid=openid))


def _errors_with_trace(handler) -> list[str]:
    for r in handler.records:
        assert r.levelno == logging.ERROR and r.exc_info and isinstance(r.exc_info[1], RuntimeError), r.getMessage()
    return [r.getMessage() for r in handler.records]


def _plain_warnings(handler) -> list[str]:
    for r in handler.records:
        assert r.levelno == logging.WARNING and r.exc_info is None, (r.levelname, r.getMessage())
        assert LEAK_MARK not in r.getMessage() and OPENID not in r.getMessage()
    return [r.getMessage() for r in handler.records]


async def _raise(*a, **k):
    raise RuntimeError("boom")


# ── 1 顶层兜底 ──


async def test_init_failure_is_an_error_with_traceback(plugin, logs, monkeypatch):
    monkeypatch.setattr(plugin.chat_service, "init_service", _raise)
    monkeypatch.setattr(plugin.chat_service, "is_initialized", lambda: False)
    await plugin.init_system()
    assert _errors_with_trace(logs) == ["[ERROR] chat_service 初始化失败: boom"]


async def test_scheduler_start_failure_is_an_error_with_traceback(plugin, logs, monkeypatch):
    async def ok():
        return None

    def start_fails(**kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugin.chat_service, "init_service", ok)
    monkeypatch.setattr(plugin.chat_service, "is_initialized", lambda: True)
    monkeypatch.setattr(config, "SCHEDULER_ENABLED", True)
    monkeypatch.setattr(plugin.scheduler_service, "start", start_fails)
    await plugin.init_system()
    assert _errors_with_trace(logs) == ["[ERROR] 定时任务调度器启动失败: boom"]


async def test_shutdown_failures_are_errors_with_traceback(plugin, logs, monkeypatch):
    monkeypatch.setattr(plugin.scheduler_service, "stop", _raise)
    monkeypatch.setattr(plugin.chat_service, "shutdown_service", _raise)
    await plugin.shutdown_system()
    assert _errors_with_trace(logs) == ["[ERROR] 定时任务调度器停止失败: boom", "[ERROR] chat_service 关闭失败: boom"]


async def test_handle_chat_fallback_is_an_error_with_traceback(plugin, logs, monkeypatch):
    async def process_fails(text, image_url=None, *, identity, **kw):
        raise RuntimeError(LEAK_MARK)

    monkeypatch.setattr(plugin.chat_service, "process_message", process_fails)
    monkeypatch.setattr(plugin.chat_service, "is_initialized", lambda: True)
    monkeypatch.setattr(config, "PROGRESS_ENABLED", False)
    matcher = FakeMatcher()
    with pytest.raises(FinishedException):
        await plugin.handle_chat(matcher, c2c_event(OPENID))
    assert matcher.sent == ["处理时出了点问题，请稍后再试"]
    [rec] = logs.records
    assert rec.levelno == logging.ERROR and rec.exc_info and str(rec.exc_info[1]) == LEAK_MARK
    assert rec.getMessage() == "[plugins.chat] 处理私聊消息出错，已回复兜底文案: RuntimeError", (
        "文案只有类型名，正文只在栈里"
    )


# ── 2 QQ 外部调用 ──


async def test_unclassified_push_failure_is_a_plain_warning(plugin, logs, monkeypatch):
    import nonebot

    class FakeBot:
        async def send_to_c2c(self, *, openid, message):
            raise RuntimeError(LEAK_MARK)

    monkeypatch.setattr(plugin, "QQBot", FakeBot)
    monkeypatch.setattr(nonebot, "get_bots", lambda: {"b": FakeBot()})
    with pytest.raises(plugin.scheduler_service.PushError):
        await plugin._qq_push(OPENID, "提醒")
    assert _plain_warnings(logs) == ["[plugins.chat] 主动推送异常 openid=MEMBERAA RuntimeError"]


def test_file_error_is_a_plain_warning(plugin, logs):
    plugin._log_file_error(OPENID, "上传", RuntimeError(LEAK_MARK), label="交付文件")
    assert _plain_warnings(logs) == ["[plugins.chat] 交付文件上传失败 openid=MEMBERAA RuntimeError"]


def test_ignored_event_is_info(plugin, logs, monkeypatch):
    monkeypatch.setattr(plugin, "_last_ignored_log", {})
    plugin._log_ignored("GroupAtMessageCreateEvent", "[plugins.chat] 忽略非私聊（C2C）事件: GroupAtMessageCreateEvent")
    [rec] = logs.records
    assert (rec.levelno, rec.getMessage()) == (
        logging.INFO,
        "[plugins.chat] 忽略非私聊（C2C）事件: GroupAtMessageCreateEvent",
    )


def test_image_decode_failure_is_a_warning_with_traceback(plugin, logs):
    seg = plugin._make_image_segment("data:image/png;base64-without-comma")
    assert seg.data.get("text") == "[图片发送失败]"
    [rec] = logs.records
    assert rec.levelno == logging.WARNING and rec.exc_info is not None
    assert rec.getMessage().startswith("[WARN] _make_image_segment 解码失败: ")


# ── 3 logger 名 ──


def test_logger_name_is_fixed_whatever_the_module_name(plugin):
    assert plugin.__name__ == "chat_plugin_logging_under_test"
    assert plugin.logger.name == "plugins.chat"


# ── 4 main.py ──


def test_cli_run_error_keeps_the_print_and_logs_an_error_with_traceback(cli_logs, capsys):
    spec = importlib.util.spec_from_file_location("cli_main_logging_under_test", ROOT / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Turn:
        def result(self):
            raise RuntimeError("boom")

    mod._report_turn(Turn(), stop_sent=False)
    assert "❌ 运行出错: boom" in capsys.readouterr().out, "CLI 界面上的那一行照旧"
    [rec] = cli_logs.records
    assert rec.levelno == logging.ERROR and rec.getMessage() == "❌ 运行出错: RuntimeError"
    assert rec.exc_info and str(rec.exc_info[1]) == "boom"


# ── 5 不再有 print ──


def test_no_print_left_in_plugin():
    source = (ROOT / "plugins" / "chat.py").read_text(encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "print" for n in calls)
    assert "traceback" not in source
