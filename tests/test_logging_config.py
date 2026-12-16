"""日志体系的单元测试：APP_LOG_* 配置项规范化、logctx、logging_config（装配 / 过滤 / 轮转 / 脱敏）。

原生 pytest：环境变量与 config 属性一律用 monkeypatch 改，不在模块顶层动全局状态。
"""

import asyncio
import contextlib
import io
import logging
import logging.config
import os
import re
import sys
import threading
import time

import pytest

from app import config
from app import logging_config as lc
from app.utils import logctx
from app.utils.context import RequestContext, get_request_context, request_context

# ---------------------------------------------------------------------------
# APP_LOG_* 配置项：非法值回落或夹紧，不抛异常
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("DEBUG", "DEBUG"),
        (" info ", "INFO"),
        ("warning", "WARNING"),
        ("WARN", "WARNING"),
        ("error", "ERROR"),
        ("CRITICAL", "CRITICAL"),
        ("", ""),
        ("verbose", ""),
        ("10", ""),
        ("NOTSET", ""),
    ],
)
def test_env_log_level_normalizes_and_falls_back(monkeypatch, raw, expected):
    monkeypatch.setenv("APP_LOG_LEVEL", raw)
    assert config._env_log_level("APP_LOG_LEVEL") == expected


def test_env_log_level_unset_means_mode_default(monkeypatch):
    monkeypatch.delenv("APP_LOG_LEVEL", raising=False)
    assert config._env_log_level("APP_LOG_LEVEL") == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", "1"),
        ("TRUE", "1"),
        ("yes", "1"),
        ("on", "1"),
        ("0", "0"),
        ("False", "0"),
        ("off", "0"),
        ("auto", "auto"),
        ("", "auto"),
        ("maybe", "auto"),
    ],
)
def test_env_log_file_normalizes(monkeypatch, raw, expected):
    monkeypatch.setenv("APP_LOG_FILE", raw)
    assert config._env_log_file("APP_LOG_FILE") == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("30", 30), ("0", 1), ("-3", 1), ("9999", 365), ("abc", 30), ("", 30), ("1.5", 30)],
)
def test_retention_days_is_clamped(monkeypatch, raw, expected):
    monkeypatch.setenv("APP_LOG_RETENTION_DAYS", raw)
    assert config._env_clamped_int("APP_LOG_RETENTION_DAYS", 30, 1, 365) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("200", 200), ("5", 10), ("99999", 10240), ("abc", 200), ("", 200)],
)
def test_max_total_mb_is_clamped(monkeypatch, raw, expected):
    monkeypatch.setenv("APP_LOG_MAX_TOTAL_MB", raw)
    assert config._env_clamped_int("APP_LOG_MAX_TOTAL_MB", 200, 10, 10240) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("200000", 200000),
        ("500000", 500000),
        ("0", 0),  # 0 = 不限
        ("-5", 200000),  # 负数回退到默认值
        ("7", 100),  # 过小的正数夹到 100
        ("abc", 200000),
        ("", 200000),
    ],
)
def test_record_max_chars_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("APP_LOG_RECORD_MAX_CHARS", raw)
    assert config._env_log_record_max("APP_LOG_RECORD_MAX_CHARS", 200000) == expected


def test_verbose_name_list_strips_dedupes_and_keeps_order(monkeypatch):
    monkeypatch.setenv("APP_LOG_VERBOSE", " httpx, langgraph ,,httpx , ")
    assert config._env_name_list("APP_LOG_VERBOSE") == ("httpx", "langgraph")
    monkeypatch.setenv("APP_LOG_VERBOSE", "")
    assert config._env_name_list("APP_LOG_VERBOSE") == ()


def test_config_module_constants_have_expected_types():
    """模块级常量在任何环境变量组合下都是规范化后的值（import 时不会崩，也不会留下原始脏值）。"""
    assert config.APP_LOG_LEVEL in ("", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    assert config.APP_LOG_FILE in ("auto", "1", "0")
    assert isinstance(config.APP_LOG_DIR, str) and config.APP_LOG_DIR
    assert 1 <= config.APP_LOG_RETENTION_DAYS <= 365
    assert 10 <= config.APP_LOG_MAX_TOTAL_MB <= 10240
    assert config.APP_LOG_RECORD_MAX_CHARS == 0 or config.APP_LOG_RECORD_MAX_CHARS >= 100
    assert isinstance(config.APP_LOG_THINKING, bool)
    assert isinstance(config.APP_LOG_VERBOSE, tuple)


# ---------------------------------------------------------------------------
# logctx：log_scope / new_turn_id / current_fields
# ---------------------------------------------------------------------------


def test_new_turn_id_is_six_hex_chars():
    ids = {logctx.new_turn_id() for _ in range(50)}
    assert all(re.fullmatch(r"[0-9a-f]{6}", i) for i in ids)
    assert len(ids) > 1


def test_log_scope_binds_and_restores():
    assert logctx.current_fields() == (None, None, None)
    with logctx.log_scope(session_id="s1", user_id="u1", turn="aaaaaa"):
        assert logctx.current_fields() == ("s1", "u1", "aaaaaa")
        assert logctx.current_turn() == "aaaaaa"
    assert logctx.current_fields() == (None, None, None)
    assert logctx.current_turn() is None


def test_log_scope_nests_and_only_overrides_given_fields():
    with logctx.log_scope(user_id="u1", turn="aaaaaa"):
        with logctx.log_scope(session_id="s1"):
            assert logctx.current_fields() == ("s1", "u1", "aaaaaa")
            with logctx.log_scope(turn="bbbbbb"):
                assert logctx.current_fields() == ("s1", "u1", "bbbbbb")
            assert logctx.current_fields() == ("s1", "u1", "aaaaaa")
        assert logctx.current_fields() == (None, "u1", "aaaaaa")
    assert logctx.current_fields() == (None, None, None)


def test_log_scope_restores_after_exception():
    with pytest.raises(RuntimeError):
        with logctx.log_scope(session_id="s1"):
            raise RuntimeError("boom")
    assert logctx.current_fields().session_id is None


def test_request_context_is_read_only_fallback():
    ctx = RequestContext(user_id="owner", session_id="sess-from-ctx", is_owner=True)
    with request_context(ctx):
        assert logctx.current_fields() == ("sess-from-ctx", "owner", None)
        # log_scope 的值优先于 RequestContext，且只覆盖自己绑定的字段
        with logctx.log_scope(session_id="scoped"):
            assert logctx.current_fields() == ("scoped", "owner", None)
    assert logctx.current_fields() == (None, None, None)


def test_log_scope_never_sets_request_context():
    """RequestContext 是 require_owner() 的权限门控：为了日志设置它会让没身份的路径变成有身份。"""
    assert get_request_context() is None
    with logctx.log_scope(session_id="s1", user_id="owner", turn="aaaaaa"):
        assert get_request_context() is None


async def test_scope_is_inherited_by_tasks_and_threads_but_not_leaked_back():
    seen: dict[str, tuple] = {}

    async def child():
        seen["task"] = tuple(logctx.current_fields())
        with logctx.log_scope(session_id="inner"):
            await asyncio.sleep(0)
            seen["inner"] = tuple(logctx.current_fields())

    with logctx.log_scope(session_id="s1", user_id="u1", turn="aaaaaa"):
        await asyncio.create_task(child())
        seen["thread"] = await asyncio.to_thread(lambda: tuple(logctx.current_fields()))
        seen["after"] = tuple(logctx.current_fields())
    assert seen["task"] == ("s1", "u1", "aaaaaa")
    assert seen["inner"] == ("inner", "u1", "aaaaaa")
    assert seen["thread"] == ("s1", "u1", "aaaaaa")
    assert seen["after"] == ("s1", "u1", "aaaaaa")  # 子任务里的 log_scope 不会漏到父任务


# ---------------------------------------------------------------------------
# logging_config：装配 / 过滤 / 轮转 / 脱敏 / 钩子
# ---------------------------------------------------------------------------

_TRACKED_LOGGERS = (
    *lc.PROJECT_LOGGERS,
    lc.THINKING_LOGGER,
    "app.x",
    "somelib",
    "somelib.sub",
    "vtest_lib",
    "vtest_lib.sub",
    "uvicorn.access",
    "uvicorn.error",
    "asyncio",
)
_OPENID = "0123456789abcdef0123456789abcdef"
_FAKE_ENV_SECRET = "fake-env" + "-value-12345"  # 合成的假值，用来验证"按环境变量名枚举密钥原值"的脱敏
_LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} (?P<level>[A-Z]+) +(?P<name>\S+)  "
    r"sid=(?P<sid>\S+) uid=(?P<uid>\S+) turn=(?P<turn>\S+) \| (?P<msg>.*)$"
)


@pytest.fixture
def log_dir(monkeypatch, tmp_path):
    """干净的日志环境：目录指到 tmp，APP_LOG_* 回到默认；结束时还原 root / 项目 logger / 异常钩子。"""
    root = logging.getLogger()
    saved_root = (root.level, list(root.handlers))
    saved = {}
    for name in _TRACKED_LOGGERS:
        lg = logging.getLogger(name)
        saved[name] = (lg.level, lg.propagate, list(lg.handlers), lg.__dict__.pop("setLevel", None))
    saved_hooks = (sys.excepthook, threading.excepthook, logging.raiseExceptions)
    saved_state, lc._state = (
        lc._state,
        None,
    )  # conftest 为了不让 import main.py 装真 handler，把 setup_logging 拦成了空操作；这里要测真的
    directory = tmp_path / "logs"
    monkeypatch.setattr(config, "APP_LOG_DIR", str(directory))
    for attr, value in {
        "APP_LOG_LEVEL": "",
        "APP_LOG_FILE": "auto",
        "APP_LOG_RETENTION_DAYS": 30,
        "APP_LOG_MAX_TOTAL_MB": 200,
        "APP_LOG_RECORD_MAX_CHARS": 200000,
        "APP_LOG_THINKING": False,
        "APP_LOG_VERBOSE": (),
        "CLI_DEBUG": "1",
    }.items():
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(lc, "_git_short_sha", lambda: "abc1234")
    monkeypatch.setattr(lc, "_stdout_is_tty", lambda: False)
    for name in lc.PROJECT_LOGGERS:  # 测试支撑 handler（如果装了）不参与：这里要精确断言终端输出
        logging.getLogger(name).handlers[:] = []
    yield directory
    lc._reset_for_tests()
    lc._state = saved_state
    root.setLevel(saved_root[0])
    root.handlers[:] = saved_root[1]
    for name, (level, propagate, handlers, set_level) in saved.items():
        lg = logging.getLogger(name)
        lg.__dict__.pop("setLevel", None)
        lg.setLevel(level)
        lg.propagate = propagate
        lg.handlers[:] = handlers
        if set_level is not None:
            lg.__dict__["setLevel"] = set_level
    sys.excepthook, threading.excepthook, logging.raiseExceptions = saved_hooks


def _handlers(kind):
    return [h for h in logging.getLogger().handlers if isinstance(h, kind)]


def _console():
    (handler,) = _handlers(lc._ConsoleHandler)
    return handler


def _file_handler():
    found = _handlers(lc._DailyFileHandler)
    return found[0] if found else None


def _read(directory, name="bot.log") -> str:
    return (directory / name).read_text(encoding="utf-8")


def _records(directory, name="bot.log") -> list[re.Match]:
    """按行首时间戳切分；TAB 开头的续行归上一条。"""
    records: list[re.Match] = []
    for line in _read(directory, name).split("\n"):
        if not line or line.startswith("\t"):
            continue
        m = _LINE_RE.match(line)
        assert m, f"不是合法的日志行: {line!r}"
        records.append(m)
    return records


# ── 各模式的默认值矩阵 ──


def test_mode_cli_defaults(log_dir):
    lc.setup_logging("cli")
    assert logging.getLogger("app").level == logging.DEBUG
    assert logging.getLogger().level == logging.WARNING
    console = _console()
    assert console._stream_name == "stdout" and console.level == logging.NOTSET
    assert _file_handler() is None  # 本机 CLI 默认不落盘
    assert not log_dir.exists()


def test_mode_server_defaults_when_not_tty(log_dir):
    lc.setup_logging("server")
    assert all(logging.getLogger(n).level == logging.INFO for n in lc.PROJECT_LOGGERS)
    console = _console()
    assert console._stream_name == "stderr" and console.level == logging.WARNING  # systemd：stderr、仅 WARNING+
    fh = _file_handler()
    assert fh is not None and os.path.basename(fh.baseFilename) == "bot.log"
    assert logging.raiseExceptions is False


def test_mode_server_on_tty_behaves_like_cli_console(log_dir, monkeypatch):
    monkeypatch.setattr(lc, "_stdout_is_tty", lambda: True)
    lc.setup_logging("server")
    console = _console()
    assert console._stream_name == "stdout" and console.level == logging.NOTSET
    assert _file_handler() is not None


def test_mode_script_defaults(log_dir):
    lc.setup_logging("script")
    assert logging.getLogger("scripts").level == logging.INFO
    console = _console()
    assert console._stream_name == "stderr" and console._color_ok is False
    assert _file_handler() is None


@pytest.mark.parametrize(
    ("mode", "value", "expected"),
    [
        ("cli", "1", "cli.log"),
        ("script", "1", "script.log"),
        ("server", "0", None),
        ("server", "auto", "bot.log"),
        ("cli", "auto", None),
    ],
)
def test_app_log_file_switch(log_dir, monkeypatch, mode, value, expected):
    monkeypatch.setattr(config, "APP_LOG_FILE", value)
    lc.setup_logging(mode)
    fh = _file_handler()
    assert (None if fh is None else os.path.basename(fh.baseFilename)) == expected


@pytest.mark.parametrize(
    ("raw", "mode", "expected"),
    [
        ("WARNING", "cli", logging.WARNING),
        ("DEBUG", "server", logging.DEBUG),
        ("bogus", "cli", logging.DEBUG),  # 非法值回落到该模式的默认
        ("bogus", "server", logging.INFO),
        ("", "script", logging.INFO),
    ],
)
def test_app_log_level_override_and_fallback(log_dir, monkeypatch, raw, mode, expected):
    monkeypatch.setattr(config, "APP_LOG_LEVEL", raw)
    lc.setup_logging(mode)
    assert logging.getLogger("app").level == expected


def test_setup_is_idempotent_and_reset_restores_state(log_dir):
    root = logging.getLogger()
    before = (root.level, list(root.handlers), sys.excepthook)
    lc.setup_logging("server")
    handlers = list(root.handlers)
    lc.setup_logging("server")
    lc.setup_logging("cli")  # 已装好之后的调用一律忽略
    assert root.handlers == handlers
    assert len(_handlers(lc._ConsoleHandler)) == 1 and len(_handlers(lc._DailyFileHandler)) == 1
    lc._reset_for_tests()
    assert (root.level, list(root.handlers), sys.excepthook) == before


def test_setup_rejects_unknown_mode(log_dir):
    with pytest.raises(ValueError):
        lc.setup_logging("daemon")  # type: ignore[arg-type]


def test_unwritable_log_dir_does_not_break_startup(log_dir, monkeypatch, capsys):
    blocker = log_dir.parent / "blocker"
    blocker.write_text("x")  # 目录位置上是个普通文件：makedirs 必然失败
    monkeypatch.setattr(config, "APP_LOG_DIR", str(blocker))
    lc.setup_logging("server")
    assert _file_handler() is None
    assert "无法写日志文件" in capsys.readouterr().err


# ── 文件格式 ──


def test_file_line_format_and_no_ansi(log_dir):
    lc.setup_logging("server")
    logging.getLogger("app.x").info("hello \x1b[31m红色\x1b[0m world")
    logging.getLogger("app.x").warning("第二条")
    text = _read(log_dir)
    assert "\x1b" not in text
    first, second = _records(log_dir)[-2:]
    assert (first["level"], first["name"], first["msg"]) == ("INFO", "app.x", "hello 红色 world")
    assert (second["level"], second["msg"]) == ("WARNING", "第二条")
    assert (first["sid"], first["uid"], first["turn"]) == ("-", "-", "-")


def test_newlines_are_escaped_so_user_text_cannot_forge_lines(log_dir):
    lc.setup_logging("server")
    forged = "2026-12-14 08:00:00.000 ERROR    app.x  sid=- uid=- turn=- | 伪造"
    logging.getLogger("app.x").info("用户说：第一行\n" + forged + "\r\n第三行\x0b ")
    lines = [ln for ln in _read(log_dir).split("\n") if ln]
    forged_records = [ln for ln in lines if "| 用户说" in ln]
    assert len(forged_records) == 1
    assert "\\n" in forged_records[0] and "\\r" in forged_records[0]
    assert all(m["level"] != "ERROR" for m in _records(log_dir))  # 伪造的那行没有变成独立记录


def test_exception_traceback_continuation_lines_start_with_tab(log_dir):
    lc.setup_logging("server")
    try:
        raise RuntimeError("出事了")
    except RuntimeError:
        logging.getLogger("app.x").exception("处理失败")
    lines = _read(log_dir).rstrip("\n").split("\n")
    idx = next(i for i, ln in enumerate(lines) if "| 处理失败" in ln)
    tail = lines[idx + 1 :]
    assert tail and all(ln.startswith("\t") for ln in tail)
    assert any("RuntimeError: 出事了" in ln for ln in tail)


def test_record_length_limit_truncates_with_marker(log_dir, monkeypatch):
    monkeypatch.setattr(config, "APP_LOG_RECORD_MAX_CHARS", 300)
    lc.setup_logging("server")
    logging.getLogger("app.x").info("x " * 500)  # 带空格：纯字母数字的长串会被当成 base64 整体替换
    (record,) = [m for m in _records(log_dir) if m["name"] == "app.x"]
    assert record["msg"] == ("x " * 500)[:300] + "…(记录共 1000 字符，已截断)"


def test_record_length_zero_means_unlimited(log_dir, monkeypatch):
    monkeypatch.setattr(config, "APP_LOG_RECORD_MAX_CHARS", 0)
    lc.setup_logging("server")
    logging.getLogger("app.x").info("y " * 150000)
    (record,) = [m for m in _records(log_dir) if m["name"] == "app.x"]
    assert record["msg"] == "y " * 150000


def test_default_limit_keeps_a_4000_char_record_whole(log_dir):
    lc.setup_logging("server")
    logging.getLogger("app.x").info("z " * 2000)
    (record,) = [m for m in _records(log_dir) if m["name"] == "app.x"]
    assert record["msg"] == "z " * 2000


def test_startup_banner_goes_to_file_only(log_dir, monkeypatch, capsys):
    monkeypatch.setattr(config, "APP_LOG_FILE", "1")
    lc.setup_logging("cli")
    assert capsys.readouterr().out == ""  # 终端观感不变：横幅不上终端
    (banner,) = _records(log_dir, "cli.log")
    assert banner["name"] == "cli" and banner["level"] == "INFO"
    for part in (f"mode=cli pid={os.getpid()}", "level=DEBUG", f"dir={log_dir}", "python=", "git=abc1234"):
        assert part in banner["msg"]


def test_banner_omits_git_when_unavailable(log_dir, monkeypatch):
    monkeypatch.setattr(lc, "_git_short_sha", lambda: None)
    lc.setup_logging("server")
    assert "git=" not in _records(log_dir)[0]["msg"]


# ── sid / uid / turn ──


def test_context_fields_from_log_scope_are_shortened(log_dir):
    lc.setup_logging("server")
    with logctx.log_scope(session_id="1a2b3c4d" + "e" * 24, user_id=_OPENID, turn="9f8e7d"):
        logging.getLogger("app.x").info("a")
    with logctx.log_scope(session_id="s" * 32, user_id="owner", turn="000001"):
        logging.getLogger("app.x").info("b")
    with logctx.log_scope(user_id="cli-alice"):
        logging.getLogger("app.x").info("c")
    a, b, c = [m for m in _records(log_dir) if m["name"] == "app.x"]
    assert (a["sid"], a["uid"], a["turn"]) == ("1a2b3c4d", _OPENID[:8], "9f8e7d")
    assert (b["sid"], b["uid"], b["turn"]) == ("s" * 8, "owner", "000001")
    assert c["uid"] == "cli-alice"


def test_request_context_is_a_read_only_fallback_for_log_fields(log_dir):
    lc.setup_logging("server")
    with request_context(RequestContext(user_id="owner", session_id="f" * 32, is_owner=True)):
        logging.getLogger("app.x").info("in ctx")
    logging.getLogger("app.x").info("out of ctx")
    inside, outside = [m for m in _records(log_dir) if m["name"] == "app.x"]
    assert (inside["sid"], inside["uid"]) == ("f" * 8, "owner")
    assert (outside["sid"], outside["uid"]) == ("-", "-")


def test_explicit_extra_does_not_raise_keyerror_and_is_kept(log_dir):
    """不能用 setLogRecordFactory 预设这三个字段：extra 里的键已存在于记录上时 makeRecord 会抛 KeyError。"""
    lc.setup_logging("server")
    with logctx.log_scope(session_id="scope-sid", user_id="owner", turn="aaaaaa"):
        logging.getLogger("app.x").info("显式", extra={"sid": "explicit", "uid": "u-explicit", "turn": "bbbbbb"})
        logging.getLogger("app.x").info("只给一个", extra={"turn": "cccccc"})
    explicit, partial = [m for m in _records(log_dir) if m["name"] == "app.x"]
    assert (explicit["sid"], explicit["uid"], explicit["turn"]) == ("explicit", "u-explicit", "bbbbbb")
    assert (partial["sid"], partial["uid"], partial["turn"]) == ("scope-si", "owner", "cccccc")


# ── 第三方噪音 ──


def test_third_party_info_is_dropped_and_warning_passes(log_dir):
    lc.setup_logging("server")
    noisy = logging.getLogger("somelib")
    noisy.setLevel(logging.DEBUG)  # 即使库自己把级别放得很低，按名字过滤也要挡住
    noisy.info("第三方 INFO")
    noisy.debug("第三方 DEBUG")
    noisy.warning("第三方 WARNING")
    logging.getLogger("app.x").info("项目 INFO")
    msgs = [m["msg"] for m in _records(log_dir)]
    assert "第三方 WARNING" in msgs and "项目 INFO" in msgs
    assert "第三方 INFO" not in msgs and "第三方 DEBUG" not in msgs


def test_uvicorn_dictconfig_after_setup_cannot_reopen_the_noise(log_dir):
    """nonebot.run() 里 uvicorn.run(log_config=…) 会 dictConfig：把 uvicorn.* 重设成 INFO 且仍向 root 传播，还会关掉已有 handler。"""
    lc.setup_logging("server")
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "handlers": {"default": {"class": "logging.NullHandler"}},
            "loggers": {
                "uvicorn.error": {"handlers": ["default"], "level": "INFO"},
                "uvicorn.access": {"handlers": ["default"], "level": "INFO"},
            },
        }
    )
    assert logging.getLogger("uvicorn.access").level == logging.INFO  # 确实被重设了
    logging.getLogger("uvicorn.access").info('127.0.0.1 - "GET / HTTP/1.1" 200')
    logging.getLogger("uvicorn.error").info("Uvicorn running on http://0.0.0.0:8080")
    logging.getLogger("uvicorn.error").warning("uvicorn 警告")
    logging.getLogger("app.x").info("dictConfig 之后项目日志照常")
    msgs = [m["msg"] for m in _records(log_dir)]
    assert "uvicorn 警告" in msgs and "dictConfig 之后项目日志照常" in msgs
    assert not any("GET /" in m or "Uvicorn running" in m for m in msgs)


def test_app_log_verbose_opens_named_third_party_loggers(log_dir, monkeypatch):
    monkeypatch.setattr(config, "APP_LOG_VERBOSE", ("vtest_lib",))
    lc.setup_logging("server")
    logging.getLogger("vtest_lib").debug("点名的库 DEBUG")
    logging.getLogger("vtest_lib.sub").debug("点名的库的子 logger DEBUG")
    logging.getLogger("somelib").debug("没点名的库 DEBUG")
    msgs = [m["msg"] for m in _records(log_dir)]
    assert "点名的库 DEBUG" in msgs and "点名的库的子 logger DEBUG" in msgs
    assert "没点名的库 DEBUG" not in msgs


def test_app_log_verbose_survives_a_library_calling_setlevel_later(log_dir, monkeypatch):
    """app/infra/models.py 在 import 时把 httpx 等压回 WARNING，而它晚于 setup_logging：点名的 logger 的级别要钉住。"""
    monkeypatch.setattr(config, "APP_LOG_VERBOSE", ("vtest_lib",))
    lc.setup_logging("server")
    logging.getLogger("vtest_lib").setLevel(logging.WARNING)
    logging.getLogger("vtest_lib").debug("还在")
    assert [m["msg"] for m in _records(log_dir) if m["name"] == "vtest_lib"] == ["还在"]
    lc._reset_for_tests()
    logging.getLogger("vtest_lib").setLevel(logging.WARNING)  # reset 之后恢复成普通 logger
    assert logging.getLogger("vtest_lib").level == logging.WARNING


# ── 思考文本 ──


def test_thinking_not_written_to_file_by_default(log_dir):
    lc.setup_logging("server")
    logging.getLogger(lc.THINKING_LOGGER).debug("思考内容")
    logging.getLogger(lc.THINKING_LOGGER).info("思考内容 INFO")
    logging.getLogger("app.trace.llm").debug("别的 DEBUG")
    assert not any(m["name"].startswith("app.trace") for m in _records(log_dir))


def test_thinking_enabled_opens_only_the_thinking_logger(log_dir, monkeypatch):
    monkeypatch.setattr(config, "APP_LOG_THINKING", True)
    lc.setup_logging("server")
    logging.getLogger(lc.THINKING_LOGGER).debug("思考内容")
    logging.getLogger("app.trace.llm").debug("别的 DEBUG")  # 不连带放开别的 DEBUG
    logging.getLogger("app.memory.x").debug("逐候选打分")
    names = [(m["name"], m["msg"]) for m in _records(log_dir)]
    assert (lc.THINKING_LOGGER, "思考内容") in names
    assert not any(msg in ("别的 DEBUG", "逐候选打分") for _name, msg in names)


def test_thinking_in_cli_is_shown_on_terminal_but_not_in_file(log_dir, monkeypatch, capsys):
    monkeypatch.setattr(config, "APP_LOG_FILE", "1")
    lc.setup_logging("cli")  # cli 默认 DEBUG：终端照旧显示思考，文件默认不写
    logging.getLogger(lc.THINKING_LOGGER).debug("思考内容")
    assert "思考内容" in capsys.readouterr().out
    assert not any(m["name"] == lc.THINKING_LOGGER for m in _records(log_dir, "cli.log"))
    monkeypatch.setattr(config, "APP_LOG_THINKING", True)  # 现读：不用重启
    logging.getLogger(lc.THINKING_LOGGER).debug("思考内容二")
    assert any(m["msg"] == "思考内容二" for m in _records(log_dir, "cli.log"))


# ── 终端 ──


class _FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_console_line_format_and_plain_when_not_tty(log_dir, capsys):
    lc.setup_logging("cli")
    logging.getLogger("app.x").info("你好")
    out = capsys.readouterr().out
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2} INFO     app\.x \| 你好\n", out), out
    assert "\x1b" not in out


def test_console_color_only_on_tty_without_no_color(log_dir, monkeypatch):
    lc.setup_logging("cli")
    for no_color, expect_color in ((None, True), ("1", False)):
        if no_color is None:
            monkeypatch.delenv("NO_COLOR", raising=False)
        else:
            monkeypatch.setenv("NO_COLOR", no_color)
        fake = _FakeTty()
        monkeypatch.setattr(sys, "stdout", fake)  # 每次 emit 才取 sys.stdout，所以装好之后再换也生效
        logging.getLogger("app.x").warning("颜色")
        assert ("\x1b[" in fake.getvalue()) is expect_color


def test_cli_debug_off_silences_terminal_only_and_is_read_per_emit(log_dir, monkeypatch, capsys):
    monkeypatch.setattr(config, "APP_LOG_FILE", "1")
    lc.setup_logging("cli")
    monkeypatch.setattr(config, "CLI_DEBUG", "0")  # 运行中才改
    logging.getLogger("app.x").info("安静的 INFO")
    logging.getLogger("app.x").warning("响亮的 WARNING")
    out = capsys.readouterr().out
    assert "安静的 INFO" not in out and "响亮的 WARNING" in out
    assert {"安静的 INFO", "响亮的 WARNING"} <= {m["msg"] for m in _records(log_dir, "cli.log")}  # 落盘不受影响
    monkeypatch.setattr(config, "CLI_DEBUG", "1")
    logging.getLogger("app.x").info("又出现了")
    assert "又出现了" in capsys.readouterr().out


def test_journald_console_takes_only_project_warnings(log_dir, capsys):
    """非 TTY 的 server：stderr 只收项目 logger 的 WARNING+；第三方的 WARNING+ 已由 NoneBot 的 LoguruHandler 写进 journald。"""
    lc.setup_logging("server")
    logging.getLogger("app.x").info("项目 INFO")
    logging.getLogger("app.x").warning("项目 WARNING")
    logging.getLogger("uvicorn.error").warning("第三方 WARNING")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "WARNING  app.x | 项目 WARNING\n"  # 纯文本、不带时间（journald 自己带）
    msgs = [m["msg"] for m in _records(log_dir)]
    assert "第三方 WARNING" in msgs and "项目 WARNING" in msgs  # 文件照常收第三方的 WARNING+


def test_tty_server_console_keeps_third_party_warnings(log_dir, monkeypatch, capsys):
    monkeypatch.setattr(lc, "_stdout_is_tty", lambda: True)
    lc.setup_logging("server")
    logging.getLogger("somelib").warning("第三方 WARNING")
    assert "第三方 WARNING" in capsys.readouterr().out


# ── 终端渲染 extra["ui"]（cli_logger 的框线 / 横幅 / 着色走这里）──

_FIXED_TIME = time.mktime((2026, 12, 16, 12, 0, 0, 0, 0, -1))
_META = "12:00:00 INFO  app.trace.tool"  # 29 列：时间、级别（补到 5 位）、来源模块


def _ui_record(level=logging.INFO, name="app.trace.tool", msg="纯文本摘要", ui=None, exc_info=None):
    record = logging.LogRecord(name, level, __file__, 1, msg, (), exc_info)
    record.created, record.msecs = _FIXED_TIME, 0
    if ui is not None:
        record.ui = ui
    return record


def test_ui_box_title_bar_carries_time_level_and_source():
    ui = {"kind": "box", "title": "T", "body": "第一行\n第二行", "color": "yellow"}
    out = lc.ConsoleFormatter().format(_ui_record(ui=ui))
    assert out.split("\n") == [
        f"╭─ {_META} ─ T " + "─" * 31,  # 70 - 标题 1 - 6 - 标题栏 29 - 3
        "│  第一行",
        "│  第二行",
        "╰" + "─" * 66,
    ]
    assert "纯文本摘要" not in out  # 终端看框里的预览，不是 msg
    empty = lc.ConsoleFormatter().format(_ui_record(ui={"kind": "box", "title": "T", "body": ""}))
    assert empty.split("\n")[1] == "│  (无内容)"


def test_ui_banner_has_a_blank_line_before_and_the_meta_in_the_top_bar():
    ui = {"kind": "banner", "lines": ["📥 [新请求]", "用户输入: 你好"], "color": "cyan"}
    out = lc.ConsoleFormatter().format(_ui_record(name="app.trace.turn", ui=ui))
    meta = "12:00:00 INFO  app.trace.turn"
    assert out.split("\n") == ["", f"╔═ {meta} " + "═" * 39, "║  📥 [新请求]", "║  用户输入: 你好", "╚" + "═" * 71]


def test_ui_line_is_the_usual_console_line_with_optional_gap_and_bold():
    ui = {"kind": "line", "color": "magenta", "bold": "MainAgent", "gap": True}
    record = _ui_record(name="app.trace.llm", msg="🤖 [LLM 调用结束] MainAgent (耗时 1.00s)", ui=ui)
    plain = lc.ConsoleFormatter().format(record)
    assert plain == "\n12:00:00 INFO     app.trace.llm | 🤖 [LLM 调用结束] MainAgent (耗时 1.00s)"
    colored = lc.ConsoleFormatter()
    colored.color = True
    out = colored.format(record)
    assert "\x1b[95m🤖 [LLM 调用结束] \x1b[1mMainAgent\x1b[0m\x1b[95m (耗时 1.00s)\x1b[0m" in out  # 只有 agent 名加粗
    assert out.startswith("\n12:00:00 \x1b[92mINFO    \x1b[0m app.trace.llm | ")  # 级别列按级别着色，和普通记录一样


def test_ui_line_text_is_what_the_terminal_shows_while_the_file_keeps_msg():
    ui = {"kind": "line", "color": "blue", "text": "┌── 🚀 [进入子专家执行 -> MapAgent] ..."}
    record = _ui_record(msg="🚀 [进入子专家执行 -> MapAgent] ...", ui=ui)
    assert lc.ConsoleFormatter().format(record).endswith("| ┌── 🚀 [进入子专家执行 -> MapAgent] ...")
    in_file = lc.FileFormatter().format(record)
    assert "| 🚀 [进入子专家执行 -> MapAgent] ..." in in_file and "┌" not in in_file  # 文件里没有树形 / 框线字符
    empty = {"kind": "line", "color": "blue", "text": ""}  # 空串视为没给，退回 msg
    assert lc.ConsoleFormatter().format(_ui_record(msg="摘要", ui=empty)).endswith("| 摘要")


def test_ui_colors_are_names_and_only_applied_on_a_color_terminal():
    fmt = lc.ConsoleFormatter()
    fmt.color = True
    box = fmt.format(_ui_record(ui={"kind": "box", "title": "T", "body": "内容", "color": "yellow"}))
    top, body, bottom = box.split("\n")
    assert top.startswith("\x1b[93m╭─ ") and top.endswith("─\x1b[0m")
    assert body == "\x1b[93m│\x1b[0m  内容"  # 只有竖线着色，正文保持原色（与迁移前一致）
    assert bottom.startswith("\x1b[93m╰") and bottom.endswith("\x1b[0m")
    unknown = fmt.format(_ui_record(ui={"kind": "box", "title": "T", "body": "内容", "color": "pink"}))
    assert "\x1b[9" not in unknown.split("\n")[0] and "内容" in unknown  # 不认识的颜色名：不上色，也不出错
    off = lc.ConsoleFormatter().format(_ui_record(ui={"kind": "box", "title": "T", "body": "内容", "color": "yellow"}))
    assert "\x1b" not in off


def test_ui_is_redacted_before_drawing(monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_API_KEY", _FAKE_ENV_SECRET)
    secret_line = f"Authorization: Bearer abc.def-123 key={_FAKE_ENV_SECRET} 平台 ID：{_OPENID}"
    fmt = lc.ConsoleFormatter()
    box = fmt.format(_ui_record(ui={"kind": "box", "title": f"标题 {_FAKE_ENV_SECRET}", "body": secret_line}))
    banner = fmt.format(_ui_record(ui={"kind": "banner", "lines": [secret_line]}))
    line = fmt.format(_ui_record(msg=secret_line, ui={"kind": "line"}))
    for out in (box, banner, line):
        assert _FAKE_ENV_SECRET not in out and "abc.def-123" not in out and _OPENID not in out, out
        assert "Bearer ***" in out or "标题" in out
    assert f"平台 ID：{_OPENID[:8]}" in box
    blob = "A" * 300  # 整段 base64：整体替换
    assert "<Base64 Data, len=300>" in fmt.format(_ui_record(ui={"kind": "box", "title": "T", "body": blob}))


def test_ui_records_do_not_append_the_traceback_but_plain_records_do():
    try:
        raise RuntimeError("boom-detail")
    except RuntimeError:
        exc = sys.exc_info()
    ui = {"kind": "box", "title": "❌ [工具异常] read_file", "body": "错误类型: RuntimeError"}
    boxed = lc.ConsoleFormatter().format(_ui_record(level=logging.ERROR, ui=ui, exc_info=exc))
    assert "Traceback" not in boxed and "boom-detail" not in boxed  # 终端观感与迁移前一致；栈在文件里
    plain = lc.ConsoleFormatter().format(_ui_record(level=logging.ERROR, exc_info=exc))
    assert "Traceback" in plain and "boom-detail" in plain


@pytest.mark.parametrize(
    "ui",
    [
        "不是字典",
        {"kind": "mystery"},
        {"title": "没有 kind"},
        {"kind": "banner", "lines": 5},
        {"kind": "box", "title": object()},
    ],
)
def test_malformed_ui_falls_back_to_the_plain_line(ui):
    out = lc.ConsoleFormatter().format(_ui_record(ui=ui))
    if isinstance(ui, dict) and ui.get("kind") == "box":
        assert out.startswith("╭─")  # 标题不是字符串也能画（str() 兜底），不抛
    else:
        assert out == "12:00:00 INFO     app.trace.tool | 纯文本摘要"


def test_ui_on_the_real_console_and_file(log_dir, monkeypatch, capsys):
    monkeypatch.setattr(config, "APP_LOG_FILE", "1")
    lc.setup_logging("cli")
    ui = {"kind": "box", "title": "🔧 [工具执行] web_search", "body": "参数: 预览", "color": "yellow"}
    logging.getLogger("app.trace.tool").info("🔧 [工具执行] web_search | 参数: 全文全文全文", extra={"ui": ui})
    out = capsys.readouterr().out
    assert out.startswith("╭─ ") and "app.trace.tool ─ 🔧 [工具执行] web_search" in out and "│  参数: 预览" in out
    assert "全文全文全文" not in out and "\x1b" not in out  # 非 TTY：框线照画，不上色；终端看预览，不是 msg
    (record,) = [m for m in _records(log_dir, "cli.log") if m["name"] == "app.trace.tool"]
    assert (
        record["msg"] == "🔧 [工具执行] web_search | 参数: 全文全文全文"
    )  # 文件只认 msg：单行纯文本，没有框线、没有 ui
    assert not set("╭╰│╔╚║─═") & set(_read(log_dir, "cli.log"))
    fake = _FakeTty()
    monkeypatch.setattr(sys, "stdout", fake)
    logging.getLogger("app.trace.tool").info("x", extra={"ui": ui})
    assert fake.getvalue().startswith("\x1b[93m╭─ ")  # TTY：框线按颜色名着色


def test_ui_is_plain_text_on_journald_and_script_stderr(log_dir, capsys):
    lc.setup_logging("server")  # 非 TTY：stderr、只收项目 WARNING+、不画框
    ui = {"kind": "box", "title": "❌ [工具异常] read_file", "body": "错误类型: ValueError"}
    logging.getLogger("app.trace.tool").error("❌ [工具异常] read_file | 错误类型: ValueError", extra={"ui": ui})
    assert capsys.readouterr().err == "ERROR    app.trace.tool | ❌ [工具异常] read_file | 错误类型: ValueError\n"
    lc._reset_for_tests()
    lc.setup_logging("script")
    logging.getLogger("scripts").info("脚本里的一行", extra={"ui": {"kind": "box", "title": "T", "body": "b"}})
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2} INFO     scripts \| 脚本里的一行\n", capsys.readouterr().err)


def test_cli_debug_off_still_shows_error_boxes_but_not_info_boxes(log_dir, monkeypatch, capsys):
    lc.setup_logging("cli")
    monkeypatch.setattr(config, "CLI_DEBUG", "0")
    info = {"kind": "box", "title": "🔧 [工具执行] a", "body": "b"}
    error = {"kind": "box", "title": "❌ [工具异常] a", "body": "b", "color": "red"}
    logging.getLogger("app.trace.tool").info("info 记录", extra={"ui": info})
    logging.getLogger("app.trace.tool").error("error 记录", extra={"ui": error})
    out = capsys.readouterr().out
    assert "工具执行" not in out and "❌ [工具异常] a" in out  # ConsoleSwitch：CLI_DEBUG=0 时终端只留 WARNING+


# ── 脱敏 ──


def test_redact_base64_images_and_long_blobs():
    assert (
        lc.redact("看图 data:image/png;base64,iVBORw0KGgo= 结束") == "看图 <Base64 Image>结束"
    )  # 正则与 cli_logger 相同，会连后面的空白一起吃掉
    assert lc.redact("A" * 300) == "<Base64 Data, len=300>"
    assert lc.redact("普通文本 " + "A" * 300) == "普通文本 " + "A" * 300  # 有空白的不整串替换，与 cli_logger 一致


def test_redact_secrets_by_pattern():
    assert lc.redact("Authorization: Bearer abc.def-123 ok") == "Authorization: Bearer *** ok"
    fake_key = "sk-" + "a1b2c3d4e5f6a7b8c9d0"  # 合成的假值，代码里拼出来
    assert lc.redact(f"key {fake_key} 结束") == "key sk-*** 结束"
    assert lc.redact("sk-short 不处理") == "sk-short 不处理"
    assert lc.redact("api_key=abc123 TOKEN=xyz password=hunter2") == "api_key=*** TOKEN=*** password=***"
    assert lc.redact("max_tokens: 100 token 没有等号") == "max_tokens: 100 token 没有等号"


def test_redact_secret_env_values_by_name(monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_API_KEY", _FAKE_ENV_SECRET)
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "shorty")  # 不足 8 位：不替换
    monkeypatch.setenv("SOME_PLAIN_SETTING", "plain-setting-value")  # 名字不以 _KEY 等结尾：不替换
    text = f"url?k={_FAKE_ENV_SECRET} shorty plain-setting-value"
    assert lc.redact(text) == "url?k=*** shorty plain-setting-value"


@pytest.mark.parametrize("sep", ["：", "="])
@pytest.mark.parametrize("label", ["平台 ID", "内部 ID"])
def test_redact_openid_only_after_anchored_prefix(label, sep):
    assert lc.redact(f"{label}{sep}{_OPENID}，其它") == f"{label}{sep}{_OPENID[:8]}，其它"


def test_redact_openid_keeps_owner_cli_and_unprefixed_ids():
    assert lc.redact("平台 ID：cli\n内部 ID：owner") == "平台 ID：cli\n内部 ID：owner"
    assert lc.redact("内部 ID：cli-alice") == "内部 ID：cli-alice"
    session_id = "a3f09c1d77b24e5e8d6a0b9c4f1e2d3c"  # 同为 32 位十六进制，不带前缀：原样保留
    assert lc.redact(f"会话 {session_id} 开始") == f"会话 {session_id} 开始"
    assert lc.redact(f"openid={_OPENID}") == f"openid={_OPENID}"


def test_redact_in_both_file_and_console(log_dir, monkeypatch, capsys):
    monkeypatch.setattr(config, "APP_LOG_FILE", "1")
    lc.setup_logging("cli")
    monkeypatch.setenv("SOME_SERVICE_API_KEY", _FAKE_ENV_SECRET)
    logging.getLogger("app.x").info(f"新用户首次出现：平台 ID={_OPENID}，内部 ID={_OPENID}，key={_FAKE_ENV_SECRET}")
    try:
        raise RuntimeError("Bearer abc123token")
    except RuntimeError:
        logging.getLogger("app.x").exception("失败")
    console_text = capsys.readouterr().out
    file_text = _read(log_dir, "cli.log")
    for text in (console_text, file_text):
        assert f"平台 ID={_OPENID[:8]}，内部 ID={_OPENID[:8]}，key=***" in text
        assert _OPENID not in text and _FAKE_ENV_SECRET not in text
        assert "Bearer ***" in text and "abc123token" not in text  # 异常栈也脱敏


def test_regexes_match_cli_logger_copies():
    from app.runtime import cli_logger

    assert lc._DATA_URI_REGEX.pattern == cli_logger.DATA_URI_REGEX.pattern
    assert lc._BASE64_LONG_REGEX.pattern == cli_logger.BASE64_LONG_REGEX.pattern


# ── 轮转与容量 ──


def _make(directory, name, size_mb=1):
    path = directory / name
    path.write_bytes(b"x" * (size_mb * 1024 * 1024))
    return path


def test_prune_logs_deletes_oldest_rotated_first_and_never_today(tmp_path):
    today = time.strftime("%Y-%m-%d")
    current = _make(tmp_path, "bot.log")
    old = [_make(tmp_path, f"bot.log.2026-01-0{i}") for i in (1, 2, 3)]
    todays_rotated = _make(tmp_path, f"bot.log.{today}")
    unrelated = _make(tmp_path, "notes.txt")
    removed = lc.prune_logs(str(tmp_path), 3)  # *.log 与 *.log.日期 共 5 MB（notes.txt 不计），上限 3 MB：删最旧的两个
    assert removed == ["bot.log.2026-01-01", "bot.log.2026-01-02"]
    assert [p.exists() for p in old] == [False, False, True]
    assert lc.prune_logs(str(tmp_path), 0) == ["bot.log.2026-01-03"]  # 上限压到 0：能删的只有旧的切分文件
    assert current.exists() and todays_rotated.exists() and unrelated.exists()


def test_prune_logs_stops_once_under_limit_and_keeps_current_even_if_over(tmp_path):
    current = _make(tmp_path, "bot.log", size_mb=2)
    older = _make(tmp_path, "bot.log.2026-01-01")
    newer = _make(tmp_path, "bot.log.2026-01-02")
    assert lc.prune_logs(str(tmp_path), 3) == ["bot.log.2026-01-01"]  # 4 MB -> 删最旧的一个后 3 MB，停
    assert not older.exists() and newer.exists() and current.exists()
    assert lc.prune_logs(str(tmp_path), 1) == ["bot.log.2026-01-02"]  # 当天文件单独就超限：只删得动切分文件
    assert current.exists()


def test_prune_logs_swallows_every_error(tmp_path, monkeypatch):
    assert lc.prune_logs(str(tmp_path / "不存在"), 10) == []
    _make(tmp_path, "bot.log.2026-01-01")

    def _boom(*_a, **_k):
        raise OSError("拒绝访问")

    monkeypatch.setattr(os, "remove", _boom)
    assert lc.prune_logs(str(tmp_path), 0) == []  # 删不掉：吞掉，不抛
    monkeypatch.setattr(os, "scandir", _boom)
    assert lc.prune_logs(str(tmp_path), 0) == []


def test_startup_prunes_the_log_dir(log_dir, monkeypatch):
    log_dir.mkdir()
    _make(log_dir, "bot.log.2026-01-01")
    _make(log_dir, "bot.log.2026-01-02")
    monkeypatch.setattr(config, "APP_LOG_MAX_TOTAL_MB", 10)
    lc.setup_logging("server")  # 2 MB 没超 10 MB 上限
    assert (log_dir / "bot.log.2026-01-01").exists()
    monkeypatch.setattr(config, "APP_LOG_MAX_TOTAL_MB", 1)  # 直接调：上限夹紧到 10 是 config 的事，这里验证接线
    seen = []
    monkeypatch.setattr(lc, "prune_logs", lambda d, mb: seen.append((d, mb)) or [])
    lc._reset_for_tests()
    lc.setup_logging("server")
    assert seen == [(str(log_dir), 1)]


def test_rollover_renames_to_dated_file_and_prunes(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(lc, "prune_logs", lambda d, mb: seen.append((d, mb)) or [])
    handler = lc._DailyFileHandler(str(tmp_path / "bot.log"), 5, 7)
    handler.setFormatter(lc.FileFormatter())
    try:
        record = logging.LogRecord("app.x", logging.INFO, __file__, 1, "昨天的", None, None)
        handler.emit(record)
        handler.rolloverAt = int(time.time()) - 1  # 让下一条触发切分
        handler.emit(logging.LogRecord("app.x", logging.INFO, __file__, 1, "今天的", None, None))
    finally:
        handler.close()
    rotated = [p.name for p in tmp_path.iterdir() if re.fullmatch(r"bot\.log\.\d{4}-\d{2}-\d{2}", p.name)]
    assert len(rotated) == 1
    assert "昨天的" in (tmp_path / rotated[0]).read_text(encoding="utf-8")
    assert "今天的" in (tmp_path / "bot.log").read_text(encoding="utf-8")
    assert seen == [(str(tmp_path), 7)]


def test_write_failure_is_reported_once_and_never_raises(tmp_path, capsys):
    handler = lc._DailyFileHandler(str(tmp_path), 5, 200)  # 日志路径是个目录：打开必然失败
    handler.setFormatter(lc.FileFormatter())
    record = logging.LogRecord("app.x", logging.INFO, __file__, 1, "x", None, None)
    handler.handle(record)
    handler.handle(record)
    assert capsys.readouterr().err.count("[logging] 写日志失败") == 1


# ── 崩溃钩子 ──


def test_server_crash_hooks_log_critical_then_call_original(log_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: calls.append(("sys", a[0])))
    monkeypatch.setattr(threading, "excepthook", lambda args: calls.append(("thread", args.exc_type)))
    lc.setup_logging("server")
    assert sys.excepthook is not lc._state.prev_excepthook  # type: ignore[union-attr]
    try:
        raise RuntimeError("主线程崩了")
    except RuntimeError as e:
        sys.excepthook(RuntimeError, e, e.__traceback__)
    try:
        raise ValueError("线程崩了")
    except ValueError as e:
        threading.excepthook(threading.ExceptHookArgs((ValueError, e, e.__traceback__, threading.current_thread())))
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)  # Ctrl-C 不记 CRITICAL，但仍交给原 hook
    assert calls == [("sys", RuntimeError), ("thread", ValueError), ("sys", KeyboardInterrupt)]
    text = _read(log_dir)
    assert text.count("CRITICAL") == 2
    assert "RuntimeError: 主线程崩了" in text and "ValueError: 线程崩了" in text
    lc._reset_for_tests()
    assert sys.excepthook is not None and calls[0][0] == "sys"  # reset 把原 hook 装回去
    sys.excepthook(RuntimeError, RuntimeError(), None)
    assert calls[-1] == ("sys", RuntimeError)


def test_cli_and_script_modes_do_not_touch_excepthooks(log_dir):
    hook = sys.excepthook
    lc.setup_logging("cli")
    assert sys.excepthook is hook


async def test_asyncio_handler_logs_critical_then_calls_default_handler(log_dir, monkeypatch):
    lc.setup_logging("server")
    loop = asyncio.get_running_loop()
    defaults = []
    monkeypatch.setattr(loop, "default_exception_handler", lambda ctx: defaults.append(ctx["message"]))
    lc.install_asyncio_exception_handler(loop)
    try:
        loop.call_exception_handler(
            {"message": "Task exception was never retrieved", "exception": ValueError("没人 await")}
        )
        loop.call_exception_handler({"message": "没有异常对象的那种"})
    finally:
        loop.set_exception_handler(None)
    assert defaults == ["Task exception was never retrieved", "没有异常对象的那种"]
    critical = [m for m in _records(log_dir) if m["level"] == "CRITICAL"]
    assert [m["name"] for m in critical] == ["bot", "bot"]
    assert "Task exception was never retrieved" in critical[0]["msg"]
    assert "ValueError: 没人 await" in _read(log_dir)


# ---------------------------------------------------------------------------
# 测试支撑（tests/_support.py + conftest.py 的 session fixture）
# ---------------------------------------------------------------------------


def test_support_handler_writes_message_only_to_the_current_stdout(capsys):
    logging.getLogger("app.x").info("你好")
    logging.getLogger("plugins.chat").debug("调试也要看得到")
    assert capsys.readouterr().out.splitlines() == ["你好", "调试也要看得到"]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        logging.getLogger("scripts").warning("警告")
    assert buffer.getvalue().splitlines() == ["警告"]


def test_support_handler_keeps_project_loggers_off_root():
    """propagate=False：不会被 root 上的 handler（含 caplog）重复收一份；要用 caplog 的测试自己临时打开。"""
    assert all(not logging.getLogger(n).propagate for n in ("app", "plugins", "cli", "bot", "scripts"))


def test_setup_logging_is_a_noop_under_the_test_suite():
    """smoke_scheduler / smoke_session_archive 会在进程里 import main.py；它顶层的 setup_logging 不能往测试进程装真 handler。"""
    root = logging.getLogger()
    before = (list(root.handlers), root.level, logging.getLogger("app").level)
    lc.setup_logging("cli")
    assert (list(root.handlers), root.level, logging.getLogger("app").level) == before
