"""日志体系的单元测试：APP_LOG_* 配置项规范化、logctx、logging_config（装配 / 过滤 / 轮转 / 脱敏）。

原生 pytest：环境变量与 config 属性一律用 monkeypatch 改，不在模块顶层动全局状态。
"""

import asyncio
import re

import pytest

from app import config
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
