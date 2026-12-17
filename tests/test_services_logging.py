"""服务层（app/services 的 chat 家族、task_commands、startup）改成 logging 之后的级别与内容（原生 pytest，共享道）。

记录直接用挂在 app.services 上的 handler 收（不用 caplog：它的捕获 handler 在 app 与 root 上各有一份，打开 propagate 会收两次）。

  1  _failure_reply 四个分支：拒图 WARNING + 栈、步骤超限 / 超时 WARNING 不带栈、通用失败 ERROR + 栈；回复文案不变
  2  新用户首次出现：平台 ID / 内部 ID 里的 openid 只留前 8 位，owner / cli / cli-… 原样；第二条消息不再记
  3  故意脱敏的点：/tasks 出错、无人值守任务出错是 ERROR，只有类型名、不带栈、不含异常正文；注入文件清单失败同理（WARNING）
  4  新补的三条 WARNING：/sessions、/archive、纯文件回执读取授权状态失败；返回值与以前一致（按“无待授权”处理）
  5  吞掉异常后继续执行的 WARNING 带栈（/stop 终止宿主机命令 / 中断沙箱失败）
  6  这八个文件里不再有 print / traceback.print_exc
"""

import ast
import logging
import pathlib
import time
from types import SimpleNamespace

import pytest
from langgraph.errors import GraphRecursionError

from app import config
from app.infra import schedule_store, session_store
from app.infra.session_store import SessionStore
from app.runtime import cli_logger
from app.services import chat_commands, chat_round, chat_scheduled, chat_steering, file_staging, task_commands
from app.services import chat_service as cs
from app.utils.identity import cli_member_identity, owner_identity, resolve_platform_user

OPENID = "0123456789ABCDEF0123456789ABCDEF"
SERVICES = pathlib.Path(__file__).resolve().parent.parent / "app" / "services"
MIGRATED = (
    "chat_round",
    "chat_steering",
    "chat_state",
    "chat_scheduled",
    "chat_commands",
    "chat_service",
    "task_commands",
    "startup",
)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def of(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if r.name == name]

    def find(self, needle: str) -> list[logging.LogRecord]:
        return [r for r in self.records if needle in r.getMessage()]


@pytest.fixture
def logs():
    handler = _ListHandler()
    target = logging.getLogger("app.services")
    target.addHandler(handler)
    yield handler
    target.removeHandler(handler)


@pytest.fixture
def store(tmp_path):
    st = SessionStore(str(tmp_path / "sessions.db"))
    session_store.set_store(st)
    yield st
    session_store.close_store()
    st.close()


@pytest.fixture
def no_turn_end(monkeypatch):
    monkeypatch.setattr(cli_logger, "log_turn_end", lambda *a, **k: None)


# ── 1 _failure_reply ──


class _Rejected(Exception):
    vision_rejected = True


def test_failure_reply_image_rejected_is_a_warning_with_traceback(logs, no_turn_end):
    exc = _Rejected("image too large")
    reply = chat_steering._failure_reply(exc, time.perf_counter())
    assert reply.text == "当前模型无法处理这张图片，请换一张图片或用文字描述后再试。"
    [rec] = logs.of("app.services.chat_steering")
    assert rec.levelno == logging.WARNING
    assert rec.getMessage() == "⚠️ [vision] 模型拒收图片，本轮结束: _Rejected"
    assert rec.exc_info and rec.exc_info[1] is exc


def test_failure_reply_recursion_limit_is_a_warning_without_traceback(logs, no_turn_end):
    reply = chat_steering._failure_reply(GraphRecursionError("too deep"), time.perf_counter())
    assert reply.text == "这个任务步骤太多，我先停下了，可以拆成几步再试。"
    [rec] = logs.of("app.services.chat_steering")
    assert rec.levelno == logging.WARNING and rec.exc_info is None
    assert rec.getMessage().startswith("[WARN] 任务步骤超限 (GraphRecursionError): too deep")


def test_failure_reply_timeout_is_a_warning_without_traceback(logs, no_turn_end):
    chat_steering._failure_reply(TimeoutError(), time.perf_counter())
    [rec] = logs.of("app.services.chat_steering")
    assert rec.levelno == logging.WARNING and rec.exc_info is None
    assert rec.getMessage() == f"[WARN] 任务运行超时 (超过 {config.AGENT_TURN_TIMEOUT_SECONDS} 秒)"


def test_failure_reply_generic_failure_is_an_error_with_traceback(logs, no_turn_end):
    exc = RuntimeError("boom")
    reply = chat_steering._failure_reply(exc, time.perf_counter())
    assert reply.text == "处理时出了点问题，请稍后再试"
    [rec] = logs.of("app.services.chat_steering")
    assert rec.levelno == logging.ERROR
    assert rec.getMessage() == "❌ [回合失败] 本轮处理出错: RuntimeError"
    assert rec.exc_info and rec.exc_info[1] is exc


# ── 2 新用户首次出现 ──


@pytest.fixture
def ready(monkeypatch, store):
    monkeypatch.setattr(cs.chat_state, "_initialized", True)

    async def fake_process(text, image_url, identity, files):
        return cs.ChatReply("ok", [])

    monkeypatch.setattr(cs, "_process_with_files", fake_process)


def _new_user_records(logs) -> list[str]:
    return [r.getMessage() for r in logs.find("新用户首次出现")]


@pytest.mark.parametrize(
    ("make", "owners", "expected"),
    [
        (lambda: resolve_platform_user(OPENID), (), "平台 ID=01234567，内部 ID=01234567，身份=成员"),
        (lambda: resolve_platform_user(OPENID), (OPENID,), "平台 ID=01234567，内部 ID=owner，身份=管理员"),
        (owner_identity, (), "平台 ID=cli，内部 ID=owner，身份=管理员"),
        (lambda: cli_member_identity("bob"), (), "平台 ID=cli，内部 ID=cli-bob，身份=成员"),
        # 超过 8 位的 cli-… 也要原样：只截 openid
        (lambda: cli_member_identity("bob_the_builder"), (), "平台 ID=cli，内部 ID=cli-bob_the_builder，身份=成员"),
    ],
    ids=["qq-member", "qq-owner", "cli-owner", "cli-member", "cli-member-long"],
)
async def test_new_user_record_shortens_only_openids(monkeypatch, ready, logs, make, owners, expected):
    monkeypatch.setattr(config, "OWNER_USER_IDS", owners)
    identity = make()
    await cs.process_message("你好", None, identity=identity)
    assert _new_user_records(logs) == [f"👤 [chat_service] 新用户首次出现：{expected}"]
    [rec] = logs.find("新用户首次出现")
    assert rec.levelno == logging.INFO and OPENID not in rec.getMessage()
    await cs.process_message("再来一条", None, identity=identity)
    assert len(_new_user_records(logs)) == 1, "只在首次出现时记一次"


# ── 3 故意脱敏 ──


def test_tasks_command_error_is_an_error_with_type_name_only(monkeypatch, logs):
    monkeypatch.setattr(config, "SCHEDULER_ENABLED", True)

    def broken():
        raise RuntimeError("SECRET-DETAIL")

    monkeypatch.setattr(schedule_store, "get_schedule_store", broken)
    assert task_commands.handle("", owner_identity()) == task_commands._ERROR_TEXT
    [rec] = logs.of("app.services.task_commands")
    assert (rec.levelno, rec.getMessage(), rec.exc_info) == (
        logging.ERROR,
        "[task_commands] /tasks 出错: RuntimeError",
        None,
    )


async def test_unattended_scheduled_failure_is_an_error_with_type_name_only(logs):
    class Agent:
        async def ainvoke(self, *a, **k):
            raise RuntimeError("SECRET-DETAIL")

    result = await chat_scheduled._scheduled_body(Agent(), "owner", OPENID, "sched-thread", "提醒我喝水")
    assert (result.ok, result.error) == (False, "error")
    [rec] = logs.of("app.services.chat_scheduled")
    assert (rec.levelno, rec.getMessage(), rec.exc_info) == (
        logging.ERROR,
        "⚠️ [scheduled] 无人值守任务出错: RuntimeError",
        None,
    )


async def test_inject_uploaded_files_failure_keeps_type_name_only(monkeypatch, logs):
    monkeypatch.setattr(config, "QQ_FILE_ENABLED", True)

    async def broken(*a, **k):
        raise RuntimeError("SECRET-PATH /work/uploads/x")

    monkeypatch.setattr(file_staging, "collect_pending_notices", broken)
    messages = ["m"]
    assert await chat_round._attach_uploaded_files(messages, "s" * 32, "owner", SimpleNamespace(seq=1)) is messages
    [rec] = logs.of("app.services.chat_round")
    assert (rec.levelno, rec.getMessage(), rec.exc_info) == (
        logging.WARNING,
        "⚠️ [file] 注入文件清单失败（非致命）: RuntimeError",
        None,
    )


# ── 4 新补的三条 WARNING ──


async def _pending_fails(*a, **k):
    raise RuntimeError("SECRET-DETAIL")


def _only_warning(logs, needle: str) -> logging.LogRecord:
    [rec] = logs.find(needle)
    assert rec.levelno == logging.WARNING and rec.exc_info is None
    assert "SECRET-DETAIL" not in rec.getMessage()
    return rec


async def test_sessions_pending_lookup_failure_is_logged(monkeypatch, store, logs, no_turn_end):
    monkeypatch.setattr(chat_commands, "_has_pending_approval", _pending_fails)
    store.get_active_session_id(user_id="owner")
    reply = await chat_commands._cmd_sessions("", time.perf_counter(), owner_identity())
    assert reply.text.startswith("最近的会话：")
    rec = _only_warning(logs, "[/sessions] 读取会话授权状态失败")
    assert rec.getMessage() == "⚠️ [/sessions] 读取会话授权状态失败 (非致命): RuntimeError"


async def test_archive_pending_lookup_failure_is_logged(monkeypatch, store, logs, no_turn_end):
    monkeypatch.setattr(chat_commands, "_has_pending_approval", _pending_fails)
    monkeypatch.setattr(file_staging, "clear_session_inbox", lambda sid: 0)
    store.get_active_session_id(user_id="owner")
    reply = await chat_commands._cmd_archive("", time.perf_counter(), owner_identity())
    assert reply.text.startswith("已归档会话") and "未处理的授权请求" not in reply.text, (
        "失败按“无待授权”处理，与以前一致"
    )
    rec = _only_warning(logs, "[/archive] 读取会话授权状态失败")
    assert rec.getMessage() == "⚠️ [/archive] 读取会话授权状态失败 (非致命): RuntimeError"


async def test_pure_file_receipt_pending_lookup_failure_is_logged(monkeypatch, store, logs):
    monkeypatch.setattr(cs, "_has_pending_approval", _pending_fails)
    monkeypatch.setattr(file_staging, "gate", lambda identity, member_code_enabled: (True, ""))

    async def staged(incoming, *, identity, session_id):
        return SimpleNamespace(staged=["a.txt"], errors=[])

    monkeypatch.setattr(file_staging, "stage_incoming", staged)
    monkeypatch.setattr(
        file_staging,
        "format_receipts",
        lambda outcome, *, is_owner, approval_pending: f"回执 pending={approval_pending}",
    )
    reply = await cs._process_with_files("", None, owner_identity(), [object()])
    assert reply.text == "回执 pending=False"
    rec = _only_warning(logs, "[file] 读取会话授权状态失败")
    assert rec.getMessage() == "⚠️ [file] 读取会话授权状态失败（非致命）: RuntimeError"


# ── 5 吞掉异常后继续执行的 WARNING 带栈 ──


def test_kill_side_effects_failures_are_warnings_with_traceback(monkeypatch, logs):
    from app.infra import host_shell, sandbox

    def broken():
        raise RuntimeError("kill failed")

    monkeypatch.setattr(host_shell, "kill_all_running", broken)
    monkeypatch.setattr(sandbox, "interrupt_sandbox", broken)
    assert cs._kill_side_effects() == 0
    recs = logs.of("app.services.chat_service")
    assert [r.getMessage() for r in recs] == [
        "⚠️ [/stop] 终止宿主机命令失败 (非致命): kill failed",
        "⚠️ [/stop] 中断沙箱失败 (非致命): kill failed",
    ]
    assert all(r.levelno == logging.WARNING and r.exc_info and isinstance(r.exc_info[1], RuntimeError) for r in recs)


# ── 6 不再有 print ──


@pytest.mark.parametrize("name", MIGRATED)
def test_no_print_left(name):
    tree = ast.parse((SERVICES / f"{name}.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    names = {n.func.id for n in calls if isinstance(n.func, ast.Name)}
    attrs = {n.func.attr for n in calls if isinstance(n.func, ast.Attribute)}
    assert "print" not in names and "print_exc" not in attrs, name
