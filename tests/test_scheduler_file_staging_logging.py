"""scheduler_service 与 file_staging 改成 logging 之后的级别与内容（原生 pytest，共享道；Phase 5 Commit B）。

记录直接用挂在 app.services 上的 handler 收（不用 caplog，理由见 test_services_logging.py）。

  1  scheduler：收尾 run 失败 / 执行异常 / run_turn 抛出异常 / 推送失败 / 推送异常都是 WARNING，只打类型名或错误码，不带栈、不含正文；
     触发是 INFO；整个文件里没有 ERROR 级调用（定时任务失败的 ERROR 只在 chat_scheduled 记一次）
  2  file_staging：新补的两条 WARNING（沙箱代标识查询失败、注入清单块失败），返回值与以前一致
  3  这两个文件里不再有 print
"""

import ast
import asyncio
import logging
import pathlib
import time
from types import SimpleNamespace

import pytest

from app import config
from app.infra import modal_sandbox, session_store
from app.infra.session_store import SessionStore
from app.services import file_staging, scheduler_service

OPENID = "0123456789ABCDEF0123456789ABCDEF"
LEAK_MARK = "do-not-log-this-detail"
SERVICES = pathlib.Path(__file__).resolve().parent.parent / "app" / "services"
SCHED = "app.services.scheduler_service"
STAGING = "app.services.file_staging"


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def of(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if r.name == name]


@pytest.fixture
def logs():
    handler = _ListHandler()
    target = logging.getLogger("app.services")
    target.addHandler(handler)
    yield handler
    target.removeHandler(handler)


def _plain_warnings(recs: list[logging.LogRecord]) -> list[str]:
    """全部是 WARNING、不带栈、不含异常正文；返回消息文本。"""
    for r in recs:
        assert r.levelno == logging.WARNING and r.exc_info is None, (r.levelname, r.getMessage())
        assert LEAK_MARK not in r.getMessage()
    return [r.getMessage() for r in recs]


def _bare_scheduler(**attrs) -> scheduler_service._Scheduler:
    s = scheduler_service._Scheduler.__new__(scheduler_service._Scheduler)
    s.clock, s.stopped, s.inflight, s.cli = time.time, False, {}, False
    s.push_lock, s.last_push = asyncio.Lock(), 0.0
    for k, v in attrs.items():
        setattr(s, k, v)
    return s


JOB = SimpleNamespace(
    id="job1234567890",
    user_id=OPENID,
    target_openid=OPENID,
    title="t",
    prompt="p",
    timezone="Asia/Shanghai",
    mode="agent",
)


async def _boom(*a, **k):
    raise RuntimeError(LEAK_MARK)


# ── 1 scheduler ──


def test_finish_failure_is_a_plain_warning(logs):
    store = SimpleNamespace(finish_run=lambda *a, **k: (_ for _ in ()).throw(RuntimeError(LEAK_MARK)))
    s = _bare_scheduler(store=store)
    assert s._finish(1, "ok") is None
    assert _plain_warnings(logs.of(SCHED)) == ["[scheduler] 收尾 run 失败: RuntimeError"]


async def test_execute_exception_is_a_plain_warning_and_still_finishes(logs):
    finished = []
    s = _bare_scheduler(_execute_inner=_boom, _finish=lambda *a, **k: finished.append((a, k)))
    await s._execute(SimpleNamespace(job=JOB, run_id=7))
    assert _plain_warnings(logs.of(SCHED)) == ["[scheduler] job=job12345 执行异常: RuntimeError"]
    assert finished == [((7, "failed"), {"error": "exception:RuntimeError"})]


async def test_run_turn_exception_is_a_plain_warning(logs):
    s = _bare_scheduler(run_turn=_boom)
    result = await s._run_agent(SimpleNamespace(job=JOB, run_id=7), time.time() + 60)
    assert (result.ok, result.error) == (False, "error")
    assert _plain_warnings(logs.of(SCHED)) == ["[scheduler] job=job12345 run_turn 抛出异常: RuntimeError"]


@pytest.fixture
def fast_push(monkeypatch):
    monkeypatch.setattr(config, "SCHEDULER_PUSH_MIN_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(config, "SCHEDULER_RETRY_MAX", 0)


async def test_push_failures_are_plain_warnings(logs, fast_push):
    async def refused(openid, text):
        raise scheduler_service.PushError("permanent", 40034, LEAK_MARK)

    s = _bare_scheduler(push=refused)
    assert (await s._push_with_policy(OPENID, "x", time.time() + 60)).kind == "permanent"
    s = _bare_scheduler(push=_boom)
    assert (await s._push_with_policy(OPENID, "x", time.time() + 60)).kind == "transient"
    assert _plain_warnings(logs.of(SCHED)) == [
        "[scheduler] 推送失败 openid=01234567 kind=permanent code=40034",
        "[scheduler] 推送异常 openid=01234567 RuntimeError",
    ]


async def test_trigger_is_info(logs):
    finished = []
    s = _bare_scheduler(_is_blocked=lambda job: True, _finish=lambda *a, **k: finished.append(a))
    await s._execute_inner(SimpleNamespace(job=JOB, run_id=3))
    [rec] = logs.of(SCHED)
    assert (rec.levelno, rec.getMessage()) == (
        logging.INFO,
        "⏰ [scheduler] 触发 job=job12345 user=01234567 mode=agent",
    )
    assert finished == [(3, "skipped")]


def test_scheduler_has_no_error_level_calls():
    """定时任务失败的 ERROR 只在 chat_scheduled（无人值守任务出错）记一次：调度器这一层一律 WARNING。"""
    tree = ast.parse((SERVICES / "scheduler_service.py").read_text(encoding="utf-8"))
    levels = {
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "logger"
    }
    assert levels == {"info", "warning"}, levels


# ── 2 file_staging 新补的两条 WARNING ──


@pytest.fixture
def store(tmp_path):
    st = SessionStore(str(tmp_path / "sessions.db"))
    session_store.set_store(st)
    yield st
    session_store.close_store()
    st.close()


async def test_sandbox_generation_lookup_failure_is_logged(monkeypatch, store, logs):
    sid = store.get_active_session_id(user_id=OPENID)
    store.emit_event(
        sid,
        session_store.EVENT_FILE_UPLOADED,
        {"name": "a.csv", "path": "/work/uploads/a.csv", "size": 3, "role": "member", "gen": "g1"},
    )

    def broken(user_id, session_id):
        raise RuntimeError(LEAK_MARK)

    monkeypatch.setattr(modal_sandbox, "session_sandbox_generation", broken)
    notices = await file_staging.collect_pending_notices(sid, OPENID, upto_seq=10**9)
    assert [(n.name, n.available) for n in notices] == [("a.csv", False)], "查不到代标识：照旧按已失效处理"
    assert _plain_warnings(logs.of(STAGING)) == [
        "⚠️ [file] 查询云端沙箱代标识失败（非致命，本轮文件按已失效处理）: RuntimeError"
    ]


def test_inject_files_block_failure_is_logged(logs):
    class Msg:
        content = "原话"

        def model_copy(self, update):
            raise RuntimeError(LEAK_MARK)

    messages = [Msg()]
    assert file_staging.inject_files_block(messages, "<uploaded_files>…</uploaded_files>") is messages
    assert _plain_warnings(logs.of(STAGING)) == ["⚠️ [file] 注入文件清单块失败（非致命，本轮不带清单）: RuntimeError"]


# ── 3 不再有 print ──


@pytest.mark.parametrize("name", ["scheduler_service", "file_staging"])
def test_no_print_left(name):
    tree = ast.parse((SERVICES / f"{name}.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "print" for n in calls), name
    assert not any(isinstance(n.func, ast.Attribute) and n.func.attr == "print_exc" for n in calls), name
