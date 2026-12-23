"""日志上下文字段（sid / uid / turn）在真实回合里的传递（原生 pytest，隔离道）：真实 create_deep_agent + 脚本化假模型 +
生产同款的 AsyncSqliteSaver / SessionStore，驱动真实的 chat_service.process_message / run_scheduled_turn。
不需要 API Key / Docker / MCP / 网络 / Modal。

  1  两个用户的回合交错进行：每条探针记录都只带自己的 sid / uid / turn，文件里的字段与之逐条一致，回合结束后调用方的 context 是干净的
  2  字段穿过：线程池里的同步工具、asyncio.to_thread、LangChain 的同步回调、回合结束之后才跑完的后台任务
  3  _failure_reply 在 sid 下运行（except 在 with 之外，靠 except 里再开的那个 with）；查 sid 本身失败时 sid 为空但不出错
  4  /stop：被停的回合仍用自己的 sid / turn 记"已被用户中止"，/stop 自己是另一个 turn；之后 context 还原，下一条消息拿到新 turn
  5  turn：外层（QQ 插件）分配过就沿用，没有（CLI）就新建；同一用户连发两条各自不同
  6  定时回合：uid / sched-… 线程号 / 新 turn
  7  运行中插话：补充接管那一轮的 _failure_reply 也在 sid 下
  8  「新请求」那条也带 sid（入口处只读的 peek）：peek 不建会话；peek 出错时消息照常处理、这一条 sid 为 "-"
自成一体：夹具改写自 test_progress_chat.py，不 import 其他测试文件（它们在 import 时会改 sys.modules）。
本文件在 import 时用 sys.modules 桩替换 orchestrator / memory / startup，必须登记在 tests/_lanes.py 的 ISOLATED。
"""

import asyncio
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import types
from dataclasses import dataclass, field
from typing import Any

import pytest
from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

# ── 桩模块：必须在 import app.services.chat_service 之前安装，避免 import 时需要 API Key / Milvus（同 test_progress_chat）──
import app
import app.agents
import app.memory
import app.services


def _stub(pkg, name, **attrs):
    m = types.ModuleType(f"{pkg.__name__}.{name}")
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[m.__name__] = m
    setattr(pkg, name, m)
    return m


async def _fake_extract_memory(user_text, *, user_id):
    return None


def _fake_build_initial_messages(user_query, history_messages=None, *, user_id, image_refs=()):
    return [HumanMessage(content=user_query, name="user")]


_stub(app.agents, "orchestrator", build_main_agents=None)
_stub(app.memory, "injector", build_initial_messages=_fake_build_initial_messages)
_stub(app.memory, "extractor", extract_and_store_memory=_fake_extract_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from app import config  # noqa: E402
from app import logging_config as lc  # noqa: E402
from app.infra import checkpointer, modal_sandbox, sandbox, session_store  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402
from app.runtime import cli_logger, image_stash  # noqa: E402
from app.services import chat_round, chat_scheduled  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.utils import logctx  # noqa: E402
from app.utils.identity import owner_identity, resolve_platform_user  # noqa: E402

ID = owner_identity()
U1 = resolve_platform_user("MEMBERAAA0001")
FAILED_TEXT = "处理时出了点问题，请稍后再试"
_TURN_RE = re.compile(r"[0-9a-f]{6}")
_LINE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} (?P<level>[A-Z]+) +(?P<name>\S+)  "
    r"sid=(?P<sid>\S+) uid=(?P<uid>\S+) turn=(?P<turn>\S+) \| (?P<msg>.*)$"
)

register_harness_profile(
    "probemodel",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_tools=frozenset({"write_file", "edit_file", "delete", "execute", "ls", "glob", "grep"}),
    ),
)


# ── 探针：在回合的各个位置记下"当前的日志字段"，同时真的写一条日志（文件侧再核对一遍）──


@dataclass
class _Probe:
    snaps: list[tuple[str, logctx.LogFields]] = field(default_factory=list)
    threads: dict[str, int] = field(default_factory=dict)
    background: list[asyncio.Task] = field(default_factory=list)
    release: asyncio.Event | None = None  # 设了就让后台任务等到测试放行，保证它在回合返回、with 退出之后才跑


PROBE = _Probe()


def snap(tag: str) -> None:
    PROBE.snaps.append((tag, logctx.current_fields()))
    PROBE.threads[tag] = threading.get_ident()
    logging.getLogger("app.probe").info("probe %s", tag)


@pytest.fixture(autouse=True)
def _fresh_probe():
    PROBE.snaps.clear()
    PROBE.threads.clear()
    PROBE.background.clear()
    PROBE.release = None
    yield


async def _late_snap(tag: str) -> None:
    if PROBE.release is not None:
        await PROBE.release.wait()
    else:
        await asyncio.sleep(0.05)
    snap(tag)


@tool
def probe_sync(label: str) -> str:
    """同步工具：LangChain 在线程池里（copy_context）运行它。"""
    snap(f"{label}:tool:sync")
    return "ok"


@tool
async def probe_async(label: str) -> str:
    """异步工具：经 asyncio.to_thread 打一个探针，再起一个不等待的后台任务（像回合里的记忆提取）。"""
    await asyncio.to_thread(snap, f"{label}:tool:to_thread")
    PROBE.background.append(asyncio.create_task(_late_snap(f"{label}:background")))
    return "ok"


class ProbeCallback(BaseCallbackHandler):
    """同步回调：LangChain 的异步路径用 run_in_executor(copy_context().run, …) 调它。"""

    def __init__(self, tag: str):
        self.tag = tag
        self.n = 0

    def on_chat_model_start(self, serialized, messages, **kwargs):
        snap(f"{self.tag}:callback{self.n}")
        self.n += 1


class ProbeModel(BaseChatModel):
    """steps 依次返回（AIMessage / str）；gate 非空时第 0 次调用先登记 parked 再等放行；fail_on 是要抛错的调用序号（可多个）。"""

    tag: str = "X"
    steps: list[Any] = []
    gate: Any | None = None
    parked: Any | None = None
    fail_on: tuple[int, ...] = ()
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "probemodel"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, *a, **k):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        n, self.idx = self.idx, self.idx + 1
        snap(f"{self.tag}:model{n}:enter")
        if n == 0 and self.gate is not None:
            self.parked.set()
            await self.gate.wait()
        snap(f"{self.tag}:model{n}:after")
        if n in self.fail_on:
            raise RuntimeError("boom")
        out = self.steps[min(n, len(self.steps) - 1)]
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        # 每次返回全新对象：同一脚本项复用时不能共用 id，否则 add_messages 会把它当成“替换”而不是“追加”
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy(deep=True, update={"id": None}))])


def model(tag: str, *steps, **kw) -> ProbeModel:
    return ProbeModel(tag=tag, steps=list(steps), callbacks=[ProbeCallback(tag)], **kw)


def tools_step(label: str) -> AIMessage:
    """一条带两个工具调用的回复：同步工具 + 异步工具。"""
    calls = [
        {"name": name, "args": {"label": label}, "id": f"{label}-{name}", "type": "tool_call"}
        for name in ("probe_sync", "probe_async")
    ]
    return AIMessage(content="", tool_calls=calls)


def expected_tags(label: str) -> set[str]:
    return {
        f"{label}:model0:enter",
        f"{label}:callback0",
        f"{label}:model0:after",
        f"{label}:tool:sync",
        f"{label}:tool:to_thread",
        f"{label}:model1:enter",
        f"{label}:callback1",
        f"{label}:model1:after",
        f"{label}:background",
    }


# ── 夹具 ──


class _Env:
    def __init__(self):
        self.base = tempfile.mkdtemp(prefix="logging_context_")
        self.saver = None
        self.store = None


@pytest.fixture
async def stack(monkeypatch):
    env = _Env()
    env.saver = await checkpointer.open_checkpointer(os.path.join(env.base, "db", "checkpoints.db"))
    env.store = SessionStore(os.path.join(env.base, "db", "sessions.db"))
    session_store.set_store(env.store)
    monkeypatch.setattr(modal_sandbox, "interrupt_session_nowait", lambda *a, **k: None)
    monkeypatch.setattr(modal_sandbox, "reset_session", lambda *a, **k: None)
    monkeypatch.setattr(modal_sandbox, "reset_user", lambda *a, **k: 0)
    monkeypatch.setattr(sandbox, "reset_sandbox", lambda: None)
    yield env
    cs.chat_state._agents, cs.chat_state._initialized, cs.chat_state._checkpointer = {}, False, None
    cs._reset_runtime_state()
    image_stash.reset_runtime_state()
    await checkpointer.close_checkpointer(env.saver)
    session_store.close_store()
    env.store.close()
    shutil.rmtree(env.base, ignore_errors=True)


def install(env, owner_model, member_model=None, scheduled_model=None):
    def graph(m):
        return create_deep_agent(model=m, tools=[probe_sync, probe_async], subagents=[], checkpointer=env.saver)

    agents = {"owner": graph(owner_model), "member": graph(member_model or owner_model)}
    if scheduled_model is not None:
        agents["scheduled"] = graph(scheduled_model)
    cs.chat_state._agents = agents
    cs.chat_state._initialized, cs.chat_state._checkpointer = True, env.saver


@pytest.fixture
def bot_log(monkeypatch, tmp_path):
    """装真的 setup_logging("server")（文件 handler 写到 tmp）；结束时还原 root / 项目 logger / 异常钩子。
    conftest 为了不让 import main.py 装真 handler，把 setup_logging 拦成了空操作，这里先摘掉哨兵。"""
    root = logging.getLogger()
    saved_root = (root.level, list(root.handlers))
    tracked = (*lc.PROJECT_LOGGERS, "asyncio")
    saved = {}
    for name in tracked:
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
        "APP_LOG_THINKING": False,
        "APP_LOG_VERBOSE": (),
        "CLI_DEBUG": "1",
    }.items():
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(lc, "_git_short_sha", lambda: "abc1234")
    monkeypatch.setattr(lc, "_stdout_is_tty", lambda: False)
    for name in lc.PROJECT_LOGGERS:  # conftest 装的测试支撑 handler 不参与
        logging.getLogger(name).handlers[:] = []
    lc.setup_logging("server")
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


# ── 辅助 ──


def snaps_of(label: str) -> list[tuple[str, logctx.LogFields]]:
    return [(t, f) for t, f in PROBE.snaps if t.startswith(label + ":")]


def triple_of(label: str) -> logctx.LogFields:
    """这个用户所有探针的字段必须完全一致，返回那一组。"""
    got = {f for _, f in snaps_of(label)}
    assert len(got) == 1, got
    return got.pop()


def active_sid(user_id: str) -> str:
    return session_store.get_store().get_active_session_id(user_id=user_id)


def display_uid(user_id: str) -> str:
    return user_id if user_id == "owner" else user_id[:8]


def probe_rows(directory) -> list[re.Match]:
    rows = []
    for line in (directory / "bot.log").read_text(encoding="utf-8").split("\n"):
        m = _LINE_RE.match(line)
        if m and m["name"] == "app.probe":
            rows.append(m)
    return rows


async def until(cond, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not cond():
        assert loop.time() < deadline, "等待超时"
        await asyncio.sleep(0.01)


def has_snap(tag: str) -> bool:
    return any(t == tag for t, _ in PROBE.snaps)


def index_of(tag: str) -> int:
    return [t for t, _ in PROBE.snaps].index(tag)


# ── 1 两个用户交错 ──


async def test_two_interleaved_users_keep_separate_fields(stack, bot_log):
    gate_a, parked_a, gate_b, parked_b = (asyncio.Event() for _ in range(4))
    install(
        stack,
        model("A", tools_step("A"), "回复A", gate=gate_a, parked=parked_a),
        model("B", tools_step("B"), "回复B", gate=gate_b, parked=parked_b),
    )
    loop_thread = threading.get_ident()
    task_a = asyncio.create_task(cs.process_message("问题A", None, identity=ID))
    task_b = asyncio.create_task(cs.process_message("问题B", None, identity=U1))
    await asyncio.wait_for(asyncio.gather(parked_a.wait(), parked_b.wait()), 30)
    # 两个回合此刻同时在途，各自停在模型调用里。先放行 B（与启动顺序相反），等它越过 gate 再放行 A，
    # 之后两边的工具、回调、后台任务自然交错。
    gate_b.set()
    await until(lambda: has_snap("B:model0:after"))
    gate_a.set()
    reply_a, reply_b = await asyncio.wait_for(asyncio.gather(task_a, task_b), 60)
    await asyncio.gather(*PROBE.background)
    assert reply_a.text.endswith("回复A") and reply_b.text.endswith("回复B")

    # 确实是交错：双方都进了模型之后才有人越过 gate，且 B 先于 A
    assert max(index_of("A:model0:enter"), index_of("B:model0:enter")) < min(
        index_of("A:model0:after"), index_of("B:model0:after")
    )
    assert index_of("B:model0:after") < index_of("A:model0:after")

    # 每个用户的每个位置都探到了（没有因为通道被跳过而假绿），并且字段完全一致
    assert {t for t, _ in snaps_of("A")} == expected_tags("A")
    assert {t for t, _ in snaps_of("B")} == expected_tags("B")
    ta, tb = triple_of("A"), triple_of("B")
    assert ta.user_id == ID.user_id and tb.user_id == U1.user_id
    assert ta.session_id == active_sid(ID.user_id) and tb.session_id == active_sid(U1.user_id)
    assert _TURN_RE.fullmatch(ta.turn) and _TURN_RE.fullmatch(tb.turn)
    assert ta.session_id != tb.session_id and ta.turn != tb.turn and ta.user_id != tb.user_id
    # 线程池 / to_thread / 同步回调确实不在事件循环线程上跑，字段却还在
    for tag in ("tool:sync", "tool:to_thread", "callback0"):
        assert PROBE.threads[f"A:{tag}"] != loop_thread and PROBE.threads[f"B:{tag}"] != loop_thread, tag

    # 文件侧：每条探针记录的 sid / uid / turn 与上面一致，A 的行里没有 B 的任何值
    rows = probe_rows(bot_log)
    assert len(rows) == len(PROBE.snaps)
    for row in rows:
        label = row["msg"].split(" ")[1].split(":")[0]
        want = {"A": ta, "B": tb}[label]
        assert (row["sid"], row["uid"], row["turn"]) == (want.session_id[:8], display_uid(want.user_id), want.turn)

    # 回合都返回之后，调用方自己的 context 是干净的
    assert logctx.current_fields() == (None, None, None)
    logging.getLogger("app.probe").info("probe after")
    assert probe_rows(bot_log)[-1]["sid"] == "-" and probe_rows(bot_log)[-1]["turn"] == "-"


# ── 2 各个传递通道（后台任务在回合返回之后才跑完）──


async def test_fields_survive_threads_callbacks_and_late_background_tasks(stack, monkeypatch):
    install(stack, model("A", tools_step("A"), "回复A"))
    real_prepare = chat_round._prepare_images

    async def spy_prepare(
        *args, **kwargs
    ):  # _run_turn 里、wake 设 RequestContext 之前：只有 _process_unblocked 的 with 能提供 sid
        snap("A:prewake")
        return await real_prepare(*args, **kwargs)

    monkeypatch.setattr(chat_round, "_prepare_images", spy_prepare)
    PROBE.release = asyncio.Event()
    loop_thread = threading.get_ident()
    reply = await cs.process_message("问题", None, identity=ID)
    assert reply.text.endswith("回复A")
    assert not has_snap("A:background"), "后台任务应还在等放行：此刻回合已返回、各层 with 都已退出"
    assert logctx.current_fields() == (None, None, None)
    PROBE.release.set()
    await asyncio.gather(*PROBE.background)

    assert {t for t, _ in snaps_of("A")} == expected_tags("A") | {"A:prewake"}
    fields = triple_of("A")
    assert fields.user_id == ID.user_id and fields.session_id == active_sid(ID.user_id)
    assert _TURN_RE.fullmatch(fields.turn)
    for tag in ("tool:sync", "tool:to_thread", "callback0", "callback1"):
        assert PROBE.threads[f"A:{tag}"] != loop_thread, tag
    assert PROBE.threads["A:background"] == loop_thread  # 后台任务在事件循环线程上，靠任务自己的 context 副本


# ── 3 失败兜底 ──


def _capture_turn_end(monkeypatch) -> list[tuple[str, logctx.LogFields]]:
    ends: list[tuple[str, logctx.LogFields]] = []
    monkeypatch.setattr(cli_logger, "log_turn_end", lambda msg, *a, **k: ends.append((msg, logctx.current_fields())))
    return ends


class _ListHandler(logging.Handler):
    """直接挂在被测 logger 上收记录。不用 caplog：实测它的捕获 handler 在 app 与 root 上各有一份，打开 propagate 会把同一条记录收两次。"""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


async def test_failure_reply_runs_inside_the_session_scope(stack, monkeypatch):
    install(stack, model("A", "x", fail_on=(0,)))
    ends = _capture_turn_end(monkeypatch)
    capture = _ListHandler()
    steering_logger = logging.getLogger("app.services.chat_steering")
    steering_logger.addHandler(capture)
    try:
        reply = await cs.process_message("问题", None, identity=ID)
    finally:
        steering_logger.removeHandler(capture)
    assert reply.text == FAILED_TEXT
    failed = [f for msg, f in ends if msg == FAILED_TEXT]
    assert len(failed) == 1
    assert failed[0].session_id == active_sid(ID.user_id) and failed[0].user_id == ID.user_id
    assert _TURN_RE.fullmatch(failed[0].turn)
    # Phase 5 起栈走 logging（原来是 traceback.print_exc 写 stderr）：_failure_reply 的通用分支记一条 ERROR，带上真实异常
    rows = capture.records
    assert [(r.levelno, r.getMessage()) for r in rows] == [(logging.ERROR, "❌ [回合失败] 本轮处理出错: RuntimeError")]
    exc = rows[0].exc_info
    assert exc and isinstance(exc[1], RuntimeError) and str(exc[1]) == "boom", (
        "except 里再开 with 之后，栈仍要随记录落盘"
    )
    assert logctx.current_fields() == (None, None, None)


async def test_failure_before_the_session_is_known_has_no_sid(stack, monkeypatch):
    install(stack, model("A", "x"))
    ends = _capture_turn_end(monkeypatch)

    def lookup_fails(*a, **k):
        raise RuntimeError("lookup failed")

    monkeypatch.setattr(stack.store, "get_active_session_id", lookup_fails)
    reply = await cs.process_message("问题", None, identity=ID)
    assert reply.text == FAILED_TEXT
    (fields,) = [f for msg, f in ends if msg == FAILED_TEXT]
    assert fields.session_id is None and fields.user_id == ID.user_id and _TURN_RE.fullmatch(fields.turn)


# ── 4 /stop ──


async def test_stop_restores_context_and_next_message_gets_a_new_turn(stack, monkeypatch):
    gate, parked = asyncio.Event(), asyncio.Event()
    install(stack, model("A", "慢回复", "新回复", gate=gate, parked=parked))
    starts: list[tuple[str, logctx.LogFields]] = []
    monkeypatch.setattr(
        cli_logger, "log_turn_start", lambda text, image=None, **_k: starts.append((text, logctx.current_fields()))
    )
    ends = _capture_turn_end(monkeypatch)

    slow = asyncio.create_task(cs.process_message("慢问题", None, identity=ID))
    await asyncio.wait_for(parked.wait(), 30)
    turn_a = dict(PROBE.snaps)["A:model0:enter"]
    await cs.process_message("/stop", None, identity=ID)
    assert await asyncio.wait_for(slow, 30) is None

    (stop_fields,) = [f for text, f in starts if text == "/stop"]
    # /stop 不查活动会话，它的 sid 来自 process_message 入口的只读 peek（此时慢回合已建好会话）
    assert stop_fields.user_id == ID.user_id and stop_fields.session_id == turn_a.session_id
    assert _TURN_RE.fullmatch(stop_fields.turn) and stop_fields.turn != turn_a.turn
    (aborted,) = [f for msg, f in ends if "已被用户中止" in msg]
    assert (aborted.session_id, aborted.user_id, aborted.turn) == (turn_a.session_id, ID.user_id, turn_a.turn)
    assert logctx.current_fields() == (None, None, None)

    reply = await cs.process_message("再来一条", None, identity=ID)
    assert reply.text.endswith("新回复")
    turn_b = dict(PROBE.snaps)["A:model1:enter"]
    assert _TURN_RE.fullmatch(turn_b.turn) and turn_b.turn not in (turn_a.turn, stop_fields.turn)
    assert turn_b.session_id == turn_a.session_id


# ── 5 turn 的沿用与新建 ──


async def test_outer_turn_is_reused_and_a_missing_one_is_created(stack):
    install(stack, model("A", "回复1", "回复2", "回复3"))
    with logctx.log_scope(turn="abc123"):  # 像 QQ 插件那样，外层已经分配了
        await cs.process_message("一", None, identity=ID)
    await cs.process_message("二", None, identity=ID)  # 像 CLI 那样，没有外层
    await cs.process_message("三", None, identity=ID)
    turns = [f.turn for t, f in PROBE.snaps if t.endswith(":enter")]
    assert turns[0] == "abc123"
    assert all(_TURN_RE.fullmatch(t) for t in turns[1:]) and len(set(turns)) == 3, turns


# ── 6 定时回合 ──


async def test_scheduled_turn_carries_user_thread_and_a_fresh_turn(stack):
    install(stack, model("A", "unused"), scheduled_model=model("S", tools_step("S"), "定时回复"))
    result = await chat_scheduled.run_scheduled_turn(
        job_id="job1234567890",
        user_id=ID.user_id,
        target_openid="OPENID0001",
        title="每日简报",
        prompt="汇总一下",
        timezone="Asia/Taipei",
        run_ref="r1",
    )
    assert result.ok and result.text == "定时回复", result
    await asyncio.gather(*PROBE.background)
    assert {t for t, _ in snaps_of("S")} == expected_tags("S")
    fields = triple_of("S")
    assert fields.user_id == ID.user_id and fields.session_id == "sched-job12345-r1"
    assert _TURN_RE.fullmatch(fields.turn)
    assert logctx.current_fields() == (None, None, None)


# ── 7 运行中插话：前一轮失败，补充自己接管一轮并也失败（_queue_followup 里的 _failure_reply）──


async def test_followup_takeover_failure_runs_inside_the_session_scope(stack, monkeypatch):
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "STEERING_ENABLED", True)
    gate, parked = asyncio.Event(), asyncio.Event()
    # 第 1 次模型调用（在途那一轮）抛错：补充没有被并入，拿到锁后自己接管；接管那一轮的模型调用（第 2 次）也抛错
    install(stack, model("A", "回复A", gate=gate, parked=parked, fail_on=(0, 1)))
    ends = _capture_turn_end(monkeypatch)

    first = asyncio.create_task(cs.process_message("问题一", None, identity=ID))
    await asyncio.wait_for(parked.wait(), 30)
    turn_first = dict(PROBE.snaps)["A:model0:enter"]
    follow = asyncio.create_task(cs.process_message("补充一句", None, identity=ID))
    await until(lambda: cs.chat_state._waiting_followups.get(ID.user_id) == 1)
    gate.set()
    reply_first, reply_follow = await asyncio.wait_for(asyncio.gather(first, follow), 60)

    assert reply_first.text == FAILED_TEXT and reply_follow.text == FAILED_TEXT
    failed = [f for msg, f in ends if msg == FAILED_TEXT]
    assert len(failed) == 2, failed  # 在途那一轮一次（_process_unblocked），补充接管那一轮一次（_queue_followup）
    taken_over = [f for f in failed if f.turn != turn_first.turn]
    assert len(taken_over) == 1, failed  # 补充是另一条入站消息，自己的 turn
    sid = active_sid(ID.user_id)
    for f in failed:
        assert f.session_id == sid == turn_first.session_id and f.user_id == ID.user_id and _TURN_RE.fullmatch(f.turn)
    assert logctx.current_fields() == (None, None, None)


# ── 8 「新请求」那条也带 sid（process_message 入口的只读 peek）──


def log_rows(directory) -> list[re.Match]:
    rows = []
    for line in (directory / "bot.log").read_text(encoding="utf-8").split("\n"):
        m = _LINE_RE.match(line)
        if m:
            rows.append(m)
    return rows


def turn_start_rows(directory) -> list[re.Match]:
    return [m for m in log_rows(directory) if m["name"] == "app.trace.turn" and "[新请求]" in m["msg"]]


async def test_turn_start_record_carries_the_active_session(stack, bot_log):
    install(stack, model("A", "回复1", "回复2"))
    sid = active_sid(ID.user_id)  # 先有活动会话；一个有效的活动会话都没有时，「新请求」这一条是 "-"（见下一个用例）
    assert (await cs.process_message("一", None, identity=ID)).text.endswith("回复1")
    assert (await cs.process_message("二", None, identity=ID)).text.endswith("回复2")
    rows = turn_start_rows(bot_log)
    assert [(r["sid"], r["uid"]) for r in rows] == [(sid[:8], "owner")] * 2
    assert rows[0]["turn"] != rows[1]["turn"]
    for row in rows:  # 同一回合的其余记录也是这个 sid：入口绑定的与 _process_unblocked 查到的一致
        same_turn = [m for m in log_rows(bot_log) if m["turn"] == row["turn"]]
        assert len(same_turn) > 1 and {m["sid"] for m in same_turn} == {sid[:8]}


async def test_peek_creates_no_session_for_a_new_user(stack, bot_log):
    install(stack, model("A", "unused"))
    assert stack.store.list_sessions(user_id=U1.user_id) == []
    reply = await cs.process_message("/whoami", None, identity=U1)
    assert "平台 ID" in reply.text
    assert stack.store.list_sessions(user_id=U1.user_id) == [], "入口的 peek 只读，不能给新用户凭空建会话"
    (row,) = turn_start_rows(bot_log)
    assert row["sid"] == "-" and row["uid"] == U1.user_id[:8] and _TURN_RE.fullmatch(row["turn"])


async def test_peek_failure_does_not_affect_the_message(stack, bot_log, monkeypatch):
    install(stack, model("A", "回复A"))
    sid = active_sid(ID.user_id)

    def peek_fails(*a, **k):
        raise RuntimeError("peek failed")

    monkeypatch.setattr(stack.store, "peek_active_session_id", peek_fails)
    reply = await cs.process_message("问题", None, identity=ID)
    assert reply.text.endswith("回复A"), "日志绑定出错不能影响消息处理"
    (row,) = turn_start_rows(bot_log)
    assert row["sid"] == "-" and row["uid"] == "owner"
    same_turn = [m for m in log_rows(bot_log) if m["turn"] == row["turn"]]
    assert any(m["sid"] == sid[:8] for m in same_turn), "查到活动会话之后的记录照常带 sid"
    assert "peek failed" not in (bot_log / "bot.log").read_text(encoding="utf-8")
    assert logctx.current_fields() == (None, None, None)
