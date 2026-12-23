"""
tests/smoke_steering.py

运行中插话（steering）离线冒烟测试：真实 create_deep_agent + 脚本化假模型 + 生产同款的 AsyncSqliteSaver / SessionStore，
驱动真实的 chat_service。不需要任何 API Key / Docker / MCP / 网络 / Modal。
  T0  配置项：STEERING_* 的默认值、非法回落、越界夹紧
  T1  步骤边界并入：工具执行期间到达的补充，在主管下一次调模型前并入（只回 1 条）
  T2  发前复查：纯聊天（单次慢模型调用）期间到达的补充，撤掉草稿、带补充补跑
  T3  补跑上限：撞上限后没吃到的补充自己接管，总共 2 条回复、不丢不死循环
  T4  前一轮失败（超时）不吞补充：补充拿锁后接管
  T5  /stop 竞态回归：5a /stop 5b 忙时 /reset 5c /block 5d wake 之前（准备图片阶段）的 /stop；不会在中止之后又开一轮
  T6  回归：desktop / 开关关闭 / 定时任务占锁 / 忙时斜杠命令 / 没有句柄的锁 / STEERING_MAX_QUEUED，忙提示逐字不变
  T7  文件：并入的补充带它前面上传的 <uploaded_files> 块
  T8  中间件与 pull_pending 的单元行为
  T10 两个用户互不串
  T11 时间不够不补跑（补跑不放大总超时）
  T13 带图的补充：并入后是“占位 + 真图片”，checkpoint 里没有图片字节（原生识图的 V7）
T9（构建物）在 tests/smoke_cloud_mode.py 的 C10。
自成一体：夹具照抄自 smoke_chat_service.py，不 import 其他 smoke 文件（它们在 import 时会改 sys.modules）。
"""

import asyncio
import base64
import contextlib
import inspect
import io
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# 本机 .env 里可能有 DEPLOY_MODE=cloud / 真实的 Modal 令牌 / 定时任务开关：load_dotenv 不覆盖已有的环境变量，所以下面几行能压过它。
# 各场景自己用 _cfg 临时切换 config.DEPLOY_MODE。
os.environ["DEPLOY_MODE"] = "desktop"
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.middleware import AgentMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from PIL import Image

# ── 桩模块：必须在 import app.services.chat_service 之前安装，避免 import 时需要 API Key / Milvus（同 smoke_chat_service）──
import app
import app.agents
import app.memory
import app.services

ROOT = Path(__file__).resolve().parent.parent


def _stub(pkg, name, **attrs):
    m = types.ModuleType(f"{pkg.__name__}.{name}")
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[m.__name__] = m
    setattr(pkg, name, m)
    return m


mem_calls: list = []


async def _fake_extract_memory(user_text, *, user_id):
    mem_calls.append(user_text)


_stub(app.agents, "orchestrator", build_main_agents=None)


def _fake_build_initial_messages(user_query, history_messages=None, *, user_id, image_refs=()):
    """与真实 injector 一致：带图时内容是 占位 + 原话，引用 id 放在 additional_kwargs；没有图时与原来逐字相同。"""
    if not image_refs:
        return [HumanMessage(content=user_query, name="user")]
    return [
        HumanMessage(
            content=image_stash.placeholder_text(len(image_refs), user_query),
            name="user",
            additional_kwargs={"image_refs": list(image_refs)},
        )
    ]


_stub(app.memory, "injector", build_initial_messages=_fake_build_initial_messages)
_stub(app.memory, "extractor", extract_and_store_memory=_fake_extract_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from app import config  # noqa: E402
from app.infra import checkpointer, modal_sandbox, sandbox, session_store  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402
from app.runtime import image_stash, steering  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.services import file_staging, image_intake  # noqa: E402
from app.utils.identity import owner_identity, resolve_platform_user  # noqa: E402

ID = owner_identity()
OWNER = ID.user_id
U1 = resolve_platform_user("MEMBERAAA0001")
U2 = resolve_platform_user("MEMBERBBB0002")

BUSY_RE = re.compile(r"^上一条消息还在处理中，请稍候再发。（已运行 \d+ 秒）如需中止请发送 /stop$")
BUSY_NO_TURN = "上一条消息还在处理中，请稍候再发。如需中止请发送 /stop"
SCHEDULED_BUSY = "正在执行你的定时任务，请稍候再发；需要中止请发送 /stop"

# 与生产一致的全局排除 profile（key = 类名小写）：主图没有内置的通用子专家
register_harness_profile(
    "steermodel",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_tools=frozenset({"write_file", "edit_file", "delete", "execute", "ls", "glob", "grep"}),
    ),
)


# ══════════════════════════════════════════════════════════════════════════════
# 夹具：能控制时序的假模型 / 闸门 / 临时环境
# ══════════════════════════════════════════════════════════════════════════════


class SteerModel(BaseChatModel):
    """按调用次数依次返回：steps 的每一项可以是 AIMessage、str（纯文字回复）或 callable(messages) -> (AIMessage | str | awaitable)。
    handler(n, messages) 优先于 steps（n 是第几次调用）。calls 记录每次调用收到的完整消息列表。只用 ainvoke，所以只实现 _agenerate。"""

    steps: list[Any] = []
    handler: Any | None = None
    idx: int = 0
    calls: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "steermodel"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        raise NotImplementedError("steering 的测试只用 ainvoke")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        n = self.idx
        self.idx += 1
        self.calls.append(list(messages))
        out = self.handler(n, messages) if self.handler is not None else self.steps[min(n, len(self.steps) - 1)]
        if callable(out):
            out = out(messages)
        if inspect.isawaitable(out):
            out = await out
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        # 每次返回一个全新的对象：同一个脚本项被复用时不能共用 id，否则 add_messages 会把它当成“替换”而不是“追加”
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy(deep=True, update={"id": None}))])


class Gate:
    """让一次模型调用（当 step 用）或工具调用停在中间，由测试决定何时放行。release 不 set 就是“永远不返回”（可被取消）。"""

    def __init__(self, reply: Any = "ok"):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.reply = reply

    async def __call__(self, messages):
        self.started.set()
        await self.release.wait()
        return self.reply


def _slow_tool(gate: Gate):
    @tool
    async def slow_tool() -> str:
        """慢工具"""
        gate.started.set()
        await gate.release.wait()
        return "工具结果"

    return slow_tool


def _call(name: str, id_: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": id_}])


class _Env:
    def __init__(self):
        self.base = tempfile.mkdtemp(prefix="steer_")
        self.cp_path = os.path.join(self.base, "db", "checkpoints.db")
        self.db_path = os.path.join(self.base, "db", "sessions.db")
        self.saver = None
        self.store = None


_env: _Env | None = None
_saved_cfg: dict = {}
_saved_attrs: list = []
_starts: list = []  # 每次 cli_logger.log_turn_start 的文本：拿到锁、真正开始处理的消息（静默退出的补充不在里面）


def _cfg(**kv):
    """临时改 config；每个场景结束时统一还原。"""
    for k, v in kv.items():
        _saved_cfg.setdefault(k, getattr(config, k))
        setattr(config, k, v)


def _cloud(**kv):
    _cfg(DEPLOY_MODE="cloud", STEERING_ENABLED=True, **kv)


def _patch(obj, name, value):
    _saved_attrs.append((obj, name, getattr(obj, name)))
    setattr(obj, name, value)


def _restore():
    for k, v in _saved_cfg.items():
        setattr(config, k, v)
    _saved_cfg.clear()
    for obj, name, old in reversed(_saved_attrs):
        setattr(obj, name, old)
    _saved_attrs.clear()


async def _install(steps=None, *, handler=None, tools=(), subagents=()) -> SteerModel:
    """装配：真实 create_deep_agent（中间件与生产 cloud 主图一致：ToolCallLimit、VisionHydration、steering 依次排列）+ 真实 AsyncSqliteSaver / SessionStore。
    steering 中间件始终挂上：没有 SteerSession 时它必须是空操作（desktop / 开关关闭的场景靠这个证明）。"""
    global _env
    _env = _Env()
    _env.saver = await checkpointer.open_checkpointer(_env.cp_path)
    _env.store = SessionStore(_env.db_path)
    session_store.set_store(_env.store)
    model = SteerModel(steps=list(steps or []), handler=handler)
    agent = create_deep_agent(
        model=model,
        tools=list(tools),
        subagents=list(subagents),
        middleware=[
            ToolCallLimitMiddleware(tool_name="task", run_limit=12, exit_behavior="continue"),
            image_stash.build_vision_hydration_middleware(),
            steering.build_steering_middleware(),
        ],
        checkpointer=_env.saver,
    )
    cs.chat_state._agents = {"owner": agent, "member": agent}
    cs.chat_state._initialized, cs.chat_state._checkpointer = True, _env.saver
    mem_calls.clear()
    _starts.clear()
    real_start = cs.cli_logger.log_turn_start

    def record_start(text, image_url=None, **kwargs):
        _starts.append(text)
        return real_start(text, image_url, **kwargs)

    _patch(cs.cli_logger, "log_turn_start", record_start)
    # Modal 钩子换成空操作（cloud 下 /stop、/reset、失败的轮、/block 都会碰到它们）
    _patch(modal_sandbox, "interrupt_session_nowait", lambda *a, **k: None)
    _patch(modal_sandbox, "reset_session", lambda *a, **k: None)
    _patch(modal_sandbox, "reset_user", lambda *a, **k: 0)
    _patch(sandbox, "reset_sandbox", lambda: None)
    return model


async def _teardown():
    """先关连接（含 -wal / -shm），再删目录（Windows 要求）。"""
    global _env
    cs.chat_state._agents, cs.chat_state._initialized, cs.chat_state._checkpointer = {}, False, None
    cs._reset_runtime_state()  # 清掉每用户的锁 / 信号量 / 当前轮句柄：它们不能跨 asyncio.run 复用
    image_stash.reset_runtime_state()
    if _env is not None:
        await checkpointer.close_checkpointer(_env.saver)
        session_store.close_store()
        if _env.store is not None:
            _env.store.close()
        shutil.rmtree(_env.base, ignore_errors=True)
        _env = None
    _restore()


def _sid(uid: str = OWNER) -> str:
    return cs.get_active_session_id(user_id=uid)


def _start(text, identity=ID, image_url=None):
    return asyncio.create_task(cs.process_message(text, image_url, identity=identity))


def _user_events(sid):
    return _env.store.get_events(sid, types=["user_message"], limit=200)


def _events(sid, type_):
    return _env.store.get_events(sid, types=[type_], limit=200)


def _info(sid):
    return _env.store.get_session(sid)


async def _until(pred, timeout: float = 10.0, what: str = "条件"):
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError(f"等待超时：{what}")
        await asyncio.sleep(0.02)


async def _wait(coro, timeout: float = 30.0):
    return await asyncio.wait_for(coro, timeout)


def _text(m) -> str:
    c = getattr(m, "content", "")
    return c if isinstance(c, str) else "\n".join(str(p) for p in c)


def _texts(msgs) -> list:
    return [_text(m) for m in msgs]


def _humans(msgs) -> list:
    return [m for m in msgs if isinstance(m, HumanMessage)]


def _assert_clean(sid, uid: str = OWNER):
    """一轮之后的通用不变量：锁已释放、没有句柄残留、没有人还在等、没有未处理事件。"""
    assert not cs._user_lock(uid).locked(), "锁没有释放"
    assert cs._current_turns.get(uid) is None, "句柄残留"
    assert cs._waiting_followups == {}, cs._waiting_followups
    assert _env.store.get_pending_events(sid) == [], _env.store.get_pending_events(sid)


# ══════════════════════════════════════════════════════════════════════════════
# T0 配置
# ══════════════════════════════════════════════════════════════════════════════


def _probe(env_overrides: dict) -> list:
    code = "from app import config; print(config.STEERING_ENABLED, config.STEERING_MAX_FOLLOWUPS, config.STEERING_MAX_QUEUED)"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "DEPLOY_MODE": "desktop", **env_overrides}
    for k in ("STEERING_ENABLED", "STEERING_MAX_FOLLOWUPS", "STEERING_MAX_QUEUED"):
        if k not in env_overrides:
            env.pop(k, None)
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8"
    )
    assert res.returncode == 0, res.stderr[-500:]
    enabled, followups, queued = res.stdout.strip().splitlines()[-1].split()
    return [enabled == "True", int(followups), int(queued)]


def test_t0_config():
    """T0 默认值；非法回落；越界夹紧；开关的几种写法。"""
    assert _probe({}) == [True, 3, 5]
    assert _probe({"STEERING_MAX_FOLLOWUPS": "99", "STEERING_MAX_QUEUED": "100"}) == [True, 10, 50]
    assert _probe({"STEERING_MAX_FOLLOWUPS": "-5", "STEERING_MAX_QUEUED": "0"}) == [True, 0, 1]
    assert _probe({"STEERING_MAX_FOLLOWUPS": "abc", "STEERING_MAX_QUEUED": "x"}) == [True, 3, 5]
    for raw, want in (("false", False), ("0", False), ("no", False), ("TRUE", True), (" yes ", True), ("1", True)):
        assert _probe({"STEERING_ENABLED": raw})[0] is want, raw


# ══════════════════════════════════════════════════════════════════════════════
# T1–T4 主流程
# ══════════════════════════════════════════════════════════════════════════════


async def test_t1_step_boundary():
    """T1 A 调 1 次慢工具，期间 B、C 到达：第 2 次模型调用里 ToolMessage 之后依次是带外壳的 B、C；只回 1 条；B、C 返回 None。"""
    _cloud()
    gate = Gate()
    model = await _install([_call("slow_tool"), "最终回复"], tools=[_slow_tool(gate)])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    tc = _start("补充C")
    await _until(lambda: len(_user_events(sid)) == 3, what="C 入队")
    gate.release.set()
    ra, rb, rc = await _wait(asyncio.gather(ta, tb, tc))

    assert ra is not None and ra.text == "最终回复" and rb is None and rc is None, (ra, rb, rc)
    assert model.idx == 2, f"并入不应多调模型: {model.idx}"
    second = model.calls[1]
    last_tool = max(i for i, m in enumerate(second) if isinstance(m, ToolMessage))
    after = second[last_tool + 1 :]
    assert len(after) == 2 and all(isinstance(m, HumanMessage) and m.name == "user" for m in after), _texts(after)
    assert "<user_followup>" in after[0].content and after[0].content.rstrip().endswith("补充B"), after[0].content
    assert "<user_followup>" in after[1].content and after[1].content.rstrip().endswith("补充C"), after[1].content
    n_sys = lambda msgs: len([m for m in msgs if isinstance(m, SystemMessage)])
    assert n_sys(second) == n_sys(model.calls[0]), "并入不得引入新的 SystemMessage（前缀静态原则）"

    ums = _user_events(sid)
    assert len(ums) == 3 and len(_events(sid, "assistant_message")) == 1 and not _events(sid, "turn_failed")
    assert _info(sid).processed_seq == ums[-1].seq, (_info(sid).processed_seq, ums[-1].seq)
    _assert_clean(sid)
    await asyncio.sleep(0.1)
    assert len(mem_calls) == 1, mem_calls
    assert all(t in mem_calls[0] for t in ("问题A", "补充B", "补充C")), mem_calls


async def test_t2_pre_send_recheck():
    """T2 A 不调工具（单次慢模型调用），B 在这次调用期间到达：撤掉草稿，带 B 补跑；回复是第 2 次的文字。"""
    _cloud()
    gate = Gate("旧稿：只回答了A")
    model = await _install([gate, "最终：回答A与B"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    gate.release.set()
    ra, rb = await _wait(asyncio.gather(ta, tb))

    assert ra is not None and ra.text == "最终：回答A与B" and rb is None, (ra, rb)
    assert model.idx == 2, model.idx
    second = _texts(model.calls[1])
    assert not any("只回答了A" in t for t in second), f"第 2 次输入里不应有草稿: {second}"
    assert any("补充B" in t and "<user_followup>" in t for t in second), second
    assert any("问题A" in t for t in second)
    payloads = [e.payload["text"] for e in _events(sid, "assistant_message")]
    assert payloads == ["最终：回答A与B"], payloads
    assert not any("只回答了A" in json_text(e.payload) for e in _env.store.get_events(sid, limit=200)), (
        "草稿不得出现在任何事件里"
    )
    _assert_clean(sid)
    await asyncio.sleep(0.1)
    assert len(mem_calls) == 1 and "问题A" in mem_calls[0] and "补充B" in mem_calls[0], mem_calls


def json_text(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)


async def test_t3_followup_cap():
    """T3 STEERING_MAX_FOLLOWUPS=1：B 首跑期间到、C 补跑期间到。A 的回复吃到 B；C 拿锁后自己跑一轮；恰好 2 条回复。"""
    _cloud(STEERING_MAX_FOLLOWUPS=1)
    g1, g2 = Gate("草稿1"), Gate("回复AB")
    model = await _install([g1, g2, "回复C"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(g1.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    g1.release.set()
    await _wait(g2.started.wait(), 10)  # A 的补跑已经开始（吃到了 B）
    tc = _start("补充C")
    await _until(lambda: len(_user_events(sid)) == 3, what="C 入队")
    g2.release.set()
    ra, rb, rc = await _wait(asyncio.gather(ta, tb, tc))

    assert ra is not None and ra.text == "回复AB", ra
    assert rb is None, rb
    assert rc is not None and rc.text == "回复C", rc
    assert sum(r is not None for r in (ra, rb, rc)) == 2
    assert model.idx == 3, model.idx
    third = model.calls[2]
    assert isinstance(third[-1], HumanMessage) and third[-1].content == "补充C", "C 接管后是一轮普通对话，不带外壳"
    assert any("回复AB" in t for t in _texts(third)), "C 接管的这一轮能看到 A 的回复"
    ums = _user_events(sid)
    assert _info(sid).processed_seq == ums[-1].seq and ums[-1].payload["text"] == "补充C"
    assert not _events(sid, "turn_failed")
    _assert_clean(sid)


async def test_t4_failure_does_not_swallow():
    """T4 A 超时：补充 B 没被并入，不能丢；B 拿锁后接管并正常回复；events 里有 A 的 turn_failed(timeout)。"""
    _cloud(AGENT_TURN_TIMEOUT_SECONDS=2.0)
    gate = Gate()  # 永远不放行：A 一定超时
    model = await _install([gate, "B的回复"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    ra, rb = await _wait(asyncio.gather(ta, tb))

    assert ra is not None and "我先停下了" in ra.text, ra
    assert rb is not None and rb.text == "B的回复", rb
    assert [e.payload["reason"] for e in _events(sid, "turn_failed")] == ["timeout"], _events(sid, "turn_failed")
    assert not _events(sid, "turn_abandoned"), _events(sid, "turn_abandoned")
    assert model.idx == 2
    ums = _user_events(sid)
    assert _info(sid).processed_seq == ums[-1].seq
    _assert_clean(sid)


# ══════════════════════════════════════════════════════════════════════════════
# T5 /stop 竞态回归
# ══════════════════════════════════════════════════════════════════════════════


def _abandoned(sid) -> list:
    return [(e.payload.get("reason"), e.payload.get("event_seq")) for e in _events(sid, "turn_abandoned")]


async def test_t5a_stop_race():
    """T5a A 慢跑、B 入队，发 /stop：A、B 都返回 None，没有新一轮，日志里有 B 的 turn_abandoned{user_stop}。
    不靠 sleep 让 /stop 先收尾：被取消的那一轮释放锁时，B 会比 /stop 之后的代码先醒，标记必须已经在了。"""
    _cloud()
    gate = Gate()
    model = await _install([gate, "不应出现的第二轮"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    b_seq = _user_events(sid)[1].seq
    stop = await _wait(cs.process_message("/stop", identity=ID), 30)
    ra = await _wait(ta, 15)
    rb = await _wait(tb, 15)

    assert "已中止" in stop.text, stop.text
    assert ra is None and rb is None, (ra, rb)
    assert model.idx == 1, f"/stop 之后不应再有新一轮: {model.idx}"
    assert _starts == ["问题A", "/stop"], f"B 拿到锁时必须已经看到丢弃标记并静默退出，而不是接管: {_starts}"
    assert _abandoned(sid) == [("user_stop", b_seq)], _abandoned(sid)
    assert [e.payload["reason"] for e in _events(sid, "turn_failed")] == ["user_stop"]
    assert not _events(sid, "assistant_message")
    _assert_clean(sid)


async def test_t5b_reset_while_busy():
    """T5b 忙时 /reset：上下文清空且没有新一轮；B 静默退出；之后是全新对话。"""
    _cloud()
    gate = Gate()
    model = await _install([gate, "全新对话的回复"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    b_seq = _user_events(sid)[1].seq
    reset = await _wait(cs.process_message("/reset", identity=ID), 30)
    ra = await _wait(ta, 15)
    rb = await _wait(tb, 15)

    assert "已先中止" in reset.text and "已清空" in reset.text, reset.text
    assert ra is None and rb is None, (ra, rb)
    assert model.idx == 1, model.idx
    assert _starts == ["问题A", "/reset"], f"B 必须静默退出而不是接管: {_starts}"
    assert ("user_stop", b_seq) in _abandoned(sid), _abandoned(sid)
    st = await cs.chat_state._agents["owner"].aget_state({"configurable": {"thread_id": sid}})
    assert not st.values.get("messages"), st.values
    _assert_clean(sid)
    r = await _wait(cs.process_message("你好", identity=ID), 30)
    assert r is not None and r.text == "全新对话的回复", r
    assert not any("问题A" in t for t in _texts(model.calls[1])), "/reset 之后应是全新对话"


async def test_t5c_block_while_busy():
    """T5c /block：被封用户排队的补充不执行；它之后的消息得到封禁固定回复。"""
    _cloud()
    gate = Gate()
    model = await _install([gate, "不应出现"])
    sid = _sid(U1.user_id)
    ta = _start("问题A", U1)
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B", U1)
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    b_seq = _user_events(sid)[1].seq
    blocked = await _wait(cs.process_message(f"/block {U1.user_id}", identity=ID), 30)
    ra = await _wait(ta, 15)
    rb = await _wait(tb, 15)

    assert "已封禁" in blocked.text and "中止" in blocked.text, blocked.text
    assert ra is None and rb is None, (ra, rb)
    assert model.idx == 1, model.idx
    assert _starts == ["问题A", f"/block {U1.user_id}"], f"B 必须静默退出，而不是走到封禁回复: {_starts}"
    assert ("user_stop", b_seq) in _abandoned(sid), _abandoned(sid)
    _assert_clean(sid, U1.user_id)
    r = await _wait(cs.process_message("我还能说话吗", identity=U1), 15)
    assert r is not None and r.text == cs._BLOCKED_TEXT, r


async def test_t5d_stop_before_wake():
    """T5d A 是图片消息，还在准备图片（下载 / 缩放，wake 还没开始、句柄上还没有 steer）时 B 入队：这时的 /stop 也要丢掉 B。"""
    _cloud()
    intake_gate = Gate(["data:image/jpeg;base64,AAAA"])

    async def gated_load(sources):
        return await intake_gate(sources)

    _patch(image_intake, "load_images", gated_load)
    model = await _install(["不应出现"])
    sid = _sid()
    ta = _start("看这个", ID, image_url="data:image/png;base64,AAAA")
    await _wait(intake_gate.started.wait(), 10)
    handle = cs._current_turns.get(OWNER)
    assert handle is not None and handle.steer is None, "此刻 wake 还没开始"
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 1, what="B 入队")
    b_seq = _user_events(sid)[0].seq
    stop = await _wait(cs.process_message("/stop", identity=ID), 30)
    ra = await _wait(ta, 15)
    rb = await _wait(tb, 15)

    assert "已中止" in stop.text and ra is None and rb is None, (stop.text, ra, rb)
    assert model.idx == 0, f"主模型一次都不应被调用: {model.idx}"
    assert _starts == ["看这个", "/stop"], f"B 必须静默退出而不是接管: {_starts}"
    assert ("user_stop", b_seq) in _abandoned(sid), _abandoned(sid)
    _assert_clean(sid)


# ══════════════════════════════════════════════════════════════════════════════
# T6 回归：这些情形下仍是原来的忙提示
# ══════════════════════════════════════════════════════════════════════════════


async def _busy_case(*, followup_text: str = "插队"):
    """A 慢跑，期间发一条消息，返回 (B 的回复, A 的回复)；放行后 A 正常结束。"""
    gate = Gate()
    model = await _install([gate, "不应出现"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    rb = await _wait(cs.process_message(followup_text, identity=ID), 15)
    assert len(_user_events(sid)) == 1, "忙提示不应写入事件日志"
    assert cs._waiting_followups == {}
    gate.release.set()
    ra = await _wait(ta, 30)
    return rb, ra, model, sid


async def test_t6a_desktop_busy():
    """T6a desktop（即使 STEERING_ENABLED=True）：忙提示逐字不变。"""
    _cfg(DEPLOY_MODE="desktop", STEERING_ENABLED=True)
    rb, ra, model, sid = await _busy_case()
    assert BUSY_RE.match(rb.text), rb.text
    assert ra is not None and ra.text == "ok" and model.idx == 1, (ra, model.idx)
    _assert_clean(sid)


async def test_t6b_switch_off_busy():
    """T6b cloud 下 STEERING_ENABLED=False：忙提示逐字不变。"""
    _cfg(DEPLOY_MODE="cloud", STEERING_ENABLED=False)
    rb, ra, model, sid = await _busy_case()
    assert BUSY_RE.match(rb.text), rb.text
    assert ra is not None and ra.text == "ok" and model.idx == 1, (ra, model.idx)
    _assert_clean(sid)


async def test_t6c_scheduled_holds_lock():
    """T6c 定时任务占锁：仍回定时任务的忙提示，不排队。"""
    _cloud()
    await _install(["不应出现"])
    sid = _sid()
    lock = cs._user_lock(OWNER)
    dummy = asyncio.create_task(asyncio.sleep(30))
    await lock.acquire()
    cs._current_turns[OWNER] = cs._TurnHandle(
        task=dummy, session_id=sid, user_id=OWNER, started_at=time.monotonic(), source="scheduled"
    )
    try:
        r = await _wait(cs.process_message("你好", identity=ID), 10)
        assert r.text == SCHEDULED_BUSY, r.text
        assert _user_events(sid) == [] and cs._waiting_followups == {}
    finally:
        cs._current_turns.pop(OWNER, None)
        dummy.cancel()
        lock.release()


async def test_t6d_slash_commands_busy():
    """T6d 忙时除 /stop 之外的斜杠命令仍回忙提示，不入队。"""
    _cloud()
    for cmd in ("/sessions", "/new 标题", "/whoami", "/switch 1"):
        rb, ra, model, sid = await _busy_case(followup_text=cmd)
        assert BUSY_RE.match(rb.text), (cmd, rb.text)
        assert ra is not None and ra.text == "ok" and model.idx == 1, (cmd, ra, model.idx)
        _assert_clean(sid)
        await _teardown()
        _cloud()


async def test_t6e_lock_without_turn():
    """T6e 锁被斜杠命令或别处占着（没有在跑的轮可并入）：仍回忙提示（不带“已运行 n 秒”）。"""
    _cloud()
    await _install(["不应出现"])
    sid = _sid()
    lock = cs._user_lock(OWNER)
    await lock.acquire()
    try:
        r = await _wait(cs.process_message("你好", identity=ID), 10)
        assert r.text == BUSY_NO_TURN, r.text
        assert _user_events(sid) == [] and cs._waiting_followups == {}
    finally:
        lock.release()


async def test_t6f_max_queued():
    """T6f STEERING_MAX_QUEUED=2：A 在跑，B、C 排队，第 3 条补充 D 回忙提示且不写事件；其余照常并入。"""
    _cloud(STEERING_MAX_QUEUED=2)
    gate = Gate("草稿")
    model = await _install([gate, "最终回复"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    tc = _start("补充C")
    await _until(lambda: len(_user_events(sid)) == 3, what="C 入队")
    assert cs._waiting_followups == {OWNER: 2}, cs._waiting_followups
    rd = await _wait(cs.process_message("补充D", identity=ID), 10)
    assert BUSY_RE.match(rd.text), rd.text
    assert len(_user_events(sid)) == 3 and cs._waiting_followups == {OWNER: 2}
    gate.release.set()
    ra, rb, rc = await _wait(asyncio.gather(ta, tb, tc))
    assert ra is not None and ra.text == "最终回复" and rb is None and rc is None, (ra, rb, rc)
    assert not any("补充D" in t for t in _texts(model.calls[-1]))
    _assert_clean(sid)


# ══════════════════════════════════════════════════════════════════════════════
# T7 文件
# ══════════════════════════════════════════════════════════════════════════════


async def test_t7_uploaded_files():
    """T7 A 在跑，用户先上传文件再发 B：并入的 B 带 <uploaded_files> 块（块在 <user_followup> 之前，A 的输入里没有）。"""
    _cloud(QQ_FILE_ENABLED=True)
    notice = file_staging.FileNotice(
        name="报告.pdf", size=1234, path="/work/uploads/报告.pdf", ts=time.time(), available=True
    )
    target: dict = {}

    async def fake_collect(session_id, user_id, *, upto_seq):
        return [notice] if upto_seq == target.get("seq") else []

    _patch(file_staging, "collect_pending_notices", fake_collect)
    gate = Gate()
    model = await _install([_call("slow_tool"), "最终回复"], tools=[_slow_tool(gate)])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("看看这个文件")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    target["seq"] = _user_events(sid)[1].seq
    gate.release.set()
    ra, rb = await _wait(asyncio.gather(ta, tb))

    assert ra is not None and ra.text == "最终回复" and rb is None, (ra, rb)
    assert not any("<uploaded_files>" in t for t in _texts(model.calls[0])), "A 的输入里不该有清单块"
    merged = [m for m in _humans(model.calls[1]) if "<user_followup>" in _text(m)]
    assert len(merged) == 1, _texts(model.calls[1])
    body = merged[0].content
    assert "<uploaded_files>" in body and "报告.pdf" in body and body.rstrip().endswith("看看这个文件"), body
    assert body.index("<uploaded_files>") < body.index("<user_followup>"), "清单块加在最前面，外壳与原话在后"
    assert merged[0].name == "user"
    _assert_clean(sid)


# ══════════════════════════════════════════════════════════════════════════════
# T8 中间件与 pull_pending 单元行为
# ══════════════════════════════════════════════════════════════════════════════


class _FakeStore:
    def __init__(self, events=()):
        self.events = list(events)
        self.calls = 0

    def get_pending_events(self, session_id):
        self.calls += 1
        return list(self.events)


def _ev(seq, text, *, has_image=False, type_="user_message"):
    payload = {"text": text, "has_image": has_image}
    if has_image:
        payload["image_count"] = 1
    return types.SimpleNamespace(seq=seq, type=type_, payload=payload)


async def test_t8_unit():
    """T8 没有 SteerSession 时返回 None 且不碰 store；游标只进不退、同一事件不会被拉两次；enrich 抛异常退回原消息；取消时不吞补充；返回的一定是 HumanMessage。"""
    mw = steering.build_steering_middleware()
    assert isinstance(mw, AgentMiddleware) and isinstance(mw, steering.SteeringMiddleware)
    assert steering.MIN_FOLLOWUP_BUDGET_SECONDS == 10

    # ① 没有 SteerSession：什么都不做（即使有一个 store 摆在旁边）
    spy = _FakeStore([_ev(1, "x")])
    assert steering.current() is None
    assert await mw.abefore_model({"messages": []}, None) is None
    assert await steering.pull_pending() == []
    assert spy.calls == 0

    # ② 游标
    store = _FakeStore([_ev(3, "甲"), _ev(5, "乙", has_image=True), _ev(6, "忽略我", type_="approval")])
    steer, token = steering.begin("sid-12345678", store)
    try:
        assert steering.current() is steer and steer.consumed_seq == 0
        msgs = await steering.pull_pending()
        assert len(msgs) == 2 and all(type(m) is HumanMessage and m.name == "user" for m in msgs), msgs
        assert not any(isinstance(m, SystemMessage) for m in msgs)
        assert all(m.content.startswith("<user_followup>") for m in msgs)
        assert msgs[0].content.endswith("\n甲") and not msgs[0].additional_kwargs, "正文取 payload['text']"
        assert "图片已失效" in msgs[1].content and msgs[1].content.endswith("乙\n" + image_stash.GONE_NOTE), (
            "带图事件在暂存里取不到图时，正文追加“图片已失效”"
        )
        assert not msgs[1].additional_kwargs
        assert steer.consumed_seq == 5 and steer.injected_texts == ["甲"], (
            "带图的不进 injected_texts（记忆提取保持现状）"
        )

        # 带图事件且暂存里有图：占位 + 原话，引用 id 放在 additional_kwargs（引用 id 不在事件 payload 里）
        refs = image_stash.put("owner", "sid-12345678", ["data:image/jpeg;base64,AAAA", "data:image/jpeg;base64,BBBB"])
        image_stash.bind_event("sid-12345678", 7, refs)
        ev7 = _ev(7, "丙图", has_image=True)
        ev7.payload["image_count"] = 2
        store.events.append(ev7)
        store.events.append(_ev(8, "", has_image=True))
        image_stash.bind_event(
            "sid-12345678", 8, image_stash.put("owner", "sid-12345678", ["data:image/jpeg;base64,CCCC"])
        )
        got = await steering.pull_pending()
        assert len(got) == 2 and all(type(m) is HumanMessage and m.name == "user" for m in got)
        assert got[0].content == steering._wrap(image_stash.placeholder_text(2, "丙图")) and got[0].content.endswith(
            "[附 2 张图片]\n丙图"
        )
        assert got[0].additional_kwargs == {"image_refs": list(refs)}
        assert (
            got[1].content == steering._wrap("[用户发送了 1 张图片]")
            and len(got[1].additional_kwargs["image_refs"]) == 1
        )
        assert not any("AAAA" in m.content or "base64" in m.content for m in got), "正文里没有图片字节"
        assert steer.consumed_seq == 8 and steer.injected_texts == ["甲"], "带图的补充仍不进 injected_texts"
        steer.consumed_seq = 5  # 还原：后面的断言沿用原来的游标
        store.events[:] = [e for e in store.events if e.seq not in (7, 8)]
        image_stash.reset_runtime_state()
        assert await steering.pull_pending() == [], "同一事件不会被拉两次"
        assert await mw.abefore_model({}, None) is None
        store.events.append(_ev(4, "迟到的小 seq"))
        assert await steering.pull_pending() == [] and steer.consumed_seq == 5, "游标只进不退"
        store.events.append(_ev(9, "丙"))
        out = await mw.abefore_model({}, None)
        assert out is not None and len(out["messages"]) == 1 and out["messages"][0].content.endswith("\n丙")
        assert steer.consumed_seq == 9 and steer.injected_texts == ["甲", "丙"]

        # ③ enrich 抛异常：退回原消息，补充照样并入
        async def boom(messages, ev):
            raise RuntimeError("boom")

        steer.enrich = boom
        store.events.append(_ev(11, "丁"))
        got = await steering.pull_pending()
        assert len(got) == 1 and got[0].content == steering._wrap("丁") and steer.consumed_seq == 11

        # ④ enrich 期间被取消：补充仍是未消费状态，能被下一次拉到（不会被悄悄吞掉）
        async def cancelled(messages, ev):
            raise asyncio.CancelledError()

        steer.enrich = cancelled
        store.events.append(_ev(12, "戊"))
        try:
            await steering.pull_pending()
            raise AssertionError("CancelledError 不应被吞")
        except asyncio.CancelledError:
            pass
        assert steer.consumed_seq == 11 and steer.injected_texts == ["甲", "丙", "丁"]

        # ⑤ enrich 成功：用补全后的消息
        async def enrich(messages, ev):
            return [
                messages[-1].model_copy(
                    update={"content": "<uploaded_files>F</uploaded_files>\n\n" + messages[-1].content}
                )
            ]

        steer.enrich = enrich
        got = await steering.pull_pending()
        assert len(got) == 1 and type(got[0]) is HumanMessage and got[0].content.startswith("<uploaded_files>")
        assert got[0].content.endswith("\n戊") and steer.consumed_seq == 12

        # ⑥ 显式传入的 steer 优先于 ContextVar
        other = steering.SteerSession(session_id="other", store=_FakeStore([_ev(1, "己")]))
        assert [m.content.endswith("\n己") for m in await steering.pull_pending(other)] == [
            True
        ] and other.consumed_seq == 1
    finally:
        steering.end(token)
    assert steering.current() is None


# ══════════════════════════════════════════════════════════════════════════════
# T10 两个用户
# ══════════════════════════════════════════════════════════════════════════════


async def test_t10_two_users():
    """T10 用户 1 的补充只会被用户 1 自己那一轮并入，用户 2 的轮不受影响；两个用户的锁与计数互不相干。"""
    _cloud()
    gates = {"U1": Gate(), "U2": Gate()}
    seen = {"U1": 0, "U2": 0}

    async def handler(n, messages):
        joined = "\n".join(_texts(messages))
        who = "U1" if "问题U1" in joined else "U2"
        seen[who] += 1
        if seen[who] == 1:
            gates[who].started.set()
            await gates[who].release.wait()
        return AIMessage(content=f"回复{who}")

    model = await _install(handler=handler)
    s1, s2 = _sid(U1.user_id), _sid(U2.user_id)
    assert s1 != s2
    t1, t2 = _start("问题U1", U1), _start("问题U2", U2)
    await _wait(gates["U1"].started.wait(), 10)
    await _wait(gates["U2"].started.wait(), 10)
    tb = _start("补充U1", U1)
    await _until(lambda: len(_user_events(s1)) == 2, what="U1 的补充入队")
    assert cs._waiting_followups == {U1.user_id: 1}, cs._waiting_followups
    assert len(_user_events(s2)) == 1 and cs._user_lock(U2.user_id).locked()
    for g in gates.values():
        g.release.set()
    r1, r2, rb = await _wait(asyncio.gather(t1, t2, tb))

    # 新 member 的第一条回复前会附带欢迎语，所以只比结尾
    assert (
        r1 is not None and r1.text.endswith("回复U1") and r2 is not None and r2.text.endswith("回复U2") and rb is None
    ), (r1, r2, rb)
    u1_calls = [c for c in model.calls if any("问题U1" in t for t in _texts(c))]
    u2_calls = [c for c in model.calls if any("问题U2" in t for t in _texts(c))]
    assert len(u1_calls) == 2 and len(u2_calls) == 1, (len(u1_calls), len(u2_calls))
    assert not any("补充U1" in t for c in u2_calls for t in _texts(c)), "用户 1 的补充不得出现在用户 2 的输入里"
    assert not any("<user_followup>" in t for c in u2_calls for t in _texts(c))
    assert any("<user_followup>" in t and "补充U1" in t for t in _texts(u1_calls[1]))
    _assert_clean(s1, U1.user_id)
    _assert_clean(s2, U2.user_id)


# ══════════════════════════════════════════════════════════════════════════════
# T11 时间不够不补跑
# ══════════════════════════════════════════════════════════════════════════════


async def test_t11_no_budget_no_rerun():
    """T11 整轮剩余时间不足 MIN_FOLLOWUP_BUDGET_SECONDS：不补跑，直接发已有的回复；没吃到的补充自己接管（不放大总超时）。"""
    _cloud(AGENT_TURN_TIMEOUT_SECONDS=5.0)
    gate = Gate("回复A")
    model = await _install([gate, "回复B"])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    gate.release.set()
    ra, rb = await _wait(asyncio.gather(ta, tb))

    assert ra is not None and ra.text == "回复A", ra
    assert rb is not None and rb.text == "回复B", rb
    assert model.idx == 2
    assert isinstance(model.calls[1][-1], HumanMessage) and model.calls[1][-1].content == "补充B", (
        "B 是自己接管的一轮，不带外壳"
    )
    _assert_clean(sid)


async def test_t12_subagent_boundary():
    """T12 补充在子专家（task）执行期间到达：子专家自己的模型看不到它（中间件只挂在主管上），主管在 task 返回后的下一次调模型前并入。"""
    _cloud()
    gate = Gate()
    sub = SteerModel(steps=[_call("slow_tool"), "子专家完成"])
    spec = {
        "name": "Helper",
        "description": "帮手",
        "system_prompt": "你是 Helper",
        "model": sub,
        "tools": [_slow_tool(gate)],
    }
    task_call = AIMessage(
        content="",
        tool_calls=[{"name": "task", "args": {"subagent_type": "Helper", "description": "去办事"}, "id": "t1"}],
    )
    model = await _install([task_call, "最终回复"], subagents=[spec])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("补充B")
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    gate.release.set()
    ra, rb = await _wait(asyncio.gather(ta, tb))

    assert ra is not None and ra.text == "最终回复" and rb is None, (ra, rb)
    assert sub.idx == 2, sub.idx
    assert not any("<user_followup>" in t or "补充B" in t for c in sub.calls for t in _texts(c)), (
        "子专家的输入里不得出现补充"
    )
    assert model.idx == 2, model.idx
    second = model.calls[1]
    last_tool = max(i for i, m in enumerate(second) if isinstance(m, ToolMessage))
    after = second[last_tool + 1 :]
    assert len(after) == 1 and isinstance(after[0], HumanMessage) and "<user_followup>" in after[0].content, _texts(
        after
    )
    assert after[0].content.rstrip().endswith("补充B")
    _assert_clean(sid)


def _png_data_uri(w=24, h=16, color=(30, 160, 60)) -> str:
    """真实的微型 PNG：图片入站管线会解码并缩放重编码。"""
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _checkpoint_bytes() -> bytes:
    """checkpoints.db 里所有表的所有列拼起来：用来证明图片字节没落进 checkpoint。"""
    out = b""
    con = sqlite3.connect(_env.cp_path)
    try:
        for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for row in con.execute(f'SELECT * FROM "{table}"').fetchall():
                for v in row:
                    out += v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8", "replace")
    finally:
        con.close()
    return out


async def test_t13_image_followup():
    """T13 A 在跑慢工具时 B 带图到达：并入后下一次模型调用里 B 是“占位 + 真图片”，只回 1 条；事件与 checkpoint 里都没有图片字节。"""
    _cloud()
    gate = Gate()
    model = await _install([_call("slow_tool"), "最终回复"], tools=[_slow_tool(gate)])
    sid = _sid()
    ta = _start("问题A")
    await _wait(gate.started.wait(), 10)
    tb = _start("看这张图", ID, image_url=_png_data_uri())
    await _until(lambda: len(_user_events(sid)) == 2, what="B 入队")
    ev_b = _user_events(sid)[1]
    assert ev_b.payload == {"text": "看这张图", "has_image": True, "image_count": 1}, ev_b.payload
    assert len(image_stash.refs_for_event(sid, ev_b.seq)) == 1, "事件写入后立即同步绑定了图片引用"
    gate.release.set()
    ra, rb = await _wait(asyncio.gather(ta, tb))

    assert ra is not None and ra.text == "最终回复" and rb is None, (ra, rb)
    assert model.idx == 2, model.idx
    assert not any(isinstance(m.content, list) for m in _humans(model.calls[0])), "A 的第一次调用里没有图片"
    merged = [m for m in _humans(model.calls[1]) if "<user_followup>" in _text(m)]
    assert len(merged) == 1, _texts(model.calls[1])
    blocks = merged[0].content
    assert isinstance(blocks, list) and blocks[0]["type"] == "image_url", blocks
    assert blocks[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"), "并入的补充带的是缩放重编码后的真图片"
    assert blocks[-1]["type"] == "text" and blocks[-1]["text"].startswith("<user_followup>"), blocks[-1]
    assert blocks[-1]["text"].endswith("[附 1 张图片]\n看这张图"), blocks[-1]["text"]
    n_system = lambda call: sum(isinstance(m, SystemMessage) for m in call)
    assert merged[0].name == "user" and n_system(model.calls[1]) == n_system(model.calls[0]), (
        "并入补充不得带来额外的 SystemMessage"
    )
    b64 = blocks[0]["image_url"]["url"].split(",", 1)[1]
    blob = _checkpoint_bytes()
    for needle in (b"data:image", b"base64", b"image_url", b64[:48].encode(), b64[-48:].encode()):
        assert needle not in blob, f"checkpoint 里出现了 {needle[:20]!r}"
    assert "[附 1 张图片]".encode() in blob, "checkpoint 里只有文字占位"
    _assert_clean(sid)


SCENARIOS = [
    ("T0 配置项", test_t0_config),
    ("T1 步骤边界并入", test_t1_step_boundary),
    ("T2 发前复查", test_t2_pre_send_recheck),
    ("T3 补跑上限", test_t3_followup_cap),
    ("T4 前一轮失败不吞补充", test_t4_failure_does_not_swallow),
    ("T5a /stop 竞态", test_t5a_stop_race),
    ("T5b 忙时 /reset", test_t5b_reset_while_busy),
    ("T5c 忙时 /block", test_t5c_block_while_busy),
    ("T5d wake 之前的 /stop", test_t5d_stop_before_wake),
    ("T6a desktop 忙提示", test_t6a_desktop_busy),
    ("T6b 开关关闭忙提示", test_t6b_switch_off_busy),
    ("T6c 定时任务占锁", test_t6c_scheduled_holds_lock),
    ("T6d 忙时斜杠命令", test_t6d_slash_commands_busy),
    ("T6e 没有句柄的锁", test_t6e_lock_without_turn),
    ("T6f STEERING_MAX_QUEUED", test_t6f_max_queued),
    ("T7 文件清单并入", test_t7_uploaded_files),
    ("T8 中间件与 pull_pending", test_t8_unit),
    ("T10 两个用户互不串", test_t10_two_users),
    ("T11 时间不够不补跑", test_t11_no_budget_no_rerun),
    ("T12 子专家执行期间到达的补充", test_t12_subagent_boundary),
    ("T13 带图的补充（占位 + 真图片，checkpoint 无图片字节）", test_t13_image_followup),
]


async def _run(fn):
    try:
        await asyncio.wait_for(fn(), timeout=90)
    finally:
        await _teardown()


def main():
    print("=" * 70)
    print("开始运行运行中插话（steering）离线冒烟测试...")
    print("=" * 70)
    passed = failed = 0
    for name, fn in SCENARIOS:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                if inspect.iscoroutinefunction(fn):
                    asyncio.run(_run(fn))
                else:
                    fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e!r}")
            traceback.print_exc()
            print("--- 该场景的输出（末尾 3000 字）---")
            print(buf.getvalue()[-3000:])
            failed += 1
            _restore()
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
