"""chat_service 的进程内状态 (所在层: L5)"""

import asyncio
import contextvars
import logging
import time
from typing import Any

from app import config
from app.infra import session_store
from app.runtime import cli_logger, hitl, image_stash, trace_recorder
from app.services import (
    file_staging,
    session_log,
)
from app.services.chat_types import ChatReply, _TurnHandle
from app.utils.identity import (
    OWNER_USER_ID,
)

logger = logging.getLogger(__name__)

# ── 全局状态：两张编译好的主图 + 每用户一把锁；会话状态全部在 SessionStore / checkpoint 里 ──
_initialized: bool = False


# {"owner": 7 个专家的图, "member": 只有 Knowledge / Media / Map 的图}
_agents: dict = {}


# init_service 里保存的 AsyncSqliteSaver：/reset 删线程、每轮结束清理嵌套 checkpoint 时用
_checkpointer = None


# 同一用户同一时刻只处理一条消息（防止连发消息并发踩同一会话 / HITL 中断状态）；不同用户互不影响
_user_locks: dict[str, asyncio.Lock] = {}


# member 全局并发上限（owner 不占用）；惰性创建，容量取 config.MAX_CONCURRENT_MEMBER_TURNS
_member_sem: asyncio.Semaphore | None = None


# member 图是否编译进了云端 CodeAgent（init_service 之后以真正编译出来的结果为准）：用于启动提示、/whoami 与文件接收的门控，
# 不用来门控任何生命周期钩子；cloud 下 owner 与 member 是同一张图，它同时代表 owner 的可用性
_member_code_enabled: bool = False


_background_tasks: set[asyncio.Task] = set()


# 每个用户当前正在运行的一轮（仅普通消息 / Y-N 审批；斜杠命令在锁内同步执行，不可被 /stop 取消）
_current_turns: dict[str, _TurnHandle] = {}


# 每个用户当前站在锁外等着的补充条数（运行中插话，见 _queue_followup）；超过 config.STEERING_MAX_QUEUED 回忙提示
_waiting_followups: dict[str, int] = {}

# 回合来源上下文（默认 "chat"，网页端在调用 process_message 前绑定为 "web"，不改 process_message 签名）
_turn_source: contextvars.ContextVar[str] = contextvars.ContextVar("chat_turn_source", default="chat")

# 网页助手产物持久化钩子（默认 None；仅网页回合绑定，避免影响 QQ/定时回合或改 process_message 签名）
_artifact_sink: contextvars.ContextVar[Any] = contextvars.ContextVar("chat_artifact_sink", default=None)


def _role_of(user_id: str) -> str:
    return "owner" if user_id == OWNER_USER_ID else "member"


def _steering_active() -> bool:
    """运行中插话是否生效：只在 cloud 形态且开关打开时。两个条件每次调用都现读，不缓存。"""
    return bool(config.STEERING_ENABLED and config.is_cloud_mode())


def _agent_for(user_id: str):
    """该用户对应的主图。缺图就抛 RuntimeError：绝不回落到 owner 图。"""
    agent = _agents.get(_role_of(user_id))
    if agent is None:
        raise RuntimeError("Agent 尚未初始化")
    return agent


def _user_lock(user_id: str) -> asyncio.Lock:
    lock = _user_locks.get(user_id)
    if lock is None:
        lock = _user_locks[user_id] = asyncio.Lock()
    return lock


def _member_semaphore() -> asyncio.Semaphore:
    global _member_sem
    if _member_sem is None:
        _member_sem = asyncio.Semaphore(config.MAX_CONCURRENT_MEMBER_TURNS)
    return _member_sem


def _reset_runtime_state() -> None:
    """清掉进程内的并发状态（锁 / 信号量 / 正在跑的轮的句柄）。shutdown 与测试共用：
    asyncio 的锁和信号量一旦在某个事件循环里发生过等待，就绑定了那个循环，不能跨 asyncio.run 复用。"""
    global _member_sem, _member_code_enabled
    _user_locks.clear()
    _current_turns.clear()
    _waiting_followups.clear()
    _member_sem = None
    _member_code_enabled = False
    file_staging.reset_runtime_state()
    image_stash.reset_runtime_state()


def get_active_session_id(*, user_id: str) -> str:
    """该用户当前活动会话 id（供斜杠命令与测试使用）。"""
    return session_store.get_store().get_active_session_id(user_id=user_id)


def _state_config(session_id: str) -> dict:
    """只读查询状态用的最小 config。"""
    return {"configurable": {"thread_id": session_id}}


def _run_config(session_id: str, user_id: str) -> dict:
    return {
        "recursion_limit": config.AGENT_RECURSION_LIMIT,
        # configurable.user_id：会话回溯工具靠它限定只读自己的会话
        "configurable": {"thread_id": session_id, "user_id": user_id},
        # metadata.user_id：cli_logger 靠它记录每次 LLM 调用属于谁。configurable 里的自定义键不会自动进回调 metadata
        # （实测：当前 langchain-core 只带 model / checkpoint_ns；thread_id 是 LangGraph 自己加的），必须显式写；
        # metadata 会被子图 / 子专家的调用继承
        "metadata": {"user_id": user_id},
        "callbacks": [cli_logger.CLIDebugCallbackHandler(), trace_recorder.TraceCallbackHandler()],
    }


async def _has_pending_approval(session_id: str, user_id: str) -> bool:
    """该会话的 checkpoint 里是否有未处理的 interrupt（按会话所属用户的角色选图）。"""
    agent = _agents.get(_role_of(user_id))
    if agent is None:
        return False
    state = await agent.aget_state(_state_config(session_id))
    return hitl.has_pending_interrupts(state)


def is_initialized() -> bool:
    return _initialized


async def _run_cancellable(
    coro, user_id: str, session_id: str, turn_start: float, source: str | None = None
) -> ChatReply | None:
    """把一轮对话放进独立 task 并登记该用户的句柄，使 /stop 能在用户锁之外取消它。

    被 /stop 取消的那一轮返回 None（plugins/chat.py 对 None 直接 return，不会多发一条回复）。
    禁止用 asyncio.current_task().cancel() 实现 /stop：当前 task 是 NoneBot handler / CLI 主 task，会误杀调用方。
    """
    effective_source = source if source is not None else _turn_source.get()
    task = asyncio.create_task(coro, name="chat-turn")
    handle = _TurnHandle(
        task=task, session_id=session_id, user_id=user_id, started_at=time.monotonic(), source=effective_source
    )
    _current_turns[user_id] = handle  # 与 create_task 之间不能有 await
    try:
        return await task
    except asyncio.CancelledError:
        me = asyncio.current_task()
        if handle.stop_requested and me is not None and me.cancelling() == 0:
            # 是内层 task 被 /stop 取消，而不是调用方自己被取消
            cli_logger.log_turn_end("（已被用户中止）", 0, False, time.perf_counter() - turn_start, outcome="user_stop")
            return None
        raise
    finally:
        if _current_turns.get(user_id) is handle:
            del _current_turns[user_id]


def _abandon_queued_followups(handle: _TurnHandle) -> None:
    """/stop、忙时 /reset、/block、关服都会走到这里：把这一轮还没并入的补充丢掉（写 turn_abandoned 并推进游标），
    站在锁外等的补充拿到锁后看到 processed_seq >= 自己的 seq，就会静默退出，不会在中止之后又开一轮。同步函数，中间不得有 await。

    consumed_seq 之内的事件（本轮自己和已并入的）不算被放弃，它们由 wake 的失败分支记 turn_failed。
    handle.steer 还是 None 有两种情况：desktop / 没开 steering 的轮（什么都不做）；或者 steering 生效但 wake 还没开始
    （正在下载 / 缩放图片等）。后一种里此刻 pending 的事件都是排队的补充（本轮自己的事件还没写），同样要丢掉。
    """
    steer = handle.steer
    if steer is None and not (handle.source in ("chat", "web") and _steering_active()):
        return
    floor = steer.consumed_seq if steer is not None else 0
    try:
        store = session_store.get_store()
        queued = [ev for ev in store.get_pending_events(handle.session_id) if ev.seq > floor]
        if not queued:
            return
        for ev in queued:
            store.emit_event(handle.session_id, "turn_abandoned", {"reason": "user_stop", "event_seq": ev.seq})
        store.mark_processed(handle.session_id)
    except Exception as e:  # 写库失败不能挡住后面的 cancel：/stop 必须照常中止这一轮
        logger.warning(f"⚠️ [/stop] 丢弃排队补充失败 (非致命): {type(e).__name__}")


async def recover_orphans() -> int:
    """启动恢复：处理崩溃前遗留的未处理入站事件（所有用户的会话），返回被标记放弃的事件数。

    先把已落盘 checkpoint 里的消息镜像进日志（按会话所属用户的角色选图），再对每条待处理事件追加 turn_abandoned 并推进游标。
    不自动重跑：回复通道已断，重放还可能让已批准的宿主机命令至少再执行一次。
    挂起中的授权不受影响：它的状态在 checkpoint 和 turn_state 里，用户回复 Y/N 照常恢复。
    """
    store = session_store.get_store()
    abandoned = 0
    for sid in await asyncio.to_thread(store.sessions_with_pending):
        info = store.get_session(sid)
        agent = _agents.get(_role_of(info.user_id)) if info is not None else None
        if agent is not None:
            try:
                state = await agent.aget_state(_state_config(sid))
                await asyncio.to_thread(session_log.mirror_messages, store, sid, state.values.get("messages", []))
            except Exception as e:
                logger.warning(f"⚠️ [启动恢复] 会话 {sid[:8]} 镜像失败 (非致命): {e}", exc_info=True)
        for ev in store.get_pending_events(sid):
            store.emit_event(sid, "turn_abandoned", {"reason": "process_restart", "event_seq": ev.seq})
            abandoned += 1
        store.mark_processed(sid)
    if abandoned:
        logger.warning(f"⚠️ [chat_service] 启动恢复：{abandoned} 条上次崩溃时未处理的消息已标记放弃（不自动重跑）。")
    return abandoned
