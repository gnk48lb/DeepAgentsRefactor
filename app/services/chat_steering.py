"""运行中插话（steering）排队 (所在层: L5)"""

import asyncio
import logging
import time
from collections.abc import Sequence

from langgraph.errors import GraphRecursionError

from app import config
from app.infra import session_store
from app.runtime import cli_logger, hitl
from app.services import chat_state
from app.services.chat_round import _emit_user_message, _prepare_images, wake
from app.services.chat_state import _agent_for, _current_turns, _run_cancellable, _state_config, _waiting_followups
from app.services.chat_types import _BLOCKED_TEXT, ChatReply, _TurnHandle
from app.utils.identity import (
    Identity,
)
from app.utils.logctx import log_scope

logger = logging.getLogger(__name__)


def _busy_reply(turn: _TurnHandle | None) -> ChatReply:
    """用户锁被占用时的忙提示（文案逐字不变）。turn 是正在跑的那一轮的句柄，没有就不带“已运行 n 秒”。"""
    busy = "上一条消息还在处理中，请稍候再发。"
    if turn is not None:
        busy += f"（已运行 {int(time.monotonic() - turn.started_at)} 秒）"
    return ChatReply(busy + "如需中止请发送 /stop", [])


def _failure_reply(exc: BaseException, turn_start: float) -> ChatReply:
    """一轮对话失败时给用户的友好文案（记日志 + log_turn_end + 构造 ChatReply）。在 except 块里调用；日志里的栈取自传入的 exc。

    vision_rejected 标记由 VisionHydrationMiddleware 在拒图的源头打上（模型对带图请求返回 400 / 413 / 422，那张图已被踢出暂存）：
    给用户一句明确的话，而不是笼统的“处理时出了点问题”。"""
    if getattr(exc, "vision_rejected", False):
        logger.warning(f"⚠️ [vision] 模型拒收图片，本轮结束: {type(exc).__name__}", exc_info=exc)
        msg = "当前模型无法处理这张图片，请换一张图片或用文字描述后再试。"
        cli_logger.log_turn_end(msg, 0, False, time.perf_counter() - turn_start, outcome="error")
        return ChatReply(msg, [])
    if isinstance(exc, GraphRecursionError):
        logger.warning(f"[WARN] 任务步骤超限 (GraphRecursionError): {exc}")
        msg = "这个任务步骤太多，我先停下了，可以拆成几步再试。"
        cli_logger.log_turn_end(msg, 0, False, time.perf_counter() - turn_start, outcome="recursion_limit")
        return ChatReply(
            text=msg,
            images=[],
            awaiting_approval=False,
        )
    if isinstance(exc, asyncio.TimeoutError):
        timeout_minutes = max(1, config.AGENT_TURN_TIMEOUT_SECONDS // 60)
        logger.warning(f"[WARN] 任务运行超时 (超过 {config.AGENT_TURN_TIMEOUT_SECONDS} 秒)")
        msg = f"这次处理超过 {timeout_minutes} 分钟还没完成，我先停下了，可以换个说法或拆成几步再试。"
        cli_logger.log_turn_end(msg, 0, False, time.perf_counter() - turn_start, outcome="timeout")
        return ChatReply(
            text=msg,
            images=[],
            awaiting_approval=False,
        )
    logger.error(f"❌ [回合失败] 本轮处理出错: {type(exc).__name__}", exc_info=exc)
    cli_logger.log_turn_end("处理时出了点问题，请稍后再试", 0, False, time.perf_counter() - turn_start, outcome="error")
    return ChatReply("处理时出了点问题，请稍后再试", [])


async def _queue_followup(
    text: str, image_url: str | Sequence[str] | None, identity: Identity, lock: asyncio.Lock
) -> ChatReply | None:
    """运行中插话（仅 cloud 且 STEERING_ENABLED）：该用户的锁被一轮普通对话占着时，补充不回忙提示，而是把消息写进事件日志后站在锁外等。

    有三种结局，全程不用 QQ 主动推送，回复一律走本条消息自己的被动 matcher：
    - 在途那一轮把它并入了（步骤边界的中间件，或发前复查）：拿到锁时 processed_seq >= 自己的 seq，返回 None（plugins/chat.py 对 None 直接 return）；
    - 被 /stop、/reset、/block 丢弃（_abandon_queued_followups 已标记）：同样返回 None；
    - 在途那一轮没吃到它（补跑上限、前一轮失败、到得太晚）：自己接管，开新一轮并回复。
    """
    uid = identity.user_id
    if _waiting_followups.get(uid, 0) >= config.STEERING_MAX_QUEUED:
        return _busy_reply(_current_turns.get(uid))

    _waiting_followups[uid] = _waiting_followups.get(uid, 0) + 1
    counted = True

    def _uncount() -> None:
        """恰好 -1 一次：拿到锁时或任何提前退出时；归零删键。"""
        nonlocal counted
        if not counted:
            return
        counted = False
        left = _waiting_followups.get(uid, 0) - 1
        if left > 0:
            _waiting_followups[uid] = left
        else:
            _waiting_followups.pop(uid, None)

    try:
        t0 = time.perf_counter()
        store = session_store.get_store()
        sid = store.get_active_session_id(user_id=uid)
        # 日志上下文：补充接管那一轮的 _failure_reply 也要在这个 sid 下运行
        with log_scope(session_id=sid):
            data_uris, early = await _prepare_images(text, image_url, t0)  # 锁外下载 / 缩放图片
            if early is not None or data_uris is None:
                return early
            my_seq = _emit_user_message(store, uid, sid, text, data_uris)
            if my_seq is None:  # 没有 event_key，正常不会发生
                return None
            logger.info(f"💬 [steering] 补充已入队：用户 {uid[:8]}，会话 {sid[:8]}，seq {my_seq}")
            async with lock:  # 站在锁外等，handler 保持存活
                _uncount()
                info = store.get_session(sid, user_id=uid)
                if info is None or info.processed_seq >= my_seq:
                    logger.info(f"💬 [steering] 补充 seq {my_seq} 已被前一轮并入或丢弃，静默退出")
                    return None
                user = store.get_user(uid)
                if user is not None and user.blocked and not identity.is_owner:
                    return ChatReply(_BLOCKED_TEXT, [])
                # 前一轮没吃到我（撞补跑上限 / 前一轮失败 / 到得太晚）：自己接管
                logger.info(f"💬 [steering] 补充 seq {my_seq} 没有被前一轮并入，接管并开新一轮")
                turn_start = time.perf_counter()
                channel = "web" if chat_state._turn_source.get() == "web" else "chat"
                cli_logger.log_turn_start(text, image_url, channel=channel)
                try:
                    return await _run_cancellable(
                        _run_taken_over(uid, sid, my_seq, turn_start, identity.raw_id), uid, sid, turn_start
                    )
                except Exception as e:  # CancelledError 是 BaseException，不吞：调用方自己被取消照常传播
                    return _failure_reply(e, turn_start)
    finally:
        _uncount()


async def _run_taken_over(uid: str, sid: str, my_seq: int, turn_start: float, raw_id: str) -> ChatReply | None:
    """补充自己接管一轮：它的事件已经在 _queue_followup 里写好，跳过了 _run_turn，所以这里补上 _run_turn 的 HITL 防御。
    cloud 图里没有 HITL 工具，正常走不到，仅防御。"""
    store = session_store.get_store()
    state = await _agent_for(uid).aget_state(_state_config(sid))
    if hitl.has_pending_interrupts(state):
        store.mark_processed(sid, up_to_seq=my_seq)
        store.emit_event(sid, "turn_abandoned", {"reason": "approval_pending", "event_seq": my_seq})
        cli_logger.log_hitl_status("REMIND", "")
        warn = hitl.format_hitl_warning(state)
        msg = f"⚠️ 当前正在等待授权确认，请回复 Y 允许或 N 拒绝。\n\n{warn}"
        cli_logger.log_turn_end(msg, 0, True, time.perf_counter() - turn_start)
        return ChatReply(msg, [], awaiting_approval=True)
    return await wake(sid, turn_start=turn_start, raw_id=raw_id)
