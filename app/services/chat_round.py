"""wake 与一轮对话的执行 (所在层: L5)"""

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from app import config
from app.infra import checkpointer, modal_sandbox, session_store
from app.memory import extractor, injector
from app.runtime import cli_logger, hitl, image_stash, outbox, progress, steering
from app.services import (
    chat_state,
    file_staging,
    image_intake,
    session_log,
)
from app.services.chat_scheduled import _attach_scheduled_context
from app.services.chat_state import (
    _agent_for,
    _background_tasks,
    _current_turns,
    _member_semaphore,
    _run_config,
    _state_config,
    _steering_active,
)
from app.services.chat_types import ChatReply, OutgoingFile
from app.utils.context import RequestContext, reset_request_context, set_request_context
from app.utils.identity import (
    OWNER_USER_ID,
    validate_user_id,
)
from app.utils.text import extract_text

logger = logging.getLogger(__name__)


def _image_sources(image_url: str | Sequence[str] | None) -> tuple[str, ...]:
    """process_message 的 image_url 可以是单个字符串（一张图）或字符串序列（多张）：归一成去重保序的元组，空值与空白项丢弃。"""
    if not image_url:
        return ()
    items = [image_url] if isinstance(image_url, str) else list(image_url)
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        source = item.strip()
        if source and source not in seen:
            seen.add(source)
            out.append(source)
    return tuple(out)


async def _prepare_images(
    text: str,
    image_url: str | Sequence[str] | None,
    turn_start: float,
) -> tuple[list[str] | None, ChatReply | None]:
    """新消息前置准备：把用户的图片校验 / 下载 / 缩放重编码成 data URI。返回 (data_uris, 提前结束的回复)。

    - 没有图片：返回 ([], None)；无文字也无图的空消息返回 (None, None)，调用方静默结束；
    - 任何一张失败：整条消息返回固定的中文错误，不写事件、不调模型、不降级（错误文案不含 URL）。"""
    sources = _image_sources(image_url)
    if not sources:
        if not text.strip():
            cli_logger.log_turn_end("（空消息）", 0, False, time.perf_counter() - turn_start)
            return None, None
        return [], None
    try:
        return await image_intake.load_images(sources), None
    except image_intake.ImageIntakeError as e:
        cli_logger.log_turn_end(e.user_message, 0, False, time.perf_counter() - turn_start, outcome="error")
        return None, ChatReply(e.user_message, [])


def _emit_user_message(store: Any, uid: str, sid: str, text: str, data_uris: Sequence[str]) -> int | None:
    """写 user_message 事件；有图时先把图放进暂存，事件写入后立即把引用绑定到 (会话, seq)。返回事件 seq。

    必须是同步函数：put -> emit_event -> bind_event 三步之间不能有 await——在途那一轮的 steering 中间件随时可能来拉这个事件，
    拉到时引用必须已经绑好。事件 payload 里没有图片字节、URL 与引用 id（引用 id 会被拼进 search_text，污染事件检索）。"""
    is_web = chat_state._turn_source.get() == "web"
    if not data_uris:
        payload: dict[str, Any] = {"text": text, "has_image": False}
        if is_web:
            payload["origin"] = "web"
        return store.emit_event(sid, "user_message", payload)
    user_artifacts: list[dict[str, Any]] = []
    if is_web:
        artifact_sink = chat_state._artifact_sink.get()
        if artifact_sink is not None and hasattr(artifact_sink, "save_user_images"):
            try:
                user_artifacts = list(artifact_sink.save_user_images(sid, uid, data_uris))
            except Exception as art_err:
                logger.warning(f"⚠️ [web_artifacts] 持久化网页用户图片失败（非致命）: {type(art_err).__name__}")
                user_artifacts = []
    refs = image_stash.put(uid, sid, data_uris)
    try:
        payload = {"text": text, "has_image": True, "image_count": len(data_uris)}
        if is_web:
            payload["origin"] = "web"
            if user_artifacts:
                payload["artifacts"] = user_artifacts
        seq = store.emit_event(sid, "user_message", payload)
    except BaseException:
        image_stash.evict(refs)
        raise
    if seq is None:  # 没有 event_key，正常不会发生
        image_stash.evict(refs)
    else:
        image_stash.bind_event(sid, seq, refs)
    return seq


async def _run_turn(
    uid: str, sid: str, text: str, image_url: str | Sequence[str] | None, turn_start: float, *, raw_id: str = ""
) -> ChatReply | None:
    """一轮普通对话（HITL 检查 -> Y/N 恢复 / 准备图片 -> 写入入站事件 -> wake）。

    跑在 _run_cancellable 创建的独立 task 里，/stop 只取消这个 task，不会波及调用方。
    """
    store = session_store.get_store()

    # 检查当前会话是否在等授权
    current_state = await _agent_for(uid).aget_state(_state_config(sid))
    if hitl.has_pending_interrupts(current_state):
        user_reply = text.strip().upper()
        if user_reply in ("Y", "N"):
            store.emit_event(sid, "approval", {"answer": user_reply})
            return await wake(sid, turn_start=turn_start, raw_id=raw_id)
        cli_logger.log_hitl_status("REMIND", user_reply)
        warn = hitl.format_hitl_warning(current_state)
        msg = f"⚠️ 当前正在等待授权确认，请回复 Y 允许或 N 拒绝。\n\n{warn}"
        cli_logger.log_turn_end(msg, 0, True, time.perf_counter() - turn_start)
        return ChatReply(msg, [], awaiting_approval=True)

    # 新消息流程：准备图片（可选）-> 写入 user_message 事件并绑定图片引用 -> wake
    data_uris, early_reply = await _prepare_images(text, image_url, turn_start)
    if early_reply is not None or data_uris is None:
        return early_reply
    _emit_user_message(store, uid, sid, text, data_uris)
    return await wake(sid, turn_start=turn_start, raw_id=raw_id)


# ══════════════════════════════════════════════════════════════════════════════
# wake：无载荷唤醒，处理会话里所有未处理的入站事件
# ══════════════════════════════════════════════════════════════════════════════
def _failure_reason(exc: BaseException, user_id: str) -> tuple[str, str]:
    if isinstance(exc, asyncio.CancelledError):
        turn = _current_turns.get(user_id)
        if turn is not None and turn.stop_requested:
            return "user_stop", "用户发送 /stop 中止"
        return "cancelled", "任务被取消"
    if isinstance(exc, GraphRecursionError):
        return "recursion_limit", str(exc)[:200]
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout", f"超过 {config.AGENT_TURN_TIMEOUT_SECONDS} 秒"
    return "error", f"{type(exc).__name__}: {str(exc)[:200]}"


async def wake(session_id: str, *, turn_start: float | None = None, raw_id: str = "") -> ChatReply | None:
    """按需触发（用户消息 / Y-N 审批）：读取该会话 seq > processed_seq 的入站事件，逐条处理。

    不携带载荷；没有待处理事件返回 None（幂等）；返回最后一条事件的 ChatReply。
    会话归属的用户决定三件事：用哪张图（owner / member）、请求上下文里的身份（工具层门控用）、
    member 是否要先过全局并发上限。raw_id 是平台原始 ID（QQ openid，CLI 为 "cli"），原样写进请求上下文：
    定时任务工具据此确定推送目标，由代码填写、模型无法指定。
    处理失败时追加 turn_failed 并把异常抛给 process_message 转成友好文案；
    无论成功失败，最后都推进游标（不做崩溃自动重试）。
    """
    store = session_store.get_store()
    info = store.get_session(session_id)  # 不带 user_id：这里就是要查出会话归属于谁
    if info is None:
        return None
    user_id = validate_user_id(info.user_id)
    agent = _agent_for(user_id)
    pending = store.get_pending_events(session_id)
    if not pending:
        return None
    started = turn_start if turn_start is not None else time.perf_counter()
    cfg = _run_config(session_id, user_id)
    is_owner = user_id == OWNER_USER_ID
    token = set_request_context(
        RequestContext(user_id=user_id, session_id=session_id, is_owner=is_owner, raw_id=raw_id)
    )
    sem = None if is_owner else _member_semaphore()
    reply: ChatReply | None = None
    steer = steer_token = None
    progress_ch = progress_token = None
    turn_ok = False
    try:
        if _steering_active():
            # 运行中插话：中间件与发前复查靠它拉取这一轮运行期间到达的补充；游标由它精确推进（见最外层 finally）
            steer, steer_token = steering.begin(
                session_id, store, initial_seq=0, enrich=_steer_enrich(session_id, user_id)
            )
            h = _current_turns.get(user_id)
            if h is not None and h.session_id == session_id:
                h.steer = steer
        if config.progress_active():
            # 阶段性进度汇报：与 steering 一样每轮现读开关。没有绑定 sink（CLI 没开 / 测试）时 begin 返回 (None, None)。
            # 进度永远不能影响这一轮：begin 出任何错都当没有进度
            try:
                progress_ch, progress_token = progress.begin(session_id)
            except Exception as e:
                logger.warning(f"⚠️ [progress] 初始化失败（非致命，本轮不发进度）: {type(e).__name__}")
                progress_ch = progress_token = None
        failed_at = 0
        try:
            if sem is not None:
                await sem.acquire()  # 排队期间可被 /stop 取消
            try:
                for i, ev in enumerate(pending):
                    if steer is not None and ev.seq <= steer.consumed_seq:
                        continue  # 已被在途的那一轮并入
                    failed_at = i
                    if steer is not None:
                        steer.consumed_seq = max(steer.consumed_seq, ev.seq)
                    if ev.type == "user_message":
                        reply = await _run_user_message(session_id, user_id, ev, agent, cfg, started)
                    elif ev.type == "approval":
                        reply = await _run_approval(session_id, user_id, ev, agent, cfg, started)
            finally:
                if sem is not None:
                    sem.release()
        except (Exception, asyncio.CancelledError) as e:
            reason, detail = _failure_reason(e, user_id)
            if (not is_owner or config.is_cloud_mode()) and reason != "user_stop":
                # 超时 / 递归上限 / 异常 / 非 /stop 的取消：已经在云端沙箱里起了的命令不会因为 asyncio 任务被取消而停下（它跑在线程里）。
                # desktop 下的 owner 没有云端沙箱（它的命令在本机），cloud 下 owner 与 member 一样要中断。
                # user_stop 已由 _stop_current_turn 处理，不重复
                try:
                    modal_sandbox.interrupt_session_nowait(user_id, session_id)
                except Exception as hook_err:
                    logger.warning(f"⚠️ 警告：中断云端沙箱失败 (非致命): {hook_err}", exc_info=True)
            try:
                store.emit_event(session_id, "turn_failed", {"reason": reason, "detail": detail})
                for rest in pending[failed_at + 1 :]:
                    if steer is not None and rest.seq > steer.consumed_seq:
                        continue  # 没被并入的补充没有被放弃：它们的 handler 拿到锁后自己接管（或已由 /stop 记过）
                    store.emit_event(
                        session_id, "turn_abandoned", {"reason": "earlier_event_failed", "event_seq": rest.seq}
                    )
            except Exception as log_err:
                logger.warning(f"⚠️ [会话日志写入失败]: {log_err}", exc_info=True)
            raise
        turn_ok = True  # 内层 except 一定 re-raise：只有成功路径会走到这里
    finally:
        try:
            if steer is not None:
                # 精确推进到“已送入模型”的位置：绝不能用无参版本，否则会把到得太晚、还没并入的补充一并标成已处理而吞掉
                store.mark_processed(session_id, up_to_seq=steer.consumed_seq)
            else:
                store.mark_processed(session_id)
        except Exception as e:
            logger.warning(f"⚠️ [推进会话游标失败]: {e}", exc_info=True)
        try:
            if progress_ch is not None:
                # 先收尾进度，wake 返回前它已全部收敛：撤销没发的；正常结束时等在途那条先到（最多 3 秒），保证它不会晚于紧接着发出的最终回复；
                # /stop、超时、异常（turn_ok 为假）立即取消不等待。aclose 自己被取消时也不能跳过下面的清理，所以外面再套一层 try/finally
                try:
                    await progress_ch.aclose(cancel=not turn_ok)
                except Exception as e:
                    logger.warning(f"⚠️ [progress] 收尾失败（非致命）: {type(e).__name__}")
                finally:
                    progress.end(progress_token)
        finally:
            if steer is not None:
                h = _current_turns.get(user_id)
                if h is not None and h.steer is steer:
                    h.steer = None
                steering.end(steer_token)
            reset_request_context(token)
    return reply


def _steer_enrich(session_id: str, user_id: str):
    """给 steering.begin 用：被并入的每条消息各自带上它前面上传、尚未注入的文件清单。永不抛异常。"""

    async def enrich(messages: list, ev: Any) -> list:
        return await _attach_uploaded_files(messages, session_id, user_id, ev)

    return enrich


async def _run_user_message(
    session_id: str, user_id: str, ev: Any, agent: Any, cfg: dict, turn_start: float
) -> ChatReply:
    payload = ev.payload
    text = str(payload.get("text", ""))
    has_image = bool(payload.get("has_image"))
    refs = image_stash.refs_for_event(session_id, ev.seq) if has_image else ()
    query = text
    if has_image and not refs:  # 入队后被 /reset 清掉等（正常走不到）：别让模型对着一条空消息瞎答
        query = f"{text}\n{image_stash.GONE_NOTE}" if text else image_stash.GONE_NOTE
    # 只有 refs 非空时才传 image_refs：没有图的轮，调用方式与以前逐字相同
    image_kwargs = {"image_refs": refs} if refs else {}

    outbox.begin()
    messages = await asyncio.to_thread(injector.build_initial_messages, query, user_id=user_id, **image_kwargs)
    try:
        first_content = getattr(messages[-1], "content", "") if messages else ""
        if isinstance(first_content, str) and "<long_term_memory>" in first_content:
            mem_m = re.search(r"<long_term_memory>([\s\S]*?)</long_term_memory>", first_content)
            mem_text = mem_m.group(1).strip() if mem_m else ""
            cli_logger.log_memory_status(True, mem_text)
        else:
            cli_logger.log_memory_status(False)
    except Exception:
        pass

    messages = await _attach_uploaded_files(messages, session_id, user_id, ev)
    messages = await _attach_scheduled_context(messages, session_id, user_id, ev)
    messages = _attach_channel_context(messages)
    messages = await _attach_previous_turn_context(messages, session_id, agent, cfg)
    steer = steering.current()
    n0 = len(steer.injected_texts) if steer is not None else 0  # 必须在第一次 ainvoke 之前取
    t0 = time.perf_counter()
    await asyncio.wait_for(
        agent.ainvoke({"messages": messages}, cfg),
        timeout=config.AGENT_TURN_TIMEOUT_SECONDS,
    )
    if steer is not None:
        await _recheck_followups(agent, cfg, steer, t0)
    # 有图片的轮不提取记忆：提取器很吝啬，而图片轮的原话常带指代（“我对这个过敏”），没有图就会变成永久注入的垃圾记忆。
    # 并入的补充（不含带图的）原话一并交给记忆提取
    memory_text = None if has_image else (text.strip() or None)
    if steer is not None and not has_image:
        parts = [text.strip(), *steer.injected_texts[n0:]]
        memory_text = "\n".join(p for p in parts if p) or None
    return await _finalize_round(session_id, user_id, agent, cfg, turn_start, memory_text)


async def _recheck_followups(agent: Any, cfg: dict, steer: Any, t0: float) -> None:
    """发前复查：agent.ainvoke 返回后、生成最终回复前再查一次有没有新到的补充（覆盖纯聊天，以及补充恰好到在“正在写最终回复”的那次模型调用期间）。
    有就撤掉没发出去的草稿，带补充在同一 thread 上补跑，最多 config.STEERING_MAX_FOLLOWUPS 次。
    补跑与首跑共用 AGENT_TURN_TIMEOUT_SECONDS：剩余不足 steering.MIN_FOLLOWUP_BUDGET_SECONDS 就不补了，没吃到的补充留给它自己接管。"""
    followups = 0
    while followups < config.STEERING_MAX_FOLLOWUPS:
        remaining = config.AGENT_TURN_TIMEOUT_SECONDS - (time.perf_counter() - t0)
        if remaining < steering.MIN_FOLLOWUP_BUDGET_SECONDS:
            break
        state = await agent.aget_state(cfg)
        if hitl.has_pending_interrupts(state):
            break
        extra = await steering.pull_pending(steer)
        if not extra:
            break
        followups += 1
        inp = list(extra)
        last = (state.values.get("messages") or [None])[-1]
        if isinstance(last, AIMessage) and not last.tool_calls and getattr(last, "id", None):
            inp = [RemoveMessage(id=last.id), *extra]  # 撤掉没发出去的草稿，模型看到的就是 […, A, B]
        await asyncio.wait_for(agent.ainvoke({"messages": inp}, cfg), timeout=remaining)


_WEB_CHANNEL_CONTEXT = (
    "<channel_context>\n"
    "本轮输出渠道为网页端：以下规则仅针对本轮网页输出，覆盖上文系统提示中关于纯文本、网址与文件名的格式限制。\n"
    "- 本轮在网页端阅读，可以使用标准 Markdown（加粗、标题、列表、表格、代码围栏）和完整网址。\n"
    "- 文件名可以写带后缀的完整名字；专家汇报里的 Markdown 无需去掉，数据和数字照旧原样保留。\n"
    "- 仍然不要自己生成图片链接、Base64 或 Markdown 图片语法，图片由系统自动发送。\n"
    "</channel_context>"
)


def _attach_channel_context(messages: list) -> list:
    """网页回合在送入模型前给末条消息前置渠道格式覆盖块（QQ 与定时回合原样返回）。

    只在 build_initial_messages 之后动 messages，不改动入参对象，不影响 RAG 查询、记忆提取与事件日志；
    复用 file_staging.inject_files_block 以同时兼容 str 与 list content（带图多段消息）。
    """
    if chat_state._turn_source.get() != "web":
        return messages
    return file_staging.inject_files_block(messages, _WEB_CHANNEL_CONTEXT)


_TURN_BOUNDARY_TYPES = ("turn_failed", "turn_abandoned", "assistant_message", "approval_request", "session_reset")


def _previous_turn_failure(session_id: str) -> Any | None:
    """判定上一轮是否没正常收场；不做 seq 过滤（超时期间排队、之后接管的插话 seq 会小于 turn_failed）。"""
    events = session_store.get_store().get_last_events(session_id, limit=200, types=_TURN_BOUNDARY_TYPES)
    for ev in reversed(events):
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        if ev.type == "turn_abandoned":
            if payload.get("reason") == "process_restart":
                return ev
            continue
        if ev.type == "turn_failed":
            if payload.get("reason") == "no_pending_approval":
                continue
            return ev
        return None
    return None


def _format_previous_turn_reason(reason: str, detail: Any) -> str:
    """固定文案映射，不把异常原文放进模型上下文；timeout 只提取秒数。"""
    if reason == "timeout":
        m = re.search(r"超过\s*(\d+)\s*秒", str(detail or ""))
        return f"整轮超时被中止（超过 {m.group(1)} 秒）" if m else "整轮超时被中止"
    if reason == "user_stop":
        return "用户发送 /stop 中止"
    if reason == "recursion_limit":
        return "步骤超过上限"
    if reason == "cancelled":
        return "任务被取消"
    if reason == "process_restart":
        return "服务重启，没处理完"
    return "内部出错"


def _format_previous_turn_block(reason: str, reason_text: str) -> str:
    if reason == "user_stop":
        interrupt_note = "上一轮由用户发送 /stop 主动中止，不是被本条新消息打断。"
    else:
        interrupt_note = "不是用户打断（也不是被本条新消息打断）。"
    return (
        "<previous_turn_status>\n"
        f"上一轮没完成。原因：{reason_text}。{interrupt_note}\n"
        "这是系统记录，仅作背景，用户的原话在本块之后。\n"
        "</previous_turn_status>"
    )


def _repair_interrupted_tool_calls(state_msgs: Sequence[Any], reason_text: str) -> list[Any]:
    """取出最后一条 HumanMessage 之后、最后一条带 tool_calls 的 AIMessage，按顺序补齐每一个 tool_call。

    已有 ToolMessage 原样保留（含 id，避免并行完成的结果只在 pending writes 里而在下一轮丢失）；
    缺失的新建带真实原因的 error ToolMessage。
    """
    if not state_msgs:
        return []
    last_human_idx = -1
    for idx in range(len(state_msgs) - 1, -1, -1):
        if isinstance(state_msgs[idx], HumanMessage):
            last_human_idx = idx
            break
    tail = state_msgs[last_human_idx + 1 :] if last_human_idx >= 0 else state_msgs
    last_ai_idx = -1
    for idx in range(len(tail) - 1, -1, -1):
        msg = tail[idx]
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            last_ai_idx = idx
            break
    if last_ai_idx < 0:
        return []
    ai_msg = tail[last_ai_idx]
    existing_by_call_id: dict[str, Any] = {}
    for msg in tail[last_ai_idx + 1 :]:
        if isinstance(msg, ToolMessage):
            cid = getattr(msg, "tool_call_id", None)
            if cid:
                existing_by_call_id[cid] = msg
    repaired: list[Any] = []
    error_content = f"该工具调用未完成：{reason_text}。"
    for tc in getattr(ai_msg, "tool_calls", None) or []:
        if not isinstance(tc, dict):
            continue
        cid = tc.get("id")
        if not cid:
            continue
        existing = existing_by_call_id.get(cid)
        if existing is not None:
            repaired.append(existing)
        else:
            repaired.append(
                ToolMessage(
                    content=error_content,
                    tool_call_id=cid,
                    name=str(tc.get("name") or ""),
                    status="error",
                )
            )
    return repaired


async def _attach_previous_turn_context(messages: list, session_id: str, agent: Any, cfg: dict) -> list:
    """上一轮非正常收场时，补齐被打断的 tool_calls 并前置 <previous_turn_status> 背景块。永不抛异常。"""
    try:
        ev = _previous_turn_failure(session_id)
        if ev is None:
            return messages
        payload = ev.payload if isinstance(ev.payload, dict) else {}
        reason = str(payload.get("reason") or "")
        reason_text = _format_previous_turn_reason(reason, payload.get("detail", ""))
        block = _format_previous_turn_block(reason, reason_text)
        state = await agent.aget_state(cfg)
        state_msgs = (state.values or {}).get("messages", []) if state is not None and state.values else []
        repaired = _repair_interrupted_tool_calls(state_msgs, reason_text)
        updated = file_staging.inject_files_block(messages, block)
        if repaired and updated:
            return [*updated[:-1], *repaired, updated[-1]]
        return updated
    except Exception as e:  # CancelledError 是 BaseException，不会被吞：/stop 照常生效
        logger.warning(f"⚠️ [session] 注入上一轮失败背景失败（非致命）: {type(e).__name__}")
        return messages


async def _attach_uploaded_files(messages: list, session_id: str, user_id: str, ev: Any) -> list:
    """把本条消息之前上传、尚未注入过的文件清单加到最后一条 HumanMessage 前面。永不抛异常；
    只在 build_initial_messages 之后动 messages：RAG 查询、记忆抽取和事件日志里的文本都不含清单块。"""
    if not config.QQ_FILE_ENABLED:
        return messages
    try:
        notices = await file_staging.collect_pending_notices(session_id, user_id, upto_seq=ev.seq)
        if not notices:
            return messages
        block = file_staging.format_uploaded_files_block(notices, is_owner=(user_id == OWNER_USER_ID))
        return file_staging.inject_files_block(messages, block) if block else messages
    except Exception as e:  # CancelledError 是 BaseException，不会被吞：/stop 照常生效
        logger.warning(f"⚠️ [file] 注入文件清单失败（非致命）: {type(e).__name__}")
        return messages


async def _run_approval(session_id: str, user_id: str, ev: Any, agent: Any, cfg: dict, turn_start: float) -> ChatReply:
    store = session_store.get_store()
    answer = str(ev.payload.get("answer", "")).strip().upper()
    state = await agent.aget_state(cfg)
    if not hitl.has_pending_interrupts(state):
        # 授权已过期 / 被 /reset 丢弃：不调用模型
        msg = "当前没有待授权的操作。"
        store.emit_event(session_id, "turn_failed", {"reason": "no_pending_approval", "detail": answer})
        cli_logger.log_turn_end(msg, 0, False, time.perf_counter() - turn_start)
        return ChatReply(msg, [])

    cli_logger.log_hitl_status("RESUMED", answer)
    turn_state = store.load_turn_state(session_id)
    outbox.resume(list(turn_state.outbox) if turn_state else [])
    store.clear_turn_state(session_id)
    resume_value = hitl.build_resume(state, answer)
    await asyncio.wait_for(
        agent.ainvoke(Command(resume=resume_value), cfg),
        timeout=config.AGENT_TURN_TIMEOUT_SECONDS,
    )
    memory_text = turn_state.user_text if turn_state else None
    return await _finalize_round(session_id, user_id, agent, cfg, turn_start, memory_text)


def _final_text_of(state_msgs) -> str:
    """本轮的最终回复文字：从后往前找最后一条**不带 tool_calls** 的 AIMessage 的文字。
    带 tool_calls 的 AIMessage 的文字可能是已经单独发给用户的阶段性进度（见 app/runtime/progress.py），绝不能当最终回复；
    找不到返回空串（调用方有兜底文案）。不在 HumanMessage 处停：旧行为一直是扫整个列表，smoke_chat_service 的脚本化假模型
    （每轮返回同一条 id 相同的 AIMessage，被 add_messages 原位更新）依赖这一点。"""
    for m in reversed(state_msgs):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            t = extract_text(getattr(m, "content", "")).strip()
            if t:
                return t
    return ""


async def _finalize_round(
    session_id: str,
    user_id: str,
    agent: Any,
    cfg: dict,
    turn_start: float,
    memory_text: str | None,
) -> ChatReply:
    """回合收尾：镜像事件日志、检查中断状态、提取最终回复、收集发件箱图片并调度后台记忆提取。"""
    store = session_store.get_store()
    after_state = await agent.aget_state(cfg)
    state_msgs = after_state.values.get("messages", [])

    try:
        await asyncio.to_thread(session_log.mirror_messages, store, session_id, state_msgs)
    except Exception as e:
        logger.warning(f"⚠️ [会话日志镜像失败]: {e}", exc_info=True)

    if hitl.has_pending_interrupts(after_state):
        pending_images = outbox.current()
        warning = hitl.format_hitl_warning(after_state)
        # 挂起态（原话 + 已产生的图片）落库，重启后用户回复 Y/N 仍能恢复；不做任何 checkpoint 清理
        store.save_turn_state(session_id, memory_text, pending_images)
        store.emit_event(session_id, "approval_request", {"text": warning})
        cli_logger.log_hitl_status("SUSPEND", warning)
        cli_logger.log_turn_end(warning, len(pending_images), True, time.perf_counter() - turn_start)
        return ChatReply(
            text=warning,
            images=[],
            awaiting_approval=True,
            persisted=True,
        )

    final_text = _final_text_of(state_msgs)

    # cloud 的文件交付：本轮 CodeAgent 交付的成品文件（没有文件时 round_files 是 []，下面的行为与以前逐字相同）
    round_files = outbox.current_files()
    if not final_text:
        final_text = f"已为你生成 {len(round_files)} 个文件。" if round_files else "（没有生成回复）"

    round_images = outbox.current()
    # 图片 / 文件字节永远不进事件日志，只记张数与文件名；网页回合额外写 origin 与已落盘的脱敏 artifact 描述
    payload: dict[str, Any] = {"text": final_text, "image_count": len(round_images)}
    if round_files:
        payload["file_count"] = len(round_files)
        payload["file_names"] = [f["name"] for f in round_files]
    if chat_state._turn_source.get() == "web":
        payload["origin"] = "web"
    artifact_sink = chat_state._artifact_sink.get()
    persisted_artifacts: list[dict[str, Any]] = []
    if artifact_sink is not None and (round_images or round_files):
        try:
            persisted_artifacts = await artifact_sink.save_outputs(session_id, user_id, round_images, round_files)
        except Exception as art_err:
            logger.warning(f"⚠️ [web_artifacts] 持久化网页助手产物失败（非致命）: {type(art_err).__name__}")
            persisted_artifacts = []
        if persisted_artifacts:
            payload["artifacts"] = persisted_artifacts
    emitted_seq = store.emit_event(session_id, "assistant_message", payload)
    if artifact_sink is not None and persisted_artifacts and emitted_seq is not None:
        try:
            ids = [str(item["artifact_id"]) for item in persisted_artifacts if item.get("artifact_id")]
            if ids:
                await artifact_sink.bind_seq(ids, emitted_seq)
        except Exception as bind_err:
            logger.warning(f"⚠️ [web_artifacts] 回填事件序号失败（非致命）: {type(bind_err).__name__}")
    store.clear_turn_state(session_id)

    try:
        if memory_text:
            mem_task = asyncio.create_task(extractor.extract_and_store_memory(memory_text, user_id=user_id))
            _background_tasks.add(mem_task)
            mem_task.add_done_callback(_background_tasks.discard)
    except Exception as bg_err:
        logger.warning(f"⚠️ [记忆提取调度异常]: {bg_err}", exc_info=True)

    # 清理只在“正常完成”时做：失败 / 超时 / 挂起时被取消的后台线程可能还在写 checkpoint
    if config.CHECKPOINT_PRUNE_NESTED and chat_state._checkpointer is not None:
        await checkpointer.prune_nested_checkpoints(chat_state._checkpointer, session_id)

    cli_logger.log_turn_end(final_text, len(round_images), False, time.perf_counter() - turn_start)
    if round_files:
        return ChatReply(
            text=final_text,
            images=round_images,
            awaiting_approval=False,
            files=[OutgoingFile(f["name"], f["data"], f["mime"]) for f in round_files],
            atomic_files=False,
            persisted=True,
        )
    return ChatReply(
        text=final_text,
        images=round_images,
        awaiting_approval=False,
        persisted=True,
    )
