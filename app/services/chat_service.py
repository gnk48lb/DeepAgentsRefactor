"""多用户多模态会话状态机与消息调度服务 (所在层: L5)

会话状态不在进程内存里：会话 / 事件日志 / 挂起态在 SessionStore（sessions.db），
模型上下文与 HITL 中断在 checkpoint（checkpoints.db），thread_id == session_id。
process_message 只负责“写入入站事件 + wake(session_id)”，wake 不带载荷，载荷全部从事件日志里读。

多用户：
- 身份由调用方（QQ 插件 / CLI）解析成 Identity 后传入 process_message；owner 与 member 各用一张编译好的主图
  （member 图在编译期就没有任何通往宿主机的专家），能力门控不靠运行时判断。
- 每个用户一把锁：同一用户串行，不同用户互不阻塞；member 另有全局并发上限（信号量），owner 不占用。
- 所有会话读写都带 user_id；wake 按会话归属设置 RequestContext，工具层的 require_owner() 靠它做纵深防御。
- /stop 只中止发送者自己的那一轮；宿主机命令与 Docker 沙箱的终止原语是进程级全局的，只有 desktop 下 owner 的 /stop 才会触发。
- member 的云端 CodeAgent（Modal 沙箱，按 (用户, 会话) 一个）的生命周期钩子都经 modal_sandbox 的模块属性调用：
  /reset 终止当前会话的沙箱，/stop 与失败的回合只中断它自己会话里的命令，/block 回收该用户的全部沙箱，关闭服务时全部终止。
  这些钩子都是尽力而为（失败只打印一行警告，不改变命令或回合的结果），desktop 下 owner 路径上没有任何 Modal 调用。
- 运行中插话（steering，仅 cloud 且 config.STEERING_ENABLED，两个条件每次调用时现读）：同一用户的锁被一轮普通对话占着时，
  普通消息不回忙提示，而是写进事件日志后站在锁外等（_queue_followup）；在途那一轮在步骤边界（app/runtime/steering.py 的中间件）
  或发前复查（_recheck_followups）把它并入后，它拿到锁时发现 processed_seq 已经覆盖自己，返回 None；没被并入的自己接管。
  wake 在这种模式下只把游标推进到“已送入模型的最大 seq”；_stop_current_turn 在 cancel 之前丢弃还没并入的补充。详见 README 2.14。
- cloud 形态（DEPLOY_MODE=cloud，config.is_cloud_mode() 在每次调用时现读，不缓存）：owner 与 member 走同一条云端沙箱路径，
  上面“owner 路径上没有任何 Modal 调用”只对 desktop 成立。cloud 下 owner 的 /reset、/stop、失败回合与文件接收都和 member 一样走 Modal
  （沙箱键是 ('owner', session_id)），不碰本机 Docker 沙箱、宿主机命令与浏览器，也没有宿主机 inbox。
  owner 的特殊待遇不变：管理类命令仅 owner、不占 member 的并发信号量、单文件上限更高。
- /archive 与 /export 和 /new、/switch 一样在该用户的锁内执行；锁被占用时回忙提示（_busy_reply），不走 /reset 的“先强杀在途任务”分支，
  也不进 steering 的补充队列（它们是斜杠命令）。/archive 是软删除（sessions.archived_at），归档后该会话在聊天链路里完全不可见，
  同时尽力释放它的 checkpoint 线程、挂起态与沙箱 / inbox（_cleanup_session_resources：失败只打印警告，不改变归档结果）；
  /export 纯代码从事件日志渲染 Markdown（不调用 LLM、不写库），文件经 ChatReply.files 交给 QQ 插件 / CLI 发送。
- 原生识图：用户的图片由主管模型直接看，不再经过 VLM 翻译。入站时 image_intake 校验 / 下载 / 缩放重编码，图片字节只放进
  runtime/image_stash 的进程内存；user_message 事件只记 {"text", "has_image", "image_count"}，图状态里的消息是纯文字占位
  （additional_kwargs 带不透明的引用 id），真正的图片只在 VisionHydrationMiddleware 发请求给模型的那一瞬间还原。
  事件写入后立即同步绑定引用（_emit_user_message）；/reset 与归档清空该会话的图片，/new、/switch 不清。详见 README 2.15。
"""

import asyncio
import contextvars
import dataclasses
import logging
import time
from collections.abc import Sequence
from typing import Any, Literal

from app import config
from app.agents import orchestrator
from app.infra import checkpointer, modal_sandbox, models, schedule_store, session_store
from app.memory import injector  # noqa: F401  re-export：测试经 chat_service.injector 打补丁
from app.runtime import cli_logger, hitl, image_stash, progress, trace_recorder
from app.services import (
    chat_commands,
    chat_state,
    file_staging,
    session_log,
    startup,
    task_commands,
)
from app.services.chat_commands import (  # noqa: F401  re-export：旧名字仍可从 chat_service 取到
    _ADMIN_COMMANDS,
    _ARCHIVE_USAGE,
    _EXPORT_USAGE,
    _SESSIONS_CMD_MAX,
    _SLASH_COMMANDS,
    _cleanup_session_resources,
    _cmd_archive,
    _cmd_export,
    _cmd_label,
    _cmd_new,
    _cmd_sessions,
    _cmd_switch,
    _cmd_users,
    _cmd_whoami,
    _parse_command,
    _resolve_user_ref,
    _resolve_user_session,
    _target_or_active,
    _user_display,
)
from app.services.chat_round import (  # noqa: F401  re-export：旧名字仍可从 chat_service 取到
    _attach_uploaded_files,
    _emit_user_message,
    _failure_reason,
    _final_text_of,
    _finalize_round,
    _image_sources,
    _prepare_images,
    _recheck_followups,
    _run_approval,
    _run_turn,
    _run_user_message,
    _steer_enrich,
    wake,
)
from app.services.chat_scheduled import (  # noqa: F401  re-export：旧名字仍可从 chat_service 取到
    _SCHEDULED_CONTEXT_ITEM_CHARS,
    _SCHEDULED_CONTEXT_MAX_ITEMS,
    _attach_scheduled_context,
    _format_scheduled_context,
    _scheduled_body,
    _scheduled_input,
    run_scheduled_turn,
)
from app.services.chat_state import (  # noqa: F401  re-export：旧名字仍可从 chat_service 取到
    _abandon_queued_followups,
    _agent_for,
    _background_tasks,
    _current_turns,
    _has_pending_approval,
    _member_semaphore,
    _reset_runtime_state,
    _role_of,
    _run_cancellable,
    _run_config,
    _state_config,
    _steering_active,
    _user_lock,
    _user_locks,
    _waiting_followups,
    get_active_session_id,
    is_initialized,
    recover_orphans,
)
from app.services.chat_steering import (  # noqa: F401  re-export：旧名字仍可从 chat_service 取到
    _busy_reply,
    _failure_reply,
    _queue_followup,
    _run_taken_over,
)
from app.services.chat_types import (  # noqa: F401  re-export：旧名字仍可从 chat_service 取到
    _BLOCKED_TEXT,
    ChatReply,
    OutgoingFile,
    _command_reply,
    _TurnHandle,
)
from app.utils.files import IncomingFile
from app.utils.identity import (
    OWNER_USER_ID,
    Identity,
    invalid_owner_ids,
    validate_user_id,
)
from app.utils.logctx import current_turn, log_scope, new_turn_id

logger = logging.getLogger(__name__)

_ADMIN_ONLY_TEXT = "该命令仅管理员可用"


def bind_progress_sink(sink):
    """接入层（QQ 插件 / CLI）在调用 process_message 前绑定“进度推送函数” async (text) -> None，返回的 token 交给 reset_progress_sink。
    process_message 的签名被测试钉死，所以走 contextvars（与 steering / outbox 同一范式）；没绑定就没有进度。
    只有 config.progress_active()（cloud 且开关为真）时 wake 才会真的用它（见 app/runtime/progress.py）。"""
    return progress.bind_sink(sink)


def reset_progress_sink(token) -> None:
    progress.reset_sink(token)


class UserBusyError(Exception):
    """用户锁已被占用（供网页写接口映射为 HTTP 409 busy）。"""


def bind_turn_source(source: Literal["web", "qq"]) -> contextvars.Token:
    """在调用 process_message 前标记回合来源（同 bind_progress_sink 范式，不改 process_message 签名）。"""
    return chat_state._turn_source.set(source)


def reset_turn_source(token: contextvars.Token) -> None:
    try:
        chat_state._turn_source.reset(token)
    except (ValueError, RuntimeError):
        chat_state._turn_source.set("chat")


def bind_artifact_sink(sink) -> contextvars.Token:
    """在调用 process_message 前绑定网页助手产物持久化钩子（提供 async save_outputs 与 async bind_seq）。"""
    return chat_state._artifact_sink.set(sink)


def reset_artifact_sink(token: contextvars.Token) -> None:
    try:
        chat_state._artifact_sink.reset(token)
    except (ValueError, RuntimeError):
        chat_state._artifact_sink.set(None)


def is_user_busy(uid: str) -> bool:
    """只读检查指定用户的锁是否正被占用（不为闲置用户创建锁对象）。"""
    lock = _user_locks.get(uid)
    return bool(lock is not None and lock.locked())


def is_member_code_enabled() -> bool:
    """只读返回当前编译出的 member / cloud 图是否启用了 CodeAgent（供网页文件上传门控使用）。"""
    return bool(chat_state._member_code_enabled)


async def stop_turn(uid: str, *, session_id: str | None = None) -> Literal["idle", "stopped", "timeout"]:
    """中止指定用户当前运行中的回合；传入 session_id 时仅当正在运行的回合匹配该会话才中止。"""
    handle = _current_turns.get(uid)
    if handle is None or handle.task.done():
        return "idle"
    if session_id is not None and handle.session_id != session_id:
        return "idle"
    status, _killed = await _stop_current_turn(uid)
    if status == "stopped":
        return "stopped"
    if status == "timeout":
        return "timeout"
    return "idle"


async def new_session(uid: str, title: str = "") -> session_store.SessionInfo:
    """在用户锁内创建并激活新会话；锁被占用时立即抛 UserBusyError，不排队不强杀在途回合。"""
    lock = _user_lock(uid)
    if lock.locked():
        raise UserBusyError()
    async with lock:
        return await asyncio.to_thread(session_store.get_store().create_session, title, activate=True, user_id=uid)


async def switch_session(uid: str, session_id: str) -> session_store.SessionInfo | None:
    """在用户锁内切换活动会话；锁忙抛 UserBusyError，会话不存在/归档/越权返回 None。"""
    lock = _user_lock(uid)
    if lock.locked():
        raise UserBusyError()
    async with lock:

        def _activate() -> session_store.SessionInfo | None:
            store = session_store.get_store()
            info = store.get_session(session_id, user_id=uid)
            if info is None:
                return None
            store.set_active_session(session_id, user_id=uid)
            return info

        return await asyncio.to_thread(_activate)


@dataclasses.dataclass(frozen=True)
class RunningTurnInfo:
    """面向接入层的运行中回合只读摘要（不暴露 time.monotonic() 的 started_at 与 asyncio.Task）。"""

    session_id: str
    elapsed_seconds: float
    source: Literal["web", "qq", "scheduled"]


def running_turn(uid: str) -> RunningTurnInfo | None:
    """返回指定用户当前运行回合的脱敏只读摘要；无运行回合或已结束时返回 None。"""
    handle = _current_turns.get(uid)
    if handle is None or handle.task.done():
        return None
    elapsed = max(0.0, time.monotonic() - handle.started_at)
    source: Literal["web", "qq", "scheduled"]
    if handle.source == "scheduled":
        source = "scheduled"
    elif handle.source == "web":
        source = "web"
    else:
        source = "qq"
    return RunningTurnInfo(session_id=handle.session_id, elapsed_seconds=elapsed, source=source)


def _peek_session_for_log(uid: str) -> str | None:
    """只给日志绑定 sid：只读、不回落、不新建会话；没有有效的活动会话或出任何错都返回 None，绝不影响消息处理。"""
    try:
        return session_store.get_store().peek_active_session_id(user_id=uid)
    except Exception:
        return None


def _id8(value: str) -> str:
    """日志里显示的平台 / 内部 ID：owner、cli、cli-… 原样，QQ openid 只留前 8 位（与 logging_config 的锚定脱敏同一口径）。"""
    return value if value in (OWNER_USER_ID, "cli") or value.startswith("cli-") else value[:8]


def _identity_consistent(identity: Any) -> bool:
    """入口校验：user_id 合法，且 is_owner 恰好等于 user_id 是否为 owner。不自洽一律拒绝（失败即关闭）。"""
    try:
        if not isinstance(identity, Identity):
            return False
        validate_user_id(identity.user_id)
        return identity.is_owner == (identity.user_id == OWNER_USER_ID)
    except ValueError:
        return False


def _startup_notices() -> list[str]:
    """启动时需要提醒运营者的事项（纯函数，便于测试）。"""
    notices: list[str] = []
    if not config.OWNER_USER_IDS:
        notices.append(
            "⚠️⚠️ 未配置 OWNER_USER_IDS：此时 QQ 上没有 owner，所有 QQ 用户都是 member（没有文件 / 命令 / 桌面 / 浏览器能力；代码只能在云端沙箱里跑）。\n"
            "   请用主号私聊机器人发 /whoami 取得平台 ID，写入 .env 的 OWNER_USER_IDS 后重启。本地 CLI 始终是 owner，不受影响。"
        )
    bad = invalid_owner_ids()
    if bad:
        notices.append(
            f"⚠️ OWNER_USER_IDS 里有格式不合法的项（永远不会命中任何 QQ 用户，多半是写错了）: {', '.join(bad)}"
        )
    if str(config.MYSQL_USER).strip().lower() == "root":
        notices.append(
            "⚠️ MYSQL_USER 是 root：MediaAgent 的 execute_sql 虽然只放行单条 SELECT，仍建议改用只读专用账号，"
            "member 现在也能驱动它生成 SQL。"
        )
    return notices


async def init_service() -> None:
    """初始化数据库、会话存储、checkpointer、MCP 服务并编译 owner / member 两张主图（cloud 下是 owner 与 member 共用的一张）。"""
    models.validate_required_keys()
    logger.info("🚀 [chat_service] 正在初始化数据环境与 Agent 服务...")
    saver = None
    try:
        await asyncio.to_thread(startup.run_global_database_init)
        store = await asyncio.to_thread(session_store.get_store)
        sid = await asyncio.to_thread(store.get_active_session_id, user_id=OWNER_USER_ID)
        saver = await checkpointer.open_checkpointer()
        chat_state._checkpointer = saver
        built = await orchestrator.build_main_agents(checkpointer=saver)
        chat_state._agents = {"owner": built.owner, "member": built.member}
        scheduled = getattr(built, "scheduled", None)  # 只有定时任务开关打开时才有；_agent_for 永远不会返回它
        if scheduled is not None:
            chat_state._agents["scheduled"] = scheduled
        await recover_orphans()
        info = store.get_session(sid, user_id=OWNER_USER_ID)
        if config.QQ_FILE_ENABLED and not config.is_cloud_mode():  # cloud 没有宿主机 inbox
            try:
                removed = await asyncio.to_thread(file_staging.cleanup_expired_inbox)
                if removed > 0:
                    logger.info(f"🧹 [chat_service] 清理过期 inbox 目录 {removed} 个")
            except Exception as e:
                logger.warning(f"⚠️ 警告：清理过期 inbox 失败 (非致命): {type(e).__name__}")
        try:
            await asyncio.to_thread(trace_recorder.prune_traces)
        except Exception as e:
            logger.warning(f"⚠️ 警告：清理过期轨迹失败 (非致命): {type(e).__name__}")
        chat_state._initialized = True
    except Exception:
        chat_state._agents = {}
        chat_state._checkpointer = None
        await checkpointer.close_checkpointer(saver)
        session_store.close_store()
        raise
    cloud = config.is_cloud_mode()
    if cloud:
        # cloud 下 owner 与 member 是同一张图（同一个专家元组）：只打印一行；多一行部署形态，方便运营者确认自己连的是哪台机器
        logger.info("🌐 [chat_service] 部署形态: cloud")
        logger.info(f"🧩 [chat_service] cloud 主图专家（owner 与 member 共用）: {', '.join(built.member_experts)}")
    else:
        logger.info(f"🧩 [chat_service] owner 图专家: {', '.join(built.owner_experts)}")
        logger.info(f"🧩 [chat_service] member 图专家: {', '.join(built.member_experts)}")
    logger.info(
        f"⏰ [chat_service] 定时任务：{'已启用' if chat_state._agents.get('scheduled') is not None else '未启用'}"
    )
    # 以真正编译出来的结果为准，不要自己再算一遍门控（cloud 下它同时代表 owner 的可用性）
    chat_state._member_code_enabled = "CodeAgent" in built.member_experts
    code_label = "云端 CodeAgent（owner 与 member 共用）" if cloud else "member 云端 CodeAgent"
    if chat_state._member_code_enabled:
        logger.info(f"☁️ [chat_service] {code_label}：已启用（Modal）")
    else:
        try:
            reason = modal_sandbox.member_code_status()[1]  # 静态判断：不联网、不抛，只用于打印
        except Exception:
            reason = ""
        logger.info(f"☁️ [chat_service] {code_label}：未启用" + (f"（{reason}）" if reason else ""))
    if info is not None:
        logger.info(
            f"💬 [chat_service] owner 当前会话 {info.short_id}「{info.title or '（无标题）'}」，事件 {info.events} 条。"
        )
    for notice in _startup_notices():
        logger.warning(notice)
    logger.info("✅ [chat_service] 初始化完成。")


async def shutdown_service() -> None:
    """关闭系统服务并释放 MCP 资源"""
    logger.info("🛑 [chat_service] 正在关闭服务...")
    # 先中止所有用户还在跑的一轮，避免关闭 MCP / 浏览器时它仍在操作桌面或宿主机命令（尽力而为）
    try:
        await _stop_all_turns()
    except Exception as e:
        logger.warning(f"⚠️ 警告：关闭前中止当前任务失败 (非致命): {e}", exc_info=True)
    # 云端沙箱按时计费：放在后面的 MCP / 浏览器 / Milvus 关闭之前，它们万一抛异常也不能把它漏掉（atexit 兜底只管正常退出）
    try:
        await asyncio.to_thread(modal_sandbox.shutdown_pool)
    except Exception as e:
        logger.warning(f"⚠️ 警告：云端沙箱销毁失败 (非致命): {e}", exc_info=True)
    cloud = config.is_cloud_mode()  # cloud 从不启动本机浏览器与本机 Docker 沙箱：下面两处只在 desktop 下 import 与调用
    from app.infra import mcp_service, milvus_client
    from app.tools import amap

    await mcp_service.shutdown_mcp()  # 幂等：cloud 里没初始化过也无害
    if not cloud:
        from app.infra import browser_service

        await browser_service.close_browser()
    milvus_client.close_client()
    await amap.aclose()
    if not cloud:
        try:
            from app.infra import sandbox

            await asyncio.to_thread(sandbox.shutdown_sandbox)
        except Exception as e:
            logger.warning(f"⚠️ 警告：沙箱销毁失败 (非致命): {e}", exc_info=True)
    chat_state._agents = {}
    chat_state._initialized = False
    _reset_runtime_state()
    saver, chat_state._checkpointer = chat_state._checkpointer, None
    await checkpointer.close_checkpointer(saver)
    session_store.close_store()
    logger.info("✅ [chat_service] 服务已关闭。")


async def _handle_command(cmd: str, arg: str, turn_start: float, identity: Identity) -> ChatReply:
    if cmd in _ADMIN_COMMANDS and not identity.is_owner:
        # 非 owner：固定回复，不泄露任何信息（连“有没有这个用户”都不透露）
        return _command_reply(_ADMIN_ONLY_TEXT, turn_start)
    if cmd == "/new":
        return await _cmd_new(arg, turn_start, identity)
    if cmd == "/sessions":
        return await _cmd_sessions(arg, turn_start, identity)
    if cmd == "/switch":
        return await _cmd_switch(arg, turn_start, identity)
    if cmd == "/archive":  # 每条命令都要有明确分支：末尾的默认分支是 /reset，漏写就会把 /archive 当成 /reset
        return await _cmd_archive(arg, turn_start, identity)
    if cmd == "/export":
        return await _cmd_export(arg, turn_start, identity)
    if cmd == "/whoami":
        return _cmd_whoami(turn_start, identity)
    if cmd == "/tasks":  # 不是管理员命令：member 管自己的，owner 另可管所有人的
        return _command_reply(task_commands.handle(arg, identity), turn_start)
    if cmd == "/web":  # 明确分支，避免落入末尾默认的 /reset
        return chat_commands._cmd_web(arg, turn_start, identity)
    if cmd == "/users":
        return _cmd_users(turn_start)
    if cmd == "/label":
        return _cmd_label(arg, turn_start)
    if cmd == "/block":
        return await _cmd_block(arg, turn_start, blocked=True)
    if cmd == "/unblock":
        return await _cmd_block(arg, turn_start, blocked=False)
    return await _cmd_reset(turn_start, identity)  # /stop 不会走到这里：它在 process_message 里锁外直接处理


async def _cmd_reset(turn_start: float, identity: Identity) -> ChatReply:
    """只清上下文：删 checkpoint 线程 + 挂起态 + 重置沙箱；不删事件日志，日志里追加 session_reset。
    desktop 下的 owner 重置本机 Docker 沙箱并清该会话的宿主机 inbox；其余（member，以及 cloud 下的 owner）只终止当前会话的那一个云端沙箱。"""
    uid = identity.user_id
    store = session_store.get_store()
    sid = store.get_active_session_id(user_id=uid)
    image_stash.clear_session(sid)  # 上下文清空后，原来的图片也不再可见
    if chat_state._checkpointer is not None:
        await chat_state._checkpointer.adelete_thread(sid)
    store.clear_turn_state(sid)
    store.emit_event(sid, "session_reset", {})
    store.mark_processed(sid)
    if identity.is_owner and not config.is_cloud_mode():
        # 本机 Docker 沙箱是进程级全局、只属于 desktop 下的 owner：member 的 /reset 绝不能去重置它；cloud 里根本没有它
        try:
            from app.infra import sandbox

            await asyncio.to_thread(sandbox.reset_sandbox)
        except Exception as e:
            logger.warning(f"⚠️ 警告：沙箱重置失败 (非致命): {e}", exc_info=True)
        try:
            await asyncio.to_thread(file_staging.clear_session_inbox, sid)  # 该会话上传的文件一并清掉
        except Exception as e:
            logger.warning(f"⚠️ 警告：清理会话 inbox 失败 (非致命): {type(e).__name__}")
    else:
        # 云端沙箱按 (用户, 会话) 隔离（member，以及 cloud 下的 owner）：只终止当前会话的那一个（/new、/switch 不动它）
        try:
            await asyncio.to_thread(modal_sandbox.reset_session, uid, sid)
        except Exception as e:
            logger.warning(f"⚠️ 警告：云端沙箱重置失败 (非致命): {e}", exc_info=True)
    return _command_reply("对话上下文已清空，会话记录仍保留。已开始新的对话。", turn_start)


async def _cmd_block(arg: str, turn_start: float, *, blocked: bool) -> ChatReply:
    cmd = "/block" if blocked else "/unblock"
    ref = arg.strip()
    if not ref:
        return _command_reply(f"用法：{cmd} <序号|id前缀>。", turn_start)
    store = session_store.get_store()
    user, err = _resolve_user_ref(store, ref)
    if user is None:
        return _command_reply(err, turn_start)
    try:
        store.set_user_blocked(user.user_id, blocked)
    except ValueError:
        return _command_reply("管理员不可被封禁。", turn_start)
    if not blocked:
        msg = f"已解封 {_user_display(user)}。"
        if config.SCHEDULER_ENABLED:
            try:  # 不自动恢复：被暂停的任务要 owner 逐个确认后手动恢复
                held = [
                    j
                    for j in schedule_store.get_schedule_store().list_jobs(user.user_id)
                    if j.status == "paused" and j.paused_reason == "admin"
                ]
                if held:
                    msg += f"它有 {len(held)} 个被暂停的定时任务不会自动恢复，需要的话用 /tasks resume <编号前缀> 逐个恢复。"
            except Exception as e:
                logger.warning(f"⚠️ 警告：查询被暂停的定时任务失败 (非致命): {type(e).__name__}")
        return _command_reply(msg, turn_start)
    msg = f"已封禁 {_user_display(user)}。"
    status, _killed = await _stop_current_turn(
        user.user_id
    )  # 顺手中止它正在跑的轮（member 不会触发任何宿主机终止原语）
    if status != "idle":
        msg += "并中止了它正在运行的任务。"
    recycled = 0
    try:
        recycled = await asyncio.to_thread(modal_sandbox.reset_user, user.user_id)  # 回收它的全部云端沙箱
    except Exception as e:
        logger.warning(f"⚠️ 警告：回收云端沙箱失败 (非致命): {e}", exc_info=True)
    if recycled and recycled > 0:
        msg += f"已回收它的 {recycled} 个云端沙箱。"
    if config.SCHEDULER_ENABLED:
        try:  # 被封禁的用户不该再收到主动推送：暂停它名下进行中的定时任务（reason=admin）
            paused = schedule_store.get_schedule_store().pause_user_jobs(user.user_id, "admin")
            if paused:
                msg += f"已暂停它的 {paused} 个定时任务。"
        except Exception as e:
            logger.warning(f"⚠️ 警告：暂停定时任务失败 (非致命): {type(e).__name__}")
    return _command_reply(msg, turn_start)


# ══════════════════════════════════════════════════════════════════════════════
# 消息入口：写入入站事件 -> wake(session_id)
# ══════════════════════════════════════════════════════════════════════════════


def _kill_side_effects() -> int:
    """终止这一轮已在宿主机 / 沙箱里起的进程（阻塞调用，放线程里跑）。返回被终止的宿主机命令数。

    两个终止原语都是进程级全局的，调用方必须保证只有 desktop 下 owner 的 /stop 才走到这里（cloud 里没有宿主机命令与本机 Docker 沙箱）。
    """
    from app.infra import host_shell, sandbox

    killed = 0
    try:
        killed = int(host_shell.kill_all_running())
    except Exception as e:
        logger.warning(f"⚠️ [/stop] 终止宿主机命令失败 (非致命): {e}", exc_info=True)
    try:
        sandbox.interrupt_sandbox()
    except Exception as e:
        logger.warning(f"⚠️ [/stop] 中断沙箱失败 (非致命): {e}", exc_info=True)
    return killed


async def _stop_current_turn(user_id: str) -> tuple[str, int]:
    """中止该用户当前正在运行的一轮（/stop、/reset、/block、关闭服务共用）。返回 (状态, 被终止的宿主机命令数)。

    状态：idle（没有在跑的轮）/ stopped（已收尾）/ timeout（已发出中止，但 AGENT_STOP_WAIT_SECONDS 内没收尾）。
    只取消 user_id 自己的那一轮，绝不碰别人的。顺序是先 cancel 再杀进程：反过来的话，被杀进程的“失败结果”会让图再往前走一步。
    """
    handle = _current_turns.get(user_id)
    if handle is None or handle.task.done():
        return "idle", 0
    now = time.monotonic()
    # 同一轮重复调用不再 cancel（会打断收尾代码），除非距上次已超过等待时限
    if not handle.stop_requested or now - handle.cancel_sent_at > config.AGENT_STOP_WAIT_SECONDS:
        handle.stop_requested = True
        handle.cancel_sent_at = now
        # 必须在 cancel 之前，且中间不得有 await：被取消的那一轮释放锁时，站在锁外等的补充会比 /stop 之后的代码先醒，
        # 标记放在中止完成之后的话，补充拿到锁时看不到它，会在 /stop 之后又开一轮
        _abandon_queued_followups(handle)
        handle.task.cancel()
    killed = 0
    if handle.source == "scheduled":
        pass  # 无人值守的图里没有宿主机命令、本机沙箱和云端沙箱：不调用任何终止原语（member 的 /stop 也绝不触发它们）
    elif user_id == OWNER_USER_ID and not config.is_cloud_mode():
        # 宿主机命令与 Docker 沙箱只有 desktop 下的 owner 能用，而这两个终止原语是进程级全局的：member 的 /stop 绝不能触发它们，
        # 否则会杀掉 owner 正在跑的命令。
        killed = await asyncio.to_thread(_kill_side_effects)
    else:
        # member，以及 cloud 下的 owner：只中断它自己这个会话的云端命令（起守护线程，立即返回）；绝不走到 _kill_side_effects，
        # 否则会杀掉 desktop 下 owner 正在跑的命令（cloud 里它根本不存在）
        try:
            modal_sandbox.interrupt_session_nowait(user_id, handle.session_id)
        except Exception as e:
            logger.warning(f"⚠️ [/stop] 中断云端沙箱失败 (非致命): {e}", exc_info=True)
    # 不用 wait_for：它超时会再取消一次
    await asyncio.wait({handle.task}, timeout=config.AGENT_STOP_WAIT_SECONDS)
    return ("stopped" if handle.task.done() else "timeout"), killed


async def _stop_all_turns() -> None:
    """关闭服务时中止所有用户还在跑的轮（并发进行，不让一个慢的拖住其他人）。"""
    uids = list(_current_turns)
    if uids:
        await asyncio.gather(*(_stop_current_turn(uid) for uid in uids), return_exceptions=True)


async def _cmd_stop(identity: Identity, turn_start: float) -> ChatReply:
    """/stop：在用户锁之外运行，只中止发送者自己的那一轮；不写 assistant_message、不提取记忆、不清 checkpoint。"""
    uid = identity.user_id
    handle = _current_turns.get(uid)
    status, killed = await _stop_current_turn(uid)
    if handle is not None and handle.source == "scheduled" and status != "idle":
        # 正在跑的是无人值守的定时任务：取消、等待收尾即可，没有会话镜像，也没有待授权的操作要检查
        if status == "timeout":
            return _command_reply(
                "已发送中止指令，但定时任务还在收尾，请稍后再发消息；仍无响应可再发一次 /stop。", turn_start
            )
        return _command_reply("已中止正在运行的定时任务。", turn_start)
    store = session_store.get_store()
    sid = handle.session_id if handle is not None else store.get_active_session_id(user_id=uid)

    async def _pending_state():
        agent = chat_state._agents.get(_role_of(uid))
        if agent is None:
            return None
        try:
            state = await agent.aget_state(_state_config(sid))
        except Exception as e:
            logger.warning(f"⚠️ [/stop] 读取会话状态失败 (非致命): {e}", exc_info=True)
            return None
        return state if hitl.has_pending_interrupts(state) else None

    if status == "idle":
        msg = "当前没有正在运行的任务。"
        pending = await _pending_state()
        if pending is not None:
            return _command_reply(
                msg + "有待授权的操作，回复 Y 允许 / N 拒绝，或 /reset 清空会话。", turn_start, awaiting=True
            )
        return _command_reply(msg, turn_start)

    if status == "timeout":
        return _command_reply("已发送中止指令，但任务还在收尾，请稍后再发消息；仍无响应可再发一次 /stop。", turn_start)

    # 让日志留下中止前已落盘的进度（非致命）
    try:
        state = await _agent_for(uid).aget_state(_state_config(sid))
        await asyncio.to_thread(session_log.mirror_messages, store, sid, state.values.get("messages", []))
    except Exception as e:
        logger.warning(f"⚠️ [会话日志镜像失败]: {e}", exc_info=True)

    msg = "已中止当前任务。"
    if killed:
        msg += f"已终止 {killed} 个正在运行的宿主机命令。"
    msg += "已经执行完的操作（点击、已写入的文件、已运行完的命令）不会回滚。"
    pending = await _pending_state()
    if pending is not None:
        # 授权恢复阶段被中止后图里仍有待处理的中断：回复必须与实际状态一致
        msg += (
            "\n仍有待授权的操作：\n\n"
            + hitl.format_hitl_warning(pending)
            + "\n回复 Y 重试 / N 放弃 / 或 /reset 清空会话。"
        )
        return _command_reply(msg, turn_start, awaiting=True)
    return _command_reply(msg, turn_start)


async def process_message(
    text: str,
    image_url: str | Sequence[str] | None = None,
    *,
    identity: Identity,
    files: Sequence[IncomingFile] | None = None,
) -> ChatReply | None:
    """处理单条用户消息。不依赖 NoneBot，纯业务逻辑层。

    image_url 是用户随消息发来的图片：一个字符串（https 链接或 data:image/...;base64,...）表示一张，字符串序列表示多张
    （去重保序，最多 QQ_IMAGE_MAX_PER_MESSAGE 张）。图片由主管模型直接看，下载 / 校验失败时整条消息返回明确的中文错误。
    形参的名字、顺序与个数被 tests/smoke_cloud_service.py 钉死：不得新增、改名或挪动。
    identity 由调用方（QQ 插件 / CLI）解析；它必须自洽，否则直接拒绝（失败即关闭，绝不回落成 owner）。
    files 是 QQ 私聊里随消息到达的文件（只有 QQ 插件在非空时才传）：落地与回执见 app/services/file_staging.py。
    返回 None 表示这一轮被 /stop 中止（调用方不应再回复）。
    """
    if not chat_state._initialized:
        return ChatReply("Agent 系统尚未初始化完成，请稍后再试。", [])

    if not _identity_consistent(identity):
        logger.warning(f"[WARN] 拒绝一条身份不自洽的消息: {identity!r:.200}")
        return ChatReply("身份无效，已拒绝。", [])

    uid = identity.user_id
    # 日志上下文：沿用接入层（QQ 插件）分配的 turn，CLI 没有外层才新建；包住其后全部。
    # sid 先用只读的 peek 绑上（「新请求」那条在查活动会话之前就打了）；_process_unblocked 查到的 sid 仍以它为准
    with log_scope(user_id=uid, session_id=_peek_session_for_log(uid), turn=current_turn() or new_turn_id()):
        user, created = session_store.get_store().touch_user(uid)
        welcome = ""
        if created:
            logger.info(
                f"👤 [chat_service] 新用户首次出现：平台 ID={_id8(identity.raw_id)}，内部 ID={_id8(uid)}，"
                f"身份={'管理员' if identity.is_owner else '成员'}"
            )
            if not identity.is_owner:
                welcome = config.MEMBER_WELCOME_TEXT.strip()

        # 被 /block 的 member：固定回复，不进入任何后续流程（owner 不可被封禁，库里即使被改坏也不会把 owner 锁在门外）
        if user.blocked and not identity.is_owner:
            return ChatReply(_BLOCKED_TEXT, [])

        reply = await _process_with_files(text, image_url, identity, files)
        if welcome and reply is not None:
            reply = dataclasses.replace(reply, text=welcome + "\n\n" + reply.text)
        return reply


async def _process_with_files(
    text: str, image_url: str | Sequence[str] | None, identity: Identity, files: Sequence[IncomingFile] | None
) -> ChatReply | None:
    """文件接收的分流：纯文件消息在锁外落地并回确定性回执（不调 LLM、不占用户锁）；
    其余消息先等本用户在途的文件下载（/stop 除外），之后与没有文件时完全一致。"""
    uid = identity.user_id
    parsed = _parse_command(text)
    incoming = list(files or ())
    pure_file = bool(incoming) and parsed is None and not text.strip() and not image_url

    # 1) 在途闸门：QQ 里"发文件 → 紧接着发文字"只隔 1~2 秒，而下载落地可能要几秒。无在途下载时同步返回
    if not pure_file and not (parsed is not None and parsed[0] == "/stop"):
        await file_staging.wait_for_pending(uid)

    # 2) 没有文件，或是命令（命令消息附带的文件直接忽略）：与改动前完全一致
    if not incoming or parsed is not None:
        return await _process_unblocked(text, image_url, identity)

    # 3) 门控：功能关闭 / member 未开放 / 云端 CodeAgent 未启用时，不下载、不落盘
    ok, why = file_staging.gate(identity, member_code_enabled=chat_state._member_code_enabled)
    if not ok:
        if pure_file:
            return ChatReply(why, [])
        reply = await _process_unblocked(text, image_url, identity)  # 带文字：忽略文件，照常回答，并在前面说明
        return reply if reply is None else dataclasses.replace(reply, text=why + "\n\n" + reply.text)

    # 4) 落地（锁外：一个慢下载不会让该用户后续消息都收到"忙"，正在跑的回合也不会让文件收不进来）
    sid = session_store.get_store().get_active_session_id(user_id=uid)
    outcome = await file_staging.stage_incoming(incoming, identity=identity, session_id=sid)

    # 5) 纯文件：确定性回执
    if pure_file:
        pending = False
        if outcome.staged:
            try:
                pending = await _has_pending_approval(sid, uid)
            except Exception as e:
                logger.warning(f"⚠️ [file] 读取会话授权状态失败（非致命）: {type(e).__name__}")
                pending = False
        return ChatReply(
            file_staging.format_receipts(outcome, is_owner=identity.is_owner, approval_pending=pending), []
        )

    # 6) 带文字（少见）：成功的文件靠 collect / inject 自动进入本回合；失败的逐条说明放在回答前面
    reply = await _process_unblocked(text, image_url, identity)
    if reply is not None and outcome.errors:
        reply = dataclasses.replace(reply, text="\n".join(outcome.errors) + "\n\n" + reply.text)
    return reply


async def _process_unblocked(text: str, image_url: str | Sequence[str] | None, identity: Identity) -> ChatReply | None:
    uid = identity.user_id
    parsed = _parse_command(text)

    # /stop 必须在用户锁之外：锁被正在运行的那一轮占着，等锁就永远停不下来
    if parsed is not None and parsed[0] == "/stop":
        stop_start = time.perf_counter()
        channel = "web" if chat_state._turn_source.get() == "web" else "chat"
        cli_logger.log_turn_start(text, None, channel=channel)  # 附带的图片忽略
        return await _cmd_stop(identity, stop_start)

    lock = _user_lock(uid)

    # /reset 忙时不干等：先中止自己的当前轮，再走原有 /reset 流程
    reset_prefix = ""
    if parsed is not None and parsed[0] == "/reset" and uid in _current_turns:
        await _stop_current_turn(uid)
        for _ in range(20):  # 被取消的那一轮释放锁可能晚一拍，最多再等 1 秒
            if not lock.locked():
                break
            await asyncio.sleep(0.05)
        reset_prefix = "已先中止正在运行的任务。"

    # 该用户的锁已被占用：直接返回占用提示；不同用户互不影响。
    # 例外：cloud 下开了 steering 时，普通消息（不是斜杠命令）站在锁外等，并入正在跑的那一轮（见 _queue_followup）
    if lock.locked():
        turn = _current_turns.get(uid)
        if turn is not None and turn.source == "scheduled":
            return ChatReply("正在执行你的定时任务，请稍候再发；需要中止请发送 /stop", [])
        if parsed is None and turn is not None and _steering_active():
            # turn 为 None 说明锁被斜杠命令或别处占着，没有在跑的轮可并入，照旧回忙提示
            return await _queue_followup(text, image_url, identity, lock)
        return _busy_reply(turn)

    async with lock:
        turn_start = time.perf_counter()
        channel = "web" if chat_state._turn_source.get() == "web" else "chat"
        cli_logger.log_turn_start(text, image_url, channel=channel)
        sid: str | None = None
        try:
            # 斜杠命令：放在 HITL 判断之前，这样 /reset 能一并丢弃挂起中的授权，/switch 也能在授权挂起时使用
            # 命令在锁内同步执行，不可被 /stop 取消
            if parsed is not None:
                reply = await _handle_command(parsed[0], parsed[1], turn_start, identity)
                if reset_prefix:
                    reply = dataclasses.replace(reply, text=reset_prefix + reply.text)
                return reply

            sid = session_store.get_store().get_active_session_id(user_id=uid)
            # 必须在 _run_cancellable 里的 asyncio.create_task 之前绑定（任务创建时复制 context）；
            # except 在 with 之外，_failure_reply 要在 except 里再开一次（sid 为 None 时 log_scope 不覆盖）
            with log_scope(session_id=sid):
                return await _run_cancellable(
                    _run_turn(uid, sid, text, image_url, turn_start, raw_id=identity.raw_id), uid, sid, turn_start
                )

        except (
            Exception
        ) as e:  # GraphRecursionError / asyncio.TimeoutError 也是 Exception 的子类，由 _failure_reply 分流
            with log_scope(session_id=sid):
                return _failure_reply(e, turn_start)
