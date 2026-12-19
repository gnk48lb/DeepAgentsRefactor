"""斜杠命令 (所在层: L5)"""

import asyncio
import logging
import time

from app import config
from app.infra import modal_sandbox, session_store
from app.runtime import hitl, image_stash
from app.services import (
    chat_state,
    file_staging,
    session_log,
    web_auth,
)
from app.services.chat_state import _agent_for, _has_pending_approval, _state_config
from app.services.chat_types import ChatReply, OutgoingFile, _command_reply
from app.utils.files import format_file_size
from app.utils.identity import (
    Identity,
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# 斜杠命令（在 HITL 判断之前拦截；回复一律纯文本，QQ 不渲染 Markdown）
# ══════════════════════════════════════════════════════════════════════════════
_SLASH_COMMANDS = {
    "/new",
    "/sessions",
    "/switch",
    "/reset",
    "/stop",
    "/archive",
    "/export",
    "/whoami",
    "/users",
    "/label",
    "/block",
    "/unblock",
    "/tasks",
    "/web",
}


_ADMIN_COMMANDS = {"/users", "/label", "/block", "/unblock"}


_SESSIONS_CMD_MAX = 30


def _parse_command(text: str) -> tuple[str, str] | None:
    """按首个空白分隔的词精确匹配；以 / 开头但不是命令的文本（如路径）按普通消息处理。"""
    parts = text.strip().split(None, 1)
    if not parts:
        return None
    cmd = parts[0].lower()
    if cmd not in _SLASH_COMMANDS:
        return None
    return cmd, (parts[1].strip() if len(parts) > 1 else "")


def is_slash_command(text: str) -> bool:
    """判断文本是否为已注册的斜杠命令（与 _parse_command 口径一致；如 /etc/passwd 视为普通消息）。"""
    return _parse_command(text) is not None


async def _cmd_new(title: str, turn_start: float, identity: Identity) -> ChatReply:
    uid = identity.user_id
    store = session_store.get_store()
    old_sid = store.get_active_session_id(user_id=uid)
    old_pending = await _has_pending_approval(old_sid, uid)
    info = store.create_session(title, activate=True, user_id=uid)
    msg = (
        f"已新建会话 {info.short_id}"
        + (f"「{info.title}」" if info.title else "（发出第一条消息后自动命名）")
        + "，旧会话已原样保留。"
    )
    if old_pending:
        msg += f"\n提醒：上一个会话 {old_sid[:8]} 还有待授权的操作，用 /switch {old_sid[:8]} 切回去后回复 Y 或 N。"
    return _command_reply(msg, turn_start)


async def _cmd_sessions(arg: str, turn_start: float, identity: Identity) -> ChatReply:
    uid = identity.user_id
    store = session_store.get_store()
    limit = config.SESSION_LIST_LIMIT
    if arg.strip().isdigit():
        limit = max(1, min(int(arg.strip()), _SESSIONS_CMD_MAX))
    infos = await asyncio.to_thread(store.list_sessions, limit, user_id=uid)
    active = store.get_active_session_id(user_id=uid)
    now = time.time()
    lines = []
    for i, info in enumerate(infos, 1):
        try:
            pending = await _has_pending_approval(info.id, uid)
        except Exception as e:
            logger.warning(f"⚠️ [/sessions] 读取会话授权状态失败 (非致命): {type(e).__name__}")
            pending = False
        lines.append(session_log.format_session_line(i, info, is_active=info.id == active, is_pending=pending, now=now))
    # 序号会随最近活跃变化，所以破坏性的 /archive 引导用 id 前缀
    msg = (
        "最近的会话：\n"
        + "\n".join(lines)
        + "\n用 /switch <序号或id前缀> 切换，/new [标题] 新建，/archive <id前缀> 归档，/export <id前缀> 导出记录。"
    )
    return _command_reply(msg, turn_start)


async def _resolve_user_session(store, uid: str, arg: str):
    """/switch /archive /export 共用的目标解析（arg 非空）。返回 (会话, 错误文案)，两者恰有一个不为 None。

    序号与前缀都只在当前用户自己的（未归档）会话里解析：找不到就说没找到，不透露别人的会话是否存在，
    也不透露已归档的会话是否存在。文案由 /switch 原样沿用过来，三个命令必须逐字一致。
    """
    if arg.isdigit():
        # 序号与 /sessions 的顺序一致：它们都是同一个“最近更新”排序的前缀
        infos = await asyncio.to_thread(store.list_sessions, _SESSIONS_CMD_MAX, user_id=uid)
        idx = int(arg)
        if 1 <= idx <= len(infos):
            return infos[idx - 1], None
    try:
        target = await asyncio.to_thread(store.resolve_session, arg, user_id=uid)
    except ValueError as e:
        return None, f"{e}，请多写几位 id 前缀。"
    if target is None:
        return None, f"没有找到会话「{arg}」，用 /sessions 查看列表。"
    return target, None


async def _cmd_switch(arg: str, turn_start: float, identity: Identity) -> ChatReply:
    uid = identity.user_id
    store = session_store.get_store()
    arg = arg.strip()
    if not arg:
        return _command_reply("用法：/switch <序号或id前缀>（先用 /sessions 查看列表）。", turn_start)

    target, err = await _resolve_user_session(store, uid, arg)
    if target is None:
        return _command_reply(err, turn_start)

    if target.id == store.get_active_session_id(user_id=uid):
        return _command_reply(f"已经在会话 {target.short_id}「{target.title or '（无标题）'}」里了。", turn_start)

    store.set_active_session(target.id, user_id=uid)
    msg = f"已切换到会话 {target.short_id}「{target.title or '（无标题）'}」（{target.turns}轮）。"
    state = await _agent_for(uid).aget_state(_state_config(target.id))
    if hitl.has_pending_interrupts(state):
        msg += "\n该会话有待授权的操作：\n\n" + hitl.format_hitl_warning(state)
        return _command_reply(msg, turn_start, awaiting=True)
    return _command_reply(msg, turn_start)


_ARCHIVE_USAGE = "用法：/archive [序号或id前缀]"


_EXPORT_USAGE = "用法：/export [序号或id前缀]（仅支持导出 Markdown）"


async def _target_or_active(store, uid: str, arg: str):
    """/archive /export 的目标：给了参数就按 _resolve_user_session 解析；不给就是当前活动会话。返回 (会话, 错误文案)。"""
    if arg:
        return await _resolve_user_session(store, uid, arg)
    sid = await asyncio.to_thread(store.get_active_session_id, user_id=uid)
    target = await asyncio.to_thread(store.get_session, sid, user_id=uid)
    if target is None:  # 刚取到的活动会话马上又不见了（竞态）：同样说没找到
        return None, f"没有找到会话「{sid[:8]}」，用 /sessions 查看列表。"
    return target, None


async def _cleanup_session_resources(sid: str, identity: Identity) -> None:
    """归档之后释放这个会话的重资源。尽力而为、永不抛：每一步独立 try/except，失败只打印一行警告，不改变归档结果。

    - 该会话在进程内存里的用户图片（image_stash）；
    - checkpoint 线程（连带挂起的 HITL 中断）；turn_state 已由 archive_session 在同一个事务里清掉，这里不再重复；
    - desktop 下的 owner：只清该会话的宿主机 inbox；
    - 其余（member，以及 cloud 下的 owner）：终止这个 (用户, 会话) 的云端沙箱；
    - 不重置本机 Docker 沙箱：它是进程级全局的，不属于任何会话（README 已知限制 16：/new、/switch 不动它，归档同理）。
    """
    uid = identity.user_id
    image_stash.clear_session(sid)  # 进程内存里的用户图片：同步、不会失败
    if chat_state._checkpointer is not None:
        try:
            await chat_state._checkpointer.adelete_thread(sid)
        except Exception as e:
            logger.warning(f"⚠️ 警告：清理会话 checkpoint 失败 (非致命): {type(e).__name__}")
    if identity.is_owner and not config.is_cloud_mode():
        try:
            await asyncio.to_thread(file_staging.clear_session_inbox, sid)
        except Exception as e:
            logger.warning(f"⚠️ 警告：清理会话 inbox 失败 (非致命): {type(e).__name__}")
    else:
        try:
            await asyncio.to_thread(modal_sandbox.reset_session, uid, sid)
        except Exception as e:
            logger.warning(f"⚠️ 警告：云端沙箱重置失败 (非致命): {e}", exc_info=True)


async def _cmd_archive(arg: str, turn_start: float, identity: Identity) -> ChatReply:
    """/archive [序号|id前缀]：软删除（不带参数 = 当前活动会话），不二次确认。

    先归档（落库）再清理资源。归档的是活动会话时自动回落到最近的未归档会话（没有就新建默认会话）；
    回落到的会话有待授权操作时，要像 /switch 一样附上授权提示并 awaiting=True，否则用户下一条普通消息会被“请回复 Y/N”拦住。
    """
    uid = identity.user_id
    store = session_store.get_store()
    arg = arg.strip()
    if len(arg.split()) > 1:
        return _command_reply(_ARCHIVE_USAGE, turn_start)
    target, err = await _target_or_active(store, uid, arg)
    if target is None:
        return _command_reply(err, turn_start)

    active_id = await asyncio.to_thread(store.get_active_session_id, user_id=uid)
    was_active = target.id == active_id
    unarchived = await asyncio.to_thread(store.count_sessions, user_id=uid, archived=False)
    has_fallback = unarchived > 1  # 除了它自己，还有别的未归档会话可以回落
    try:
        pending = await _has_pending_approval(target.id, uid)
    except Exception as e:
        logger.warning(f"⚠️ [/archive] 读取会话授权状态失败 (非致命): {type(e).__name__}")
        pending = False

    ok = await asyncio.to_thread(store.archive_session, target.id, user_id=uid)
    if not ok:  # 竞态：刚解析到它，转眼就被归档 / 删除了
        return _command_reply(f"没有找到会话「{arg or target.short_id}」，用 /sessions 查看列表。", turn_start)
    await _cleanup_session_resources(target.id, identity)

    msg = f"已归档会话 {target.short_id}「{target.title or '（无标题）'}」（{target.turns}轮）。"
    hitl_text = ""
    if was_active:
        new_sid = await asyncio.to_thread(
            store.get_active_session_id, user_id=uid
        )  # 自动回落；没有别的会话就新建默认会话
        new_info = await asyncio.to_thread(store.get_session, new_sid, user_id=uid)
        if has_fallback and new_info is not None:
            msg += f"已自动切换到会话 {new_info.short_id}「{new_info.title or '（无标题）'}」（{new_info.turns}轮）。"
        else:
            msg += f"已自动新建空会话 {new_sid[:8]}。"
        try:
            state = await _agent_for(uid).aget_state(_state_config(new_sid))
            if hitl.has_pending_interrupts(state):
                hitl_text = "\n该会话有待授权的操作：\n\n" + hitl.format_hitl_warning(state)
        except Exception as e:
            logger.warning(f"⚠️ 警告：读取新活动会话的授权状态失败 (非致命): {type(e).__name__}")
    else:
        active_info = await asyncio.to_thread(store.get_session, active_id, user_id=uid)
        msg += f"当前仍在会话 {active_id[:8]}「{(active_info.title if active_info is not None else '') or '（无标题）'}」里。"
    if pending:
        msg += "该会话有未处理的授权请求，已随归档丢弃。"
    msg += "归档后在聊天里无法再查看或恢复。"
    if not identity.is_owner:
        msg += "记录不会被彻底删除，需要彻底删除请联系管理员。"
    return _command_reply(msg + hitl_text, turn_start, awaiting=bool(hitl_text))


async def _cmd_export(arg: str, turn_start: float, identity: Identity) -> ChatReply:
    """/export [序号|id前缀]：把会话渲染成精简 Markdown 作为文件发出（不带参数 = 当前活动会话）。

    纯读操作：不写事件、不改 updated_at、不动活动会话，也不调用任何 LLM（纯代码从事件日志渲染）。
    回复文字里不放文件名：.md 是合法顶级域名，QQ 可能把它当成域名而整条拒收（README 已知限制 15 的同类问题）。
    """
    uid = identity.user_id
    store = session_store.get_store()
    arg = arg.strip()
    if len(arg.split()) > 1:
        return _command_reply(_EXPORT_USAGE, turn_start)
    target, err = await _target_or_active(store, uid, arg)
    if target is None:
        return _command_reply(err, turn_start)

    events = await asyncio.to_thread(session_log.collect_export_events, store, target.id)
    if not session_log.has_exportable_content(events):
        return _command_reply(f"会话 {target.short_id} 暂无可导出的对话记录。", turn_start)
    data = await asyncio.to_thread(lambda: session_log.render_session_markdown(target, events).encode("utf-8"))
    limit = config.SESSION_EXPORT_MAX_BYTES
    if len(data) > limit:
        msg = f"会话 {target.short_id} 的导出内容有 {format_file_size(len(data))}，超过 {format_file_size(limit)} 的上限，没有发送。"
        if identity.is_owner:
            msg += "可调大 SESSION_EXPORT_MAX_BYTES。"
        return _command_reply(msg, turn_start)
    msg = f"已导出会话 {target.short_id}「{target.title or '（无标题）'}」（共 {target.turns} 轮），正在发送文件。"
    return _command_reply(msg, turn_start, files=[OutgoingFile(session_log.make_export_filename(target), data)])


def _cmd_whoami(turn_start: float, identity: Identity) -> ChatReply:
    """所有人可用的纯文本自查：平台 ID（拿去写 OWNER_USER_IDS）、内部 ID、身份、CodeAgent 后端。
    cloud 下后端对所有人都是云端沙箱（或未启用），并多一行部署形态；desktop 的输出不变。"""
    cloud = config.is_cloud_mode()
    if cloud:
        backend = "云端沙箱（Modal）" if chat_state._member_code_enabled else "未启用"
    else:
        backend = (
            "本机 Docker"
            if identity.is_owner
            else ("云端沙箱（Modal）" if chat_state._member_code_enabled else "未启用")
        )
    msg = (
        f"平台 ID：{identity.raw_id}\n"
        f"内部 ID：{identity.user_id}\n"
        f"身份：{'管理员' if identity.is_owner else '成员'}\n"
        f"CodeAgent 后端：{backend}"
    )
    if cloud:
        msg += "\n部署形态：cloud"
    return _command_reply(msg, turn_start)


def _cmd_web(arg: str, turn_start: float, identity: Identity) -> ChatReply:
    """/web 获取一次性网页登录码，/web off 撤销当前身份的全部网页登录会话。"""
    if web_auth.is_cli_raw_id(identity.raw_id):
        return _command_reply("命令行里不需要网页登录。", turn_start)
    if not config.WEB_ENABLED or not config.is_cloud_mode():
        return _command_reply("网页入口未开启。", turn_start)
    sub = arg.strip().lower()
    if sub == "off":
        web_auth.revoke_user_sessions(identity.raw_id)
        return _command_reply("已退出该账号的所有网页登录。", turn_start)
    if sub:
        return _command_reply("用法：/web 获取登录码，/web off 退出所有网页登录。", turn_start)
    code = web_auth.issue_login_code(identity.raw_id)
    minutes = web_auth.CODE_TTL_SECONDS // 60
    msg = f"网页登录码：{code}\n有效期 {minutes} 分钟，只能使用一次。\n只能自己用，别发给别人。\n如需退出所有网页登录，可发送 /web off。"
    return _command_reply(msg, turn_start)


def _resolve_user_ref(store, ref: str):
    """/label /block /unblock 的目标：序号（与 /users 一致）或 user_id 前缀。返回 (用户, 错误文案)。"""
    ref = ref.strip()
    if ref.isdigit():
        users = store.list_users()
        idx = int(ref)
        if 1 <= idx <= len(users):
            return users[idx - 1], None
    try:
        user = store.resolve_user(ref)
    except ValueError as e:
        return None, f"{e}，请多写几位 id 前缀。"
    if user is None:
        return None, f"没有找到用户「{ref}」，用 /users 查看列表。"
    return user, None


def _user_display(user) -> str:
    return f"{user.label}（{user.user_id[:8]}）" if user.label else user.user_id[:8]


def _cmd_users(turn_start: float) -> ChatReply:
    store = session_store.get_store()
    users = store.list_users()
    if not users:
        return _command_reply("还没有任何用户记录。", turn_start)
    now = time.time()
    lines = []
    for i, u in enumerate(users, 1):
        sessions = store.count_sessions(user_id=u.user_id, archived=False)
        archived = store.count_sessions(user_id=u.user_id, archived=True)
        lines.append(
            f"{i}. {u.label or '（无备注）'} | {u.user_id[:8]} | 最后活跃 {session_log.format_relative_time(u.last_seen, now)}"
            f" | {sessions} 个会话"
            + (f"（另有 {archived} 个已归档）" if archived else "")
            + (" [已封禁]" if u.blocked else "")
        )
    msg = (
        "用户列表：\n"
        + "\n".join(lines)
        + "\n用 /label <序号|id前缀> <备注> 加备注，/block 或 /unblock <序号|id前缀> 封禁 / 解封。"
    )
    return _command_reply(msg, turn_start)


def _cmd_label(arg: str, turn_start: float) -> ChatReply:
    parts = arg.strip().split(None, 1)
    if not parts:
        return _command_reply("用法：/label <序号|id前缀> <备注>（备注留空会清除）。", turn_start)
    store = session_store.get_store()
    user, err = _resolve_user_ref(store, parts[0])
    if user is None:
        return _command_reply(err, turn_start)
    label = parts[1] if len(parts) > 1 else ""
    store.set_user_label(user.user_id, label)
    saved = store.get_user(user.user_id)
    return _command_reply(
        f"已给 {user.user_id[:8]} 设置备注「{saved.label}」。"
        if saved is not None and saved.label
        else f"已清除 {user.user_id[:8]} 的备注。",
        turn_start,
    )
