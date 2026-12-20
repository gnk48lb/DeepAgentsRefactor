import asyncio
import base64
import functools
import io
import logging
import time
import zipfile

from nonebot import get_driver, on_message
from nonebot.adapters.qq import Bot as QQBot
from nonebot.adapters.qq import exception as qq_exc
from nonebot.adapters.qq.event import C2CMessageCreateEvent, MessageEvent
from nonebot.adapters.qq.message import Message, MessageSegment
from nonebot.adapters.qq.models import Media
from nonebot.drivers import Request
from nonebot.exception import FinishedException
from nonebot.matcher import Matcher

from app import config
from app.services import chat_service, scheduler_service
from app.utils.files import defang_file_names, incoming_files_from_attachments
from app.utils.identity import resolve_platform_user
from app.utils.logctx import log_scope, new_turn_id
from app.utils.text import URL_REGEX, defang_urls

# 显式取名：生产里 __name__ 就是 plugins.chat，但测试用 spec_from_file_location 以别的模块名加载本文件，
# 用 __name__ 会落到项目 logger 根集合之外（测试支撑 handler 收不到、文件里也会被第三方过滤器挡掉 INFO）
logger = logging.getLogger("plugins.chat")


def _strip_urls(text: str) -> str:
    """对文本中的显式 URL 进行脱敏替换，避免 QQ 官方平台因域名白名单拒收消息"""
    if not text:
        return text
    return URL_REGEX.sub("（链接已省略）", text)


driver = get_driver()

# 同类“被忽略”的日志限频：群聊 / 频道消息可能很多，每类每 60 秒最多打一行，别刷屏
_IGNORED_LOG_INTERVAL = 60.0
_last_ignored_log: dict[str, float] = {}


def _log_ignored(kind: str, message: str) -> None:
    now = time.monotonic()
    last = _last_ignored_log.get(kind)
    if last is not None and now - last < _IGNORED_LOG_INTERVAL:
        return
    _last_ignored_log[kind] = now
    logger.info(message)


def _make_image_segment(url: str) -> MessageSegment:
    """
    智能图片 Segment 工厂函数。
    - 如果 url 是 data URI（base64 内嵌图片），解码为 bytes 并使用 file_image()。
    - 否则直接使用 image() 发送普通 URL。
    """
    if url.startswith("data:"):
        try:
            header, b64data = url.split(",", 1)
            img_bytes = base64.b64decode(b64data)
            return MessageSegment.file_image(img_bytes)
        except Exception as e:
            logger.warning(f"[WARN] _make_image_segment 解码失败: {e}", exc_info=True)
            return MessageSegment.text("[图片发送失败]")
    return MessageSegment.image(url)


# ── 主动推送（定时任务到点后由 scheduler_service 调用）──
# 错误码表：ActionFailed.code -> PushError.kind。“来源”是依据，“实测”指 tests/live_qq_push.py 在真机上是否触发过：
# 2026-11-26 的第一轮真机探针里，无 msg_id 的主动文本能发出，没有触发过下面任何一个错误码，所以全部是平台文档的说法、未实测；
# 用户关闭“允许主动发送消息”之后的错误码那一项（用例 ⑥）那次也没量到（发送仍然成功），permanent 组仍是文档值。
_PUSH_CODE_KINDS = {
    40034105: "permanent",  # 无主动消息权限                来源：平台文档    实测：否
    40054013: "permanent",  # 用户拒绝接收                  来源：平台文档    实测：否
    40034100: "transient",  # 频率限制                      来源：平台文档    实测：否（连发 8 条没有触发）
    50055001: "transient",  # 服务端要求重试                来源：平台文档    实测：否
    40054016: "transient",  # 机器人离线                    来源：平台文档    实测：否
    40054005: "dedupe",  # 内容重复                      来源：平台文档    实测：否（间隔 1 秒的相同内容没有被去重）
    40054007: "too_long",  # 内容过长                      来源：平台文档    实测：否（4000 字可发）
    40054010: "url_rejected",  # 含不允许的链接                来源：平台文档    实测：否（https 链接与裸域名都没被拒）
}
# 表外的 ActionFailed 一律按 transient 处理（有次数与时间上限）。适配器里另有几类不是 ActionFailed 的情况：
#   AuditException（2xx 且带 audit_id，消息进入审核）、HTTP 201 / 202（适配器统一抛成 ActionFailed）：都按“平台已受理”处理；
#   RateLimitException（429）/ UnauthorizedException（401，适配器已刷新过一次令牌）/ NetworkError / ApiNotAvailable：transient。
_PUSH_LOG_MESSAGE_CHARS = 100


async def _progress_push(openid: str, text: str) -> None:
    """阶段性进度（cloud）：经 _qq_push 主动发一条纯文本，best-effort。
    失败（用户关了“允许主动发送消息”、网络抖动……）由 ProgressChannel 吞掉并熔断本轮，最坏退化为没有进度，绝不影响最终回复；
    不占被动回复的 msg_seq / QQ_PASSIVE_REPLY_LIMIT，所以不会挤掉文件交付名额。"""
    await _qq_push(openid, text)


async def _qq_push(openid: str, text: str) -> None:
    """经 QQ C2C 向用户主动发一条纯文本（不带 msg_id）；失败一律抛 scheduler_service.PushError。

    get_bots 在函数里惰性导入：smoke_multiuser 的桩加载器只替换了 on_message / get_driver。
    文本先过 _strip_urls（主动消息里的链接会被 40054010 拒收）。日志里 openid 只显示前 8 位，不记录正文。"""
    from nonebot import get_bots

    PushError = scheduler_service.PushError
    bot = next((b for b in get_bots().values() if isinstance(b, QQBot)), None)
    if bot is None:
        raise PushError("transient", None, "bot offline")
    tag = openid[:8]

    def scrub(value) -> str:
        return " ".join(str(value or "").replace(openid, tag).split())[:_PUSH_LOG_MESSAGE_CHARS]

    try:
        await bot.send_to_c2c(openid=openid, message=_strip_urls(text))
    except qq_exc.AuditException:
        return  # 进入审核：平台已受理
    except qq_exc.RateLimitException as e:
        logger.warning(f"[plugins.chat] 主动推送被限频 openid={tag} code={e.code}")
        raise PushError("transient", e.code, "rate limited") from None
    except qq_exc.UnauthorizedException:
        logger.warning(f"[plugins.chat] 主动推送未授权（令牌刷新后仍被拒）openid={tag}")
        raise PushError("transient", None, "unauthorized") from None
    except qq_exc.ActionFailed as e:
        if e.status_code in (201, 202):
            return
        logger.warning(
            f"[plugins.chat] 主动推送失败 openid={tag} status={e.status_code} code={e.code} message={scrub(e.message)!r}"
        )
        raise PushError(
            _PUSH_CODE_KINDS.get(e.code, "transient"), e.code, f"status={e.status_code} {scrub(e.message)}"
        ) from None
    except (qq_exc.NetworkError, qq_exc.ApiNotAvailable) as e:
        logger.warning(f"[plugins.chat] 主动推送网络 / 接口不可用 openid={tag} {type(e).__name__}")
        raise PushError("transient", None, type(e).__name__) from None
    except Exception as e:
        logger.warning(f"[plugins.chat] 主动推送异常 openid={tag} {type(e).__name__}")
        raise PushError("transient", None, type(e).__name__) from None


# ── 发文件（/export 的 Markdown）──
# 适配器 nonebot-adapter-qq 1.6.7 的 Bot.post_c2c_files 签名里没有 file_name，MessageSegment.file_file 发出去在 QQ 里会变成无后缀的“未命名”，
# 所以上传要自己发请求。请求体的形状是 tests/live_qq_send_file.py 在 QQ 真机上实测通过的，字段不得改动：
#   POST {api_base}/v2/users/{openid}/files  {"file_type": 4, "file_data": <base64>, "file_name": <含中文的 .md 名>, "srv_send_msg": false}
# 响应里取 file_info，再用 bot.post_c2c_messages(msg_type=7, media=Media(file_info=...)) 发出去。
# 这里依赖适配器的内部接口（Bot._request：加鉴权头、401 时刷新令牌重试一次、把错误映射成 ActionFailed 等；QQMessageEvent._reply_seq），
# 升级适配器前先跑 tests/smoke_session_archive.py 的适配器契约用例。不读取 AppID / Secret / token。
_FILE_UPLOAD_TIMEOUT_SECONDS = 60.0
_EXPORT_FAILED_TEXT = (
    "导出文件发送失败，请稍后重试。"  # 文字里不要出现文件名：.md 是合法顶级域名，可能被当成域名而整条被拒
)

# ── 对话里的文件交付（cloud：CodeAgent 把成品文件发给用户；ChatReply.atomic_files 为 False）──
# 被动回复对同一条入站消息有次数上限（平台文档摘录写 5 次、开源实现按 4 次，取保守的 config.QQ_PASSIVE_REPLY_LIMIT，默认 4），
# 其中 1 次被文字消息占用，所以最多发 QQ_PASSIVE_REPLY_LIMIT - 1 个文件。
_DELIVERY_UPLOAD_TIMEOUT_SECONDS = 90.0  # 真机实测 5 MiB 上传约 5 秒、耗时随体积近似线性；90 秒绰绰有余
_FILE_SEND_INTERVAL_SECONDS = 0.5  # 相邻两条消息的间隔：真机 burst 探针用的就是 0.5 s，1 条文字 + 3 个文件全部成功
_DELIVERY_FAILED_HINT = (
    "有文件没能发送成功，可以稍后让我重新发送。"  # 文字里不得出现任何带后缀的文件名（原因同 _EXPORT_FAILED_TEXT）
)
_ZIP_RETRY_SKIP_STATUS = frozenset({401, 408, 429})  # 鉴权 / 超时 / 限频：打成 zip 也没用


async def _upload_c2c_file(bot: QQBot, openid: str, file, *, timeout: float = _FILE_UPLOAD_TIMEOUT_SECONDS) -> str:
    """把一个 chat_service.OutgoingFile 上传成 QQ 富媒体，返回 file_info；失败抛异常（适配器的 ActionFailed 等原样向上）。"""
    request = Request(
        "POST",
        bot.adapter.get_api_base().joinpath("v2", "users", openid, "files"),
        json={
            "file_type": 4,
            "file_data": base64.b64encode(file.data).decode("ascii"),
            "file_name": file.filename,
            "srv_send_msg": False,
        },
        timeout=timeout,
    )
    resp = await bot._request(request)
    file_info = resp.get("file_info") if isinstance(resp, dict) else None
    if not file_info:
        raise RuntimeError("上传成功但响应里没有 file_info")
    return str(file_info)


def _next_reply_seq(event) -> int:
    """被动回复的 msg_seq：与 Bot.send 对 C2C 事件的做法一致（每发一条先 +1 再用），所以 matcher.send / finish 每调用一次序号就走一步，
    我们自己发的文件消息必须接着同一个计数往下走，否则会和文字消息撞上同一个 msg_seq。属性缺失按 0 起算。"""
    seq = int(getattr(event, "_reply_seq", 0) or 0) + 1
    event._reply_seq = seq
    return seq


def _log_file_error(openid: str, stage: str, exc: BaseException, *, label: str = "导出文件") -> None:
    """日志里 openid 只显示前 8 位；绝不打印令牌、base64 或文件正文：非 ActionFailed 的异常只记类型名。"""
    tag = openid[:8]
    if isinstance(exc, qq_exc.ActionFailed):
        message = " ".join(str(getattr(exc, "message", "") or "").replace(openid, tag).split())[
            :_PUSH_LOG_MESSAGE_CHARS
        ]
        logger.warning(
            f"[plugins.chat] {label}{stage}失败 openid={tag} status={exc.status_code} code={exc.code} message={message!r}"
        )
    else:
        logger.warning(f"[plugins.chat] {label}{stage}失败 openid={tag} {type(exc).__name__}")


def _defang_file_names(text: str, files: list) -> str:
    """把本条回复已交付的文件名脱敏（"." 显示成 "[.]"）：只做这几个精确文件名，不按后缀通配（见 app.utils.files.defang_file_names）。"""
    return defang_file_names(text, [getattr(f, "filename", "") for f in files])


def _zip_retryable(exc: BaseException, file) -> bool:
    """上传失败后值得“打成同名 zip 再试一次”吗（对应：扩展名被平台拒收）：只有 4xx 的 ActionFailed（排除 401 / 408 / 429），
    且原文件不是 zip。5xx（真机实测 8 MiB 的 850012）、超时、网络错误重试既无效又白等 8 - 10 秒，一律不重试。
    HTTP 状态码是 ActionFailed.status_code（response.status_code）；e.code 是响应体里的业务码，不是它。"""
    return (
        isinstance(exc, qq_exc.ActionFailed)
        and 400 <= exc.status_code < 500
        and exc.status_code not in _ZIP_RETRY_SKIP_STATUS
        and not file.filename.lower().endswith(".zip")
    )


def _zipped(file) -> chat_service.OutgoingFile:
    """内存里把文件打成同名 .zip（标准库 zipfile）。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(file.filename, file.data)
    stem = file.filename.rsplit(".", 1)[0] if "." in file.filename else file.filename
    return chat_service.OutgoingFile(f"{stem}.zip", buf.getvalue(), "application/zip")


async def _upload_for_delivery(bot: QQBot, openid: str, file) -> str | None:
    """上传一个待交付的文件：成功返回 file_info；失败返回 None（已记日志）。"""
    try:
        return await _upload_c2c_file(bot, openid, file, timeout=_DELIVERY_UPLOAD_TIMEOUT_SECONDS)
    except Exception as e:
        _log_file_error(openid, "上传", e, label="交付文件")
        if not _zip_retryable(e, file):
            return None
    packed = _zipped(file)
    if len(packed.data) > config.DELIVERY_MAX_FILE_MB * 1024 * 1024:
        logger.warning(f"[plugins.chat] 交付文件打成 zip 后仍超过单文件上限，不重试 openid={openid[:8]}")
        return None
    logger.info(f"[plugins.chat] 交付文件上传被平台拒收，改用 zip 重试一次 openid={openid[:8]}")
    try:
        return await _upload_c2c_file(bot, openid, packed, timeout=_DELIVERY_UPLOAD_TIMEOUT_SECONDS)
    except Exception as e:
        _log_file_error(openid, "zip 重试上传", e, label="交付文件")
        return None


async def _send_delivered_files(
    matcher: Matcher, event: C2CMessageCreateEvent, bot: QQBot | None, files: list, out_msg: Message
) -> None:
    """对话里交付成品文件（atomic_files=False）：能发几个发几个，失败降级、保文字；以 matcher.finish() 收尾。

    1. 只处理前 QQ_PASSIVE_REPLY_LIMIT - 1 个文件（文字消息占 1 次被动回复），多出的计入“没发出”；
    2. 先预上传全部文件（90 秒超时；仅 4xx 且打包后不超限时 zip 重试一次）；
    3. 上传结果已知，失败 / 没发出的说明直接并进文字消息，不额外占一条被动回复；
    4. 先发文字（+ 图）一条，再逐个 msg_type=7 发文件，msg_seq 接着同一个计数，相邻两条间隔 0.5 秒；
       发送阶段个别失败只记日志，被动回复次数还有余量时才补一条通用提示。bot 取不到（None）视为全部上传失败。
    """
    openid = event.author.id
    limit = config.QQ_PASSIVE_REPLY_LIMIT
    sendable = list(files[: max(0, limit - 1)])
    dropped = len(files) - len(sendable)
    infos: list[str] = []
    failed = 0
    if bot is None:
        logger.warning(f"[plugins.chat] 交付文件无法发送：取不到 QQ bot openid={openid[:8]}")
        failed = len(sendable)
    else:
        for file in sendable:
            info = await _upload_for_delivery(bot, openid, file)
            if info is None:
                failed += 1
            else:
                infos.append(info)
    hints = []
    if failed:
        hints.append(_DELIVERY_FAILED_HINT)
    if dropped:
        hints.append(f"另有 {dropped} 个文件超出单次回复能发送的数量，没有发出，可以让我分批再发。")
    msg = out_msg
    if hints:
        msg = out_msg + MessageSegment.text(("\n\n" if len(out_msg) else "") + "\n".join(hints))
    await matcher.send(msg)
    used = 1
    send_failed = False
    for info in infos:
        await asyncio.sleep(_FILE_SEND_INTERVAL_SECONDS)
        used += 1
        try:
            await bot.post_c2c_messages(
                openid=openid, msg_type=7, media=Media(file_info=info), msg_id=event.id, msg_seq=_next_reply_seq(event)
            )
        except Exception as e:
            send_failed = True
            _log_file_error(openid, "发送", e, label="交付文件")
    if send_failed and not failed and used < limit:
        await matcher.send(_DELIVERY_FAILED_HINT)
    await matcher.finish()


async def _send_reply_with_files(
    matcher: Matcher,
    event: C2CMessageCreateEvent,
    bot: QQBot | None,
    files: list,
    out_msg: Message,
    *,
    atomic: bool = True,
) -> None:
    """回复里带文件时的发送流程；以 matcher.finish() 收尾（抛 FinishedException，调用方照常向外抛）。

    atomic=True（/export）：先把所有文件上传拿到 file_info：任一失败只发一条失败提示，不发那条“已导出”的文字；全部成功才先发文字（占 msg_seq 1），
    再逐个用 msg_type=7 发文件，某个文件发送异常则降级为一条失败提示。bot 取不到（None）视为全部上传失败。
    atomic=False（对话里交付的成品）：见 _send_delivered_files。
    """
    if not atomic:
        await _send_delivered_files(matcher, event, bot, files, out_msg)
        return
    openid = event.author.id
    infos: list[str] = []
    ok = bot is not None
    if bot is None:
        logger.warning(f"[plugins.chat] 导出文件无法发送：取不到 QQ bot openid={openid[:8]}")
    else:
        for file in files:
            try:
                infos.append(await _upload_c2c_file(bot, openid, file))
            except Exception as e:
                ok = False
                _log_file_error(openid, "上传", e)
                break
    if not ok or bot is None:
        await matcher.send(_EXPORT_FAILED_TEXT)
        await matcher.finish()
        return
    await matcher.send(out_msg)
    for info in infos:
        try:
            await bot.post_c2c_messages(
                openid=openid, msg_type=7, media=Media(file_info=info), msg_id=event.id, msg_seq=_next_reply_seq(event)
            )
        except Exception as e:
            _log_file_error(openid, "发送", e)
            await matcher.send(_EXPORT_FAILED_TEXT)
    await matcher.finish()


@driver.on_startup
async def init_system():
    """在 NoneBot 启动时初始化 chat_service 服务"""
    try:
        await chat_service.init_service()
    except Exception as e:
        logger.exception(f"[ERROR] chat_service 初始化失败: {e}")
    # 定时任务调度器必须在 init_service 成功之后启动（NoneBot 的 startup 钩子按注册顺序串行）
    if chat_service.is_initialized() and config.SCHEDULER_ENABLED:
        try:
            scheduler_service.start(run_turn=chat_service.run_scheduled_turn, push=_qq_push, cli=False)
        except Exception as e:
            logger.exception(f"[ERROR] 定时任务调度器启动失败: {e}")


@driver.on_shutdown
async def shutdown_system():
    """在 NoneBot 关闭时释放 chat_service 与 MCP 资源"""
    # shutdown 钩子倒序执行：先停调度器（取消在途的定时任务），再关服务
    try:
        await scheduler_service.stop()
    except Exception as e:
        logger.exception(f"[ERROR] 定时任务调度器停止失败: {e}")
    try:
        await chat_service.shutdown_service()
    except Exception as e:
        logger.exception(f"[ERROR] chat_service 关闭失败: {e}")


# 注册事件响应器，接收所有消息事件，再在处理函数里只放行好友私聊（C2C）
chat_matcher = on_message(priority=10, block=False)


@chat_matcher.handle()
async def handle_chat(matcher: Matcher, event: MessageEvent, bot: QQBot | None = None):
    # 只处理好友私聊（C2C）：群 @、频道、频道私信等其他事件一律忽略，只打一行限频日志。
    # 这里用 isinstance 而不是靠类型标注过滤：标注不匹配时 NoneBot 会静默跳过，打不出日志。
    if not isinstance(event, C2CMessageCreateEvent):
        _log_ignored(type(event).__name__, f"[plugins.chat] 忽略非私聊（C2C）事件: {type(event).__name__}")
        return

    if not chat_service.is_initialized():
        await matcher.finish("Agent 系统尚未初始化完成，请稍后再试。")

    # 身份：C2C 事件的 get_user_id() 是 user_openid（只在当前机器人 AppID 范围内有效）。格式不合法就忽略，不进入任何流程。
    raw_id = str(event.get_user_id()).strip()
    try:
        identity = resolve_platform_user(raw_id)
    except ValueError:
        _log_ignored("bad_user_id", f"[plugins.chat] 忽略一条用户 ID 格式不合法的私聊消息（长度 {len(raw_id)}）")
        return

    # 日志上下文：一条入站消息一个 turn；包住解析、回复发送与文件交付（这些在 process_message 之外）
    with log_scope(user_id=identity.user_id, turn=new_turn_id()):
        # 提取消息中的图片和文本。图片收集全部（按 URL 去重保序）：恰好 1 张传 str，2 张及以上传 tuple，没有图传 None；
        # 不给 process_message 加新的关键字（测试里有旧签名的 fake）。图片链接带签名，等同凭证，这里不打印、不记录
        image_urls: list = []
        text_parts = []
        message = event.get_message()

        for msg_seg in message:
            if msg_seg.type in ["image", "attachment"]:
                url = msg_seg.data.get("url")
                if url and url not in image_urls:
                    image_urls.append(url)
            elif msg_seg.type == "text":
                text_parts.append(msg_seg.data.get("text", ""))

        image_url = None if not image_urls else (image_urls[0] if len(image_urls) == 1 else tuple(image_urls))
        raw_text = "".join(text_parts).strip()

        # 文件：QQ 的 file 段只留下载地址（丢了文件名和大小），所以文件名 / 大小取自 event.attachments；
        # 下载地址带签名，等同凭证，这里不打印、不记录。只有确实带文件时才传 files，其余消息的调用与改动前完全一致
        incoming_files = incoming_files_from_attachments(getattr(event, "attachments", None), message)
        kwargs = {"files": incoming_files} if incoming_files else {}

        try:
            progress_token = None
            if config.progress_active():
                # 只在这一次 process_message 期间绑定（contextvars）；process_message 的签名不能改
                progress_token = chat_service.bind_progress_sink(functools.partial(_progress_push, identity.raw_id))
            try:
                reply = await chat_service.process_message(
                    text=raw_text, image_url=image_url, identity=identity, **kwargs
                )
            finally:
                if progress_token is not None:
                    chat_service.reset_progress_sink(progress_token)
            if reply is None:
                return

            if (
                config.WEB_ENABLED
                and config.is_cloud_mode()
                and getattr(reply, "persisted", False)
                and (reply.images or reply.files)
            ):
                try:
                    from app.services import web_chat

                    await web_chat.persist_qq_reply_artifacts(identity.user_id, reply)
                except Exception as e:
                    logger.warning(f"[plugins.chat] 保存 QQ 回合网页产物失败（不影响 QQ 回复）: {type(e).__name__}")

            out_msg = Message()
            if reply.text:
                reply_text = reply.text
                if len(reply_text) > config.QQ_MAX_REPLY_CHARS:
                    reply_text = reply_text[: config.QQ_MAX_REPLY_CHARS] + "\n（内容过长已截断）"
                sanitize = defang_urls if reply.awaiting_approval else _strip_urls
                text = sanitize(reply_text)
                # 对话里交付的文件（不是 /export 的原子回复）：把本条回复已交付的文件名脱敏，正文里的 xx.pdf 可能被当成域名而整条被拒
                if reply.files and not getattr(reply, "atomic_files", True) and config.QQ_FILE_SAFE_NAMES:
                    text = _defang_file_names(text, reply.files)
                out_msg += MessageSegment.text(text)
            for img_item in reply.images:
                url = img_item.get("image_url", {}).get("url", "")
                if url:
                    out_msg += _make_image_segment(url)

            if reply.files:
                await _send_reply_with_files(
                    matcher, event, bot, reply.files, out_msg, atomic=getattr(reply, "atomic_files", True)
                )
                return  # 真实的 matcher.finish 一定抛 FinishedException，走不到这里；防止重复发送
            await matcher.finish(out_msg)

        except FinishedException:
            raise
        except Exception as e:
            logger.exception(f"[plugins.chat] 处理私聊消息出错，已回复兜底文案: {type(e).__name__}")
            await matcher.finish("处理时出了点问题，请稍后再试")
