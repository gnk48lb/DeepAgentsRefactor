"""用户图片入站：校验、下载、缩放重编码 (所在层: L5)

把用户随消息发来的图片（QQ 的 https 链接，或 CLI 的 data:image/...;base64,... ）变成可以直接发给多模态模型的
data:image/jpeg;base64,... 字符串。每张图都要经过：来源校验 -> 下载（或解码 data URI） -> 按 EXIF 转正 -> 缩放重编码成 JPEG。
data URI 也不原样放行：超大者先按长度挡掉，其余同样走缩放重编码。

下载直接复用 file_staging._download（强制 https、拒 IP / 非 443 / userinfo / 内网、重定向逐跳复验、总期限、
content-length 预检、流式限长、固定中文错误），不复制那份对安全敏感的代码。

任何一张失败，整条消息抛 ImageIntakeError：调用方不写事件、不调模型、不降级。
下载地址带签名参数，等同凭证：错误文案是固定的中文，不含 URL；图片字节与 URL 都不写日志。
"""

import asyncio
import base64
import binascii
import re
import time
from collections.abc import Sequence

from app import config
from app.services import file_staging
from app.utils.images import encode_image_bytes

_DATA_URI_RE = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,(.*)$", re.DOTALL | re.IGNORECASE)
_JPEG_PREFIX = "data:image/jpeg;base64,"
_MB = 1024 * 1024


class ImageIntakeError(Exception):
    """.user_message 是可以直接给用户看的固定中文短句；__str__ 也只返回它（绝不含 URL）。"""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message

    def __str__(self) -> str:
        return self.user_message


def _too_large() -> ImageIntakeError:
    return ImageIntakeError(f"图片超过 {config.QQ_IMAGE_MAX_MB}MB 限制，请压缩后重新发送。")


def _invalid_link() -> ImageIntakeError:
    return ImageIntakeError("图片链接无效，请重新发送。")


def _decode_data_uri(source: str, limit: int) -> bytes:
    m = _DATA_URI_RE.match(source.strip())
    if m is None:
        raise _invalid_link()
    payload = m.group(1)
    if len(payload) > limit // 3 * 4 + 8:          # base64 比原始字节长 4/3；先按长度挡掉超大者再解码
        raise _too_large()
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise _invalid_link() from None
    if not data:
        raise _invalid_link()
    if len(data) > limit:
        raise _too_large()
    return data


async def _download(source: str, limit: int, deadline: float) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ImageIntakeError("下载超时，请重新发送。")
    buf = bytearray()
    try:
        await file_staging._download(source, limit=limit, on_chunk=buf.extend, timeout=remaining, noun="图片")
    except file_staging._TooLarge:
        raise _too_large() from None
    except file_staging.FileStageError as e:
        text = e.user_message
        raise ImageIntakeError(text if text.endswith("。") else text + "。") from None
    return bytes(buf)


async def load_images(image_urls: Sequence[str]) -> list[str]:
    """逐张处理，返回与输入同序的 data:image/jpeg;base64,... 列表。

    张数超过 QQ_IMAGE_MAX_PER_MESSAGE 直接拒绝整条消息（明说，不截断）；整条消息共用一个总下载期限
    QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS（每张用剩余时间）。失败抛 ImageIntakeError。
    """
    sources = list(image_urls)
    if len(sources) > config.QQ_IMAGE_MAX_PER_MESSAGE:
        raise ImageIntakeError(f"一次最多发送 {config.QQ_IMAGE_MAX_PER_MESSAGE} 张图片，请分开发送。")
    limit = config.QQ_IMAGE_MAX_MB * _MB
    deadline = time.monotonic() + config.QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS
    out: list[str] = []
    for source in sources:
        if not isinstance(source, str) or not source.strip():
            raise _invalid_link()
        if source.lstrip()[:5].lower() == "data:":
            raw = _decode_data_uri(source, limit)
        else:
            raw = await _download(source, limit, deadline)
        b64 = await asyncio.to_thread(
            encode_image_bytes,
            raw,
            max_side=config.VISION_IMAGE_MAX_SIDE,
            quality=config.VISION_IMAGE_QUALITY,
            respect_exif=True,
        )
        if b64 is None:
            raise ImageIntakeError("图片格式无法解析或分辨率过高，请换一张再试。")
        out.append(_JPEG_PREFIX + b64)
    return out
