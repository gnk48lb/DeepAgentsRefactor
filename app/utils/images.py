"""图像压缩与格式探测工具 (L0)"""

import base64
import logging
from io import BytesIO

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


def compress_image_to_base64(image_path: str, max_size=(1024, 1024), quality=80) -> str:
    """压缩图片并转换为 base64"""
    img: Image.Image  # with 拿到的是 ImageFile，下面会换成 convert() 返回的 Image：先声明成基类
    try:
        with Image.open(image_path) as img:
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            img.thumbnail(max_size, Image.Resampling.LANCZOS)
            buffered = BytesIO()
            img.save(buffered, format="JPEG", quality=quality)
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
    except Exception as e:
        logger.exception(f"Error compressing image {image_path}: {e}")
        return ""


def encode_image_bytes(
    data: bytes,
    *,
    max_side: int,
    quality: int,
    max_pixels: int = 40_000_000,
    respect_exif: bool = False,
) -> str | None:
    """对传入的图片原始字节进行尺寸校验、RGB 转换、LANCZOS 缩放，并输出 JPEG base64 字符串（不带 data: 前缀）。

    若图片解析失败或像素数 (宽 * 高) 超过 max_pixels，返回 None。
    respect_exif=True 时按 EXIF 方向标记转正（手机竖拍照片）；默认关闭，沙箱等既有调用方的输出不变。
    """
    img: Image.Image  # 同上
    try:
        with Image.open(BytesIO(data)) as img:
            width, height = img.size
            if width * height > max_pixels:
                return None
            if respect_exif:
                img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                converted = img.convert("RGBA")
                bg.paste(converted, mask=converted.split()[3])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buffered = BytesIO()
            img.save(buffered, format="JPEG", quality=quality)
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
    except Exception as e:
        logger.exception(f"Error encoding image bytes: {e}")
        return None


def guess_mime_type(data: bytes, default: str = "image/jpeg") -> str:
    """根据字节头判断图片的 MIME 类型"""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    elif data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    elif data.startswith(b"GIF8"):
        return "image/gif"
    elif data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP":
        return "image/webp"
    return default


def sniff_safe_image_mime(data: bytes) -> str | None:
    """严格按魔数嗅探可安全内联展示的图片 MIME（无兜底回落）。

    仅接受 PNG / JPEG / GIF / WEBP 完整魔数签名；SVG、HTML、PDF、伪装扩展名或截断数据一律返回 None。
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None
