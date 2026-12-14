"""文件成果交付（仅 cloud）：/work/outputs/ 里哪些文件可以交给用户 (所在层: L0)

规则只在这里写一份：L1 的 modal_sandbox 做单文件判定，L3 的 code_tools 算每轮总量，都用它。
函数在调用时才读 config（DELIVERY_*），测试里临时改 config 立即生效。纯数据与纯函数（扩展名白名单、MIME、文件名脱敏）在 app/utils/files.py。
"""

import re

from app import config
from app.utils.files import DELIVERABLE_EXTS, IMAGE_EXTS, format_file_size, split_suffix

_TEMP_SUFFIXES = frozenset({".tmp", ".part", ".swp", ".crdownload", ".bak"})
_GENERIC_STEM_RE = re.compile(
    r"(?:output|result|results|out|tmp|temp|test|untitled|file|new|final|document|doc|download|export)[-_ ]?\d*"
)


def deliverable_exts() -> frozenset:
    """当前可交付的扩展名：白名单 + DELIVERY_EXTRA_EXTS - DELIVERY_DENY_EXTS，永远不含图片后缀。"""
    return (DELIVERABLE_EXTS | config.DELIVERY_EXTRA_EXTS) - config.DELIVERY_DENY_EXTS - IMAGE_EXTS


def deliverable_skip_reason(rel_path: str, size: int) -> tuple[str, str] | None:
    """判断 /work/outputs/ 下一个新增或改写过的非图片文件能不能交付。rel_path 相对 /work/outputs/。

    返回 None = 可交付；("silent", "") = 静默忽略（隐藏 / 私有 / 临时 / 空文件，不打扰模型）；
    ("note", 说明) = 不交付，说明写给模型看，让它知道原因和办法。
    路径里任何一级以 . / _ / ~$ 开头（如 __pycache__/x.pyc、.cache/y）按私有处理，不给“子目录”说明刷屏。"""
    parts = [p for p in str(rel_path).replace("\\", "/").split("/") if p]
    if not parts:
        return ("silent", "")
    name = parts[-1]
    if any(p.startswith((".", "_", "~$")) for p in parts):
        return ("silent", "")
    if len(parts) > 1:
        return (
            "note",
            f"{rel_path} 在子目录里，没有交付：只交付 /work/outputs/ 顶层的文件，请把成品放到顶层（或打成一个 zip）",
        )
    stem, suffix = split_suffix(name)
    if suffix in _TEMP_SUFFIXES or size <= 0:
        return ("silent", "")
    if suffix not in deliverable_exts():
        return (
            "note",
            (
                f"{name} 的类型（{suffix or '无扩展名'}）不在可交付范围，没有交付（支持文档、表格、PDF、压缩包、文本与代码等）；"
                "需要的话改成 Markdown / Word / Excel / PDF，或打成一个 zip"
            ),
        )
    limit_mb = config.DELIVERY_MAX_FILE_MB
    if size > limit_mb * 1024 * 1024:
        return (
            "note",
            f"{name} 有 {format_file_size(size)}，超过单文件上限 {limit_mb} MB，没有交付；请压缩或拆分（同名覆盖后会重新触发交付）",
        )
    if _GENERIC_STEM_RE.fullmatch(stem.lower()):
        return ("note", f"文件名 {name} 太笼统，没有交付；请改成能表达内容的名字（如 项目方案对比.pdf）后重新生成")
    return None
