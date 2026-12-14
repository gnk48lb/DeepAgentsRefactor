#!/usr/bin/env python3
"""PDF 工具箱（基于 pymupdf（import pymupdf）+ Pillow）：信息、合并、拆分、抽页、删页、旋转、水印、压缩、转逐页图、转 Markdown。

用法：python /opt/delivery/pdftool.py <子命令> ...      各子命令的参数用 <子命令> --help 看
    info FILE                                     页数、是否加密、哪些页没有文本层、体积
    merge A.pdf B.pdf ... [--name N]
    split FILE (--every N | --ranges "1-3,4-6")   产物 > 3 个时自动打 <name>_split.zip，零散部分留在 /work/tmp
    extract FILE --pages "1-3,7"                  按给出的顺序抽取
    delete FILE --pages "2,5-6"
    rotate FILE --angle 90|180|270 [--pages ...]
    watermark FILE --text "机密" [--opacity 0.15] [--angle 45] [--size 48] [--tile]
    compress FILE [--level 1|2|3]                 尽力而为：不保证达到某个目标体积，JSON 里如实给前后字节数
    to-images FILE [--pages ...] [--dpi 144] [--fmt jpg|png]   ≤ 4 页：图片直接放 /work/outputs；> 4 页：图放 /work/tmp 并打 <name>_pages.zip
    to-md FILE [--pages ...]                      pymupdf4llm，默认不导出图片；默认写到 /work/tmp，给路径与前 40 行预览

页码一律从 1 起；范围写法：1-3,5,8-（8 到最后一页）、-4（前 4 页）、N（单页）。
加密 PDF 退出码 3（不支持输入密码或去除密码）；疑似扫描件（to-md 抽不出文本）退出码 4（没有 OCR）。
所有会产生 PDF 的子命令结束前都会回读校验（能打开、页数对）。成品先写到 /work/tmp，成功后 os.replace 过去。
成功时 stdout 只有一行 JSON：{"ok": true, "outputs": [{"path", "bytes"}], "warnings": [...], ...}；失败时 {"ok": false, "error": "中文说明"}。
"""

import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

# ── 各脚本共用的一小段：脚本要单独随镜像分发，所以刻意在每个文件里各放一份（改动时 4 个脚本同步）──
TMP_DIR = os.environ.get("DELIVERY_TMP_DIR", "/work/tmp")
OUT_DIR = os.environ.get("DELIVERY_OUT_DIR", "/work/outputs")
MAX_LIST = 50


class ToolError(Exception):
    """可预期的失败：message 是给模型看的中文说明，code 是退出码。"""

    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def cap_list(items, limit=MAX_LIST):
    """stdout 会被截断到约 8000 字符：列表超过 limit 项只留前 limit 项，并返回一句说明（没超则为 None）。"""
    if len(items) <= limit:
        return list(items), None
    return list(items[:limit]), f"共 {len(items)} 项，只列出前 {limit} 项"


def publish(src, dest):
    """成品原子落盘：同一文件系统直接 os.replace；跨文件系统先拷成 dest.part 再 replace（.part 后缀不会被当成品交付）。"""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    try:
        os.replace(src, dest)
    except OSError:
        part = dest + ".part"
        shutil.copyfile(src, part)
        os.replace(part, dest)
        try:
            os.unlink(src)
        except OSError:
            pass


# ── 常量 ──
EXIT_ENCRYPTED = 3
EXIT_SCANNED = 4
MAX_IMAGES_INLINE = 4  # to-images：不超过这个页数直接发图，超过就打 zip
MAX_SPLIT_INLINE = 3  # split：不超过这个份数直接发 PDF，超过就打 zip
MAX_SPLIT_PARTS = 200
MAX_IMAGE_PIXELS = 40_000_000  # 与图片管线的总像素上限一致，超了自动降 dpi
WATERMARK_SCALE = 3  # 水印 PNG 按 3 像素 / pt 渲染，缩小到页面上才清晰
SCANNED_CHARS_PER_PAGE = 15  # 平均每页抽出的字数低于它，按“没有文本层”处理
_CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]")

_RANGE_TRANSLATE = str.maketrans(
    {
        "，": ",",
        "、": ",",
        "；": ",",
        ";": ",",
        "－": "-",
        "–": "-",
        "—": "-",
        "~": "-",
        "～": "-",
        "至": "-",
        "到": "-",
    }
)
_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
)


# ── 页码范围 ──
def parse_pages(spec, total):
    """'1-3,5,8-' / '-4' / 'N' → 0 起的页下标列表：保持书写顺序、去重；越界给出合法范围。"""
    if total < 1:
        raise ToolError("这个 PDF 没有页面")
    text = (spec or "").translate(_RANGE_TRANSLATE).replace(" ", "")
    parts = [p for p in text.split(",") if p]
    if not parts:
        raise ToolError(f"页码范围是空的；写法如 1-3,5,8-（页码从 1 起，这份 PDF 共 {total} 页）")
    result, seen = [], set()
    for part in parts:
        match = re.fullmatch(r"(\d*)-(\d*)", part)
        if match and (match.group(1) or match.group(2)):
            lo = int(match.group(1)) if match.group(1) else 1
            hi = int(match.group(2)) if match.group(2) else total
        elif part.isdigit():
            lo = hi = int(part)
        else:
            raise ToolError(f"页码范围里的“{part}”看不懂；写法如 1-3,5,8-（页码从 1 起，这份 PDF 共 {total} 页）")
        for number in (lo, hi):
            if number < 1 or number > total:
                raise ToolError(f"页码 {number} 超出范围：这份 PDF 共 {total} 页，合法范围是 1-{total}")
        if lo > hi:
            raise ToolError(f"范围“{part}”的起止颠倒了")
        for index in range(lo - 1, hi):
            if index not in seen:
                seen.add(index)
                result.append(index)
    return result


def format_pages(indices):
    """0 起的下标列表 → '1-3,7' 这种 1 起的紧凑写法。"""
    runs, start, prev = [], None, None
    for index in sorted(set(indices)):
        if start is None:
            start = prev = index
        elif index == prev + 1:
            prev = index
        else:
            runs.append((start, prev))
            start = prev = index
    if start is not None:
        runs.append((start, prev))
    return ",".join(str(a + 1) if a == b else f"{a + 1}-{b + 1}" for a, b in runs)


# ── 打开与校验 ──
def _fitz():
    """pymupdf 模块。优先 import pymupdf（1.28 起 import fitz 会打印弃用警告），老版本回退 fitz。"""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError:
            raise ToolError("缺少 pymupdf，PDF 工具不可用。")
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    return fitz


def clean_name(name):
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
    for ext in (".pdf", ".zip", ".md", ".jpg", ".png"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)].rstrip(" .")
    return name or "document"


def stem_of(path):
    return clean_name(os.path.splitext(os.path.basename(path))[0])


def open_pdf(path, for_write=False):
    """打开 PDF 并做基本校验。需要密码的一律退出码 3；要改写的 PDF 若带权限加密（限制编辑）也不处理。"""
    fitz = _fitz()
    if not os.path.isfile(path):
        raise ToolError(f"找不到文件：{path}")
    try:
        doc = fitz.open(path)
    except Exception as e:
        raise ToolError(f"无法打开 PDF（文件可能已损坏，或者不是 PDF）：{type(e).__name__}")
    if doc.needs_pass:
        doc.close()
        raise ToolError("PDF 已加密，需要密码；本工具不支持输入密码，也不会去除密码。", EXIT_ENCRYPTED)
    if not doc.is_pdf:
        doc.close()
        raise ToolError(f"{os.path.basename(path)} 不是 PDF 文件。")
    if for_write and doc.is_encrypted:
        doc.close()
        raise ToolError(
            "PDF 带有权限加密（限制编辑），本工具不修改这类文件；可以改用“转逐页图片”或“转 Markdown”。", EXIT_ENCRYPTED
        )
    if doc.page_count < 1:
        doc.close()
        raise ToolError("这个 PDF 没有页面。")
    return doc


def verify_pdf(path, expected_pages=None):
    """成品回读校验：能打开、页数合理。"""
    fitz = _fitz()
    try:
        with fitz.open(path) as doc:
            pages = doc.page_count
    except Exception as e:
        raise ToolError(f"生成的 PDF 回读校验失败（{type(e).__name__}），已放弃交付。")
    if pages < 1 or (expected_pages is not None and pages != expected_pages):
        raise ToolError(f"生成的 PDF 页数不对（期望 {expected_pages}，实际 {pages}），已放弃交付。")
    return pages


def save_pdf(doc, path, **kwargs):
    doc.save(path, garbage=3, deflate=True, **kwargs)


def new_workdir():
    os.makedirs(TMP_DIR, exist_ok=True)
    return tempfile.mkdtemp(prefix="pdftool_", dir=TMP_DIR)


def finish(outputs, warnings=(), **extra):
    listed, note = cap_list(outputs)
    result = {"ok": True, "outputs": listed, "warnings": list(warnings), **extra}
    if note:
        result["outputs_note"] = note
    emit(result)
    return 0


def deliver(tmp_path, out_dir, filename):
    """把 tmp_path 落盘到 out_dir/filename，返回输出条目。"""
    dest = os.path.join(out_dir, filename)
    size = os.path.getsize(tmp_path)
    publish(tmp_path, dest)
    return {"path": dest, "bytes": size}


def make_zip(files, zip_path):
    """files: [(磁盘路径, 包内文件名)]；原子写。"""
    tmp = zip_path + ".part"
    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, arcname in files:
            zf.write(path, arcname)
    os.replace(tmp, zip_path)


# ── 子命令 ──
def cmd_info(args):
    doc = open_pdf(args.file)
    try:
        without_text = [i for i in range(doc.page_count) if not doc[i].get_text("text").strip()]
        first = doc[0].rect
        listed, note = cap_list([i + 1 for i in without_text])
        extra = {
            "pages": doc.page_count,
            "encrypted": bool(doc.is_encrypted),
            "bytes": os.path.getsize(args.file),
            "pages_without_text": listed,
            "page_size_pt": [round(first.width), round(first.height)],
            "scanned_like": len(without_text) == doc.page_count,
        }
        if note:
            extra["pages_without_text_note"] = note
        title = (doc.metadata or {}).get("title")
        if title:
            extra["title"] = title[:100]
    finally:
        doc.close()
    return finish([], **extra)


def cmd_merge(args):
    fitz = _fitz()
    if len(args.files) < 2:
        raise ToolError("合并至少需要两个 PDF。")
    work = new_workdir()
    try:
        merged = fitz.open()
        total = 0
        for path in args.files:
            with open_pdf(path, for_write=True) as src:
                merged.insert_pdf(src)
                total += src.page_count
        tmp = os.path.join(work, "merged.pdf")
        save_pdf(merged, tmp)
        merged.close()
        verify_pdf(tmp, total)
        name = clean_name(args.name) if args.name else stem_of(args.files[0]) + "_合并"
        out = deliver(tmp, args.out_dir, name + ".pdf")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return finish([{**out, "pages": total}], pages=total)


def _write_subset(doc, indices, tmp):
    """把 indices 指定的页按顺序存成新 PDF（doc 只在内存里被改，不动原文件）。"""
    doc.select(indices)
    save_pdf(doc, tmp)


def cmd_extract(args):
    doc = open_pdf(args.file, for_write=True)
    work = new_workdir()
    try:
        indices = parse_pages(args.pages, doc.page_count)
        tmp = os.path.join(work, "extract.pdf")
        _write_subset(doc, indices, tmp)
        verify_pdf(tmp, len(indices))
        name = clean_name(args.name) if args.name else stem_of(args.file) + "_摘录"
        out = deliver(tmp, args.out_dir, name + ".pdf")
    finally:
        doc.close()
        shutil.rmtree(work, ignore_errors=True)
    return finish([{**out, "pages": len(indices)}], pages=len(indices), kept=format_pages(indices))


def cmd_delete(args):
    doc = open_pdf(args.file, for_write=True)
    work = new_workdir()
    try:
        removed = set(parse_pages(args.pages, doc.page_count))
        keep = [i for i in range(doc.page_count) if i not in removed]
        if not keep:
            raise ToolError("不能删除全部页面，至少要保留一页。")
        tmp = os.path.join(work, "delete.pdf")
        _write_subset(doc, keep, tmp)
        verify_pdf(tmp, len(keep))
        name = clean_name(args.name) if args.name else stem_of(args.file) + "_删页后"
        out = deliver(tmp, args.out_dir, name + ".pdf")
    finally:
        doc.close()
        shutil.rmtree(work, ignore_errors=True)
    return finish([{**out, "pages": len(keep)}], pages=len(keep), removed=format_pages(removed))


def cmd_rotate(args):
    doc = open_pdf(args.file, for_write=True)
    work = new_workdir()
    try:
        total = doc.page_count
        indices = parse_pages(args.pages, total) if args.pages else list(range(total))
        for index in indices:
            page = doc[index]
            page.set_rotation((page.rotation + args.angle) % 360)
        tmp = os.path.join(work, "rotate.pdf")
        save_pdf(doc, tmp)
        verify_pdf(tmp, total)
        name = clean_name(args.name) if args.name else stem_of(args.file) + "_旋转后"
        out = deliver(tmp, args.out_dir, name + ".pdf")
    finally:
        doc.close()
        shutil.rmtree(work, ignore_errors=True)
    return finish([{**out, "pages": total}], pages=total, rotated=format_pages(indices), angle=args.angle)


def cmd_split(args):
    doc = open_pdf(args.file, for_write=True)
    total = doc.page_count
    if args.every is not None:
        if args.every < 1:
            raise ToolError("--every 要大于 0")
        groups = [list(range(a, min(a + args.every, total))) for a in range(0, total, args.every)]
    else:
        groups = []
        for token in args.ranges.translate(_RANGE_TRANSLATE).replace(" ", "").split(","):
            if token:
                groups.append(parse_pages(token, total))
        if not groups:
            raise ToolError('--ranges 是空的；写法如 "1-3,4-6"')
    if len(groups) > MAX_SPLIT_PARTS:
        doc.close()
        raise ToolError(f"拆出的份数太多（{len(groups)} 份，上限 {MAX_SPLIT_PARTS}）。")
    name = clean_name(args.name) if args.name else stem_of(args.file)
    # 零散部分放在 /work/tmp/<name>_parts：份数多时只交付 zip，用户要单个时模型还能从这里取
    parts_dir = os.path.join(TMP_DIR, f"{name}_parts")
    os.makedirs(parts_dir, exist_ok=True)
    fitz = _fitz()
    made = []
    try:
        for indices in groups:
            first, last = indices[0] + 1, indices[-1] + 1
            label = f"第{first}页" if first == last else f"第{first}-{last}页"
            path = os.path.join(parts_dir, f"{name}_{label}.pdf")
            piece = fitz.open()
            for index in indices:
                piece.insert_pdf(doc, from_page=index, to_page=index)
            save_pdf(piece, path + ".part")
            piece.close()
            verify_pdf(path + ".part", len(indices))
            os.replace(path + ".part", path)
            made.append((path, len(indices)))
    finally:
        doc.close()
    warnings = []
    if len(made) <= MAX_SPLIT_INLINE:
        outputs = []
        for path, pages in made:
            outputs.append({**deliver(path, args.out_dir, os.path.basename(path)), "pages": pages})
        return finish(outputs, warnings, parts=len(made))
    zip_path = os.path.join(args.out_dir, f"{name}_split.zip")
    make_zip([(path, os.path.basename(path)) for path, _ in made], zip_path)
    warnings.append(f"拆出 {len(made)} 份，已打成一个 zip 交付；单个文件留在 {parts_dir}")
    return finish(
        [{"path": zip_path, "bytes": os.path.getsize(zip_path)}], warnings, parts=len(made), parts_dir=parts_dir
    )


# —— 水印 ——
def find_cjk_font():
    override = os.environ.get("DELIVERY_FONT")
    candidates = ([override] if override else []) + list(_FONT_CANDIDATES)
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], capture_output=True, timeout=10)
        path = out.stdout.decode("utf-8", "replace").strip()
        if path and os.path.isfile(path):
            return path
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _load_font(path, px):
    from PIL import ImageFont

    if path is None:
        try:
            return ImageFont.load_default(size=px)
        except TypeError:
            return ImageFont.load_default()
    for index in (2, 0):  # Noto Sans CJK 的 .ttc 里第 3 个字形集是简体中文；单字体文件只有 0
        try:
            return ImageFont.truetype(path, px, index=index)
        except OSError:
            continue
    return ImageFont.truetype(path, px)


def render_watermark(text, size_pt, angle, opacity):
    """用 Pillow 把水印文字渲染成透明 PNG（不把 CJK 字体嵌进 PDF，避免体积暴涨）。返回 (PNG 字节, (宽, 高) 像素)。"""
    from PIL import Image, ImageDraw

    font_path = find_cjk_font()
    if font_path is None and _CJK_RE.search(text):
        raise ToolError("沙箱里找不到中文字体，画不出中文水印；可以改用英文 / 数字水印。")
    px = max(8, int(size_pt * WATERMARK_SCALE))
    font = _load_font(font_path, px)
    left, top, right, bottom = ImageDraw.Draw(Image.new("RGBA", (8, 8))).textbbox((0, 0), text, font=font)
    pad = int(px * 0.3)
    canvas = Image.new("RGBA", (right - left + 2 * pad, bottom - top + 2 * pad), (0, 0, 0, 0))
    alpha = max(1, min(255, int(round(opacity * 255))))
    ImageDraw.Draw(canvas).text((pad - left, pad - top), text, font=font, fill=(90, 90, 90, alpha))
    if angle % 360:
        canvas = canvas.rotate(angle, expand=True, resample=Image.BICUBIC)
    buf = io.BytesIO()
    canvas.save(buf, "PNG", optimize=True)
    return buf.getvalue(), canvas.size


def _watermark_centers(page_w, page_h, w, h, tile):
    if not tile:
        return [(page_w / 2, page_h / 2)]
    step_x, step_y = max(w * 1.6, 60), max(h * 2.4, 60)
    centers, row = [], 0
    y = step_y / 2
    while y < page_h and len(centers) < 60:
        x = step_x / 2 + (step_x / 2 if row % 2 else 0)
        while x < page_w and len(centers) < 60:
            centers.append((x, y))
            x += step_x
        y += step_y
        row += 1
    return centers


def apply_watermark(page, png, size_px, tile, xref=0):
    """在一页上叠水印，返回图片的 xref（后面的页复用它，体积不会随页数线性增长）。"""
    fitz = _fitz()
    width_pt, height_pt = size_px[0] / WATERMARK_SCALE, size_px[1] / WATERMARK_SCALE
    visible = page.rect  # 已经包含页面自带的旋转
    fit = min(1.0, visible.width * 0.9 / width_pt, visible.height * 0.9 / height_pt)
    width_pt, height_pt = width_pt * fit, height_pt * fit
    swap = page.rotation in (90, 270)
    for cx, cy in _watermark_centers(visible.width, visible.height, width_pt, height_pt, tile):
        point = fitz.Point(cx, cy) * page.derotation_matrix
        half_w, half_h = (height_pt, width_pt) if swap else (width_pt, height_pt)
        rect = fitz.Rect(point.x - half_w / 2, point.y - half_h / 2, point.x + half_w / 2, point.y + half_h / 2)
        kwargs = {"xref": xref} if xref else {"stream": png}
        xref = page.insert_image(rect, overlay=True, rotate=(-page.rotation) % 360, **kwargs) or xref
    return xref


def cmd_watermark(args):
    text = args.text.replace("\n", " ").strip()
    if not text:
        raise ToolError("水印文字不能为空。")
    if len(text) > 40:
        raise ToolError("水印文字太长（上限 40 个字符）。")
    if not 0.02 <= args.opacity <= 1:
        raise ToolError("--opacity 取值范围是 0.02 到 1。")
    doc = open_pdf(args.file, for_write=True)
    work = new_workdir()
    try:
        png, size_px = render_watermark(text, args.size, args.angle, args.opacity)
        before = os.path.getsize(args.file)
        xref = 0
        total = doc.page_count
        for page in doc:
            xref = apply_watermark(page, png, size_px, args.tile, xref)
        tmp = os.path.join(work, "watermark.pdf")
        save_pdf(doc, tmp)
        verify_pdf(tmp, total)
        name = clean_name(args.name) if args.name else stem_of(args.file) + "_水印"
        out = deliver(tmp, args.out_dir, name + ".pdf")
    finally:
        doc.close()
        shutil.rmtree(work, ignore_errors=True)
    return finish([{**out, "pages": total}], pages=total, before=before, after=out["bytes"])


# —— 压缩 ——
_COMPRESS_LEVELS = {  # level -> (dpi_threshold, dpi_target, JPEG 质量)；1 只做结构优化，不动图片
    2: (150, 120, 75),
    3: (110, 96, 60),
}


def cmd_compress(args):
    doc = open_pdf(args.file, for_write=True)
    work = new_workdir()
    warnings = []
    try:
        before = os.path.getsize(args.file)
        total = doc.page_count
        if args.level >= 2:
            threshold, target, quality = _COMPRESS_LEVELS[args.level]
            if hasattr(doc, "rewrite_images"):
                doc.rewrite_images(dpi_threshold=threshold, dpi_target=target, quality=quality)
            else:
                warnings.append("当前 pymupdf 版本不支持图片降采样，只做了结构优化")
        tmp = os.path.join(work, "compress.pdf")
        doc.save(tmp, garbage=4, deflate=True, deflate_images=True, deflate_fonts=True, clean=True)
        verify_pdf(tmp, total)
        after = os.path.getsize(tmp)
        if after >= before:
            warnings.append(
                f"压缩后没有变小（{before} → {after} 字节），没有生成新文件；这份 PDF 可能已经压缩过，或主要是矢量 / 文字内容。"
            )
            return finish([], warnings, pages=total, before=before, after=after, smaller=False, level=args.level)
        name = clean_name(args.name) if args.name else stem_of(args.file) + "_压缩"
        out = deliver(tmp, args.out_dir, name + ".pdf")
    finally:
        doc.close()
        shutil.rmtree(work, ignore_errors=True)
    return finish(
        [{**out, "pages": total}], warnings, pages=total, before=before, after=after, smaller=True, level=args.level
    )


# —— 转图片与 Markdown ——
def cmd_to_images(args):
    from PIL import Image

    fitz = _fitz()
    doc = open_pdf(args.file)
    name = clean_name(args.name) if args.name else stem_of(args.file)
    ext = "jpg" if args.fmt == "jpg" else "png"
    warnings = []
    try:
        indices = parse_pages(args.pages, doc.page_count) if args.pages else list(range(doc.page_count))
        inline = len(indices) <= MAX_IMAGES_INLINE
        directory = args.out_dir if inline else os.path.join(TMP_DIR, f"{name}_pages")
        os.makedirs(directory, exist_ok=True)
        files = []
        for index in indices:
            page = doc[index]
            dpi = max(36, min(args.dpi, 300))
            area = page.rect.width * page.rect.height
            max_dpi = int(72 * math.sqrt(MAX_IMAGE_PIXELS / area)) if area else dpi
            if dpi > max_dpi:
                warnings.append(f"第 {index + 1} 页太大，dpi 从 {dpi} 降到 {max_dpi}")
                dpi = max(36, max_dpi)
            pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=fitz.csRGB)
            path = os.path.join(directory, f"{name}_第{index + 1}页.{ext}")
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            tmp = path + ".part"
            if ext == "jpg":
                image.save(tmp, "JPEG", quality=88, optimize=True)
            else:
                image.save(tmp, "PNG", optimize=True)
            os.replace(tmp, path)
            files.append(path)
    finally:
        doc.close()
    if inline:
        return finish(
            [{"path": p, "bytes": os.path.getsize(p)} for p in files], warnings, pages=len(files), mode="images"
        )
    zip_path = os.path.join(args.out_dir, f"{name}_pages.zip")
    make_zip([(p, os.path.basename(p)) for p in files], zip_path)
    warnings.append(f"共 {len(files)} 页，超过 {MAX_IMAGES_INLINE} 页，已打成一个 zip 交付；单张图片留在 {directory}")
    return finish(
        [{"path": zip_path, "bytes": os.path.getsize(zip_path)}],
        warnings,
        pages=len(files),
        mode="zip",
        images_dir=directory,
    )


def cmd_to_md(args):
    doc = open_pdf(args.file)
    try:
        indices = parse_pages(args.pages, doc.page_count) if args.pages else list(range(doc.page_count))
        chars = sum(len(doc[i].get_text("text").strip()) for i in indices)
        if chars < SCANNED_CHARS_PER_PAGE * len(indices):
            raise ToolError("这个 PDF 没有文本层（疑似扫描件），不支持 OCR；可以改为导出逐页图片。", EXIT_SCANNED)
        try:
            import pymupdf4llm
        except ImportError:
            raise ToolError("缺少 pymupdf4llm，转 Markdown 不可用。")
        try:
            markdown = pymupdf4llm.to_markdown(doc, pages=indices, write_images=False, show_progress=False)
        except TypeError:  # 个别版本没有 show_progress 参数
            markdown = pymupdf4llm.to_markdown(doc, pages=indices, write_images=False)
    finally:
        doc.close()
    work = new_workdir()
    try:
        tmp = os.path.join(work, "out.md")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(markdown)
        name = clean_name(args.name) if args.name else stem_of(args.file)
        out = deliver(tmp, args.out_dir, name + ".md")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    preview = "\n".join(markdown.splitlines()[:40])[:3000]
    return finish([out], pages=len(indices), chars=len(markdown), preview=preview)


# ── 入口 ──
def build_parser():
    parser = argparse.ArgumentParser(
        prog="pdftool.py",
        description="PDF 工具箱。页码从 1 起：1-3,5,8-（8 到最后）、-4（前 4 页）、N。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text, with_out=True):
        p = sub.add_parser(name, help=help_text, description=help_text)
        if with_out:
            p.add_argument("--out-dir", default=None, help="成品目录（默认 /work/outputs；to-md 默认 /work/tmp）")
            p.add_argument("--name", default=None, help="成品文件名，不含后缀")
        return p

    p = add("info", "页数、是否加密、哪些页没有文本层", with_out=False)
    p.add_argument("file")
    p.set_defaults(func=cmd_info)

    p = add("merge", "合并多个 PDF（按给出的顺序）")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_merge)

    p = add("split", '拆分：--every N 每 N 页一份，或 --ranges "1-3,4-6" 按范围；产物超过 3 个自动打 zip')
    p.add_argument("file")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--every", type=int)
    group.add_argument("--ranges")
    p.set_defaults(func=cmd_split)

    p = add("extract", "抽取指定页（按给出的顺序）")
    p.add_argument("file")
    p.add_argument("--pages", required=True)
    p.set_defaults(func=cmd_extract)

    p = add("delete", "删除指定页")
    p.add_argument("file")
    p.add_argument("--pages", required=True)
    p.set_defaults(func=cmd_delete)

    p = add("rotate", "旋转页面（顺时针）")
    p.add_argument("file")
    p.add_argument("--angle", type=int, required=True, choices=(90, 180, 270))
    p.add_argument("--pages", default=None, help="默认全部页")
    p.set_defaults(func=cmd_rotate)

    p = add("watermark", "加文字水印（Pillow 渲染成透明图片再叠加，支持中文）")
    p.add_argument("file")
    p.add_argument("--text", required=True)
    p.add_argument("--opacity", type=float, default=0.15)
    p.add_argument("--angle", type=float, default=45)
    p.add_argument("--size", type=float, default=48, help="字号（pt）")
    p.add_argument("--tile", action="store_true", help="平铺（默认只在页面正中放一个）")
    p.set_defaults(func=cmd_watermark)

    p = add("compress", "尽力而为的压缩：level 1 只优化结构，2 / 3 另外降低图片分辨率与质量；不保证达到某个目标体积")
    p.add_argument("file")
    p.add_argument("--level", type=int, default=2, choices=(1, 2, 3))
    p.set_defaults(func=cmd_compress)

    p = add("to-images", "转逐页图片：不超过 4 页直接放 /work/outputs，更多的打成 zip")
    p.add_argument("file")
    p.add_argument("--pages", default=None, help="默认全部页")
    p.add_argument("--dpi", type=int, default=144)
    p.add_argument("--fmt", choices=("jpg", "png"), default="jpg")
    p.set_defaults(func=cmd_to_images)

    p = add("to-md", "转 Markdown（pymupdf4llm，不导出图片）；默认写到 /work/tmp，是否交付由你决定")
    p.add_argument("file")
    p.add_argument("--pages", default=None, help="默认全部页")
    p.set_defaults(func=cmd_to_md, default_out=TMP_DIR)
    return parser


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "out_dir", "unset") is None:
        args.out_dir = getattr(args, "default_out", None) or OUT_DIR  # to-md 默认不进交付箱
    return args.func(args)


def main(argv=None):
    try:
        return run(argv)
    except ToolError as e:
        emit({"ok": False, "error": str(e)})
        return e.code
    except Exception as e:  # 兜底：别把堆栈甩给模型
        emit({"ok": False, "error": f"处理失败：{type(e).__name__}: {e}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
