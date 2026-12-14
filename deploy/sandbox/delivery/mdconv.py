#!/usr/bin/env python3
"""Markdown → Word / 单文件离线 HTML / PDF（Markdown 是唯一的源格式）。

用法：
    python /opt/delivery/mdconv.py INPUT.md --to docx [--to html] [--to pdf]
           [--out-dir /work/outputs] [--name 项目方案对比] [--title 标题] [--toc] [--landscape]
           [--image-max-width 1600]

- 解析统一用 pandoc（Markdown 读入，开 pipe_tables / task_lists / strikeout / yaml_metadata_block，关 smart；
  pandoc 支持时再开 east_asian_line_breaks，中文硬换行不会在输出里变成空格）。
- docx：pandoc + /opt/delivery/reference.docx（构建镜像时由 make_reference_docx.py 生成）。
- html：pandoc 出正文，套内置模板、内联 doc.css，本地图片转成 data URI：零外链、零 CDN，一个文件离线能开。
- pdf：同一份 HTML 交给 WeasyPrint，再叠加 pdf.css（A4、页脚页码；--landscape 整份横向）。
- 图片查找顺序：相对 INPUT 所在目录 → /work/tmp → /work/outputs → /work/uploads → /work。只嵌入本地文件，
  远程图片不抓取；缺失、远程、打不开的图片记入 warnings，文档照常生成。宽度超过 --image-max-width 的图先缩小，大图转 JPEG。
- 不修改输入；只写 --out-dir 与 /work/tmp。成品先写到 /work/tmp，成功后 os.replace 过去（超时被杀不会在输出目录留半截文件）。
成功时 stdout 只有一行 JSON：{"ok": true, "outputs": [{"path", "bytes", "pages"?}], "images_embedded", "images_missing", "warnings"}；
失败时 {"ok": false, "error": "中文说明"} 加非零退出码。
"""

import argparse
import base64
import html as html_lib
import json
import logging
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse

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


# ── 配置 ──
DELIVERY_DIR = os.path.dirname(
    os.path.abspath(__file__)
)  # doc.css / pdf.css / reference.docx 和本脚本放在同一个目录（镜像里是 /opt/delivery）
IMAGE_SEARCH_DIRS = ("/work/tmp", "/work/outputs", "/work/uploads", "/work")
DEFAULT_IMAGE_MAX_WIDTH = 1600
JPEG_QUALITY = 85
BIG_IMAGE_BYTES = 300 * 1024  # 超过它的不带透明的图转 JPEG 以控制成品体积
PANDOC_TIMEOUT_SECONDS = 120
_FORMATS = ("docx", "html", "pdf")

_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".bmp": "image/bmp",
}

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_MD_IMAGE_RE = re.compile(
    r"""!\[(?P<alt>[^\]\n]*)\]\(\s*(?P<url><[^>\n]*>|[^)\s]+)(?P<title>\s+(?:"[^"\n]*"|'[^'\n]*'))?\s*\)"""
)
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.I)
_HTML_SRC_RE = re.compile(r"""\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):")

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$if(title)$$title$$else$$pagetitle$$endif$</title>
<!--DOC-CSS-->
</head>
<body>
$if(title)$<header><h1 class="title">$title$</h1></header>$endif$
$if(toc)$<nav id="TOC" role="doc-toc">
$table-of-contents$
</nav>$endif$
$body$
</body>
</html>
"""


# ── Markdown 里的图片 ──
def split_fences(text):
    """把文本按 ``` / ~~~ 围栏切成 [(是否代码块, 片段)]；围栏内的内容原样保留，不做图片改写。"""
    segments, buf, fence = [], [], None
    for line in text.splitlines(keepends=True):
        match = _FENCE_RE.match(line)
        if fence is None:
            if match:
                if buf:
                    segments.append((False, "".join(buf)))
                    buf = []
                fence = match.group(1)
            buf.append(line)
        else:
            buf.append(line)
            if (
                match
                and match.group(1)[0] == fence[0]
                and len(match.group(1)) >= len(fence)
                and line.strip() == match.group(1)
            ):
                segments.append((True, "".join(buf)))
                buf, fence = [], None
    if buf:
        segments.append((fence is not None, "".join(buf)))
    return segments


def is_remote(url):
    """http(s)://、//、data: 之外带协议头的都按“不是本地文件”处理；单字母协议头是 Windows 盘符，算本地。"""
    if url.startswith("//"):
        return True
    match = _SCHEME_RE.match(url)
    if not match:
        return False
    scheme = match.group(1).lower()
    return len(scheme) > 1 and scheme not in ("file",)


def resolve_image(ref, base_dir, search_dirs=None):
    """把 Markdown 里的图片引用解析成存在的本地文件路径；找不到返回 None。
    绝对路径直接用；相对路径依次在 base_dir、search_dirs 里找。"""
    ref = ref.strip()
    if ref.startswith("<") and ref.endswith(">"):
        ref = ref[1:-1].strip()
    if ref.lower().startswith("file://"):
        ref = ref[7:]
    ref = urllib.parse.unquote(ref.split("#", 1)[0].split("?", 1)[0])
    if not ref:
        return None
    if os.path.isabs(ref):
        return ref if os.path.isfile(ref) else None
    dirs = [base_dir, *(IMAGE_SEARCH_DIRS if search_dirs is None else search_dirs)]
    for directory in dirs:
        candidate = os.path.normpath(os.path.join(directory, ref))
        if os.path.isfile(candidate):
            return candidate
    return None


def to_data_uri(path):
    """本地文件 → data URI（HTML 成品零外链靠它）。"""
    ext = os.path.splitext(path)[1].lower()
    mime = _MIME_BY_EXT.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        payload = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def prepare_image(src, dest_dir, index, max_width):
    """复制一份规整过的图片到 dest_dir（ASCII 文件名，路径里不会有空格或中文），返回新路径。
    宽度超过 max_width 的缩小；带透明的保留 PNG；不带透明且偏大、或格式不是 PNG / JPEG 的转 JPEG；EXIF 旋转摊平。
    打不开（不是图片 / 损坏 / SVG）时抛 ValueError。"""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("缺少 Pillow，无法处理图片")
    try:
        with Image.open(src) as opened:
            opened.load()
            fmt = (opened.format or "").upper()
            orientation = opened.getexif().get(0x0112, 1)
            img = ImageOps.exif_transpose(opened) if orientation not in (None, 0, 1) else opened
            width, height = img.size
            has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
            needs_resize = width > max_width
            big = os.path.getsize(src) > BIG_IMAGE_BYTES
            reencode = (
                needs_resize or fmt not in ("PNG", "JPEG") or (big and not has_alpha) or orientation not in (None, 0, 1)
            )
            if not reencode:
                ext = ".png" if fmt == "PNG" else ".jpg"
                dest = os.path.join(dest_dir, f"img_{index:03d}{ext}")
                shutil.copyfile(src, dest)
                return dest
            if needs_resize:
                img = img.resize((max_width, max(1, round(height * max_width / width))), Image.LANCZOS)
            if has_alpha:
                dest = os.path.join(dest_dir, f"img_{index:03d}.png")
                img.convert("RGBA").save(dest, "PNG", optimize=True)
            else:
                dest = os.path.join(dest_dir, f"img_{index:03d}.jpg")
                img.convert("RGB").save(dest, "JPEG", quality=JPEG_QUALITY, optimize=True)
            return dest
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"不是可用的图片（{type(e).__name__}）")


class ImageRewriter:
    """把 Markdown 里的本地图片换成规整过的临时副本，缺失 / 远程 / 打不开的换成一行文字占位。"""

    def __init__(self, base_dir, work_dir, max_width, search_dirs=None):
        self.base_dir = base_dir
        self.work_dir = work_dir
        self.max_width = max_width
        self.search_dirs = search_dirs
        self.embedded = 0
        self.missing = []
        self.warnings = []
        self._cache = {}
        self._prepared = 0

    @staticmethod
    def _placeholder(label):
        name = re.sub(r"[*_\[\]`<>]", "", label).strip() or "图片"
        return f"*〔图片未嵌入：{name}〕*"

    def _local_copy(self, ref):
        """返回规整后的本地路径；失败返回 None，并记下原因。"""
        key = ref.strip()
        if key in self._cache:
            return self._cache[key]
        result = None
        if is_remote(key):
            self.missing.append(key)
            self.warnings.append(f"远程图片没有抓取：{key[:80]}")
        else:
            found = resolve_image(key, self.base_dir, self.search_dirs)
            if found is None:
                self.missing.append(key)
                self.warnings.append(f"找不到图片：{key[:80]}")
            else:
                try:
                    result = prepare_image(found, self.work_dir, self._prepared + 1, self.max_width)
                    self._prepared += 1
                except ValueError as e:
                    self.missing.append(key)
                    self.warnings.append(f"图片 {os.path.basename(found)[:60]} 没有嵌入：{e}")
        self._cache[key] = result
        return result

    def _md_sub(self, match):
        url = match.group("url")
        if url.lower().startswith("data:"):
            return match.group(0)
        local = self._local_copy(url)
        if local is None:
            return self._placeholder(match.group("alt") or os.path.basename(url.strip("<>")))
        self.embedded += 1
        return f"![{match.group('alt')}]({local.replace(os.sep, '/')})"

    def _html_sub(self, match):
        tag = match.group(0)
        src = _HTML_SRC_RE.search(tag)
        if not src:
            return tag
        url = html_lib.unescape(src.group(1) if src.group(1) is not None else src.group(2))
        if url.lower().startswith("data:"):
            return tag
        local = self._local_copy(url)
        if local is None:
            return self._placeholder(os.path.basename(url))
        self.embedded += 1
        return _HTML_SRC_RE.sub(lambda _m: 'src="%s"' % local.replace(os.sep, "/"), tag, count=1)

    def rewrite(self, text):
        parts = []
        for is_code, segment in split_fences(text):
            if is_code:
                parts.append(segment)
            else:
                segment = _MD_IMAGE_RE.sub(self._md_sub, segment)
                parts.append(_HTML_IMG_RE.sub(self._html_sub, segment))
        return "".join(parts)


def first_heading(text):
    """第一个一级标题（围栏外），给 <title> 当后备；没有返回 None。"""
    for is_code, segment in split_fences(text):
        if not is_code:
            match = re.search(r"(?m)^#[ \t]+(.+?)[ \t]*#*[ \t]*$", segment)
            if match:
                return match.group(1).strip()
    return None


def inline_html_images(html_text, base_dir):
    """把 HTML 里剩下的本地 <img src> 换成 data URI；读不了的删掉并返回一条警告。返回 (新 HTML, 警告列表)。"""
    warnings = []

    def sub(match):
        tag = match.group(0)
        src = _HTML_SRC_RE.search(tag)
        if not src:
            return tag
        url = html_lib.unescape(src.group(1) if src.group(1) is not None else src.group(2))
        if url.lower().startswith("data:"):
            return tag
        path = None if is_remote(url) else resolve_image(url, base_dir, ())
        if path is None:
            warnings.append(f"HTML 里的图片没有嵌入：{url[:80]}")
            return ""
        return _HTML_SRC_RE.sub(lambda _m: 'src="%s"' % to_data_uri(path), tag, count=1)

    return _HTML_IMG_RE.sub(sub, html_text), warnings


# ── pandoc ──
_PANDOC_CACHE = {}


def pandoc_path():
    path = shutil.which("pandoc")
    if not path:
        raise ToolError("找不到 pandoc，镜像里应该已经装好；请告诉用户沙箱环境异常。")
    return path


def pandoc_version():
    """(主, 次, ...) 版本元组；解析不出来返回 (0,)。"""
    if "version" not in _PANDOC_CACHE:
        out = subprocess.run([pandoc_path(), "--version"], capture_output=True, timeout=30).stdout.decode(
            "utf-8", "replace"
        )
        match = re.search(r"pandoc(?:\.exe)?\s+(\d+(?:\.\d+)*)", out)
        _PANDOC_CACHE["version"] = tuple(int(p) for p in match.group(1).split(".")) if match else (0,)
    return _PANDOC_CACHE["version"]


def pandoc_has_extension(name):
    """pandoc 的 markdown 读入是否支持某个扩展（east_asian_line_breaks 要新一点的 pandoc）。"""
    key = "ext:" + name
    if key not in _PANDOC_CACHE:
        proc = subprocess.run([pandoc_path(), "--list-extensions=markdown"], capture_output=True, timeout=30)
        listed = {line.strip().lstrip("+-") for line in proc.stdout.decode("utf-8", "replace").splitlines()}
        _PANDOC_CACHE[key] = name in listed
    return _PANDOC_CACHE[key]


def reader_format():
    ext = "markdown-smart+pipe_tables+task_lists+strikeout+yaml_metadata_block"
    if pandoc_has_extension("east_asian_line_breaks"):
        ext += "+east_asian_line_breaks"
    return ext


def run_pandoc(args, cwd):
    """跑 pandoc；失败抛 ToolError，成功返回 stderr 里的警告行。"""
    proc = subprocess.run([pandoc_path(), *args], cwd=cwd, capture_output=True, timeout=PANDOC_TIMEOUT_SECONDS)
    stderr = proc.stderr.decode("utf-8", "replace").strip()
    if proc.returncode != 0:
        raise ToolError("pandoc 转换失败：" + (stderr[-400:] or f"退出码 {proc.returncode}"))
    return [line.strip()[:200] for line in stderr.splitlines() if line.strip()][:5]


def _common_pandoc_args(work_dir, base_dir, title, pagetitle):
    resource = os.pathsep.join([work_dir, base_dir, *[d for d in IMAGE_SEARCH_DIRS if os.path.isdir(d)]])
    args = ["-f", reader_format(), f"--resource-path={resource}"]
    if title:
        args += ["-M", f"title={title}"]
    if pagetitle:
        args += ["-M", f"pagetitle={pagetitle}"]
    return args


def _landscape_docx(path):
    """pandoc 没有“横向”开关：转完用 python-docx 把每一节改成横向（宽高对调；节里没写页面尺寸时按 A4 算）。"""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Cm

    doc = Document(path)
    for section in doc.sections:
        width, height = section.page_width or Cm(21.0), section.page_height or Cm(29.7)
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width, section.page_height = max(width, height), min(width, height)
    doc.save(path)


def build_docx(md_path, out_path, work_dir, base_dir, opts, warnings):
    args = _common_pandoc_args(work_dir, base_dir, opts["title"], None)
    reference = os.path.join(DELIVERY_DIR, "reference.docx")
    if os.path.isfile(reference):
        args.append(f"--reference-doc={reference}")
    else:
        warnings.append("没有找到 reference.docx，Word 用了 pandoc 的默认样式")
    if opts["toc"]:
        args.append("--toc")
    warnings.extend(run_pandoc([*args, "-t", "docx", "-o", out_path, md_path], work_dir))
    if opts["landscape"]:
        try:
            _landscape_docx(out_path)
        except Exception as e:
            warnings.append(f"Word 改横向失败（{type(e).__name__}），保持纵向")


def build_html_text(md_path, work_dir, base_dir, opts, warnings):
    """pandoc 出正文 → 套模板 → 内联 doc.css → 本地图片转 data URI。返回完整 HTML 文本。"""
    template = os.path.join(work_dir, "_template.html")
    with open(template, "w", encoding="utf-8") as f:
        f.write(_HTML_TEMPLATE)
    raw = os.path.join(work_dir, "_body.html")
    args = _common_pandoc_args(work_dir, base_dir, opts["title"], opts["pagetitle"])
    args += ["-t", "html5", "--standalone", f"--template={template}"]
    # pandoc 3.8 起 --no-highlight 改叫 --syntax-highlighting=none：不输出带 class 的高亮 span（没有对应样式表，反而会乱）
    args.append("--syntax-highlighting=none" if pandoc_version() >= (3, 8) else "--no-highlight")
    if opts["toc"]:
        args.append("--toc")
    warnings.extend(run_pandoc([*args, "-o", raw, md_path], work_dir))
    with open(raw, encoding="utf-8") as f:
        text = f.read()
    with open(os.path.join(DELIVERY_DIR, "doc.css"), encoding="utf-8") as f:
        css = f.read()
    text = text.replace("<!--DOC-CSS-->", "<style>\n" + css + "\n</style>", 1)
    text, extra = inline_html_images(text, work_dir)
    warnings.extend(extra)
    return text


def count_pdf_pages(path):
    try:
        import pymupdf
    except ImportError:
        from pypdf import PdfReader

        return len(PdfReader(path).pages)
    with pymupdf.open(path) as doc:
        return doc.page_count


def build_pdf(html_text, out_path, base_dir):
    logging.getLogger("weasyprint").setLevel(logging.ERROR)
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    try:
        from weasyprint import CSS, HTML
    except (ImportError, OSError) as e:
        raise ToolError(f"PDF 渲染库不可用（{type(e).__name__}: {str(e)[:150]}），请改交 Word 或 HTML。")
    with open(os.path.join(DELIVERY_DIR, "pdf.css"), encoding="utf-8") as f:
        pdf_css = f.read()
    HTML(string=html_text, base_url=base_dir).write_pdf(out_path, stylesheets=[CSS(string=pdf_css)])
    pages = count_pdf_pages(out_path)
    if pages < 1:
        raise ToolError("PDF 渲染结果没有页面，请检查 Markdown 内容。")
    return pages


# ── 入口 ──
def _clean_name(name):
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
    for ext in (".docx", ".html", ".pdf", ".md", ".markdown"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)].rstrip(" .")
    return name or "document"


def _read_markdown(path, warnings):
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.append("输入文件不是 UTF-8，按 GB18030 读取")
        return raw.decode("gb18030", "replace")


def run(argv=None):
    parser = argparse.ArgumentParser(
        description="Markdown → docx / html / pdf。--to 可重复；成品放到 --out-dir（默认 /work/outputs）。"
        "Markdown 里列表和表格前要留空行；图片用相对或绝对路径引用 /work/tmp、/work/uploads 里的文件。",
    )
    parser.add_argument("input", help="输入的 Markdown 文件")
    parser.add_argument(
        "--to",
        dest="formats",
        action="append",
        choices=_FORMATS,
        required=True,
        help="输出格式，可重复：--to docx --to pdf",
    )
    parser.add_argument("--out-dir", default=OUT_DIR, help="成品目录（默认 /work/outputs）")
    parser.add_argument("--name", default=None, help="成品文件名，不含后缀（默认取输入文件名）")
    parser.add_argument("--title", default=None, help="文档标题（覆盖 Markdown 里 YAML 头的 title）")
    parser.add_argument("--toc", action="store_true", help="生成目录")
    parser.add_argument("--landscape", action="store_true", help="横向页面（列很多的宽表格用）；对 docx 与 pdf 生效")
    parser.add_argument(
        "--image-max-width",
        type=int,
        default=DEFAULT_IMAGE_MAX_WIDTH,
        help="嵌入前把更宽的图缩小到这个像素宽（默认 1600）",
    )
    args = parser.parse_args(argv)

    source = os.path.abspath(args.input)
    if not os.path.isfile(source):
        raise ToolError(f"找不到输入文件：{args.input}")
    if args.image_max_width < 100:
        raise ToolError("--image-max-width 不能小于 100")
    formats = list(dict.fromkeys(args.formats))
    name = _clean_name(args.name or os.path.splitext(os.path.basename(source))[0])
    base_dir = os.path.dirname(source)
    warnings = []
    text = _read_markdown(source, warnings)

    os.makedirs(TMP_DIR, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="mdconv_", dir=TMP_DIR)
    outputs = []
    try:
        rewriter = ImageRewriter(base_dir, work_dir, args.image_max_width)
        rewritten = os.path.join(work_dir, "_source.md")
        with open(rewritten, "w", encoding="utf-8") as f:
            f.write(rewriter.rewrite(text))
        warnings.extend(rewriter.warnings)

        opts = {
            "title": args.title,
            "toc": args.toc,
            "landscape": args.landscape,
            "pagetitle": args.title or first_heading(text) or name,
        }
        html_text = None
        if "html" in formats or "pdf" in formats:
            html_text = build_html_text(rewritten, work_dir, base_dir, opts, warnings)
        staged = []
        for fmt in formats:
            tmp_out = os.path.join(work_dir, f"{name}.{fmt}")
            entry = {}
            if fmt == "docx":
                build_docx(rewritten, tmp_out, work_dir, base_dir, opts, warnings)
            elif fmt == "html":
                with open(tmp_out, "w", encoding="utf-8") as f:
                    f.write(html_text)
            else:
                pdf_html = html_text.replace("<body>", '<body class="landscape">', 1) if args.landscape else html_text
                entry["pages"] = build_pdf(pdf_html, tmp_out, base_dir)
            staged.append((fmt, tmp_out, entry))
        os.makedirs(args.out_dir, exist_ok=True)
        for fmt, tmp_out, entry in staged:  # 全部成功才落盘：前面任何一步失败都不会在输出目录留东西
            dest = os.path.join(args.out_dir, f"{name}.{fmt}")
            size = os.path.getsize(tmp_out)
            publish(tmp_out, dest)
            outputs.append({"path": dest, "bytes": size, **entry})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    missing, missing_note = cap_list(rewriter.missing)
    result = {
        "ok": True,
        "outputs": outputs,
        "images_embedded": rewriter.embedded,
        "images_missing": missing,
        "warnings": cap_list(list(dict.fromkeys(warnings)))[0],
    }
    if missing_note:
        result["images_missing_note"] = missing_note
    emit(result)
    return 0


def main(argv=None):
    try:
        return run(argv)
    except ToolError as e:
        emit({"ok": False, "error": str(e)})
        return e.code
    except subprocess.TimeoutExpired:
        emit({"ok": False, "error": "转换超时，文档可能过大；请拆分后分别转换。"})
        return 1
    except Exception as e:  # 兜底：别把堆栈甩给模型
        emit({"ok": False, "error": f"处理失败：{type(e).__name__}: {e}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
