#!/usr/bin/env python3
"""Word / PowerPoint → Markdown。

用法：python /opt/delivery/office2md.py FILE.(docx|pptx) [-o OUT.md]

- docx：pandoc -t gfm --wrap=none；文档里的图片不转换（Markdown 里换成“[图片]”，并在 warnings 里写明张数）。
- pptx：python-pptx。每页一个 "## 第 N 页：标题"，要点按段落层级缩进成列表，表格转管道表格，备注转引用块，
  组合形状里的文字会递归读取；图片与图表不转换，warnings 里写“含 N 张图片 / M 个图表未转换”。
- 旧版 .doc / .ppt 不支持（退出码 2）：请用户另存为 docx / pptx。
- 不给 -o 时写到 /work/tmp/<原文件名>.md，JSON 里给出路径与前 40 行预览，是否交付给用户由你决定（交付要放进 /work/outputs/ 顶层）。
成功时 stdout 只有一行 JSON：{"ok": true, "outputs": [{"path", "bytes"}], "preview", "lines", "warnings"}；
失败时 {"ok": false, "error": "中文说明"} 加非零退出码。
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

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


EXIT_UNSUPPORTED = 2
PANDOC_TIMEOUT_SECONDS = 120
_IMG_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)(?:\{[^}]*\})?")
_IMG_HTML_RE = re.compile(r"<img\b[^>]*>", re.I)


# ── docx ──
def docx_to_md(path):
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise ToolError("找不到 pandoc，镜像里应该已经装好；请告诉用户沙箱环境异常。")
    proc = subprocess.run(
        [pandoc, "-f", "docx", "-t", "gfm", "--wrap=none", path],
        capture_output=True,
        timeout=PANDOC_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        raise ToolError(
            "pandoc 读取失败（文件可能已损坏或带密码）：" + proc.stderr.decode("utf-8", "replace").strip()[-300:]
        )
    markdown = proc.stdout.decode("utf-8", "replace").replace("\r\n", "\n")  # Windows 上的 pandoc 会输出 CRLF
    warnings = []
    images = len(_IMG_MD_RE.findall(markdown)) + len(_IMG_HTML_RE.findall(markdown))
    if images:
        markdown = _IMG_HTML_RE.sub("[图片]", _IMG_MD_RE.sub("[图片]", markdown))
        warnings.append(f"含 {images} 张图片未转换")
    return markdown.strip() + "\n", warnings


# ── pptx ──
def _cell_text(text):
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>").replace("\v", "<br>").strip() or " "


def _table_md(table):
    rows = [[_cell_text(cell.text) for cell in row.cells] for row in table.rows]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [" "] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return lines


def _walk(shapes):
    """递归遍历形状：组合形状里的内容也要读。"""
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _walk(shape.shapes)
        else:
            yield shape


def _is_boilerplate(shape):
    """页码、页脚、日期占位符不是内容。"""
    try:
        from pptx.enum.shapes import PP_PLACEHOLDER

        return shape.is_placeholder and shape.placeholder_format.type in (
            PP_PLACEHOLDER.SLIDE_NUMBER,
            PP_PLACEHOLDER.FOOTER,
            PP_PLACEHOLDER.DATE,
        )
    except Exception:
        return False


def pptx_to_md(path):
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    try:
        presentation = Presentation(path)
    except Exception as e:
        raise ToolError(f"无法打开 pptx（文件可能已损坏或带密码）：{type(e).__name__}")
    lines, pictures, charts = [], 0, 0
    for number, slide in enumerate(presentation.slides, 1):
        title_shape = slide.shapes.title
        title = (
            " ".join(title_shape.text_frame.text.split())
            if title_shape is not None and title_shape.has_text_frame
            else ""
        )
        lines.append(f"## 第 {number} 页：{title}" if title else f"## 第 {number} 页")
        lines.append("")
        for shape in _walk(slide.shapes):
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            if _is_boilerplate(shape):
                continue
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE or type(shape).__name__ == "PlaceholderPicture":
                pictures += 1
            elif getattr(shape, "has_chart", False) and shape.has_chart:
                charts += 1
            elif getattr(shape, "has_table", False) and shape.has_table:
                lines += _table_md(shape.table)
                lines.append("")
            elif shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = " ".join(paragraph.text.replace("\v", " ").split())
                    if text:
                        lines.append("  " * min(paragraph.level, 6) + "- " + text)
                lines.append("")
        if slide.has_notes_slide:
            notes = (
                slide.notes_slide.notes_text_frame.text.strip()
                if slide.notes_slide.notes_text_frame is not None
                else ""
            )
            if notes:
                lines += ["> 备注：" + notes.splitlines()[0]] + ["> " + ln for ln in notes.splitlines()[1:]]
                lines.append("")
    warnings = []
    if pictures or charts:
        warnings.append(f"含 {pictures} 张图片 / {charts} 个图表未转换")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    return text, warnings


# ── 入口 ──
def run(argv=None):
    parser = argparse.ArgumentParser(description="docx / pptx → Markdown（旧版 .doc / .ppt 不支持）。")
    parser.add_argument("file")
    parser.add_argument("-o", "--out", default=None, help="输出的 .md 路径（默认 /work/tmp/<原文件名>.md）")
    args = parser.parse_args(argv)

    ext = os.path.splitext(args.file)[1].lower()
    if ext in (".doc", ".ppt"):
        raise ToolError(f"不支持旧版格式 {ext}，请让用户另存为 {ext}x 后重新发送。", EXIT_UNSUPPORTED)
    if ext not in (".docx", ".pptx"):
        raise ToolError(f"只支持 docx / pptx，收到的是 {ext or '无扩展名'}。", EXIT_UNSUPPORTED)
    if not os.path.isfile(args.file):
        raise ToolError(f"找不到文件：{args.file}")

    markdown, warnings = docx_to_md(args.file) if ext == ".docx" else pptx_to_md(args.file)
    stem = (
        re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", os.path.splitext(os.path.basename(args.file))[0]).strip(" .")
        or "document"
    )
    dest = args.out or os.path.join(TMP_DIR, stem + ".md")
    os.makedirs(TMP_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix="office2md_", dir=TMP_DIR)
    try:
        tmp = os.path.join(work, "out.md")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(markdown)
        size = os.path.getsize(tmp)
        publish(tmp, dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    lines = markdown.splitlines()
    emit(
        {
            "ok": True,
            "outputs": [{"path": dest, "bytes": size}],
            "lines": len(lines),
            "preview": "\n".join(lines[:40])[:3000],
            "warnings": warnings,
        }
    )
    return 0


def main(argv=None):
    try:
        return run(argv)
    except ToolError as e:
        emit({"ok": False, "error": str(e)})
        return e.code
    except subprocess.TimeoutExpired:
        emit({"ok": False, "error": "转换超时，文件可能过大。"})
        return 1
    except Exception as e:  # 兜底：别把堆栈甩给模型
        emit({"ok": False, "error": f"处理失败：{type(e).__name__}: {e}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
