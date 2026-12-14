#!/usr/bin/env python3
"""生成 pandoc 的 reference.docx（构建镜像时跑一次，见 app/infra/modal_image.py 的 build_commands）。

用法：python make_reference_docx.py OUT.docx

先让 pandoc 吐出它默认的 reference.docx，再用 python-docx 改样式：A4、页边距 2.54 cm；正文西文 Calibri / 东亚 微软雅黑、
10.5 pt、1.5 倍行距、段后 6 pt；标题 1-4 级字号层级；代码等宽 + 浅灰底；引用块缩进 + 左线；
pandoc 表格用的 "Table" 样式加细边框、首行加粗 + 浅灰底（最容易漏的一项，要改样式 XML）。
生成后自检：能被 python-docx 重新打开、上述样式都在、Table 样式 XML 里有边框定义。
成功时 stdout 只有一行 JSON；失败时 {"ok": false, "error": ...} 加非零退出码。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

# ── 各脚本共用的一小段：脚本要单独随镜像分发，所以刻意在每个文件里各放一份（改动时 4 个脚本同步）──
TMP_DIR = os.environ.get("DELIVERY_TMP_DIR", "/work/tmp")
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


# ── 样式 ──
# w:pPr 子元素在 OOXML schema 里有固定顺序，乱序 Word 可能报文件损坏；这里按 schema 顺序插入
_PPR_ORDER = (
    "pStyle",
    "keepNext",
    "keepLines",
    "pageBreakBefore",
    "framePr",
    "widowControl",
    "numPr",
    "suppressLineNumbers",
    "pBdr",
    "shd",
    "tabs",
    "suppressAutoHyphens",
    "kinsoku",
    "wordWrap",
    "overflowPunct",
    "topLinePunct",
    "autoSpaceDE",
    "autoSpaceDN",
    "bidi",
    "adjustRightInd",
    "snapToGrid",
    "spacing",
    "ind",
    "contextualSpacing",
    "mirrorIndents",
    "suppressOverlap",
    "jc",
    "textDirection",
    "textAlignment",
    "textboxTightWrap",
    "outlineLvl",
    "divId",
    "cnfStyle",
    "rPr",
    "sectPr",
    "pPrChange",
)
# w:style 子元素的顺序（只列用到的）
_STYLE_ORDER = (
    "name",
    "aliases",
    "basedOn",
    "next",
    "link",
    "autoRedefine",
    "hidden",
    "uiPriority",
    "semiHidden",
    "unhideWhenUsed",
    "qFormat",
    "locked",
    "personal",
    "personalCompose",
    "personalReply",
    "rsid",
    "pPr",
    "rPr",
    "tblPr",
    "trPr",
    "tcPr",
    "tblStylePr",
)

_THEME_ATTRS = ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme")
_HEADING_SIZES = {1: 22, 2: 18, 3: 15, 4: 13}
_HEADING_SPACE_BEFORE = {1: 18, 2: 14, 3: 12, 4: 10}


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _insert_ordered(parent, child, order):
    """把 child 按 order 里的顺序插进 parent（同名旧元素先删掉）。"""
    name = _local(child.tag)
    for old in [c for c in parent if _local(c.tag) == name]:
        parent.remove(old)
    rank = order.index(name) if name in order else len(order)
    for index, existing in enumerate(list(parent)):
        other = _local(existing.tag)
        if (order.index(other) if other in order else len(order)) > rank:
            parent.insert(index, child)
            return child
    parent.append(child)
    return child


def _el(tag, **attrs):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    element = OxmlElement(tag)
    for key, value in attrs.items():
        element.set(qn(f"w:{key}"), str(value))
    return element


def _get_style(styles, name, kind, base="Normal"):
    """取样式，没有就新建（pandoc 默认模板里有的样式名一般都在，新建只是兜底）。"""
    try:
        return styles[name]
    except KeyError:
        style = styles.add_style(name, kind)
        if base:
            try:
                style.base_style = styles[base]
            except KeyError:
                pass
        return style


def _set_fonts(style, latin, east):
    """显式写 rFonts，并去掉主题字体属性（主题属性优先于显式字体，不清掉就改不动）。"""
    from docx.oxml.ns import qn

    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = _el("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in _THEME_ATTRS:
        key = qn(f"w:{attr}")
        if key in rfonts.attrib:
            del rfonts.attrib[key]
    for attr in ("ascii", "hAnsi", "cs"):
        rfonts.set(qn(f"w:{attr}"), latin)
    rfonts.set(qn("w:eastAsia"), east)


def _paragraph(style, before, after, line):
    pf = style.paragraph_format
    pf.space_before = before
    pf.space_after = after
    pf.line_spacing = line


def _shading(fill):
    return _el("w:shd", val="clear", color="auto", fill=fill)


def _left_border(color, size=18, space=8):
    pbdr = _el("w:pBdr")
    pbdr.append(_el("w:left", val="single", sz=size, space=space, color=color))
    return pbdr


def _table_style(styles):
    """pandoc 的表格都套 "Table" 样式：细边框 + 单元格内边距 + 首行加粗浅灰底。"""
    from docx.enum.style import WD_STYLE_TYPE

    style = _get_style(styles, "Table", WD_STYLE_TYPE.TABLE, base=None)
    element = style.element
    for child in list(element):
        if _local(child.tag) in ("tblPr", "trPr", "tcPr", "tblStylePr"):
            element.remove(child)

    tbl_pr = _el("w:tblPr")
    tbl_pr.append(_el("w:tblW", w=0, type="auto"))
    borders = _el("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(_el(f"w:{side}", val="single", sz=4, space=0, color="BFBFBF"))
    tbl_pr.append(borders)
    margins = _el("w:tblCellMar")
    for side, width in (("top", 40), ("left", 100), ("bottom", 40), ("right", 100)):
        margins.append(_el(f"w:{side}", w=width, type="dxa"))
    tbl_pr.append(margins)
    _insert_ordered(element, tbl_pr, _STYLE_ORDER)

    first_row = _el("w:tblStylePr", type="firstRow")
    rpr = _el("w:rPr")
    rpr.append(_el("w:b"))
    rpr.append(_el("w:bCs"))
    first_row.append(rpr)
    tc_pr = _el("w:tcPr")
    tc_pr.append(_shading("F2F2F2"))
    first_row.append(tc_pr)
    _insert_ordered(element, first_row, _STYLE_ORDER)


def style_document(path):
    """原地改 path 指向的 docx 的样式。"""
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor

    doc = Document(path)
    if not doc.sections:
        doc.element.body.get_or_add_sectPr()
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.54)
        section.top_margin = section.bottom_margin = Cm(2.54)

    styles = doc.styles
    para = WD_STYLE_TYPE.PARAGRAPH
    dark = RGBColor(0x1F, 0x29, 0x37)

    normal = _get_style(styles, "Normal", para, base=None)
    normal.font.size = Pt(10.5)
    _set_fonts(normal, "Calibri", "微软雅黑")
    _paragraph(normal, Pt(0), Pt(6), 1.5)

    for name in ("Body Text", "First Paragraph"):
        _paragraph(_get_style(styles, name, para), Pt(0), Pt(6), 1.5)
    compact = _get_style(styles, "Compact", para)
    _paragraph(compact, Pt(0), Pt(2), 1.3)

    for level, size in _HEADING_SIZES.items():
        style = _get_style(styles, f"Heading {level}", para)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = dark
        _set_fonts(style, "Calibri", "微软雅黑")
        _paragraph(style, Pt(_HEADING_SPACE_BEFORE[level]), Pt(6), 1.25)
        style.paragraph_format.keep_with_next = True

    title = _get_style(styles, "Title", para)
    title.font.size = Pt(26)
    title.font.bold = True
    title.font.color.rgb = dark
    _set_fonts(title, "Calibri", "微软雅黑")
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _paragraph(title, Pt(0), Pt(12), 1.25)

    # 代码：字符样式 Verbatim Char 管字体，段落样式 Source Code 管灰底
    verbatim = _get_style(styles, "Verbatim Char", WD_STYLE_TYPE.CHARACTER, base=None)
    verbatim.font.size = Pt(9.5)
    _set_fonts(verbatim, "Consolas", "微软雅黑")
    source = _get_style(styles, "Source Code", para)
    _paragraph(source, Pt(0), Pt(0), 1.2)
    source.font.size = Pt(9.5)
    _set_fonts(source, "Consolas", "微软雅黑")
    _insert_ordered(source.element.get_or_add_pPr(), _shading("F3F4F6"), _PPR_ORDER)

    # 引用块：缩进 + 左线 + 灰字
    quote = _get_style(styles, "Block Text", para)
    _paragraph(quote, Pt(6), Pt(6), 1.5)
    quote.paragraph_format.left_indent = Cm(0.75)
    quote.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)
    _insert_ordered(quote.element.get_or_add_pPr(), _left_border("D1D5DB"), _PPR_ORDER)

    _table_style(styles)
    doc.save(path)


def selfcheck(path):
    """重新打开并核对关键样式，返回 [(项目, 是否通过, 说明)]。"""
    from docx import Document
    from docx.oxml.ns import qn

    doc = Document(path)
    names = {style.name for style in doc.styles}
    results = []
    for name in (
        "Normal",
        "Body Text",
        "Heading 1",
        "Heading 2",
        "Heading 3",
        "Heading 4",
        "Source Code",
        "Block Text",
        "Table",
    ):
        results.append((f"样式 {name}", name in names, ""))
    table = next((s for s in doc.styles if s.name == "Table"), None)
    xml = table.element.xml if table is not None else ""
    results.append(("Table 样式有边框定义", "w:tblBorders" in xml and "w:insideV" in xml, ""))
    results.append(("Table 样式首行加粗并有底色", "firstRow" in xml and 'w:fill="F2F2F2"' in xml, ""))
    normal = doc.styles["Normal"].element.get_or_add_rPr().find(qn("w:rFonts"))
    east = normal.get(qn("w:eastAsia")) if normal is not None else None
    results.append(("Normal 东亚字体 = 微软雅黑", east == "微软雅黑", str(east)))
    section = doc.sections[0]
    results.append(
        ("页面为 A4", abs(section.page_width.cm - 21.0) < 0.05 and abs(section.page_height.cm - 29.7) < 0.05, "")
    )
    return results


def run(argv=None):
    parser = argparse.ArgumentParser(description="生成 pandoc 的 reference.docx（构建镜像时跑一次）。")
    parser.add_argument("out", help="输出路径，如 /opt/delivery/reference.docx")
    args = parser.parse_args(argv)

    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise ToolError("找不到 pandoc，请确认镜像已安装。")
    try:
        import docx  # noqa: F401
    except ImportError:
        raise ToolError("找不到 python-docx，请确认镜像已安装。")

    os.makedirs(TMP_DIR, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="refdocx_", dir=TMP_DIR)
    try:
        draft = os.path.join(workdir, "reference.docx")
        proc = subprocess.run(
            [pandoc, "-o", draft, "--print-default-data-file", "reference.docx"],
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0 or not os.path.exists(draft):
            raise ToolError("pandoc 取默认模板失败：" + proc.stderr.decode("utf-8", "replace").strip()[-300:])
        style_document(draft)
        results = selfcheck(draft)
        failed = [f"{label}（{detail}）" if detail else label for label, ok, detail in results if not ok]
        if failed:
            raise ToolError("reference.docx 自检未通过：" + "；".join(failed))
        publish(draft, args.out)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    emit(
        {
            "ok": True,
            "outputs": [{"path": args.out, "bytes": os.path.getsize(args.out)}],
            "checks": [label for label, _, _ in results],
            "warnings": [],
        }
    )
    return 0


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
