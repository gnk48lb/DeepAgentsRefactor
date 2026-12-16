"""构建并发布 Modal 云端沙箱镜像（member 的 CodeAgent 用），随后在一个临时沙箱里做验收

运行时代码只用 Image.from_name(MODAL_IMAGE_NAME)，绝不在运行时构建镜像；镜像由你手动运行本脚本构建并发布一次。
构建会在 Modal 上产生少量费用，可能需要几分钟。镜像内容变了就升 tag（如 :v2）并改 .env 里的 MODAL_IMAGE_NAME，不要原地覆盖。

用法：
    uv run python scripts/build_modal_image.py [--name NAME[:TAG]] [--with-optional] [--force] [--check-only] [--yes]

    --name           要发布的镜像名（默认取 config.MODAL_IMAGE_NAME）
    --with-optional  额外安装 ffmpeg / nodejs / npm（体积大，默认不装）
    --force          强制重建（默认命中 Modal 的缓存时不会重建）
    --check-only     只做验收，不构建也不发布。这也是判断“镜像到底发布了没有”的唯一方式
    --yes            跳过交互确认

退出码：0 成功；1 失败（构建失败、验收有 ❌、镜像不存在、已取消）；2 缺少令牌或没装 modal；130 被 Ctrl-C 中断。
令牌只在 .env 里，本脚本不读取、不打印令牌；任何异常文本都先脱敏。
"""

from app import bootstrap

bootstrap.apply()

from app import logging_config

logging_config.setup_logging("script")

import argparse
import io
import re
import sys
from typing import Any

from PIL import Image

from app import config
from app.infra import modal_image, modal_sandbox

_IMPORT_CHECK = (
    "import pandas, numpy, matplotlib, scipy, seaborn, openpyxl, xlrd, tabulate, yaml, sympy, sklearn, "
    "httpx, requests, bs4, lxml, PIL, pypdf, pdfplumber, docx, pptx, xlsxwriter, networkx, statsmodels, "
    "pymupdf, pymupdf4llm, weasyprint"
)
_CLI_TOOLS = (
    "rg",
    "jq",
    "unzip",
    "zip",
    "file",
    "tree",
    "git",
    "curl",
    "wget",
    "pdftotext",
    "sqlite3",
    "dot",
    "timeout",
    "bash",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="构建并发布 Modal 云端沙箱镜像，然后在临时沙箱里验收（会产生少量 Modal 费用）"
    )
    parser.add_argument("--name", default=None, help="要发布的镜像名 NAME[:TAG]（默认取 MODAL_IMAGE_NAME）")
    parser.add_argument(
        "--with-optional", action="store_true", help="额外安装 ffmpeg / nodejs / npm（体积大，默认不装）"
    )
    parser.add_argument("--force", action="store_true", help="强制重建镜像（默认命中缓存时不会重建）")
    parser.add_argument("--check-only", action="store_true", help="只做验收，不构建也不发布")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认")
    return parser


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


class _Check:
    """逐项打印 ✅ / ❌ / ⚠️ 并统计失败数。"""

    def __init__(self):
        self.failed = 0

    def ok(self, label: str, detail: str = "") -> None:
        print(f"  ✅ {label}" + (f"：{detail}" if detail else ""))

    def fail(self, label: str, detail: str = "") -> None:
        self.failed += 1
        print(f"  ❌ {label}" + (f"：{detail}" if detail else ""))

    def warn(self, label: str, detail: str = "") -> None:
        print(f"  ⚠️ {label}" + (f"：{detail}" if detail else ""))

    def expect(self, label: str, condition: bool, detail: str = "") -> None:
        (self.ok if condition else self.fail)(label, detail)


def _run(sb: Any, argv: tuple, timeout: int = 120) -> tuple[int | None, str, str]:
    """在验收沙箱里跑一条命令，返回 (退出码, stdout, stderr)。"""
    proc = sb.exec(*argv, workdir="/work", timeout=timeout, text=True)
    out = "".join(proc.stdout)
    err = "".join(proc.stderr)
    return proc.wait(), out, err


def _freeze_map(text: str) -> dict:
    result = {}
    for line in text.splitlines():
        if "==" in line:
            name, _, version = line.strip().partition("==")
            result[_norm(name)] = version.strip()
    return result


# ── 文件交付的功能自检 ──
# 每一项都是一段在验收沙箱里用 `python -c` 跑的内联 Python：造输入、调 /opt/delivery/* 里的脚本、回读断言；
# 通过时最后打印哨兵行 DELIVERY_CHECK_OK:<名字>（退出码 0 但没有哨兵也算失败）。
# 路径用 @@D@@（脚本目录）与 @@W@@（工作根目录）占位，生成代码时替换，这样离线也能用别的目录把它们真跑一遍。
_CHECK_PRELUDE = r"""
import io, json, os, shutil, subprocess, sys, zipfile
CHECK_NAME = "@@NAME@@"
D, W = "@@D@@", "@@W@@"
os.environ["DELIVERY_TMP_DIR"], os.environ["DELIVERY_OUT_DIR"] = W + "/tmp", W + "/outputs"
CHECK = W + "/tmp/accept_" + CHECK_NAME
shutil.rmtree(CHECK, ignore_errors=True)
os.makedirs(CHECK)
DETAIL = ""

def tool(script, *args):
    r = subprocess.run([sys.executable, D + "/" + script + ".py", *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    try:
        data = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        data = {"ok": False, "error": (r.stdout + r.stderr)[-300:]}
    return r.returncode, data
"""

_CHECK_POSTLUDE = r"""
shutil.rmtree(CHECK, ignore_errors=True)
print("DELIVERY_CHECK_OK:" + CHECK_NAME, DETAIL)
"""

# 中文 Markdown（表格 + 代码块 + 一张 matplotlib 图）：docx 与 pdf / html 两项共用
_CHECK_DOC_SETUP = r'''
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(["方案A", "方案B"], [100, 80])
ax.set_title("成本对比 (-1.5)")
fig.savefig(CHECK + "/chart.png", dpi=110)
plt.close(fig)
open(CHECK + "/report.md", "w", encoding="utf-8").write("""# 项目方案对比

这是第一行中文，
这是第二行中文，不应出现多余空格。

| 方案 | 成本 | 周期 |
|------|------|------|
| A | 100 | 3 周 |
| B | 80 | 5 周 |

```python
print("你好")
```

![成本对比图](chart.png)
""")
'''

_CHECK_MD_DOCX = (
    _CHECK_DOC_SETUP
    + r"""
code, res = tool("mdconv", CHECK + "/report.md", "--to", "docx", "--out-dir", CHECK, "--name", "校验报告")
assert code == 0 and res.get("ok"), res
assert res["images_embedded"] == 1 and not res["images_missing"], res
import docx
document = docx.Document(CHECK + "/校验报告.docx")
text = "\n".join(p.text for p in document.paragraphs)
assert "项目方案对比" in text, text[:300]
assert "这是第一行中文，这是第二行中文，不应出现多余空格。" in text, "中文硬换行被变成了空格或断开：" + text[:300]
assert len(document.tables) >= 1 and document.tables[0].cell(1, 0).text == "A", "表格没有转出来"
assert len(document.inline_shapes) >= 1, "没有内嵌图片"
styles = [s for s in document.styles if s.name == "Table"]
assert styles and "w:tblBorders" in styles[0].element.xml, "Table 样式没有边框定义"
DETAIL = "docx %d 字节，表格 %d 个，图片 %d 张" % (os.path.getsize(CHECK + "/校验报告.docx"), len(document.tables), len(document.inline_shapes))
"""
)

_CHECK_MD_PDF_HTML = (
    _CHECK_DOC_SETUP
    + r"""
code, res = tool("mdconv", CHECK + "/report.md", "--to", "pdf", "--to", "html", "--out-dir", CHECK, "--name", "校验报告", "--toc")
assert code == 0 and res.get("ok"), res
pdf = [o for o in res["outputs"] if o["path"].endswith(".pdf")][0]
assert pdf["pages"] >= 1, pdf
assert pdf["bytes"] < 3 * 1024 * 1024, "PDF 体积 %d 字节，字体子集化可能没生效" % pdf["bytes"]
import pymupdf
with pymupdf.open(pdf["path"]) as doc:
    page_text = "".join(page.get_text() for page in doc)
assert "项目方案对比" in page_text and "成本" in page_text, "PDF 里抽不出中文文本：" + page_text[:200]
html = open(CHECK + "/校验报告.html", encoding="utf-8").read()
assert "data:image/" in html, "HTML 里没有内嵌图片"
assert 'id="TOC"' in html and 'href="#' in html, "--toc 没有生成目录（pandoc 模板变量与版本不匹配？）"
for bad in ('src="http', "src='http", 'href="http', "href='http", "<link", "@import", "<script"):
    assert bad not in html, "HTML 含外部引用：" + bad
DETAIL = "pdf %d 页 %d 字节，html %d 字节" % (pdf["pages"], pdf["bytes"], len(html.encode("utf-8")))
"""
)

_CHECK_PDFTOOL = r"""
import pymupdf
def make(path, pages, noisy=False):
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), "Page %d of %s sample text" % (i + 1, os.path.basename(path)), fontsize=14)
        if noisy:
            from PIL import Image
            buf = io.BytesIO()
            Image.frombytes("RGB", (900, 900), os.urandom(900 * 900 * 3)).save(buf, "PNG")
            page.insert_image(pymupdf.Rect(40, 150, 540, 650), stream=buf.getvalue())
    doc.save(path)
    doc.close()

def pages_of(path):
    with pymupdf.open(path) as d:
        return d.page_count

def images_per_page(path):
    with pymupdf.open(path) as d:
        return [len(p.get_images()) for p in d]

a, b, heavy, six = (CHECK + "/" + n for n in ("a.pdf", "b.pdf", "heavy.pdf", "six.pdf"))
make(a, 3); make(b, 2); make(heavy, 2, noisy=True); make(six, 6)
out = CHECK + "/out"

code, res = tool("pdftool", "merge", a, b, "--out-dir", out, "--name", "merged")
assert code == 0 and pages_of(out + "/merged.pdf") == 5, ("merge", res)

code, res = tool("pdftool", "watermark", a, "--text", "机密", "--out-dir", out, "--name", "wm")
assert code == 0, ("watermark", res)
assert images_per_page(out + "/wm.pdf") == [1, 1, 1], "每页应恰好多一张水印图"
assert res["after"] < res["before"] + 100000, "水印让体积暴涨：%s" % res

code, res = tool("pdftool", "compress", heavy, "--level", "3", "--out-dir", out, "--name", "small")
assert code == 0 and res.get("smaller") and pages_of(out + "/small.pdf") == 2, ("compress", res)
compress_detail = "%d→%d 字节" % (res["before"], res["after"])

code, res = tool("pdftool", "to-images", a, "--out-dir", out + "/img3", "--dpi", "72")
assert code == 0 and res["mode"] == "images" and len(res["outputs"]) == 3, ("to-images ≤4 页", res)
code, res = tool("pdftool", "to-images", six, "--out-dir", out + "/img6", "--dpi", "72")
assert code == 0 and res["mode"] == "zip" and len(zipfile.ZipFile(res["outputs"][0]["path"]).namelist()) == 6, ("to-images >4 页", res)

code, res = tool("pdftool", "to-md", a, "--out-dir", out + "/md")
assert code == 0 and "Page 1" in res["preview"], ("to-md", res)

enc = CHECK + "/enc.pdf"
doc = pymupdf.open(a)
doc.save(enc, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
doc.close()
code, res = tool("pdftool", "info", enc)
assert code == 3 and "加密" in res["error"], ("加密 PDF 应退出码 3", code, res)
DETAIL = "合并 / 水印 / 压缩（%s）/ 转图 / 转 Markdown / 加密 PDF 退出码 3" % compress_detail
"""

_CHECK_OFFICE2MD = r"""
import docx
from pptx import Presentation
prs = Presentation()
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "产品路线图"
slide.placeholders[1].text_frame.text = "第一阶段：调研"
prs.save(CHECK + "/deck.pptx")
code, res = tool("office2md", CHECK + "/deck.pptx", "-o", CHECK + "/deck.md")
assert code == 0, ("pptx", res)
text = open(CHECK + "/deck.md", encoding="utf-8").read()
assert "## 第 1 页：产品路线图" in text and "- 第一阶段：调研" in text, text

document = docx.Document()
document.add_heading("季度报告", 1)
document.add_paragraph("正文一段。")
document.save(CHECK + "/r.docx")
code, res = tool("office2md", CHECK + "/r.docx", "-o", CHECK + "/r.md")
assert code == 0, ("docx", res)
text = open(CHECK + "/r.md", encoding="utf-8").read()
assert "# 季度报告" in text and "正文一段。" in text, text

open(CHECK + "/old.doc", "wb").write(b"x")
code, res = tool("office2md", CHECK + "/old.doc")
assert code == 2 and "旧版" in res["error"], ("旧版 .doc 应退出码 2", code, res)
DETAIL = "pptx、docx 转 Markdown 正常，旧版 .doc 退出码 2"
"""

_CHECK_SAFE_UNZIP = r"""
raw = "文档.txt".encode("gbk")
placeholder = b"G" * len(raw)
path = CHECK + "/gbk.zip"
with zipfile.ZipFile(path, "w") as zf:
    zf.writestr(placeholder.decode(), "gbk content")
    zf.writestr("../evil.txt", "x")
    zf.writestr("ok/a.txt", "a")
data = open(path, "rb").read()
assert data.count(placeholder) == 2, "造测试包失败"
open(path, "wb").write(data.replace(placeholder, raw))      # 条目没有 UTF-8 标志位、名字字节是 GBK：Windows 中文版压缩软件的包
dest = CHECK + "/unzipped"
code, res = tool("safe_unzip", path, "-d", dest)
assert code == 0 and res["fixed_names"] == 1, res
assert os.path.isfile(dest + "/文档.txt"), os.listdir(dest)
assert os.path.isfile(dest + "/ok/a.txt")
assert [s["reason"] for s in res["skipped"] if s["name"] == "../evil.txt"] == ["路径含 .."], res["skipped"]
assert not os.path.exists(CHECK + "/evil.txt"), "路径穿越的条目被写到了目录之外"
DETAIL = "GBK 文件名已修回，../evil.txt 被拒"
"""

_DELIVERY_CHECKS = (
    (
        "md_docx",
        "中文 Markdown（表格 / 代码块 / matplotlib 图）→ docx，回读文本、表格、图片与 Table 边框",
        _CHECK_MD_DOCX,
    ),
    (
        "md_pdf_html",
        "同一份 Markdown → pdf（页数、中文可抽取、< 3 MB）与 html（含 data:image、无外链）",
        _CHECK_MD_PDF_HTML,
    ),
    (
        "pdftool",
        "pdftool：合并 / 水印 / 压缩 / 转图（≤ 4 页与 > 4 页）/ 转 Markdown / 加密 PDF 退出码 3",
        _CHECK_PDFTOOL,
    ),
    ("office2md", "office2md：pptx 与 docx 转 Markdown，旧版 .doc 退出码 2", _CHECK_OFFICE2MD),
    ("safe_unzip", "safe_unzip：GBK 文件名修复与 ../evil 被拒", _CHECK_SAFE_UNZIP),
)


def delivery_check_code(name: str, delivery_dir: str = modal_image.DELIVERY_DIR, work: str = "/work") -> str:
    """某一项功能自检的完整 Python 源码（delivery_dir 与 work 默认是镜像里的真实路径；离线测试用临时目录替换）。"""
    body = next(code for key, _, code in _DELIVERY_CHECKS if key == name)
    full = _CHECK_PRELUDE + body + _CHECK_POSTLUDE
    return full.replace("@@NAME@@", name).replace("@@D@@", delivery_dir).replace("@@W@@", work)


def _version_tuple(text: str) -> tuple:
    match = re.search(r"(\d+(?:\.\d+)+)", text)
    return tuple(int(p) for p in match.group(1).split(".")) if match else (0,)


def _delivery_acceptance(sb: Any, c: "_Check", frozen: dict) -> None:
    """文件交付：脚本与 reference.docx 齐全、pandoc 版本、中文字体、五项功能自检、关键库版本。"""
    print("  —— 文件交付 ——")
    expected = (*modal_image.DELIVERY_ASSETS, "reference.docx")
    listing = f"for f in {' '.join(expected)}; do test -f {modal_image.DELIVERY_DIR}/$f || echo MISSING:$f; done"
    code, out, _ = _run(sb, ("bash", "-c", listing))
    c.expect(
        f"{modal_image.DELIVERY_DIR} 里的脚本、样式与 reference.docx 齐全",
        code == 0 and "MISSING" not in out,
        out.strip()[:200],
    )

    code, out, _ = _run(sb, ("pandoc", "--version"))
    first = out.splitlines()[0] if out.strip() else ""
    c.expect("pandoc 版本 ≥ 2.14", code == 0 and _version_tuple(first) >= (2, 14), first)
    code, out, _ = _run(sb, ("fc-match", "Noto Sans CJK SC"))
    c.expect("fontconfig 找得到 Noto Sans CJK SC", code == 0 and "Noto" in out and "CJK" in out, out.strip()[:120])

    for name, label, _ in _DELIVERY_CHECKS:
        code, out, err = _run(sb, ("python", "-c", delivery_check_code(name)), timeout=300)
        sentinel = f"DELIVERY_CHECK_OK:{name}"
        passed = code == 0 and sentinel in out
        detail = out.split(sentinel, 1)[1].strip()[:150] if passed else (err.strip() or out.strip())[-300:]
        c.expect(label, passed, detail)

    for package in ("pymupdf", "pymupdf4llm", "weasyprint"):
        c.expect(f"pip freeze 里有 {package}", package in frozen, frozen.get(package, "缺少"))
    print("  —— 文件交付相关版本（写进 PR 说明 / 记下来以便以后钉版本）——")
    print(f"     {first or 'pandoc 版本未取到'}")
    for package in (
        "pymupdf",
        "pymupdf4llm",
        "pymupdf-layout",
        "onnxruntime",
        "weasyprint",
        "python-docx",
        "python-pptx",
        "pillow",
        "pypdf",
    ):
        print(f"     {package}=={frozen.get(package, '（未安装）')}")


def _acceptance(modal: Any, app: Any, image_name: str) -> int:
    """在一个临时沙箱里验收镜像（创建参数与运行时一致）。沙箱在 finally 里终止，包括 Ctrl-C。返回失败项数。"""
    print(f"\n== 验收镜像 {image_name} ==")
    sb = None
    try:
        try:
            sb = modal.Sandbox.create(
                "sleep",
                "infinity",
                **modal_sandbox.sandbox_create_kwargs(
                    modal,
                    app,
                    tags={"svc": "gnk48", "role": "image-check"},
                    image_name=image_name,
                    timeout=600,
                    idle_timeout=120,
                ),
            )
        except Exception as e:
            exc_cls = getattr(getattr(modal, "exception", None), "NotFoundError", None)
            if exc_cls is not None and isinstance(e, exc_cls):
                print("❌ 镜像不存在：请去掉 --check-only 重新运行本脚本来构建并发布它。")
            else:
                print(f"❌ 无法创建验收沙箱：{modal_sandbox.explain(e)}")
            return 1

        c = _Check()
        code, out, _ = _run(sb, ("python", "--version"))
        c.expect("python 版本", code == 0 and modal_image.IMAGE_PYTHON_VERSION in out, out.strip())
        code, out, _ = _run(sb, ("python3", "--version"))
        c.expect("python3 版本", code == 0 and modal_image.IMAGE_PYTHON_VERSION in out, out.strip())
        code, out, _ = _run(sb, ("id", "-u"))
        c.expect("以 root 运行（id -u = 0）", code == 0 and out.strip() == "0", out.strip())
        code, out, _ = _run(sb, ("pwd",))
        c.expect("工作目录 pwd = /work", out.strip() == "/work", out.strip())
        code, out, _ = _run(sb, ("bash", "-c", "echo $HOME"))
        c.expect("HOME = /work", out.strip() == "/work", out.strip())
        code, _, _ = _run(sb, ("bash", "-c", "touch /work/outputs/.w && rm /work/outputs/.w"))
        c.expect("/work/outputs 可写", code == 0)

        code, _, err = _run(sb, ("python", "-c", _IMPORT_CHECK))
        c.expect("一次导入全部库", code == 0, err.strip()[-200:] if code else "")

        code, out, _ = _run(sb, ("pip", "freeze"))
        frozen = _freeze_map(out)
        mismatched = []
        for line in modal_image.read_pinned_requirements():
            if "==" not in line:
                continue
            name, _, version = line.partition("==")
            if frozen.get(_norm(name)) != version.strip():
                mismatched.append(f"{name}: 期望 {version.strip()}，实际 {frozen.get(_norm(name))}")
        c.expect(
            "pip freeze 与 deploy/sandbox/requirements.txt 的固定版本一致",
            code == 0 and not mismatched,
            "; ".join(mismatched),
        )
        print("  —— pip freeze（想钉 PIP_EXTRA 的版本时参考）——")
        for line in out.splitlines():
            print(f"     {line}")

        missing = []
        for tool in _CLI_TOOLS:
            code, _, _ = _run(sb, ("bash", "-c", f"command -v {tool}"))
            if code != 0:
                missing.append(tool)
        c.expect("命令行工具齐全", not missing, "缺少: " + ", ".join(missing) if missing else "")
        code, _, _ = _run(sb, ("find", "/work", "-maxdepth", "0", "-printf", ""))
        c.expect("GNU find 支持 -printf（产物收集依赖它）", code == 0)

        code, out, _ = _run(sb, ("bash", "-c", "echo $MPLBACKEND $MATPLOTLIBRC $MPLCONFIGDIR"))
        c.expect("matplotlib 环境变量", out.strip() == "Agg /opt/mplrc /opt/mplcache", out.strip())

        selfcheck = modal_image.font_selfcheck_py("/work/outputs/selftest.png")
        code, out, err = _run(sb, ("python", "-c", selfcheck))
        png_ok = False
        if code == 0:
            try:
                data = sb.filesystem.read_bytes("/work/outputs/selftest.png")
                with Image.open(io.BytesIO(data)) as img:
                    img.verify()
                png_ok = len(data) > 0
            except Exception as e:
                err = f"取回或校验 PNG 失败: {type(e).__name__}"
        c.expect(
            "中文与负号出图（无 Glyph missing / findfont 噪声）",
            code == 0 and png_ok,
            (err.strip()[-200:] if not png_ok else ""),
        )
        _run(sb, ("rm", "-f", "/work/outputs/selftest.png"))

        _delivery_acceptance(sb, c, frozen)

        if config.MODAL_BLOCK_NETWORK:
            print("  ℹ️ MODAL_BLOCK_NETWORK=true，跳过公网检查")
        else:
            code, out, err = _run(
                sb,
                (
                    "python",
                    "-c",
                    "import urllib.request; print(urllib.request.urlopen('https://pypi.org', timeout=10).status)",
                ),
            )
            if code == 0 and out.strip() == "200":
                c.ok("公网可达（pypi.org）")
            else:
                c.warn("公网检查没通过（不算失败）", err.strip()[-120:])
        return c.failed
    finally:
        if sb is not None:
            try:
                sb.terminate(wait=False)
            except Exception:
                pass


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    name = (args.name or config.MODAL_IMAGE_NAME).strip()

    if not config.MODAL_TOKENS_PRESENT:
        print("❌ 没有配置 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET：请把令牌写进 .env（令牌只放在 .env 里）后重试。")
        return 2
    try:
        modal = modal_sandbox.load_modal()
    except Exception as e:
        print(f"❌ 无法导入 modal 包（请先 uv sync）: {modal_sandbox.redact(f'{type(e).__name__}: {e}')[:200]}")
        return 2

    try:
        if not args.check_only:
            pinned = modal_image.read_pinned_requirements()
            apt = [*modal_image.APT_PACKAGES, *(modal_image.APT_OPTIONAL if args.with_optional else ())]
            print("== 构建计划 ==")
            print(f"  镜像名: {name}")
            print(f"  基础: debian_slim, Python {modal_image.IMAGE_PYTHON_VERSION}")
            print(f"  apt: {' '.join(apt)}")
            print(f"  pip: {' '.join([*pinned, *modal_image.PIP_EXTRA])}")
            print(f"  强制重建: {'是' if args.force else '否（命中 Modal 缓存时不重建）'}")
            print("⚠️ 这会在 Modal 上构建镜像，产生少量费用，可能需要几分钟。")
            if not args.yes:
                try:
                    answer = input("确认继续？输入 yes 继续: ").strip().lower()
                except EOFError:
                    answer = ""
                if answer not in ("yes", "y"):
                    print("已取消。")
                    return 1
            try:
                app = modal.App.lookup(config.MODAL_APP_NAME, create_if_missing=True)
                image = modal_image.build_image(modal, with_optional=args.with_optional, force=args.force)
                with modal.enable_output():
                    image.build(app)
                image.publish(name)
            except Exception as e:
                print(f"❌ 构建失败: {modal_sandbox.explain(e, limit=500)}")
                return 1
            print(f"✅ 镜像已发布：{name}")
        else:
            try:
                app = modal.App.lookup(config.MODAL_APP_NAME, create_if_missing=True)
            except Exception as e:
                print(f"❌ 无法连接 Modal: {modal_sandbox.explain(e)}")
                return 1

        try:
            failed = _acceptance(modal, app, name)
        except Exception as e:
            print(f"❌ 验收过程出错: {modal_sandbox.explain(e)}")
            failed = 1
    except KeyboardInterrupt:
        print("\n已中断（临时沙箱已清理）。")
        return 130

    if failed:
        print(f"\n❌ 验收有 {failed} 项没通过，请按上面的提示处理。")
        return 1
    print(f"\n✅ 镜像已发布并通过验收：{name}。如果与 .env 里的 MODAL_IMAGE_NAME 不同，请改成它。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
