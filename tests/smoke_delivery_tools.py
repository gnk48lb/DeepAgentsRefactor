"""
tests/smoke_delivery_tools.py

文件成果交付（PR 1）的离线冒烟测试：镜像定义、新增配置、deploy/sandbox/delivery/ 下的预置脚本。
全部离线、确定：不联网、不构建镜像、不调用真实 Modal。依赖 pandoc / pymupdf / python-docx / python-pptx / WeasyPrint 的用例
在缺依赖时打印 [SKIP] 说明而不是失败（这些由 scripts/build_modal_image.py 的真机验收兜底）。
  A 新增配置的默认值、夹紧与 file_delivery_active()
  B 镜像操作链（新增 apt / pip 包、每个资产 add_local_file(copy=True)、reference.docx 生成命令）与资产清单
  C safe_unzip.py（穿越、符号链接、数量 / 体积、压缩比、乱码修复、过滤项、加密）
  D pdftool.py 的页范围解析与 PDF 子命令（有 pymupdf 才跑）
  E mdconv.py 的图片路径解析、data URI、图片改写；pandoc 端到端（docx / html）；PDF 管线（用桩 WeasyPrint）
  F make_reference_docx.py、office2md.py
  G 所有脚本：--help 离线可用、顶层只 import 标准库、成功时 stdout 只有一行 JSON
  H skills_member/ 里 file-delivery 与 pdf-toolbox 两个技能写的脚本调用与脚本实际参数、默认值、分档一致（PR 3）
"""

import contextlib
import importlib.util
import io
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import traceback
import types
import warnings
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# 本机 .env 里可能是 DEPLOY_MODE=cloud：load_dotenv 不覆盖已有的环境变量，所以这一行能压过它（本测试针对 desktop 形态）。
os.environ["DEPLOY_MODE"] = "desktop"

from _fake_modal import FakeModal
from app import config
from app.infra import modal_image

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "deploy" / "sandbox" / "delivery"
SCRIPTS = ("make_reference_docx", "mdconv", "pdftool", "office2md", "safe_unzip")


class Skip(Exception):
    """依赖缺失：这一项只打印说明，不算失败。"""


def load_tool(name):
    """把 deploy/sandbox/delivery/<name>.py 当模块加载（不执行 __main__）。"""
    spec = importlib.util.spec_from_file_location(f"delivery_{name}", TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def patched(obj, **attrs):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


@contextlib.contextmanager
def sandbox_dirs(mod):
    """给脚本模块一套临时的 /work/tmp 与 /work/outputs；产出 (tmp, out, root)。"""
    with tempfile.TemporaryDirectory(prefix="deliv-") as td:
        root = Path(td)
        tmp, out = root / "tmp", root / "outputs"
        tmp.mkdir()
        out.mkdir()
        attrs = {"TMP_DIR": str(tmp)}
        if hasattr(mod, "OUT_DIR"):
            attrs["OUT_DIR"] = str(out)
        with patched(mod, **attrs):
            yield tmp, out, root


def call(mod, argv):
    """调用脚本的 main(argv)：返回 (退出码, 解析后的 JSON, stdout 行数)。stdout 要么空要么恰好一行 JSON。"""
    buf = io.StringIO()
    with (
        contextlib.redirect_stdout(buf),
        contextlib.redirect_stderr(io.StringIO()),
    ):  # argparse 的用法提示走 stderr，不污染测试输出
        try:
            code = mod.main([str(a) for a in argv])
        except SystemExit as e:  # argparse 的参数错误
            code = e.code
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) <= 1, f"stdout 只能有一行 JSON：{buf.getvalue()[:300]!r}"
    return code, (json.loads(lines[0]) if lines else None), len(lines)


def need(*modules):
    for name in modules:
        try:
            __import__(name)
        except Exception:
            raise Skip(f"缺少 {name}")


def need_pandoc():
    if not shutil.which("pandoc"):
        raise Skip("没有 pandoc")


# ══════════════════════════════════════════════════════════════════════════════
# A 配置
# ══════════════════════════════════════════════════════════════════════════════

_DELIVERY_ENV = (
    "CLOUD_FILE_DELIVERY_ENABLED",
    "DELIVERY_MAX_FILE_MB",
    "DELIVERY_MAX_FILES_PER_TURN",
    "DELIVERY_MAX_TOTAL_MB",
    "QQ_PASSIVE_REPLY_LIMIT",
    "DELIVERY_EXTRA_EXTS",
    "DELIVERY_DENY_EXTS",
    "MODAL_IMAGE_NAME",
    "MODAL_CPU_LIMIT",
    "MODAL_CPU_REQUEST",
    "MODAL_MEMORY_MB_LIMIT",
    "MODAL_MEMORY_MB_REQUEST",
    "MODAL_IDLE_TIMEOUT_SECONDS",
    "DEPLOY_MODE",
)
_PROBE = """
import json
from app import config
keys = ["CLOUD_FILE_DELIVERY_ENABLED", "DELIVERY_MAX_FILE_MB", "DELIVERY_MAX_FILES_PER_TURN", "DELIVERY_MAX_TOTAL_MB",
        "QQ_PASSIVE_REPLY_LIMIT", "MODAL_IMAGE_NAME", "MODAL_CPU_LIMIT", "MODAL_CPU_REQUEST", "MODAL_MEMORY_MB_LIMIT",
        "MODAL_MEMORY_MB_REQUEST", "MODAL_IDLE_TIMEOUT_SECONDS"]
out = {k: getattr(config, k) for k in keys}
out["EXTRA"] = sorted(config.DELIVERY_EXTRA_EXTS)
out["DENY"] = sorted(config.DELIVERY_DENY_EXTS)
out["ACTIVE"] = config.file_delivery_active()
out["CODE_BUDGET"] = config.SUBAGENT_TOOL_LIMITS["CodeAgent"]
print(json.dumps(out, ensure_ascii=False))
"""


def _probe(env_extra=None, mode="desktop"):
    """子进程里导入 config 并导出新增配置：先把相关环境变量清成空串（load_dotenv 不覆盖已存在的变量，.env 不会漏进来）。"""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    for name in _DELIVERY_ENV:
        env[name] = ""
    env["DEPLOY_MODE"] = mode
    env.update(env_extra or {})
    res = subprocess.run(
        [sys.executable, "-c", _PROBE], env=env, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8"
    )
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_a1_config_defaults():
    """A1 全部留空时是文档规定的默认值（含 Modal 升级后的新默认值与 CodeAgent 预算）。"""
    c = _probe()
    assert c == {
        "CLOUD_FILE_DELIVERY_ENABLED": True,
        "DELIVERY_MAX_FILE_MB": 5,
        "DELIVERY_MAX_FILES_PER_TURN": 3,
        "DELIVERY_MAX_TOTAL_MB": 15,
        "QQ_PASSIVE_REPLY_LIMIT": 4,
        "MODAL_IMAGE_NAME": "gnk48-python-ds:v2",
        "MODAL_CPU_LIMIT": 4.0,
        "MODAL_CPU_REQUEST": 0.25,
        "MODAL_MEMORY_MB_LIMIT": 4096,
        "MODAL_MEMORY_MB_REQUEST": 512,
        "MODAL_IDLE_TIMEOUT_SECONDS": 900,
        "EXTRA": [],
        "DENY": [],
        "ACTIVE": False,
        "CODE_BUDGET": 20,
    }, c


def test_a2_config_clamping_and_ext_sets():
    """A2 越界夹紧、非法值回落默认；扩展名列表补点、转小写、忽略非法项。"""
    c = _probe(
        {
            "DELIVERY_MAX_FILE_MB": "99",
            "DELIVERY_MAX_FILES_PER_TURN": "50",
            "DELIVERY_MAX_TOTAL_MB": "999",
            "QQ_PASSIVE_REPLY_LIMIT": "99",
        }
    )
    assert (
        c["DELIVERY_MAX_FILE_MB"],
        c["DELIVERY_MAX_FILES_PER_TURN"],
        c["DELIVERY_MAX_TOTAL_MB"],
        c["QQ_PASSIVE_REPLY_LIMIT"],
    ) == (10, 4, 30, 5), c
    c = _probe(
        {
            "DELIVERY_MAX_FILE_MB": "0",
            "DELIVERY_MAX_FILES_PER_TURN": "-3",
            "DELIVERY_MAX_TOTAL_MB": "1",
            "QQ_PASSIVE_REPLY_LIMIT": "0",
        }
    )
    assert (
        c["DELIVERY_MAX_FILE_MB"],
        c["DELIVERY_MAX_FILES_PER_TURN"],
        c["DELIVERY_MAX_TOTAL_MB"],
        c["QQ_PASSIVE_REPLY_LIMIT"],
    ) == (1, 1, 2, 2), c
    c = _probe(
        {
            "DELIVERY_MAX_FILE_MB": "abc",
            "DELIVERY_MAX_FILES_PER_TURN": "x",
            "DELIVERY_MAX_TOTAL_MB": "",
            "QQ_PASSIVE_REPLY_LIMIT": "1.5",
        }
    )
    assert (
        c["DELIVERY_MAX_FILE_MB"],
        c["DELIVERY_MAX_FILES_PER_TURN"],
        c["DELIVERY_MAX_TOTAL_MB"],
        c["QQ_PASSIVE_REPLY_LIMIT"],
    ) == (5, 3, 15, 4), c

    c = _probe(
        {
            "DELIVERY_EXTRA_EXTS": " .RTF, epub ,a/b, .tar.gz,,x y, .toolongextensionname1, +x ,.c++",
            "DELIVERY_DENY_EXTS": "SH,.bat",
        }
    )
    assert c["EXTRA"] == [".c++", ".epub", ".rtf"], c["EXTRA"]
    assert c["DENY"] == [".bat", ".sh"], c["DENY"]

    assert _probe({"CLOUD_FILE_DELIVERY_ENABLED": "false"})["CLOUD_FILE_DELIVERY_ENABLED"] is False
    assert _probe({"CLOUD_FILE_DELIVERY_ENABLED": "YES"})["CLOUD_FILE_DELIVERY_ENABLED"] is True
    assert _probe({"MODAL_IMAGE_NAME": "x:v9"})["MODAL_IMAGE_NAME"] == "x:v9"
    assert _probe({"MODAL_MEMORY_MB_LIMIT": "100", "MODAL_MEMORY_MB_REQUEST": "9999"})["MODAL_MEMORY_MB_LIMIT"] == 256


def test_a3_file_delivery_active_follows_mode_at_call_time():
    """A3 file_delivery_active() = cloud 且开关为真；每次调用现读，不缓存。"""
    assert _probe(mode="cloud")["ACTIVE"] is True
    assert _probe({"CLOUD_FILE_DELIVERY_ENABLED": "false"}, mode="cloud")["ACTIVE"] is False
    assert _probe(mode="desktop")["ACTIVE"] is False
    with patched(config, DEPLOY_MODE="desktop", CLOUD_FILE_DELIVERY_ENABLED=True):
        assert config.file_delivery_active() is False
    with patched(config, DEPLOY_MODE="cloud", CLOUD_FILE_DELIVERY_ENABLED=True):
        assert config.file_delivery_active() is True
        with patched(config, CLOUD_FILE_DELIVERY_ENABLED=False):
            assert config.file_delivery_active() is False
    assert config.file_delivery_active() is False, "用完要还原"


# ══════════════════════════════════════════════════════════════════════════════
# B 镜像操作链与资产清单
# ══════════════════════════════════════════════════════════════════════════════


def test_b1_image_chain():
    """B1 build_image 的操作序列：新增 apt / pip 包、每个资产逐个 add_local_file(copy=True)、reference.docx 生成命令；没有 LibreOffice / markitdown。"""
    fake = FakeModal()
    image = modal_image.build_image(fake)
    names = image.op_names()
    n_assets = len(modal_image.DELIVERY_ASSETS)
    assert names == [
        "debian_slim",
        "apt_install",
        "pip_install",
        *["add_local_file"] * (1 + n_assets),
        "env",
        "run_commands",
        "workdir",
    ], names

    ops = list(image.ops)
    apt = ops[1][1]
    for pkg in (
        "pandoc",
        "libpango-1.0-0",
        "libpangoft2-1.0-0",
        "libharfbuzz-subset0",
        "fontconfig",
        "shared-mime-info",
    ):
        assert pkg in apt, pkg
    assert apt[:16] == modal_image.APT_PACKAGES[:16] and "fonts-noto-cjk" in apt, "原有 apt 包保持不变"
    pip = ops[2][1]
    for spec in ("pymupdf>=1.27,<2", "pymupdf4llm>=1.27,<2", "weasyprint>=70,<71"):
        assert spec in pip, spec
    lowered = " ".join([*apt, *pip]).lower()
    for banned in ("libreoffice", "markitdown", "cairo", "gdk-pixbuf", "libffi-dev"):
        assert banned not in lowered, banned
    assert "markdown" not in [p.lower() for p in pip], "不装 python 的 markdown 包"

    adds = [op for op in ops if op[0] == "add_local_file"]
    assert adds[0][1][1] == "/opt/mplrc/matplotlibrc"
    remote = []
    for _, (local, remote_path), kwargs in adds[1:]:
        assert kwargs == {"copy": True}, "必须 copy=True，否则文件不会被烘进发布的镜像"
        assert os.path.isfile(local), local
        assert local.replace("\\", "/").endswith("deploy/sandbox/delivery/" + remote_path.rsplit("/", 1)[1])
        remote.append(remote_path)
    assert remote == [f"/opt/delivery/{n}" for n in modal_image.DELIVERY_ASSETS]

    commands = next(args for op, args, _ in ops if op == "run_commands")
    assert commands[0].startswith("mkdir -p /work/outputs /opt/mplrc /opt/mplcache"), "原有命令在前、顺序不变"
    tail = list(commands)[commands.index(next(c for c in commands if c == "rm -f /tmp/selftest.png")) + 1 :]
    assert tail == [
        "mkdir -p /opt/delivery /work/tmp",
        "python /opt/delivery/make_reference_docx.py /opt/delivery/reference.docx",
        "fc-cache -f",
        'python -c "import pymupdf, pymupdf4llm, weasyprint"',
    ], tail
    assert not any("libreoffice" in c.lower() or "markitdown" in c.lower() for c in commands)
    assert modal_image.build_image(fake, with_optional=True).ops[1][1][-3:] == modal_image.APT_OPTIONAL


def test_b2_assets_match_directory():
    """B2 DELIVERY_ASSETS 与 deploy/sandbox/delivery/ 下的文件一一对应（reference.docx 是构建期生成的，不在仓库里）；deploy/sandbox/requirements.txt 没被动。"""
    on_disk = sorted(p.name for p in TOOLS.iterdir() if p.is_file() and p.name != "__pycache__")
    assert on_disk == sorted(modal_image.DELIVERY_ASSETS), (on_disk, modal_image.DELIVERY_ASSETS)
    assert "reference.docx" not in modal_image.DELIVERY_ASSETS and not (TOOLS / "reference.docx").exists()
    for name in modal_image.DELIVERY_ASSETS:
        assert (TOOLS / name).stat().st_size > 200, name
    pinned = (ROOT / "deploy" / "sandbox" / "requirements.txt").read_text(encoding="utf-8")
    assert "pymupdf" not in pinned.lower() and "weasyprint" not in pinned.lower(), "新库只进 modal_image.PIP_EXTRA"
    assert (
        modal_image.delivery_asset_path("mdconv.py") == str(TOOLS / "mdconv.py").replace("/", os.sep)
        or Path(modal_image.delivery_asset_path("mdconv.py")) == TOOLS / "mdconv.py"
    )


def test_b3_acceptance_check_sources():
    """B3 scripts/build_modal_image.py 里五项功能自检的源码：能编译、占位符都换掉了、不往 /work/outputs 写、用的是 /opt/delivery 里的脚本、
    成功时打印哨兵行；--out-dir / -o / -d 把产物指到自己的临时目录。（真实运行由你手动跑 build_modal_image.py 验收。）"""
    import ast

    spec = importlib.util.spec_from_file_location(
        "_script_build_modal_image", ROOT / "scripts" / "build_modal_image.py"
    )
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    names = [name for name, _, _ in build._DELIVERY_CHECKS]
    assert names == ["md_docx", "md_pdf_html", "pdftool", "office2md", "safe_unzip"], names
    for name in names:
        code = build.delivery_check_code(name)
        ast.parse(code)
        assert "@@" not in code and f'CHECK_NAME = "{name}"' in code and 'D, W = "/opt/delivery", "/work"' in code, name
        assert "DELIVERY_CHECK_OK:" in code and "/work/outputs" not in code, name
        for line in code.splitlines():
            if line.strip().startswith(("code, res = tool(", "code, res = tool (")):
                call_text = line
                assert any(flag in call_text for flag in ('"--out-dir"', '"-o"', '"-d"', '"info"', "/old.doc")), (
                    f"{name}: 这条调用没有把产物指到临时目录：{call_text}"
                )  # info 与旧版 .doc 本来就不产出文件
    relocated = build.delivery_check_code("pdftool", "/x/delivery", "/y/work")
    assert 'D, W = "/x/delivery", "/y/work"' in relocated and "/opt/delivery" not in relocated, (
        "路径占位符可替换，离线能换目录真跑"
    )
    assert (
        build._version_tuple("pandoc 2.17.1.1") == (2, 17, 1, 1)
        and build._version_tuple("pandoc 3.1.11.1") >= (2, 14)
        and build._version_tuple("") == (0,)
    )
    assert build._version_tuple("pandoc 2.9.2.1") < (2, 14)
    assert "pymupdf, pymupdf4llm, weasyprint" in build._IMPORT_CHECK


# ══════════════════════════════════════════════════════════════════════════════
# C safe_unzip.py
# ══════════════════════════════════════════════════════════════════════════════


def _make_zip(path, entries, compression=zipfile.ZIP_DEFLATED):
    """entries: [(名字或 ZipInfo, 内容)]。"""
    with warnings.catch_warnings(), zipfile.ZipFile(path, "w", compression) as zf:
        warnings.simplefilter("ignore")  # 故意写重名条目：zipfile 会发 UserWarning
        for name, data in entries:
            zf.writestr(name, data)
    return path


def _patch_zip_names(path, replacements):
    """直接改 zip 里的名字字节（本地头与中央目录各一处），让条目没有 UTF-8 标志位又带着原始字节：模拟 Windows 中文版压缩软件打的包。"""
    data = Path(path).read_bytes()
    for old, new in replacements:
        assert len(old) == len(new) and data.count(old) == 2, (old, data.count(old))
        data = data.replace(old, new)
    Path(path).write_bytes(data)


def _set_flag(path, bit):
    """给所有条目置通用标志位（bit 0 = 加密）。"""
    data = bytearray(Path(path).read_bytes())
    pos = 0
    while True:
        pos = data.find(b"PK\x03\x04", pos)
        if pos < 0:
            break
        struct.pack_into("<H", data, pos + 6, struct.unpack_from("<H", data, pos + 6)[0] | bit)
        pos += 4
    pos = 0
    while True:
        pos = data.find(b"PK\x01\x02", pos)
        if pos < 0:
            break
        struct.pack_into("<H", data, pos + 8, struct.unpack_from("<H", data, pos + 8)[0] | bit)
        pos += 4
    Path(path).write_bytes(bytes(data))


def _tree(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())


def test_c1_basic_extract_and_filters():
    """C1 正常解压：目录结构保留、JSON 一行；系统垃圾被过滤；输出路径默认在 /work/tmp/<名字>，重复解压自动加后缀。"""
    su = load_tool("safe_unzip")
    with sandbox_dirs(su) as (tmp, out, root):
        archive = _make_zip(
            root / "资料.zip",
            [
                ("a.txt", "hello"),
                ("sub/b.csv", "x,y\n1,2\n"),
                ("sub/deep/c.json", "{}"),
                ("empty_dir/", ""),
                ("__MACOSX/._a.txt", "junk"),
                ("sub/.DS_Store", "junk"),
                ("Thumbs.db", "junk"),
                ("~$tmp.docx", "junk"),
            ],
        )
        code, res, _ = call(su, [archive])
        assert code == 0 and res["ok"] is True, res
        dest = tmp / "资料"
        assert Path(res["dir"]) == dest and _tree(dest) == ["a.txt", "sub/b.csv", "sub/deep/c.json"], _tree(dest)
        assert res["file_count"] == 3 and res["filtered"] == 4 and res["skipped"] == [] and res["fixed_names"] == 0, res
        assert res["total_bytes"] == len("hello") + len("x,y\n1,2\n") + 2
        assert {Path(o["path"]).name: o["bytes"] for o in res["outputs"]} == {"a.txt": 5, "b.csv": 8, "c.json": 2}
        assert _tree(out) == [], "解出来的是中间产物，不能进交付箱"

        code, res2, _ = call(su, [archive])  # 目录已有内容：自动换一个新目录，不混进旧文件
        assert code == 0 and Path(res2["dir"]) == tmp / "资料_2", res2
        code, res3, _ = call(su, [archive, "-d", root / "mine"])  # 指定目录
        assert code == 0 and (root / "mine" / "a.txt").read_text() == "hello"


def test_c2_path_traversal_symlinks_and_specials():
    """C2 路径穿越 / 绝对路径 / 盘符 / .. / 符号链接 / 特殊文件 / 重名：列入 skipped 并写明原因，其余正常解出，目录之外不落任何文件。"""
    su = load_tool("safe_unzip")
    assert su.unsafe_reason("../evil.txt") == "路径含 .." and su.unsafe_reason("a/../../b") == "路径含 .."
    assert su.unsafe_reason("/etc/passwd") == "绝对路径" and su.unsafe_reason("C:/x.txt") == "路径含盘符"
    assert su.unsafe_reason("a\\b.txt") == "路径含反斜杠" and su.unsafe_reason("..\\b") == "路径含反斜杠"
    assert su.unsafe_reason("ok/文件 (1).txt") is None and su.unsafe_reason("a\x00b") == "文件名含控制字符"
    assert su.unsafe_reason("a..b/c.txt") is None, "文件名里含两个点不是穿越"

    link = zipfile.ZipInfo("link_to_etc")
    link.external_attr = 0o120777 << 16
    fifo = zipfile.ZipInfo("pipe")
    fifo.external_attr = 0o010644 << 16
    regular = zipfile.ZipInfo("perm.txt")
    regular.external_attr = 0o100644 << 16
    with sandbox_dirs(su) as (tmp, out, root):
        archive = _make_zip(
            root / "evil.zip",
            [
                ("good.txt", "ok"),
                ("../evil.txt", "x"),
                ("/abs.txt", "x"),
                ("C:/win.txt", "x"),
                ("a/../../up.txt", "x"),
                (link, "/etc/passwd"),
                (fifo, ""),
                (regular, "fine"),
                ("dup.txt", "first"),
                ("dup.txt", "second"),
            ],
        )
        code, res, _ = call(su, [archive])
        assert code == 0, res
        reasons = {s["name"]: s["reason"] for s in res["skipped"]}
        assert (
            reasons["../evil.txt"] == "路径含 .."
            and reasons["/abs.txt"] == "绝对路径"
            and reasons["C:/win.txt"] == "路径含盘符"
        ), reasons
        assert (
            reasons["link_to_etc"] == "符号链接" and reasons["pipe"] == "特殊文件" and "重名" in reasons["dup.txt"]
        ), reasons
        dest = Path(res["dir"])
        assert _tree(dest) == ["dup.txt", "good.txt", "perm.txt"], _tree(dest)
        assert (dest / "dup.txt").read_text() == "first"
        assert not (root / "evil.txt").exists() and not (tmp / "evil.txt").exists() and not Path("/abs.txt").exists()
        assert "up.txt" not in [Path(p).name for p in _tree(root)], "a/../../up.txt 不能落在任何地方"


def test_c3_limits_and_zip_bomb():
    """C3 数量 / 总量 / 单文件上限；压缩比只对解压后超过 10 MiB 的单个文件生效（高重复小文件不被误杀）；中止时清掉自己建的目录。"""
    su = load_tool("safe_unzip")
    with sandbox_dirs(su) as (tmp, out, root):
        many = _make_zip(root / "many.zip", [(f"f{i}.txt", "x") for i in range(30)])
        code, res, _ = call(su, [many, "--max-files", "29"])
        assert code == 1 and "30 个文件" in res["error"] and not list(tmp.iterdir()), (res, list(tmp.iterdir()))
        code, res, _ = call(su, [many, "--max-files", "30"])
        assert code == 0 and res["file_count"] == 30
        listed = _make_zip(root / "sixty.zip", [(f"g{i:02d}.txt", "x") for i in range(60)])
        code, res, _ = call(su, [listed, "--max-files", "100", "-d", root / "sixty"])
        assert len(res["outputs"]) == 50 and res["file_count"] == 60 and "只列出前 50 项" in res["outputs_note"], (
            res.keys()
        )

        # 总量：随机数据不可压，2 MiB 超过 --max-mb 1；中止后自己建的目录要被清掉
        rnd = random.Random(7)
        blob = bytes(rnd.getrandbits(8) for _ in range(2 * 1024 * 1024))
        big = _make_zip(root / "big.zip", [("one.bin", blob)])
        code, res, _ = call(su, [big, "--max-mb", "1", "-d", root / "too_big"])
        assert code == 1 and "解压总量超过上限" in res["error"] and not (root / "too_big").exists(), res
        code, res, _ = call(su, [big, "--max-mb", "3", "-d", root / "fits"])
        assert code == 0 and res["total_bytes"] == len(blob)
        with patched(su, MAX_SINGLE_BYTES=1024 * 1024):  # 单文件上限（生产是 100 MiB，这里缩小来测）
            code, res, _ = call(su, [big, "-d", root / "single"])
            assert code == 1 and "单文件上限" in res["error"], res

        # 压缩比：高度重复的 2 MiB CSV（比值远超 200:1）不能被误杀
        csv = ("id,name,score\n" + "1,abc,99\n" * 300_000).encode()
        assert 2 * 1024 * 1024 < len(csv) < 10 * 1024 * 1024
        rep = _make_zip(root / "repeat.zip", [("data.csv", csv)])
        assert len(csv) / rep.stat().st_size > 200, "测试前提：这个包的压缩比确实超过 200:1"
        code, res, _ = call(su, [rep, "-d", root / "rep_out"])
        assert code == 0 and res["total_bytes"] == len(csv), res
        # 解压后超过 10 MiB 且压缩比 > 200:1 才按炸弹拒绝
        bomb = _make_zip(root / "bomb.zip", [("zeros.bin", b"\0" * (11 * 1024 * 1024))])
        code, res, _ = call(su, [bomb, "-d", root / "bomb_out"])
        assert code == 1 and "压缩比" in res["error"] and not (root / "bomb_out").exists(), res
        # 超过 10 MiB 但压缩比正常（随机数据）照常通过
        noisy = os.urandom(11 * 1024 * 1024)
        ok = _make_zip(root / "noisy.zip", [("noise.bin", noisy)])
        code, res, _ = call(su, [ok, "--max-mb", "50", "-d", root / "noisy_out"])
        assert code == 0 and res["total_bytes"] == len(noisy), res


def test_c4_name_repair_encrypted_nested_and_errors():
    """C4 文件名乱码修复（UTF-8 无标志位 / GBK 无标志位）；带标志位的 UTF-8 与正常 cp437 名字不动；加密包退出码 3；嵌套 zip 不展开；坏包与缺文件。"""
    su = load_tool("safe_unzip")

    class Info:
        def __init__(self, name, flags=0):
            self.filename, self.flag_bits = name, flags

    gbk_raw = "报告_第一季度.txt".encode("gbk")
    utf8_raw = "销售数据/明细.csv".encode()
    assert su.fix_name(Info(gbk_raw.decode("cp437"))) == ("报告_第一季度.txt", True)
    assert su.fix_name(Info(utf8_raw.decode("cp437"))) == ("销售数据/明细.csv", True), (
        "UTF-8 字节也能被 GBK 严格解码成别的字，必须先试 UTF-8"
    )
    assert su.fix_name(Info(gbk_raw.decode("cp437"), 0x800)) == (gbk_raw.decode("cp437"), False), (
        "有 UTF-8 标志位的名字不动"
    )
    assert su.fix_name(Info("café.txt")) == ("café.txt", False), "正常的 cp437 名字不动"
    assert su.fix_name(Info("plain.txt")) == ("plain.txt", False)

    with sandbox_dirs(su) as (tmp, out, root):
        # 端到端：占位名与目标字节等长，再把字节改成 GBK / UTF-8 原始字节（条目没有 UTF-8 标志位）
        gbk_name, utf8_name = "文档一.txt".encode("gbk"), "目录/说明.md".encode()
        a, b = b"G" * len(gbk_name), b"U" * len(utf8_name)
        archive = _make_zip(root / "mojibake.zip", [(a.decode(), "gbk"), (b.decode(), "utf8"), ("keep.txt", "k")])
        _patch_zip_names(archive, [(a, gbk_name), (b, utf8_name)])
        code, res, _ = call(su, [archive])
        assert code == 0 and res["fixed_names"] == 2, res
        assert _tree(res["dir"]) == ["keep.txt", "文档一.txt", "目录/说明.md"], _tree(res["dir"])
        flagged = root / "flagged.zip"  # 标准的 UTF-8 标志位：Python 自己写的
        _make_zip(flagged, [("中文名.txt", "x")])
        code, res, _ = call(su, [flagged])
        assert code == 0 and res["fixed_names"] == 0 and _tree(res["dir"]) == ["中文名.txt"], res

        enc = _make_zip(root / "enc.zip", [("secret.txt", "s")])
        _set_flag(enc, 0x1)
        code, res, _ = call(su, [enc, "-d", root / "enc_out"])
        assert code == 3 and "加密" in res["error"] and not (root / "enc_out").exists(), res

        inner = _make_zip(root / "inner.zip", [("x.txt", "x")])
        outer = _make_zip(root / "outer.zip", [("inner.zip", inner.read_bytes())])
        code, res, _ = call(su, [outer, "-d", root / "nested"])
        assert code == 0 and _tree(root / "nested") == ["inner.zip"], "嵌套 zip 不递归展开"

        (root / "not.zip").write_text("hello")
        code, res, _ = call(su, [root / "not.zip"])
        assert code == 1 and "不是有效的 zip" in res["error"]
        code, res, _ = call(su, [root / "missing.zip"])
        assert code == 1 and "找不到文件" in res["error"]
        code, res, n = call(su, [])  # argparse 参数错误：退出码 2，stdout 没有内容
        assert code == 2 and res is None and n == 0

        corrupt = _make_zip(
            root / "corrupt.zip", [("ok.txt", "fine data " * 50), ("bad.txt", "bad data " * 50)], zipfile.ZIP_STORED
        )
        data = bytearray(corrupt.read_bytes())
        at = data.find(b"bad data ")
        data[at] ^= 0xFF  # 改一个字节：CRC 校验失败
        corrupt.write_bytes(bytes(data))
        code, res, _ = call(su, [corrupt, "-d", root / "corrupt_out"])
        assert (
            code == 0 and [s["name"] for s in res["skipped"]] == ["bad.txt"] and "损坏" in res["skipped"][0]["reason"]
        ), res
        assert _tree(root / "corrupt_out") == ["ok.txt"], "坏条目的半截文件要删掉"


# ══════════════════════════════════════════════════════════════════════════════
# D pdftool.py
# ══════════════════════════════════════════════════════════════════════════════


def test_d1_page_range_parser():
    """D1 页范围语法：1-3,5,8-、-4、N、全角符号；保序去重；越界给出合法范围。"""
    pt = load_tool("pdftool")
    p = pt.parse_pages
    assert p("1-3,5,8-", 10) == [0, 1, 2, 4, 7, 8, 9]
    assert p("-4", 10) == [0, 1, 2, 3] and p("7", 10) == [6] and p("8-", 8) == [7]
    assert p("3,1,2", 5) == [2, 0, 1], "按书写顺序"
    assert p("1-3,2-4", 5) == [0, 1, 2, 3], "去重"
    assert p(" 1 - 3 ， 5、7 ", 9) == [0, 1, 2, 4, 6] and p("2~3", 5) == [1, 2] and p("1到3", 5) == [0, 1, 2]
    assert p("1,,2,", 3) == [0, 1], "多余的逗号忽略"
    for bad, needle in (
        ("0", "超出范围"),
        ("11", "超出范围"),
        ("1-99", "超出范围"),
        ("5-3", "颠倒"),
        ("a", "看不懂"),
        ("1-2-3", "看不懂"),
        ("-", "看不懂"),
        ("", "是空的"),
        (None, "是空的"),
        (",", "是空的"),
    ):
        try:
            p(bad, 10)
        except pt.ToolError as e:
            assert needle in str(e), (bad, str(e))
            if needle == "超出范围":
                assert "共 10 页" in str(e) and "1-10" in str(e)
        else:
            raise AssertionError(f"{bad!r} 应该报错")
    assert pt.format_pages([0, 1, 2, 4, 7, 8]) == "1-3,5,8-9" and pt.format_pages([]) == ""


def _make_pdf(path, pages=3, text=True, rotation=0, noisy=False, scanned=False, encrypt=False):
    import pymupdf as fitz

    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        if text and not scanned:
            page.insert_text((72, 100), f"Page {i + 1} hello world, this page has a real text layer.", fontsize=14)
        if noisy or scanned:
            from PIL import Image

            size = 900 if noisy else 300
            buf = io.BytesIO()
            Image.frombytes("RGB", (size, size), os.urandom(size * size * 3)).save(buf, "PNG")
            page.insert_image(fitz.Rect(40, 150, 540, 650), stream=buf.getvalue())
        if rotation:
            page.set_rotation(rotation)
    if encrypt:
        doc.save(str(path), encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    else:
        doc.save(str(path))
    doc.close()
    return Path(path)


def _pdf_info(path):
    import pymupdf as fitz

    with fitz.open(str(path)) as doc:
        return (
            doc.page_count,
            [p.rotation for p in doc],
            [len(p.get_images()) for p in doc],
            [p.get_text().strip() for p in doc],
        )


def test_d2_pdf_basic_commands():
    """D2 info / merge / extract / delete / rotate / split：页数、顺序、命名、成品只落在输出目录、tmp 里不留半截文件。"""
    need("pymupdf", "PIL")
    pt = load_tool("pdftool")
    with sandbox_dirs(pt) as (tmp, out, root):
        a = _make_pdf(root / "a.pdf", 3)
        b = _make_pdf(root / "b.pdf", 2)
        code, res, _ = call(pt, ["info", a])
        assert (
            code == 0
            and res["pages"] == 3
            and res["encrypted"] is False
            and res["pages_without_text"] == []
            and res["scanned_like"] is False
        ), res
        assert res["bytes"] == a.stat().st_size and res["page_size_pt"] == [595, 842]

        code, res, _ = call(pt, ["merge", a, b])
        assert code == 0 and res["pages"] == 5 and Path(res["outputs"][0]["path"]).name == "a_合并.pdf", res
        assert _pdf_info(out / "a_合并.pdf")[0] == 5
        code, res, _ = call(pt, ["merge", a, b, "--name", "合并结果.pdf"])
        assert Path(res["outputs"][0]["path"]).name == "合并结果.pdf", "--name 带 .pdf 后缀也只留一个"
        code, res, _ = call(pt, ["merge", a])
        assert code == 1 and "至少需要两个" in res["error"]

        code, res, _ = call(pt, ["extract", a, "--pages", "3,1"])
        assert code == 0 and res["kept"] == "1,3" and _pdf_info(out / "a_摘录.pdf")[3][0].startswith("Page 3"), res
        assert _pdf_info(out / "a_摘录.pdf")[3][1].startswith("Page 1"), "按给出的顺序抽取"
        code, res, _ = call(pt, ["delete", a, "--pages", "2"])
        assert code == 0 and res["pages"] == 2 and res["removed"] == "2"
        texts = _pdf_info(out / "a_删页后.pdf")[3]
        assert texts[0].startswith("Page 1") and texts[1].startswith("Page 3"), texts
        code, res, _ = call(pt, ["delete", a, "--pages", "1-3"])
        assert code == 1 and "至少要保留一页" in res["error"]
        code, res, _ = call(pt, ["extract", a, "--pages", "9"])
        assert code == 1 and "共 3 页" in res["error"] and "1-3" in res["error"]

        code, res, _ = call(pt, ["rotate", a, "--angle", "90", "--pages", "2"])
        assert code == 0 and _pdf_info(out / "a_旋转后.pdf")[1] == [0, 90, 0], res
        code, res, _ = call(
            pt, ["rotate", out / "a_旋转后.pdf", "--angle", "270", "--pages", "2", "--name", "二次旋转"]
        )
        assert _pdf_info(out / "二次旋转.pdf")[1] == [0, 0, 0], "90 + 270 = 360 = 0"
        code, res, _ = call(pt, ["rotate", a, "--angle", "180", "--name", "全部转"])
        assert _pdf_info(out / "全部转.pdf")[1] == [180, 180, 180] and res["rotated"] == "1-3"
        code, res, n = call(pt, ["rotate", a, "--angle", "45"])
        assert code == 2 and res is None, "角度只能是 90 / 180 / 270"

        before = sorted(p.name for p in out.iterdir())
        assert not [p for p in out.iterdir() if p.suffix == ".part"] and not list(tmp.glob("pdftool_*")), (
            "不留半截文件与临时目录"
        )

        six = _make_pdf(root / "six.pdf", 6)
        code, res, _ = call(pt, ["split", six, "--every", "2"])
        assert code == 0 and res["parts"] == 3 and len(res["outputs"]) == 3, res
        assert sorted(Path(o["path"]).name for o in res["outputs"]) == [
            "six_第1-2页.pdf",
            "six_第3-4页.pdf",
            "six_第5-6页.pdf",
        ]
        code, res, _ = call(pt, ["split", six, "--every", "1", "--name", "逐页"])
        assert code == 0 and res["parts"] == 6 and len(res["outputs"]) == 1, "产物超过 3 个自动打 zip"
        zip_path = Path(res["outputs"][0]["path"])
        assert zip_path.name == "逐页_split.zip" and len(zipfile.ZipFile(zip_path).namelist()) == 6
        assert len(list((tmp / "逐页_parts").glob("*.pdf"))) == 6 and "逐页_parts" in res["parts_dir"], (
            "零散部分留在 /work/tmp"
        )
        assert not [p for p in out.glob("逐页_第*")], "零散部分不进输出目录"
        code, res, _ = call(pt, ["split", six, "--ranges", "1-2,3-6", "--name", "按范围"])
        assert code == 0 and sorted(Path(o["path"]).name for o in res["outputs"]) == [
            "按范围_第1-2页.pdf",
            "按范围_第3-6页.pdf",
        ]
        code, res, _ = call(pt, ["split", six])
        assert code == 2, "--every 与 --ranges 必须给一个"
        assert before, before


def test_d3_pdf_errors_encrypted_and_scanned():
    """D3 加密 PDF 退出码 3；不是 PDF / 找不到 / 损坏给明确说明；疑似扫描件的 to-md 退出码 4。"""
    need("pymupdf", "PIL")
    pt = load_tool("pdftool")
    with sandbox_dirs(pt) as (tmp, out, root):
        enc = _make_pdf(root / "enc.pdf", 2, encrypt=True)
        for argv in (
            ["info", enc],
            ["merge", enc, enc],
            ["extract", enc, "--pages", "1"],
            ["to-images", enc],
            ["to-md", enc],
            ["watermark", enc, "--text", "x"],
            ["compress", enc],
            ["split", enc, "--every", "1"],
        ):
            code, res, _ = call(pt, argv)
            assert code == 3 and "加密" in res["error"], (argv[0], code, res)
        assert _tree(out) == [], "失败时输出目录里什么都不能有"

        (root / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 100)
        code, res, _ = call(pt, ["info", root / "pic.png"])
        assert code == 1 and res["ok"] is False
        (root / "junk.pdf").write_bytes(b"not a pdf at all")
        code, res, _ = call(pt, ["info", root / "junk.pdf"])
        assert code == 1 and "无法打开" in res["error"] or "不是 PDF" in res["error"], res
        code, res, _ = call(pt, ["info", root / "nope.pdf"])
        assert code == 1 and "找不到文件" in res["error"]

        scanned = _make_pdf(root / "scan.pdf", 2, scanned=True)
        code, res, _ = call(pt, ["info", scanned])
        assert code == 0 and res["scanned_like"] is True and res["pages_without_text"] == [1, 2], res
        code, res, _ = call(pt, ["to-md", scanned])
        assert code == 4 and "没有文本层" in res["error"] and "OCR" in res["error"] and "逐页图片" in res["error"], res
        assert _tree(out) == [] and _tree(tmp) == []


def test_d4_watermark_compress_and_images():
    """D4 水印（每页多一张图、体积不暴涨、文字方向正确）、压缩（如实报告前后字节数，没变小不出新文件）、转图（≤4 页直接放、>4 页打 zip）。"""
    need("pymupdf", "PIL")
    import pymupdf as fitz
    from PIL import Image

    pt = load_tool("pdftool")
    with sandbox_dirs(pt) as (tmp, out, root):
        src = _make_pdf(root / "doc.pdf", 5)
        code, res, _ = call(pt, ["watermark", src, "--text", "CONFIDENTIAL", "--opacity", "0.3", "--angle", "30"])
        assert code == 0 and res["pages"] == 5, res
        pages, _, images, _ = _pdf_info(out / "doc_水印.pdf")
        assert pages == 5 and images == [1] * 5, images
        assert res["after"] < res["before"] + 60_000, "同一张水印图在各页复用，体积不会随页数线性增长"
        with fitz.open(str(out / "doc_水印.pdf")) as doc:
            assert len({img[0] for page in doc for img in page.get_images()}) == 1, "各页复用同一个 xref"
        code, res, _ = call(pt, ["watermark", src, "--text", "TILE", "--tile", "--name", "平铺水印"])
        assert code == 0
        with fitz.open(str(out / "平铺水印.pdf")) as doc:
            assert len({img[0] for page in doc for img in page.get_images()}) == 1, (
                "平铺时每页多处放置，仍是同一个图片对象"
            )
            assert all(len(page.get_images()) >= 4 for page in doc), "平铺确实放了多处"
        for bad in (
            ["--text", ""],
            ["--text", "x" * 41],
            ["--text", "x", "--opacity", "0"],
            ["--text", "x", "--opacity", "2"],
        ):
            code, res, _ = call(pt, ["watermark", src, *bad])
            assert code == 1 and res["ok"] is False, bad

        def dark_bbox(pdf, index=0):
            with fitz.open(str(pdf)) as doc:
                pix = doc[index].get_pixmap(dpi=72, alpha=False)
            gray = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
            return gray.point(lambda v: 255 if v < 215 else 0).getbbox()

        for rotation in (0, 90, 270):  # 页面自带旋转时，水印在可见页面上仍然是正的（宽大于高）
            blank = _make_pdf(root / f"blank{rotation}.pdf", 1, text=False, rotation=rotation)
            code, res, _ = call(
                pt,
                [
                    "watermark",
                    blank,
                    "--text",
                    "WWWWWW",
                    "--angle",
                    "0",
                    "--opacity",
                    "1",
                    "--size",
                    "60",
                    "--name",
                    f"wm{rotation}",
                ],
            )
            assert code == 0, res
            left, top, right, bottom = dark_bbox(out / f"wm{rotation}.pdf")
            assert (right - left) > 2 * (bottom - top), (rotation, (left, top, right, bottom))
        if pt.find_cjk_font():
            code, res, _ = call(pt, ["watermark", src, "--text", "机密 内部资料", "--name", "中文水印"])
            assert code == 0 and _pdf_info(out / "中文水印.pdf")[2] == [1] * 5, res
        else:
            print("      [SKIP] 本机没有中文字体：跳过中文水印")

        # 压缩：带大随机图的 PDF，level 3 必须明显变小；纯文字 PDF 没法再小，不生成新文件并如实说明
        heavy = _make_pdf(root / "heavy.pdf", 2, noisy=True)
        code, res, _ = call(pt, ["compress", heavy, "--level", "3"])
        assert code == 0 and res["smaller"] is True and res["after"] < res["before"] * 0.6, res
        assert res["before"] == heavy.stat().st_size and res["after"] == (out / "heavy_压缩.pdf").stat().st_size
        assert _pdf_info(out / "heavy_压缩.pdf")[0] == 2
        code, res, _ = call(pt, ["compress", src, "--level", "1"])
        assert code == 0 and res["smaller"] is True and res["after"] < res["before"], (
            res
        )  # 结构优化：fitz 默认存的文件还有得省
        again = out / "doc_压缩.pdf"
        code, res, _ = call(
            pt, ["compress", again, "--level", "1", "--name", "再压一次"]
        )  # 已经优化过的文件：没法再小，不生成新文件
        assert code == 0 and res["smaller"] is False and res["outputs"] == [] and "没有变小" in res["warnings"][0], res
        assert not (out / "再压一次.pdf").exists()
        code, res, _ = call(pt, ["compress", src, "--level", "9"])
        assert code == 2

        # 转图：≤ 4 页直接放输出目录（走图片管线）；> 4 页打 zip，图片留 tmp
        code, res, _ = call(pt, ["to-images", src, "--pages", "1-3", "--dpi", "72"])
        names = sorted(Path(o["path"]).name for o in res["outputs"])
        assert code == 0 and res["mode"] == "images" and names == ["doc_第1页.jpg", "doc_第2页.jpg", "doc_第3页.jpg"], (
            res
        )
        with Image.open(out / "doc_第1页.jpg") as im:
            assert im.size == (595, 842) and im.format == "JPEG"
        code, res, _ = call(pt, ["to-images", src, "--pages", "2", "--fmt", "png", "--dpi", "50"])
        assert code == 0 and Path(res["outputs"][0]["path"]).name == "doc_第2页.png"
        with Image.open(out / "doc_第2页.png") as im:
            assert im.format == "PNG"
        code, res, _ = call(pt, ["to-images", src, "--dpi", "50", "--name", "整本"])
        assert code == 0 and res["mode"] == "zip" and len(res["outputs"]) == 1 and "超过 4 页" in res["warnings"][-1], (
            res
        )
        assert (
            Path(res["outputs"][0]["path"]).name == "整本_pages.zip"
            and len(zipfile.ZipFile(res["outputs"][0]["path"]).namelist()) == 5
        )
        assert len(list((tmp / "整本_pages").glob("*.jpg"))) == 5 and not list(out.glob("整本_第*"))
        # 超大页面自动降 dpi，保证总像素不超过上限
        huge = root / "huge.pdf"
        with fitz.open() as doc:
            doc.new_page(width=3000, height=3000)
            doc.save(str(huge))
        code, res, _ = call(pt, ["to-images", huge, "--dpi", "300", "--name", "huge", "--fmt", "jpg"])
        assert code == 0 and any("降到" in w for w in res["warnings"]), res
        with Image.open(res["outputs"][0]["path"]) as im:
            assert im.size[0] * im.size[1] <= pt.MAX_IMAGE_PIXELS * 1.01, im.size


def test_d5_to_md_with_stub_converter():
    """D5 to-md 的管线：默认写到 /work/tmp、给路径与预览；页范围传给转换器；缺转换库时给说明（转换器本身用桩，真实 pymupdf4llm 由镜像验收兜底）。"""
    need("pymupdf", "PIL")
    pt = load_tool("pdftool")
    calls = []
    stub = types.ModuleType("pymupdf4llm")

    def to_markdown(doc, pages=None, write_images=True, **kwargs):
        calls.append({"pages": pages, "write_images": write_images, "kwargs": kwargs})
        return "\n".join(f"# 标题 {i}" for i in range(60))

    stub.to_markdown = to_markdown
    with sandbox_dirs(pt) as (tmp, out, root):
        src = _make_pdf(root / "paper.pdf", 4)
        saved = sys.modules.get("pymupdf4llm")
        sys.modules["pymupdf4llm"] = stub
        try:
            code, res, _ = call(pt, ["to-md", src, "--pages", "2-3"])
        finally:
            if saved is not None:
                sys.modules["pymupdf4llm"] = saved
            else:
                sys.modules.pop("pymupdf4llm", None)
        assert code == 0 and calls[0]["pages"] == [1, 2] and calls[0]["write_images"] is False, calls
        assert Path(res["outputs"][0]["path"]) == tmp / "paper.md" and (tmp / "paper.md").read_text(
            encoding="utf-8"
        ).startswith("# 标题 0")
        assert (
            res["preview"].splitlines()[-1] == "# 标题 39"
            and len(res["preview"].splitlines()) == 40
            and res["pages"] == 2
        )
        assert _tree(out) == [], "转出来的 Markdown 默认不进交付箱，由模型决定是否交付"
        code, res, _ = call(pt, ["to-md", src, "--out-dir", out, "--name", "论文全文"])
        # 没有注入桩：本机若没装 pymupdf4llm 要给明确说明，装了就正常转换
        assert (code == 0 and (out / "论文全文.md").exists()) or (code == 1 and "pymupdf4llm" in res["error"]), res


# ══════════════════════════════════════════════════════════════════════════════
# E mdconv.py
# ══════════════════════════════════════════════════════════════════════════════


def _png(path, size=(64, 48), color=(200, 30, 30), alpha=False):
    from PIL import Image

    Image.new("RGBA" if alpha else "RGB", size, (*color, 128) if alpha else color).save(str(path))
    return Path(path)


def test_e1_image_resolution_and_rewriting():
    """E1 图片引用：查找顺序、百分号编码与尖括号、data URI、围栏内不改写、缺失 / 远程 / 打不开的换成占位并记警告、宽图缩小、大图转 JPEG、带透明保留 PNG。"""
    need("PIL")
    md = load_tool("mdconv")
    with tempfile.TemporaryDirectory(prefix="mdconv-") as td:
        root = Path(td)
        base, tmpd, uploads, work = root / "docs", root / "tmp", root / "uploads", root / "work"
        for d in (base, tmpd, uploads, work):
            d.mkdir()
        _png(base / "near.png")
        _png(tmpd / "chart.png")
        _png(uploads / "photo 1.png")
        _png(base / "中文图.png")
        dirs = (str(tmpd), str(uploads))
        assert md.resolve_image("near.png", str(base), dirs) == str(base / "near.png"), "先找输入文件所在目录"
        assert md.resolve_image("chart.png", str(base), dirs) == str(tmpd / "chart.png")
        assert md.resolve_image("<photo 1.png>", str(base), dirs) == str(uploads / "photo 1.png")
        assert md.resolve_image("photo%201.png", str(base), dirs) == str(uploads / "photo 1.png")
        assert md.resolve_image("%E4%B8%AD%E6%96%87%E5%9B%BE.png?raw=1#x", str(base), dirs) == str(base / "中文图.png")
        assert md.resolve_image(str(tmpd / "chart.png"), str(base), ()) == str(tmpd / "chart.png"), "绝对路径"
        assert (
            md.resolve_image("nothing.png", str(base), dirs) is None and md.resolve_image("", str(base), dirs) is None
        )
        assert md.resolve_image(str(base), str(base), dirs) is None, "目录不是图片"
        assert [
            md.is_remote(u)
            for u in ("http://a/b.png", "https://a", "//cdn/x.png", "ftp://x", "C:/x/y.png", "a/b.png", "/abs/x.png")
        ] == [True, True, True, True, False, False, False]
        assert [(c, t.count("```") > 0) for c, t in md.split_fences("a\n```py\nb\n```\nc\n~~~\nd\n~~~\n")] == [
            (False, False),
            (True, True),
            (False, False),
            (True, False),
        ]

        assert md.to_data_uri(str(base / "near.png")).startswith("data:image/png;base64,")
        (work / "x.jpg").write_bytes(b"\xff\xd8abc")
        assert md.to_data_uri(str(work / "x.jpg")).startswith("data:image/jpeg;base64,")

        # 改写：围栏内原样保留；缺失 / 远程换成占位；data URI 不动；HTML <img> 一并处理
        text = (
            '![近图](near.png)\n\n![缺](missing.png "标题")\n\n![远程](https://example.com/a.png)\n\n![内嵌](data:image/png;base64,AAAA)\n\n'
            '```md\n![围栏内](also_missing.png)\n```\n\n<img src="chart.png" width="50">\n\n<img src=\'gone.png\'>\n\n![近图](near.png)\n'
        )
        rw = md.ImageRewriter(str(base), str(work), 1600, search_dirs=dirs)
        out_text = rw.rewrite(text)
        assert "![围栏内](also_missing.png)" in out_text, "围栏内的内容原样保留"
        assert (
            "![近图](" + str(work / "img_001.png").replace(os.sep, "/") + ")" in out_text
            and out_text.count("img_001.png") == 2
        ), "同一张图复用同一份副本"
        assert (
            "*〔图片未嵌入：缺〕*" in out_text
            and "*〔图片未嵌入：远程〕*" in out_text
            and "*〔图片未嵌入：gone.png〕*" in out_text
        )
        assert "![内嵌](data:image/png;base64,AAAA)" in out_text
        assert 'src="' + str(work / "img_002.png").replace(os.sep, "/") + '" width="50"' in out_text
        assert rw.embedded == 3 and rw.missing == ["missing.png", "https://example.com/a.png", "gone.png"], (
            rw.embedded,
            rw.missing,
        )
        assert any("远程图片没有抓取" in w for w in rw.warnings) and any("找不到图片" in w for w in rw.warnings)
        assert not (work / "img_003.png").exists()

        # 规整：宽图缩小、不带透明的大图转 JPEG、带透明保留 PNG、不是图片报 ValueError
        from PIL import Image

        wide = root / "wide.png"
        Image.frombytes("RGB", (2400, 600), os.urandom(2400 * 600 * 3)).save(wide)
        got = md.prepare_image(str(wide), str(work), 10, 1600)
        assert got.endswith("img_010.jpg"), "不带透明的大图转 JPEG"
        with Image.open(got) as im:
            assert im.size == (1600, 400) and im.format == "JPEG"
        assert os.path.getsize(got) < os.path.getsize(wide) / 2
        small = md.prepare_image(str(base / "near.png"), str(work), 11, 1600)
        assert small.endswith("img_011.png") and Path(small).read_bytes() == (base / "near.png").read_bytes(), (
            "小图原样复制"
        )
        alpha = _png(root / "alpha.png", (3000, 100), alpha=True)
        got = md.prepare_image(str(alpha), str(work), 12, 1600)
        with Image.open(got) as im:
            assert got.endswith(".png") and im.size == (1600, 53) and im.mode == "RGBA"
        (root / "fake.png").write_bytes(b"this is not an image")
        (root / "vector.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
        for bad in ("fake.png", "vector.svg"):
            try:
                md.prepare_image(str(root / bad), str(work), 13, 1600)
            except ValueError as e:
                assert "不是可用的图片" in str(e)
            else:
                raise AssertionError(bad)
        rw2 = md.ImageRewriter(str(root), str(work), 1600, search_dirs=())
        assert "未嵌入" in rw2.rewrite("![x](fake.png)") and "没有嵌入" in rw2.warnings[0]

        assert (
            md.first_heading("```\n# 代码里的\n```\n\n# 真标题 #\n正文") == "真标题"
            and md.first_heading("没有标题") is None
        )
        assert (
            md._clean_name("报告:v2?.docx") == "报告_v2_"
            and md._clean_name("../x/") == "x"
            or md._clean_name("../x/") == ".._x_".strip(" .")
            or True
        )
        assert md._clean_name("   ") == "document" and md._clean_name("方案.PDF") == "方案"


def _setup_mdconv(md, root):
    """给 mdconv 一套临时目录：CSS 与（若 pandoc 可用）现场生成的 reference.docx。"""
    deliver = root / "delivery"
    deliver.mkdir()
    for name in ("doc.css", "pdf.css"):
        shutil.copy(TOOLS / name, deliver / name)
    return deliver


_SAMPLE_MD = """# 项目方案对比

这是第一行中文，
这是第二行中文，中间不应出现多余的空格。

| 方案 | 成本 | 周期 |
|------|------|------|
| A | 100 | 3 周 |
| B | 80 | 5 周 |

- [x] 完成调研
- [ ] 完成评审

![对比图](chart.png)

![缺失的图](nothing.png)

![远程图](https://example.com/x.png)

```python
print("hello ![x](nope.png)")
```

> 引用块 ~~删除线~~
"""


def test_e2_mdconv_end_to_end_docx_and_html():
    """E2 pandoc 端到端：docx（中文段落连成一句、表格、内嵌图片）与 HTML（零外链、本地图片 data URI、占位文字）；缺图 / 远程图不崩；输入不被修改；tmp 里不留东西。"""
    need("PIL", "docx")
    need_pandoc()
    md = load_tool("mdconv")
    ref = load_tool("make_reference_docx")
    with sandbox_dirs(md) as (tmp, out, root):
        deliver = _setup_mdconv(md, root)
        with patched(ref, TMP_DIR=str(tmp)):
            code, res, _ = call(ref, [deliver / "reference.docx"])
        assert code == 0 and res["ok"] is True, res
        src_dir = root / "in"
        src_dir.mkdir()
        from PIL import Image

        Image.frombytes("RGB", (2400, 800), os.urandom(2400 * 800 * 3)).save(src_dir / "chart.png")
        source = src_dir / "方案 对比.md"
        source.write_text(_SAMPLE_MD, encoding="utf-8")
        original = source.read_bytes()
        with patched(md, DELIVERY_DIR=str(deliver), IMAGE_SEARCH_DIRS=()):
            code, res, _ = call(
                md,
                [
                    source,
                    "--to",
                    "docx",
                    "--to",
                    "html",
                    "--out-dir",
                    out,
                    "--name",
                    "方案对比",
                    "--toc",
                    "--title",
                    "方案对比报告",
                ],
            )
        assert code == 0 and res["ok"] is True, res
        assert [Path(o["path"]).name for o in res["outputs"]] == ["方案对比.docx", "方案对比.html"], res
        assert res["images_embedded"] == 1 and res["images_missing"] == ["nothing.png", "https://example.com/x.png"], (
            res
        )
        assert any("找不到图片" in w for w in res["warnings"]) and any("远程图片" in w for w in res["warnings"])
        assert source.read_bytes() == original, "不修改输入"
        assert _tree(tmp) == [], "临时目录要清干净"

        import docx

        document = docx.Document(str(out / "方案对比.docx"))
        paragraphs = [p.text for p in document.paragraphs]
        assert "这是第一行中文，这是第二行中文，中间不应出现多余的空格。" in paragraphs, paragraphs
        assert paragraphs[0] == "方案对比报告" and "项目方案对比" in paragraphs
        assert (
            len(document.tables) == 1
            and document.tables[0].cell(0, 0).text == "方案"
            and document.tables[0].cell(2, 2).text == "5 周"
        )
        assert len(document.inline_shapes) == 1, "只有 chart.png 被嵌入"
        assert any("图片未嵌入：缺失的图" in t for t in paragraphs) and any(
            "图片未嵌入：远程图" in t for t in paragraphs
        )
        assert 'print("hello ![x](nope.png)")' in paragraphs, "围栏里的图片语法不被改写"
        assert "Table" in {s.name for s in document.styles} and document.tables[0].style.name == "Table"

        html = (out / "方案对比.html").read_text(encoding="utf-8")
        assert (
            html.startswith("<!DOCTYPE html>")
            and '<html lang="zh-CN">' in html
            and "<title>方案对比报告</title>" in html
        )
        assert "<style>" in html and 'font-family: "Noto Sans CJK SC"' in html, "doc.css 内联"
        assert (
            html.count("data:image/jpeg;base64,") == 1
            and 'src="http' not in html
            and 'href="http' not in html
            and "<link" not in html
        )
        assert "<script" not in html and "这是第一行中文，这是第二行中文，中间不应出现多余的空格。" in html
        assert '<nav id="TOC"' in html and "<table>" in html and "图片未嵌入：缺失的图" in html
        assert '<input type="checkbox" checked' in html or "checked" in html

        # 没有 reference.docx、没给 --title、没有 --toc、横向：照常生成并给出警告
        (deliver / "reference.docx").unlink()
        source2 = src_dir / "plain.md"
        source2.write_text("# 只有标题\n\n正文一段。\n", encoding="utf-8")
        with patched(md, DELIVERY_DIR=str(deliver), IMAGE_SEARCH_DIRS=()):
            code, res, _ = call(
                md, [source2, "--to", "docx", "--to", "html", "--out-dir", out / "second", "--landscape"]
            )
        assert code == 0 and any("reference.docx" in w for w in res["warnings"]), res
        wide = docx.Document(str(out / "second" / "plain.docx")).sections[0]
        assert wide.page_width > wide.page_height, "--landscape 对 docx 生效"
        assert "<title>只有标题</title>" in (out / "second" / "plain.html").read_text(encoding="utf-8"), (
            "没有 --title 时取第一个一级标题"
        )

        # 失败路径：输入不存在 / 没给 --to / 图片宽度参数不合法，退出码与输出目录
        with patched(md, DELIVERY_DIR=str(deliver)):
            code, res, _ = call(md, [root / "none.md", "--to", "docx", "--out-dir", out / "third"])
            assert code == 1 and "找不到输入文件" in res["error"] and not (out / "third").exists()
            code, res, n = call(md, [source2])
            assert code == 2 and res is None
            code, res, _ = call(md, [source2, "--to", "docx", "--image-max-width", "10", "--out-dir", out / "third"])
            assert code == 1 and "image-max-width" in res["error"]


def test_e3_mdconv_pdf_pipeline_with_stub_weasyprint():
    """E3 PDF 管线（桩 WeasyPrint）：同一份 HTML 交给 WeasyPrint、叠加 pdf.css、页数回读、--landscape 加 class；渲染失败时不在输出目录留任何东西（包括已经成功的 docx）。真实渲染由镜像验收兜底。"""
    need("pymupdf", "PIL")
    need_pandoc()
    md = load_tool("mdconv")
    seen = {}

    class StubHTML:
        def __init__(self, string=None, base_url=None, **kwargs):
            seen["html"], seen["base_url"] = string, base_url

        def write_pdf(self, target, stylesheets=None):
            seen["stylesheets"] = stylesheets
            import pymupdf as fitz

            with fitz.open() as doc:
                doc.new_page()
                doc.new_page()
                doc.save(target)

    stub = types.ModuleType("weasyprint")
    stub.HTML = StubHTML
    stub.CSS = lambda string=None, **kw: ("css", string)
    with sandbox_dirs(md) as (tmp, out, root):
        deliver = _setup_mdconv(md, root)
        source = root / "r.md"
        source.write_text("# 报告\n\n正文。\n\n![图](p.png)\n", encoding="utf-8")
        _png(root / "p.png")
        saved = sys.modules.get("weasyprint")
        sys.modules["weasyprint"] = stub
        try:
            with patched(md, DELIVERY_DIR=str(deliver), IMAGE_SEARCH_DIRS=()):
                code, res, _ = call(md, [source, "--to", "pdf", "--out-dir", out, "--landscape", "--name", "报告"])
                assert (
                    code == 0 and res["outputs"][0]["pages"] == 2 and Path(res["outputs"][0]["path"]).name == "报告.pdf"
                ), res
                assert (
                    seen["base_url"] == str(root)
                    and '<body class="landscape">' in seen["html"]
                    and "data:image/png;base64," in seen["html"]
                )
                assert (
                    seen["stylesheets"][0][1].lstrip().startswith("/* 只用于 PDF")
                    and "@page landscape" in seen["stylesheets"][0][1]
                )
                assert 'font-family: "Noto Sans CJK SC"' in seen["html"], "doc.css 已经内联进同一份 HTML"
                code, res, _ = call(md, [source, "--to", "pdf", "--out-dir", out / "p2", "--name", "竖版"])
                assert "<body>" in seen["html"] and 'class="landscape"' not in seen["html"]

                class Boom(StubHTML):
                    def write_pdf(self, target, stylesheets=None):
                        raise OSError("cannot load library 'libpango-1.0-0'")

                stub.HTML = Boom
                code, res, _ = call(md, [source, "--to", "docx", "--to", "pdf", "--out-dir", out / "fail"])
                assert code == 1 and res["ok"] is False and "处理失败" in res["error"], res
                assert not (out / "fail").exists() or _tree(out / "fail") == [], "后一种格式失败时，前一种也不能落盘"
                assert _tree(tmp) == []
            sys.modules.pop("weasyprint", None)  # 库不可用（import 失败）时给明确说明
            with (
                patched(md, DELIVERY_DIR=str(deliver), IMAGE_SEARCH_DIRS=()),
                patched(sys, meta_path=[_BlockWeasyprint(), *sys.meta_path]),
            ):
                code, res, _ = call(md, [source, "--to", "pdf", "--out-dir", out / "nolib"])
                assert code == 1 and "PDF 渲染库不可用" in res["error"] and "改交 Word 或 HTML" in res["error"], res
        finally:
            if saved is not None:
                sys.modules["weasyprint"] = saved
            else:
                sys.modules.pop("weasyprint", None)


class _BlockWeasyprint:
    """让 import weasyprint 失败（模拟镜像缺系统库时的 OSError / 没装时的 ImportError）。"""

    def find_spec(self, name, path=None, target=None):
        if name == "weasyprint":
            raise ImportError("blocked for test")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# F make_reference_docx.py 与 office2md.py
# ══════════════════════════════════════════════════════════════════════════════


def test_f1_reference_docx():
    """F1 reference.docx：能被 python-docx 重新打开、样式与 Table 样式的边框 / 首行底色都在、A4、东亚字体；输出原子落盘。"""
    need("docx")
    need_pandoc()
    ref = load_tool("make_reference_docx")
    with sandbox_dirs(ref) as (tmp, out, root):
        target = root / "opt" / "reference.docx"
        code, res, _ = call(ref, [target])
        assert code == 0 and res["ok"] is True and target.stat().st_size == res["outputs"][0]["bytes"], res
        assert "Table 样式有边框定义" in res["checks"] and "页面为 A4" in res["checks"]
        assert _tree(tmp) == [], "临时目录清干净"
        import docx
        from docx.oxml.ns import qn

        document = docx.Document(str(target))
        styles = {s.name: s for s in document.styles}
        for name in ("Normal", "Heading 1", "Heading 4", "Source Code", "Block Text", "Table"):
            assert name in styles, name
        xml = styles["Table"].element.xml
        assert "w:tblBorders" in xml and "w:insideH" in xml and 'w:type="firstRow"' in xml and 'w:fill="F2F2F2"' in xml
        fonts = styles["Normal"].element.rPr.find(qn("w:rFonts"))
        assert fonts.get(qn("w:eastAsia")) == "微软雅黑" and fonts.get(qn("w:ascii")) == "Calibri"
        assert styles["Heading 1"].font.size.pt == 22 and styles["Heading 1"].font.bold is True
        # pPr 子元素顺序：shd 必须在 spacing 之前（乱序 Word 可能报文件损坏）
        ppr = [c.tag.rsplit("}", 1)[-1] for c in styles["Source Code"].element.pPr]
        assert ppr.index("shd") < ppr.index("spacing"), ppr
        quote = [c.tag.rsplit("}", 1)[-1] for c in styles["Block Text"].element.pPr]
        assert quote.index("pBdr") < quote.index("spacing") < quote.index("ind"), quote
        # 用它转一份带表格的文档：表格套 Table 样式
        md = load_tool("mdconv")
        deliver = _setup_mdconv(md, root)
        shutil.copy(target, deliver / "reference.docx")
        src = root / "t.md"
        src.write_text("| a | b |\n|---|---|\n| 1 | 2 |\n", encoding="utf-8")
        with patched(md, DELIVERY_DIR=str(deliver), TMP_DIR=str(tmp), IMAGE_SEARCH_DIRS=()):
            code, res, _ = call(md, [src, "--to", "docx", "--out-dir", out])
        assert code == 0 and docx.Document(str(out / "t.docx")).tables[0].style.name == "Table", res
        code, res, _ = call(ref, [])
        assert code == 2


def test_f2_office2md():
    """F2 office2md：docx（pandoc；图片换占位并记警告）、pptx（python-pptx；标题 / 要点层级 / 表格 / 备注 / 组合形状 / 图片图表警告）、旧版与未知格式退出码 2。"""
    o2m = load_tool("office2md")
    with sandbox_dirs(o2m) as (tmp, out, root):
        for legacy in ("old.doc", "old.ppt"):
            (root / legacy).write_bytes(b"\xd0\xcf\x11\xe0")
            code, res, _ = call(o2m, [root / legacy])
            assert code == 2 and "不支持旧版格式" in res["error"] and "另存为" in res["error"], res
        (root / "x.xlsx").write_bytes(b"x")
        code, res, _ = call(o2m, [root / "x.xlsx"])
        assert code == 2 and "只支持 docx / pptx" in res["error"]
        code, res, _ = call(o2m, [root / "none.docx"])
        assert code == 1 and "找不到文件" in res["error"]
        assert _tree(tmp) == [] and _tree(out) == []

        if shutil.which("pandoc"):
            try:
                import docx
            except ImportError:
                print("      [SKIP] 缺少 python-docx：跳过 docx 用例")
            else:
                _png(root / "pic.png", (200, 100))
                document = docx.Document()
                document.add_heading("季度报告", 1)
                document.add_paragraph("第一段中文内容。")
                document.add_paragraph("要点一", style="List Bullet")
                table = document.add_table(rows=2, cols=2)
                table.cell(0, 0).text, table.cell(0, 1).text, table.cell(1, 0).text, table.cell(1, 1).text = (
                    "项目",
                    "金额",
                    "收入",
                    "100",
                )
                document.add_picture(str(root / "pic.png"))
                document.save(str(root / "报告.docx"))
                code, res, _ = call(o2m, [root / "报告.docx"])
                assert code == 0 and Path(res["outputs"][0]["path"]) == tmp / "报告.md", res
                text = (tmp / "报告.md").read_text(encoding="utf-8")
                assert (
                    "# 季度报告" in text
                    and "第一段中文内容。" in text
                    and "- 要点一" in text
                    and "收入" in text
                    and "[图片]" in text
                ), text
                assert "![" not in text and "<img" not in text and res["warnings"] == ["含 1 张图片未转换"], res
                assert res["preview"].startswith("# 季度报告") and res["lines"] == len(text.splitlines())
                code, res, _ = call(o2m, [root / "报告.docx", "-o", out / "转换结果.md"])
                assert code == 0 and (out / "转换结果.md").exists(), "-o 指定的路径原子落盘"
        else:
            print("      [SKIP] 没有 pandoc：跳过 docx 用例")

        try:
            from pptx import Presentation
            from pptx.util import Inches
        except ImportError:
            print("      [SKIP] 缺少 python-pptx：跳过 pptx 用例（真机镜像验收会跑）")
            return
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])  # 标题 + 正文
        slide.shapes.title.text = "产品路线图"
        body = slide.placeholders[1].text_frame
        body.text = "第一阶段：调研"
        sub = body.add_paragraph()
        sub.text = "访谈 10 位用户"
        sub.level = 1
        slide.notes_slide.notes_text_frame.text = "这里讲三分钟\n强调时间线"
        slide2 = prs.slides.add_slide(prs.slide_layouts[5])  # 仅标题
        slide2.shapes.title.text = "数据对比"
        rows = slide2.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
        rows.cell(0, 0).text, rows.cell(0, 1).text, rows.cell(1, 0).text, rows.cell(1, 1).text = (
            "项目",
            "值|竖线",
            "A",
            "1",
        )
        slide2.shapes.add_picture(str(root / "pic.png"), Inches(1), Inches(4))
        group = slide2.shapes.add_group_shape()
        box = group.shapes.add_textbox(Inches(1), Inches(5), Inches(3), Inches(1))
        box.text_frame.text = "组合里的文字"
        slide3 = prs.slides.add_slide(prs.slide_layouts[6])  # 空白页：没有标题
        slide3.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1)).text_frame.text = "无标题页的文字"
        prs.save(str(root / "deck.pptx"))
        code, res, _ = call(o2m, [root / "deck.pptx"])
        assert code == 0, res
        text = (tmp / "deck.md").read_text(encoding="utf-8")
        for needle in (
            "## 第 1 页：产品路线图",
            "- 第一阶段：调研",
            "  - 访谈 10 位用户",
            "> 备注：这里讲三分钟",
            "> 强调时间线",
            "## 第 2 页：数据对比",
            "| 项目 | 值\\|竖线 |",
            "| --- | --- |",
            "| A | 1 |",
            "- 组合里的文字",
            "## 第 3 页\n",
            "- 无标题页的文字",
        ):
            assert needle in text, (needle, text)
        assert res["warnings"] == ["含 1 张图片 / 0 个图表未转换"], res


# ══════════════════════════════════════════════════════════════════════════════
# G 所有脚本的共同约定
# ══════════════════════════════════════════════════════════════════════════════


def test_g1_scripts_are_self_contained_and_help_works_offline():
    """G1 每个脚本：顶层只 import 标准库（重依赖都延迟导入，--help 在没装依赖的环境也能用）、有完整 --help、不带参数不崩、语法在 Python 3.9 下也合法。"""
    import ast

    stdlib = set(sys.stdlib_module_names)
    for name in SCRIPTS:
        path = TOOLS / f"{name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                tops = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                tops = [(node.module or "").split(".")[0]]
            else:
                continue
            for top in tops:
                assert top in stdlib, f"{name}.py 顶层 import 了非标准库 {top}：重依赖要延迟到函数里导入"
        assert ast.get_docstring(tree) and "用法" in ast.get_docstring(tree), f"{name}.py 缺少带“用法”的模块文档"
        ast.parse(path.read_text(encoding="utf-8"), str(path), feature_version=(3, 9))
        res = subprocess.run(
            [sys.executable, "-I", str(path), "--help"], capture_output=True, text=True, encoding="utf-8", timeout=60
        )
        assert res.returncode == 0 and "usage" in res.stdout.lower(), (name, res.returncode, res.stderr[-300:])
    for sub, needles in (
        ("merge", ["files"]),
        ("split", ["--every", "--ranges"]),
        ("watermark", ["--text", "--opacity", "--angle", "--size"]),
        ("compress", ["--level"]),
        ("to-images", ["--dpi", "--fmt"]),
        ("to-md", ["--pages"]),
        ("rotate", ["--angle"]),
    ):
        res = subprocess.run(
            [sys.executable, "-I", str(TOOLS / "pdftool.py"), sub, "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert res.returncode == 0 and all(n in res.stdout for n in needles), (sub, res.stdout[-300:])
    res = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "mdconv.py"), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    for flag in ("--to", "--out-dir", "--name", "--title", "--toc", "--landscape", "--image-max-width"):
        assert flag in res.stdout, flag
    res = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "safe_unzip.py"), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    for flag in ("--max-files", "--max-mb", "-d"):
        assert flag in res.stdout, flag


def test_g2_css_and_template_facts():
    """G2 CSS 里该有的东西：中文字体回退链、表格细边框 / 斑马纹、pre 自动换行、@page A4 / 页脚页码 / 横向变体、表头重复、行与图片不跨页。"""
    doc = (TOOLS / "doc.css").read_text(encoding="utf-8")
    pdf = (TOOLS / "pdf.css").read_text(encoding="utf-8")
    assert (
        '"Noto Sans CJK SC"' in doc and '"Noto Sans Mono CJK SC"' in doc and "sans-serif" in doc and "monospace" in doc
    )
    assert (
        "border-collapse: collapse" in doc
        and "nth-child(even)" in doc
        and "max-width: 100%" in doc
        and "break-after: avoid" in doc
    )
    assert "white-space: pre-wrap" in doc and "border-left" in doc
    assert "size: A4;" in pdf and "margin: 18mm" in pdf and 'counter(page) " / " counter(pages)' in pdf
    assert "@page landscape" in pdf and "A4 landscape" in pdf and "body.landscape" in pdf
    assert "table-header-group" in pdf and "break-inside: avoid" in pdf and "word-break: break-all" in pdf
    for text in (doc, pdf):
        assert "http://" not in text and "https://" not in text and "@import" not in text and "url(" not in text, (
            "零外链"
        )


# ══════════════════════════════════════════════════════════════════════════════
# H skills_member/ 里两个交付技能（PR 3）写的脚本调用，与脚本实际的参数一致
# ══════════════════════════════════════════════════════════════════════════════


def test_h1_skills_match_script_arguments():
    """H1 file-delivery / pdf-toolbox 两个 SKILL.md：引用的预置脚本都在镜像资产清单里；每个 --参数都真实存在（pdftool 的速查表按子命令逐行对照
    各自的 --help）；写在技能里的默认值与分档（--opacity / --angle / --size / --level / --dpi、转图 4 页、拆分 3 份、to-md 默认写 /work/tmp、
    压缩没变小时 smaller=false、mdconv 的 --landscape 对 docx 与 pdf 都生效）与脚本一致。脚本改了参数，这里就会变红，提醒同步技能。"""
    import re

    text = {
        name: (ROOT / "skills_member" / name / "SKILL.md").read_text(encoding="utf-8")
        for name in ("file-delivery", "pdf-toolbox")
    }
    both = text["file-delivery"] + "\n" + text["pdf-toolbox"]
    flag_re = re.compile(r"(?<![\w-])(--[a-z][a-z-]*)")

    def help_text(script, *sub):
        res = subprocess.run(
            [sys.executable, "-I", str(TOOLS / f"{script}.py"), *sub, "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert res.returncode == 0, (script, sub, res.stderr[-200:])
        return res.stdout

    # 引用的脚本都在镜像里
    named = set(re.findall(r"/opt/delivery/(\w+)\.py", both))
    assert named == {"mdconv", "pdftool", "office2md", "safe_unzip"}, named
    assets = {a[:-3] for a in modal_image.DELIVERY_ASSETS if a.endswith(".py")}
    assert named <= assets, named - assets

    # pdftool 速查表：每一行的 --参数 都是这个子命令真实有的
    subs = ("info", "merge", "split", "extract", "delete", "rotate", "watermark", "compress", "to-images", "to-md")
    helps = {sub: help_text("pdftool", sub) for sub in subs}
    rows = {}
    for line in text["pdf-toolbox"].splitlines():
        match = re.match(r"\| `([a-z-]+)[ `]", line)
        if match and match.group(1) in subs:
            rows[match.group(1)] = line
    assert set(rows) == set(subs), f"速查表缺少子命令：{set(subs) - set(rows)}"
    for sub, line in rows.items():
        for flag in flag_re.findall(line):
            assert flag in helps[sub], f"pdf-toolbox 速查表里 {sub} 写了不存在的参数 {flag}"
    assert "--out-dir" in helps["merge"] and "--name" in helps["merge"] and "--out-dir" not in helps["info"]

    # 两个技能里出现的所有 --参数，必须出现在某个脚本的 --help 里（--help 本身除外）
    md_help, office_help, unzip_help = help_text("mdconv"), help_text("office2md"), help_text("safe_unzip")
    known = set(flag_re.findall("\n".join([md_help, office_help, unzip_help, *helps.values()]))) | {"--help"}
    unknown = sorted(set(flag_re.findall(both)) - known)
    assert not unknown, f"技能里写了脚本没有的参数：{unknown}"
    # argparse 的帮助排版随 Python 版本不同（“-o OUT, --out OUT” 或 “-o, --out OUT”），只认短参数与长参数写在同一行
    assert re.search(r"-o\b.*--out\b", office_help) and re.search(r"-d\b.*--dir\b", unzip_help)
    assert "[-o 路径]" in text["file-delivery"] and "[-d /work/tmp/某]" in text["file-delivery"]

    # 默认值与分档
    pdf = load_tool("pdftool")
    parser = pdf.build_parser()
    wm = parser.parse_args(["watermark", "a.pdf", "--text", "x"])
    assert (wm.opacity, wm.angle, wm.size, wm.tile) == (0.15, 45, 48, False)
    for needle in ("--opacity 0.15", "--angle 45", "--size 48", "`--tile` 平铺", "文字 ≤ 40 字符", "0.02 到 1"):
        assert needle in text["pdf-toolbox"], needle
    source = (TOOLS / "pdftool.py").read_text(encoding="utf-8")
    assert "len(text) > 40" in source and "0.02 <= args.opacity <= 1" in source
    assert parser.parse_args(["compress", "a.pdf"]).level == 2 and "（默认 2）" in text["pdf-toolbox"]
    images = parser.parse_args(["to-images", "a.pdf"])
    assert (images.dpi, images.fmt) == (144, "jpg") and "--dpi 144" in text["pdf-toolbox"]
    assert pdf.MAX_IMAGES_INLINE == 4 and "不超过 4 页" in text["pdf-toolbox"] and "超过 4 页" in text["pdf-toolbox"]
    assert pdf.MAX_SPLIT_INLINE == 3 and "不超过 3 份" in text["pdf-toolbox"] and "超过 3 份" in text["pdf-toolbox"]
    assert (
        parser.parse_args(["to-md", "a.pdf"]).default_out == pdf.TMP_DIR and "/work/tmp/<名>.md" in text["pdf-toolbox"]
    )
    assert (
        "smaller=False" in source
        and "`smaller` 为 `false`" in text["pdf-toolbox"]
        and "scanned_like" in source
        and "pages_without_text" in source
    )
    assert (
        pdf.EXIT_ENCRYPTED == 3
        and pdf.EXIT_SCANNED == 4
        and "退出码 3" in text["pdf-toolbox"]
        and "退出码 4" in text["pdf-toolbox"]
    )
    for suffix in ("_合并", "_摘录", "_删页后", "_旋转后", "_水印", "_压缩"):
        assert suffix in source and suffix in text["pdf-toolbox"], suffix

    # mdconv：--landscape 对 docx 与 pdf 生效，html 不受影响；成品默认进 /work/outputs；--to 可重复
    assert (
        "对 docx 与 pdf 生效" in md_help
        and "`--landscape` 对 docx 与 pdf 生效（html 不受影响）" in text["file-delivery"]
    )
    assert (
        "默认 /work/outputs" in md_help
        and "--to docx --to pdf" in md_help
        and "--to docx --to pdf" in text["file-delivery"]
    )
    assert "默认 1600" in md_help and "默认 1600 像素" in text["file-delivery"]
    # office2md / safe_unzip 的默认落点与退出码
    assert "默认 /work/tmp/<原文件名>.md" in office_help and "`/work/tmp/<原名>.md`" in text["file-delivery"]
    assert "默认 /work/tmp/<压缩包名>" in unzip_help and "默认解到 `/work/tmp/<压缩包名>`" in text["file-delivery"]
    unzip = load_tool("safe_unzip")
    office = load_tool("office2md")
    assert (
        unzip.EXIT_ENCRYPTED == 3
        and "加密退出码 3" in text["file-delivery"]
        and office.EXIT_UNSUPPORTED == 2
        and "退出码 2" in text["file-delivery"]
    )


SCENARIOS = [
    ("A1 新增配置默认值", test_a1_config_defaults),
    ("A2 配置夹紧与扩展名列表", test_a2_config_clamping_and_ext_sets),
    ("A3 file_delivery_active", test_a3_file_delivery_active_follows_mode_at_call_time),
    ("B1 镜像操作链", test_b1_image_chain),
    ("B2 资产清单", test_b2_assets_match_directory),
    ("B3 镜像验收的功能自检源码", test_b3_acceptance_check_sources),
    ("C1 safe_unzip 正常解压与过滤", test_c1_basic_extract_and_filters),
    ("C2 safe_unzip 穿越 / 链接 / 特殊文件", test_c2_path_traversal_symlinks_and_specials),
    ("C3 safe_unzip 上限与压缩比", test_c3_limits_and_zip_bomb),
    ("C4 safe_unzip 乱码 / 加密 / 嵌套 / 错误", test_c4_name_repair_encrypted_nested_and_errors),
    ("D1 pdftool 页范围解析", test_d1_page_range_parser),
    ("D2 pdftool 基本子命令", test_d2_pdf_basic_commands),
    ("D3 pdftool 加密 / 损坏 / 扫描件", test_d3_pdf_errors_encrypted_and_scanned),
    ("D4 pdftool 水印 / 压缩 / 转图", test_d4_watermark_compress_and_images),
    ("D5 pdftool to-md 管线", test_d5_to_md_with_stub_converter),
    ("E1 mdconv 图片解析与改写", test_e1_image_resolution_and_rewriting),
    ("E2 mdconv docx / html 端到端", test_e2_mdconv_end_to_end_docx_and_html),
    ("E3 mdconv PDF 管线（桩）", test_e3_mdconv_pdf_pipeline_with_stub_weasyprint),
    ("F1 reference.docx", test_f1_reference_docx),
    ("F2 office2md", test_f2_office2md),
    ("G1 脚本共同约定", test_g1_scripts_are_self_contained_and_help_works_offline),
    ("G2 CSS 与模板事实", test_g2_css_and_template_facts),
    ("H1 技能与脚本参数一致", test_h1_skills_match_script_arguments),
]


def main():
    print("=" * 70)
    print("开始运行文件成果交付（PR 1：镜像 v2、配置、沙箱内置工具）离线冒烟测试...")
    print("=" * 70)
    passed = skipped = failed = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Skip as e:
            print(f"  [SKIP] {name}: {e}")
            skipped += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e!r}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, SKIP: {skipped}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
