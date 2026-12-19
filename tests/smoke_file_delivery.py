"""
tests/smoke_file_delivery.py

文件成果交付（PR 2：沙箱采集 -> 文件发件箱 -> chat_service -> QQ 发送）离线冒烟测试。
全部离线、确定：不联网、不调用真实 Modal / QQ（FakeModal + 假 bot / matcher / event），不读 .env 的内容。
  A 规则  deliverable_skip_reason / deliverable_exts / guess_mime / defang_file_names / file_delivery_active 开关
  B 采集  ModalSandbox.collect_new_outputs 在 cloud 下采集可交付文件：顶层白名单、静默忽略、子目录合并说明、指纹增量、
          单次扫描的数量 / 总量上限、读取失败、审计、路由层；desktop 与总开关关闭时与改动前一致
  C 发件箱 begin / push_file / current_files / resume 的语义与上下文隔离
  D 工具层 publish_files 的每轮上限与同名替换、_run_code 的交付文本
  E 中间件 SandboxOutputsMiddleware 对 execute / write_file / edit_file 的触发与 [系统提示]
  F 服务层 _finalize_round 带文件的回复、事件载荷、兜底文字
  G QQ 插件 对话文件交付的发送顺序 / 降级 / zip 重试 / 被动回复配额 / 文件名脱敏
  H 端到端 真 ModalSandbox + 真中间件 + 真 _finalize_round
自成一体：夹具照抄自 smoke_modal.py / smoke_session_archive.py，不 import 其他 smoke 模块（只用 tests/_fake_modal.py 与 _support.py）。
"""

import asyncio
import base64
import contextlib
import contextvars
import dataclasses
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import types
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

for _k in (
    "GEMINI_API_KEY",
    "SILICON_FLOW_API_KEY",
    "HUGGINGFACEHUB_API_TOKEN",
    "AMAP_API_KEY",
    "MAGPIE_API_KEY",
    "TAVILY_API_KEY",
):
    os.environ[_k] = "dummy"  # 占位值：本测试绝不应使用真实 key
# 本机 .env 里可能有真实的 Modal 令牌 / 定时任务开关 / DEPLOY_MODE=cloud：load_dotenv 不覆盖已有的环境变量，所以下面几行能压过它。
# 云端场景由各夹具临时 monkeypatch config.DEPLOY_MODE。
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DEPLOY_MODE"] = "desktop"

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from PIL import Image  # noqa: E402

# ── 桩模块：必须在 import app.services.chat_service 之前安装，避免 import 时需要 API Key / Milvus ──
import app  # noqa: E402
import app.agents  # noqa: E402
import app.memory  # noqa: E402
import app.services  # noqa: E402


def _stub(pkg, name, **attrs):
    m = types.ModuleType(f"{pkg.__name__}.{name}")
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[m.__name__] = m
    setattr(pkg, name, m)
    return m


async def _fake_extract_memory(user_text, *, user_id):
    return None


_stub(app.agents, "orchestrator", build_main_agents=None)
_stub(
    app.memory,
    "injector",
    build_initial_messages=lambda user_query, history_messages=None, *, user_id: [
        HumanMessage(content=user_query, name="user")
    ],
)
_stub(app.memory, "extractor", extract_and_store_memory=_fake_extract_memory)
_stub(app.services, "startup", run_global_database_init=lambda: None)

from _fake_modal import FakeModal  # noqa: E402
from _support import member_context  # noqa: E402
from app import config  # noqa: E402
from app.agents.experts import code_agent  # noqa: E402
from app.infra import modal_sandbox, session_store  # noqa: E402
from app.infra.sandbox import OutputsResult, RunResult, SandboxFile  # noqa: E402
from app.infra.session_store import SessionStore  # noqa: E402
from app.runtime import outbox  # noqa: E402
from app.services import chat_service as cs  # noqa: E402
from app.tools import code_tools  # noqa: E402
from app.utils import delivery, files  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UID = "member001"
OPENID = "OPENIDAAAA00001234"
MIB = 1024 * 1024


# ══════════════════════════════════════════════════════════════════════════════
# 公用夹具
# ══════════════════════════════════════════════════════════════════════════════


@contextlib.contextmanager
def _setattrs(obj, **attrs):
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


class _Env:
    """每个场景一个：注入 FakeModal、审计日志写到临时目录；cloud=True 时把 config.DEPLOY_MODE 切到 cloud，
    并把交付相关的 config 钉成默认值（防止本机 .env 混进来），再按需覆盖；退出时全部还原。"""

    def __init__(self, *, cloud: bool = True, **cfg):
        self.cloud, self.cfg = cloud, cfg

    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="deliv-smoke-")
        self.audit_path = os.path.join(self.tmp, "audit", "modal_audit.log")
        overrides = {
            "MODAL_AUDIT_LOG": self.audit_path,
            "DEPLOY_MODE": "cloud" if self.cloud else "desktop",
            "CLOUD_FILE_DELIVERY_ENABLED": True,
            "DELIVERY_MAX_FILE_MB": 5,
            "DELIVERY_MAX_FILES_PER_TURN": 3,
            "DELIVERY_MAX_TOTAL_MB": 15,
            "DELIVERY_EXTRA_EXTS": frozenset(),
            "DELIVERY_DENY_EXTS": frozenset(),
            "QQ_PASSIVE_REPLY_LIMIT": 4,
            "QQ_FILE_SAFE_NAMES": True,
            **self.cfg,
        }
        self._saved = {}
        for key, value in overrides.items():
            self._saved[key] = getattr(config, key)
            setattr(config, key, value)
        self.fake = FakeModal()
        self.fake.publish_default_image()
        modal_sandbox.set_modal_module(self.fake)
        self.pool = modal_sandbox.ModalSandboxPool(self.fake, clock=self.fake.clock)
        return self

    def __exit__(self, *exc):
        try:
            self.pool.shutdown(deadline_s=2.0)
        finally:
            modal_sandbox.set_modal_module(None)  # 同时关闭审计 handler（Windows 上不关就删不掉临时目录）
            for key, value in self._saved.items():
                setattr(config, key, value)
            shutil.rmtree(self.tmp, ignore_errors=True)
        return False

    def use_pool(self) -> None:
        modal_sandbox._pool = self.pool

    @contextlib.contextmanager
    def sandbox(self, uid: str = UID, sid: str = "s1"):
        """租一个沙箱并惰性创建出来；产出 (ModalSandbox, 假文件系统)。"""
        with self.pool.lease(uid, sid) as sb:
            sb.execute("true")
            yield sb, self.fake.created[-1].filesystem

    def tick(self, seconds: float = 1.0) -> None:
        self.fake.clock.advance(seconds)

    def put(self, fs, path: str, data: bytes) -> None:
        """放一个文件并让时钟前进 1 秒：文件的 mtime 严格递增，按 mtime 取文件的顺序才确定。"""
        fs.put(path, data)
        self.tick()

    def audit(self) -> list:
        if not os.path.exists(self.audit_path):
            return []
        with open(self.audit_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def audit_text(self) -> str:
        return open(self.audit_path, encoding="utf-8").read() if os.path.exists(self.audit_path) else ""


def _png(w: int = 8, h: int = 8, color=(255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def _names(items) -> list:
    return [i.name for i in items]


# ══════════════════════════════════════════════════════════════════════════════
# A 规则
# ══════════════════════════════════════════════════════════════════════════════


def test_a1_skip_rules():
    """A1 可交付判定：白名单 / 静默忽略 / 说明三类结果与顺序；大小写、边界值、EXTRA / DENY、图片后缀永不交付。"""
    with _setattrs(config, DELIVERY_MAX_FILE_MB=5, DELIVERY_EXTRA_EXTS=frozenset(), DELIVERY_DENY_EXTS=frozenset()):
        skip = delivery.deliverable_skip_reason
        for name in (
            "项目方案对比.docx",
            "销售表.xlsx",
            "report.v2.final.md",
            "方案对比 (终版).xlsx",
            "批改脚本.py",
            "page.html",
            "data.jsonl",
            "notes.tex",
            "icon.svg",
            "批处理成品.zip",
            "result_final.pdf",
            "output_report.docx",
            "REPORT.PDF",
            "新.md",
        ):
            assert skip(name, 1234) is None, name

        for name, size in (
            (".hidden.md", 5),
            ("_draft.md", 5),
            ("~$报告.docx", 5),
            ("a.tmp", 5),
            ("b.part", 5),
            ("c.swp", 5),
            ("d.crdownload", 5),
            ("e.bak", 5),
            ("empty.csv", 0),
            ("neg.csv", -1),
            (".cache/x.csv", 5),
            ("__pycache__/m.pyc", 5),
            ("ok/_private/x.csv", 5),
            ("ok/.git/config.txt", 5),
        ):
            assert skip(name, size) == ("silent", ""), (name, size, skip(name, size))

        verdict = skip("sub/deep.csv", 5)
        assert verdict and verdict[0] == "note" and "子目录" in verdict[1] and "sub/deep.csv" in verdict[1], verdict

        for name in ("deck.pptx", "old.doc", "tool.exe", "noext", "photo.heic", "pic.png", "a.tar.gz"):
            verdict = skip(name, 5)
            assert verdict and verdict[0] == "note" and "不在可交付范围" in verdict[1], (name, verdict)
        assert "无扩展名" in skip("noext", 5)[1]

        assert skip("big.pdf", 5 * MIB) is None, "恰好等于上限可以交付"
        verdict = skip("big.pdf", 5 * MIB + 1)
        assert verdict and verdict[0] == "note", verdict
        assert (
            "超过单文件上限 5 MB" in verdict[1]
            and "压缩或拆分" in verdict[1]
            and "同名覆盖后会重新触发交付" in verdict[1]
        ), verdict
        assert skip("big.pdf", 5 * MIB + 1)[1] != skip("output.pdf", 5)[1], "超限优先于文件名过于笼统"

        for name in (
            "output.pdf",
            "Result_1.xlsx",
            "tmp.txt",
            "TEMP 2.csv",
            "untitled.md",
            "final.docx",
            "export-3.csv",
            "doc.pdf",
            "FILE.csv",
        ):
            verdict = skip(name, 5)
            assert verdict and verdict[0] == "note" and "太笼统" in verdict[1], (name, verdict)

    with _setattrs(config, DELIVERY_MAX_FILE_MB=1, DELIVERY_EXTRA_EXTS=frozenset(), DELIVERY_DENY_EXTS=frozenset()):
        assert delivery.deliverable_skip_reason("a.csv", MIB) is None
        assert delivery.deliverable_skip_reason("a.csv", MIB + 1)[0] == "note"
        assert "超过单文件上限 1 MB" in delivery.deliverable_skip_reason("a.csv", MIB + 1)[1]

    with _setattrs(
        config, DELIVERY_EXTRA_EXTS=frozenset({".rtf", ".png"}), DELIVERY_DENY_EXTS=frozenset({".sh", ".pdf"})
    ):
        exts = delivery.deliverable_exts()
        assert ".rtf" in exts and ".docx" in exts, sorted(exts)
        assert ".png" not in exts and ".sh" not in exts and ".pdf" not in exts, "DENY 剔除；图片后缀永远不进白名单"
        assert delivery.deliverable_skip_reason("a.rtf", 5) is None
        assert delivery.deliverable_skip_reason("a.sh", 5)[0] == "note"
        assert delivery.deliverable_skip_reason("pic.png", 5)[0] == "note"
    assert not (delivery.deliverable_exts() & files.IMAGE_EXTS)


def test_a2_mime_defang_and_switch():
    """A2 guess_mime 的固定映射；defang_file_names 的边界；file_delivery_active 只在 cloud 且开关为真时为真。"""
    assert files.guess_mime("a.pdf") == "application/pdf"
    assert files.guess_mime("报告.DOCX") == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert files.guess_mime("x.xlsx") == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    assert files.guess_mime("a.zip") == "application/zip" and files.guess_mime("a.json") == "application/json"
    assert files.guess_mime("a.md").startswith("text/markdown") and files.guess_mime("a.csv").startswith("text/csv")
    assert (
        files.guess_mime("noext") == "application/octet-stream" and files.guess_mime(None) == "application/octet-stream"
    )
    assert files.guess_mime("a.unknownzzz") == "application/octet-stream"

    d = files.defang_file_names
    names = ["项目方案对比.docx", "report.pdf"]
    assert d("已生成 项目方案对比.docx 和 report.pdf。", names) == "已生成 项目方案对比[.]docx 和 report[.]pdf。"
    assert d("项目方案对比.docx已发送，请查收report.pdf", names) == "项目方案对比[.]docx已发送，请查收report[.]pdf", (
        "中文紧挨着文件名也要命中"
    )
    for text in (
        "myreport.pdf",
        "a.report.pdf",
        "path/report.pdf",
        "https://x.com/report.pdf",
        "report.pdf2",
        "report.pdf_old",
        "C:\\report.pdf",
        "me@report.pdf",
        "-report.pdf",
    ):
        assert d(text, names) == text, text
    assert d("<report.pdf>，report.pdf.", names) == "<report[.]pdf>，report[.]pdf."
    assert d("【report.pdf】", names) == "【report[.]pdf】"
    # 围栏：里面原样，外面照脱；围栏没闭合时后面都保持原样（保守）
    fenced = "先看 report.pdf\n```\nreport.pdf\n```\n再看 report.pdf\n"
    assert d(fenced, names) == "先看 report[.]pdf\n```\nreport.pdf\n```\n再看 report[.]pdf\n"
    unclosed = "先看 report.pdf\n```\nreport.pdf\nreport.pdf\n"
    assert d(unclosed, names) == "先看 report[.]pdf\n```\nreport.pdf\nreport.pdf\n"
    # 正则元字符、较长名字优先、空与无点的名字
    assert d("报告(1).docx", ["报告(1).docx"]) == "报告(1)[.]docx"
    assert d("draft_a.md 与 a.md", ["a.md", "draft_a.md"]) == "draft_a[.]md 与 a[.]md"
    assert (
        d("report.pdf", []) == "report.pdf"
        and d("report.pdf", ["", "noext", None, 5]) == "report.pdf"
        and d("", names) == ""
    )
    assert d("报告.PDF", ["报告.pdf"]) == "报告.PDF", "精确匹配，大小写不同不算"

    for deploy, flag, expect in (
        ("cloud", True, True),
        ("cloud", False, False),
        ("desktop", True, False),
        ("desktop", False, False),
    ):
        with _setattrs(config, DEPLOY_MODE=deploy, CLOUD_FILE_DELIVERY_ENABLED=flag):
            assert config.file_delivery_active() is expect, (deploy, flag)


# ══════════════════════════════════════════════════════════════════════════════
# B 采集
# ══════════════════════════════════════════════════════════════════════════════


def test_b1_cloud_collection_rules():
    """B1 cloud 下 run_python 采集：顶层白名单文件交付（mtime 升序），静默忽略的不产生任何输出，子目录合并成一条说明，
    不支持的类型 / 超限 / 笼统文件名各一条说明，图片（含子目录里的）照旧走图片管线。"""
    with _Env(DELIVERY_MAX_FILES_PER_TURN=4) as e, e.sandbox() as (sb, fs):
        pdf, csv = b"%PDF-" + b"x" * 40, b"a,b\n1,2\n"
        e.put(fs, "/work/outputs/报告.pdf", pdf)
        e.put(fs, "/work/outputs/data.csv", csv)
        for silent in (".hidden.md", "_private.txt", "~$tmp.docx", "work.tmp", "__pycache__/m.txt"):
            e.put(fs, f"/work/outputs/{silent}", b"secret-content")
        e.put(fs, "/work/outputs/empty.txt", b"")
        e.put(fs, "/work/outputs/sub/deep.csv", b"1")
        e.put(fs, "/work/outputs/sub2/x.json", b"{}")
        e.put(fs, "/work/outputs/deck.pptx", b"PK")
        e.put(fs, "/work/outputs/huge.zip", b"z" * (6 * MIB))
        e.put(fs, "/work/outputs/output.docx", b"PK")
        png_a, png_b = _png(8, 8), _png(4, 4, (0, 0, 255))
        e.put(fs, "/work/outputs/chart.png", png_a)
        e.put(fs, "/work/outputs/sub/pic.png", png_b)
        reads = []
        real_read = fs.read_bytes
        fs.read_bytes = lambda p: (reads.append(p), real_read(p))[1]

        res = sb.run_python("print(1)")
        assert isinstance(res, RunResult)
        assert _names(res.files) == ["报告.pdf", "data.csv"], _names(res.files)
        assert res.files[0].data == pdf and res.files[0].size == len(pdf) and res.files[1].data == csv
        assert all(isinstance(f, SandboxFile) for f in res.files)
        assert {i.name: i.data for i in res.images} == {"chart.png": png_a, "pic.png": png_b}, (
            "图片管线不变，子目录里的图片照收"
        )
        other = dict(res.other_files)
        assert set(other) == {"sub/deep.csv", "sub2/x.json", "deck.pptx", "huge.zip", "output.docx"}, other
        blob = "\n".join(res.notes) + str(res.other_files)
        for hidden in (".hidden.md", "_private.txt", "~$tmp.docx", "work.tmp", "__pycache__", "empty.txt"):
            assert hidden not in blob, f"静默忽略的文件不得出现在说明里：{hidden}"
        subdir = [n for n in res.notes if "子目录" in n]
        assert len(subdir) == 1 and "sub/deep.csv" in subdir[0] and "sub2/x.json" in subdir[0], res.notes
        assert any("deck.pptx" in n and "不在可交付范围" in n for n in res.notes), res.notes
        assert any("huge.zip" in n and "超过单文件上限 5 MB" in n for n in res.notes), res.notes
        assert any("output.docx" in n and "太笼统" in n for n in res.notes), res.notes
        assert not any("/huge.zip" in p for p in reads), "超限文件不读字节"
        assert sorted(reads) == sorted(
            ["/work/outputs/报告.pdf", "/work/outputs/data.csv", "/work/outputs/chart.png", "/work/outputs/sub/pic.png"]
        ), reads

        # run_python 之外直接采集也一样；指纹没变就什么也没有
        again = sb.collect_new_outputs()
        assert (
            isinstance(again, OutputsResult)
            and again.files == []
            and again.images == []
            and again.notes == []
            and again.other_files == []
        )


def test_b2_fingerprint_dedupe():
    """B2 指纹增量：没变不重发；覆盖内容或只是 touch（mtime 变）都会重发；被说明过的（含超限的）文件不会每轮重复提醒。"""
    with _Env() as e, e.sandbox() as (sb, fs):
        e.put(fs, "/work/outputs/a.csv", b"1,2\n")
        e.put(fs, "/work/outputs/big.zip", b"z" * (6 * MIB))
        first = sb.collect_new_outputs()
        assert _names(first.files) == ["a.csv"] and any("big.zip" in n for n in first.notes)
        second = sb.collect_new_outputs()
        assert second.files == [] and second.notes == [] and second.other_files == [], "没变的文件与说明都不重复"
        fs.put("/work/outputs/a.csv", b"1,2\n")  # 内容相同、mtime 变了 = touch
        e.tick(5)
        third = sb.collect_new_outputs()
        assert _names(third.files) == ["a.csv"] and third.files[0].data == b"1,2\n"
        e.put(fs, "/work/outputs/a.csv", b"1,2,3\n")  # 改内容
        fourth = sb.collect_new_outputs()
        assert [(f.name, f.data) for f in fourth.files] == [("a.csv", b"1,2,3\n")]
        e.put(fs, "/work/outputs/big.zip", b"z" * (7 * MIB))  # 超限的文件被改写：再说明一次
        fifth = sb.collect_new_outputs()
        assert fifth.files == [] and any("big.zip" in n and "超过单文件上限" in n for n in fifth.notes), fifth.notes
        e.put(fs, "/work/outputs/big.zip", b"ok-now")  # 压小后同名覆盖：交付
        sixth = sb.collect_new_outputs()
        assert _names(sixth.files) == ["big.zip"] and sixth.notes == []


def test_b3_scan_caps():
    """B3 单次扫描的上限：按 mtime 升序取前 N 个（数量上限 / 合计上限），超出的不读字节、只写“打成一个 zip”的说明，且之后不再重复触发。"""
    with _Env(DELIVERY_MAX_FILES_PER_TURN=2) as e, e.sandbox() as (sb, fs):
        for n in ("f1", "f2", "f3", "f4"):
            e.put(fs, f"/work/outputs/{n}.csv", n.encode())
        reads = []
        real_read = fs.read_bytes
        fs.read_bytes = lambda p: (reads.append(p), real_read(p))[1]
        res = sb.collect_new_outputs()
        assert _names(res.files) == ["f1.csv", "f2.csv"], _names(res.files)
        assert reads == ["/work/outputs/f1.csv", "/work/outputs/f2.csv"], "超出的文件不读字节"
        over = [n for n in res.notes if "打成一个 zip" in n]
        assert len(over) == 1 and "f3.csv" in over[0] and "f4.csv" in over[0] and "最多 2 个" in over[0], res.notes
        assert {n for n, _ in res.other_files} == {"f3.csv", "f4.csv"}
        assert sb.collect_new_outputs().files == [], "已见过的文件不会再次触发"

    with _Env(DELIVERY_MAX_TOTAL_MB=2, DELIVERY_MAX_FILES_PER_TURN=4) as e, e.sandbox() as (sb, fs):
        chunk = b"x" * int(1.2 * MIB)
        for n in ("a", "b", "c"):
            e.put(fs, f"/work/outputs/{n}.csv", chunk)
        res = sb.collect_new_outputs()
        assert _names(res.files) == ["a.csv"], "第 2 个就会超过合计 2 MB"
        assert any("b.csv" in n and "c.csv" in n and "合计不超过 2 MB" in n for n in res.notes), res.notes

    with _Env(DELIVERY_MAX_FILES_PER_TURN=1) as e, e.sandbox() as (sb, fs):
        for i in range(7):
            e.put(fs, f"/work/outputs/g{i}.csv", b"1")
        res = sb.collect_new_outputs()
        over = [n for n in res.notes if "打成一个 zip" in n]
        assert len(res.files) == 1 and len(over) == 1 and "等 6 个" in over[0], res.notes


def test_b4_not_active_keeps_legacy_behaviour():
    """B4 desktop 或总开关关闭：非图片产物仍只报告不导出，输出逐字与改动前一致，res.files 恒为空。"""
    for env_kwargs in ({"cloud": False}, {"cloud": True, "CLOUD_FILE_DELIVERY_ENABLED": False}):
        with _Env(**env_kwargs) as e, e.sandbox() as (sb, fs):
            e.put(fs, "/work/outputs/data.csv", b"1,2,3")
            e.put(fs, "/work/outputs/.hidden.md", b"x")
            e.put(fs, "/work/outputs/sub/deep.csv", b"1")
            e.put(fs, "/work/outputs/a.png", _png())
            res = sb.run_python("print(1)")
            assert res.files == [], env_kwargs
            assert sorted(res.other_files) == [(".hidden.md", 1), ("data.csv", 5), ("deep.csv", 1)], (
                env_kwargs,
                res.other_files,
            )
            assert "非图片产物未导出：data.csv (5 字节)" in res.notes, res.notes
            assert [i.name for i in res.images] == ["a.png"]
            assert not e.audit() or all(r["event"] != "deliver" for r in e.audit())


def test_b5_audit_and_read_failures():
    """B5 审计只记数量与字节数（不含文件名与内容）；读取失败 / 读到时已经变大都变成说明，不抛、不影响其他文件。"""
    with _Env() as e, e.sandbox() as (sb, fs):
        secret = "绝密正文-SECRET-BODY".encode()
        e.put(fs, "/work/outputs/机密报告.md", secret)
        e.put(fs, "/work/outputs/b.csv", b"12345")
        res = sb.collect_new_outputs()
        assert len(res.files) == 2
        events = [r for r in e.audit() if r["event"] == "deliver"]
        assert len(events) == 1 and events[0]["files"] == 2 and events[0]["bytes"] == len(secret) + 5, events
        text = e.audit_text()
        assert "机密报告" not in text and "SECRET-BODY" not in text and "b.csv" not in text, (
            "审计里不得出现文件名与内容"
        )

    with _Env() as e, e.sandbox() as (sb, fs):
        e.put(fs, "/work/outputs/bad.csv", b"1")
        e.put(fs, "/work/outputs/grow.csv", b"1")
        e.put(fs, "/work/outputs/ok.csv", b"ok")
        real_read = fs.read_bytes

        def flaky(path):
            if path.endswith("bad.csv"):
                raise RuntimeError("disk gone")
            if path.endswith("grow.csv"):
                return b"g" * (6 * MIB)
            return real_read(path)

        fs.read_bytes = flaky
        res = sb.collect_new_outputs()
        assert _names(res.files) == ["ok.csv"], _names(res.files)
        assert any("读取 bad.csv 失败" in n for n in res.notes), res.notes
        assert any("grow.csv" in n and "超过单文件上限 5 MB" in n for n in res.notes), res.notes
        assert {n for n, _ in res.other_files} == {"bad.csv", "grow.csv"}


def test_b6_routed_sandbox():
    """B6 经路由层（ModalRoutedSandbox）的 run_python 与 collect_new_outputs 同样带出文件；沙箱没创建时不创建。"""
    with _Env() as e:
        e.use_pool()
        with member_context(UID, "s-route"):
            routed = modal_sandbox.get_routed_sandbox()
            assert routed.collect_new_outputs().files == [] and e.fake.created == [], "没有沙箱时扫描不得创建沙箱"
            routed.execute("true")
            fs = e.fake.created[0].filesystem
            e.put(fs, "/work/outputs/a.csv", b"1,2")
            e.put(fs, "/work/outputs/b.csv", b"3,4")
            res = routed.run_python("print(1)")
            assert _names(res.files) == ["a.csv", "b.csv"], _names(res.files)
            e.put(fs, "/work/outputs/c.csv", b"5,6")
            direct = routed.collect_new_outputs()
            assert _names(direct.files) == ["c.csv"]


# ══════════════════════════════════════════════════════════════════════════════
# C 发件箱
# ══════════════════════════════════════════════════════════════════════════════


def _file_item(name: str, data: bytes = b"x") -> dict:
    return {"name": name, "data": data, "mime": "text/plain"}


def test_c1_outbox_semantics():
    """C1 文件发件箱：begin 清空、同名覆盖并移到末尾、没 begin 时是空操作；图片发件箱的旧语义不变。"""

    def inner():
        assert outbox.current_files() == [], "没调用 begin：空"
        outbox.push_file(_file_item("a.txt"))
        assert outbox.current_files() == [], "没调用 begin 的上下文里 push_file 是空操作"
        lst = outbox.begin()
        assert lst == [] and outbox.current() is lst and outbox.current_files() == []
        outbox.push_file(_file_item("a.txt", b"1"))
        outbox.push_file(_file_item("b.txt", b"2"))
        assert [f["name"] for f in outbox.current_files()] == ["a.txt", "b.txt"]
        outbox.push_file(_file_item("a.txt", b"3"))
        cur = outbox.current_files()
        assert [(f["name"], f["data"]) for f in cur] == [("b.txt", b"2"), ("a.txt", b"3")], "同名覆盖并移到末尾"
        cur.append(_file_item("zzz"))
        assert len(outbox.current_files()) == 2, "current_files 返回的是拷贝"
        outbox.push({"type": "image_url"})
        assert outbox.current() == [{"type": "image_url"}] and lst is outbox.current()
        again = outbox.begin()
        assert again == [] and again is not lst and outbox.current_files() == [], "begin 同时清空图片与文件"
        # resume：只绑回图片列表，文件发件箱保证可用
        restored = [{"type": "image_url", "n": 1}]
        outbox.resume(restored)
        assert outbox.current() is restored
        outbox.push_file(_file_item("c.txt"))
        assert [f["name"] for f in outbox.current_files()] == ["c.txt"]

    contextvars.Context().run(inner)

    def resume_without_begin():
        outbox.resume([])
        outbox.push_file(_file_item("x.txt"))
        assert [f["name"] for f in outbox.current_files()] == ["x.txt"], "全新上下文里 resume 之后 push_file 也能用"

    contextvars.Context().run(resume_without_begin)


def test_c2_outbox_isolation_and_threads():
    """C2 上下文隔离（每个用户 / 每条消息各自的发件箱）；asyncio.to_thread 里推进的文件主线程能看到；裸线程看不到也不报错。"""

    def user(name):
        outbox.begin()
        outbox.push_file(_file_item(name))
        return [f["name"] for f in outbox.current_files()]

    ctx_a, ctx_b = contextvars.Context(), contextvars.Context()
    assert ctx_a.run(user, "a.txt") == ["a.txt"] and ctx_b.run(user, "b.txt") == ["b.txt"]
    assert ctx_a.run(lambda: [f["name"] for f in outbox.current_files()]) == ["a.txt"], "互不串"
    assert contextvars.Context().run(outbox.current_files) == []

    async def main():
        outbox.begin()
        await asyncio.to_thread(outbox.push_file, _file_item("from-thread.txt"))
        return [f["name"] for f in outbox.current_files()]

    assert asyncio.run(main()) == ["from-thread.txt"], "to_thread 复制了上下文，但可变的发件箱是同一个对象"

    seen = []

    def bare():
        outbox.push_file(_file_item("lost.txt"))
        seen.append(outbox.current_files())

    def run_bare():
        outbox.begin()
        t = threading.Thread(target=bare)
        t.start()
        t.join()
        return [f["name"] for f in outbox.current_files()]

    assert contextvars.Context().run(run_bare) == [] and seen == [[]], "裸线程没有上下文：空操作，不抛"


# ══════════════════════════════════════════════════════════════════════════════
# D 工具层
# ══════════════════════════════════════════════════════════════════════════════


def _sf(name: str, size: int = 10) -> SandboxFile:
    return SandboxFile(name=name, data=b"x" * size, size=size)


def test_d1_publish_files_caps():
    """D1 publish_files：文件名清洗与 MIME；每轮数量上限与合计上限；同名替换不重复计数；超限的不推送并说明原因。"""

    def inner():
        with _setattrs(config, DELIVERY_MAX_FILES_PER_TURN=2, DELIVERY_MAX_TOTAL_MB=2):
            outbox.begin()
            delivered, failed = code_tools.publish_files([_sf("报告.pdf", 2048), _sf("a/b.csv", 5)])
            assert delivered == ["报告.pdf (2.0 KB)", "b.csv (5 B)"] and failed == [], (delivered, failed)
            cur = outbox.current_files()
            assert [(f["name"], f["mime"]) for f in cur] == [
                ("报告.pdf", "application/pdf"),
                ("b.csv", "text/csv; charset=utf-8"),
            ]
            delivered, failed = code_tools.publish_files([_sf("c.txt")])
            assert delivered == [] and len(failed) == 1 and "c.txt" in failed[0] and "每轮上限 2 个" in failed[0], (
                failed
            )
            assert len(outbox.current_files()) == 2
            delivered, failed = code_tools.publish_files([_sf("报告.pdf", 4096)])  # 同名替换：不算新增
            assert delivered == ["报告.pdf (4.0 KB)"] and failed == []
            assert [f["name"] for f in outbox.current_files()] == ["b.csv", "报告.pdf"] and len(
                outbox.current_files()[1]["data"]
            ) == 4096

            outbox.begin()  # 合计上限 2 MiB（单个文件各自没超过）
            delivered, failed = code_tools.publish_files([_sf("a.csv", int(1.5 * MIB)), _sf("b.csv", int(1.5 * MIB))])
            assert delivered == ["a.csv (1.5 MB)"] and len(failed) == 1 and "合计会超过 2 MB" in failed[0], (
                delivered,
                failed,
            )
            delivered, failed = code_tools.publish_files([_sf("a.csv", int(1.9 * MIB))])  # 同名替换后总量按新大小算
            assert len(delivered) == 1 and failed == []

    contextvars.Context().run(inner)


class _StubSandbox:
    def __init__(self, result):
        self.result = result

    def run_python(self, code):
        return self.result


def _run_result(**kw) -> RunResult:
    base = dict(
        stdout="hello",
        stderr="",
        exit_code=0,
        timed_out=False,
        duration=0.5,
        work_listing=[],
        images=[],
        other_files=[],
        notes=[],
    )
    base.update(kw)
    return RunResult(**base)


def test_d2_run_code_text():
    """D2 _run_code：cloud 下交付文件并在文本里列出已交付 / 未能交付；desktop 的文本与改动前一致（没有“已向用户交付”）。"""

    def inner():
        res = _run_result(
            files=[_sf("报告.pdf", 100)],
            other_files=[("deck.pptx", 5)],
            notes=["deck.pptx 的类型不支持"],
            work_listing=["a.txt"],
        )
        with _setattrs(config, DEPLOY_MODE="cloud", CLOUD_FILE_DELIVERY_ENABLED=True):
            outbox.begin()
            text = code_tools._run_code(lambda: _StubSandbox(res), "print(1)", workspace_hint=False)
            assert isinstance(text, str)
            assert "已向用户交付文件：报告.pdf (100 B)" in text and "未能交付的文件: deck.pptx (5 字节)" in text, text
            assert "未导出的非图片产物" not in text and "• deck.pptx 的类型不支持" in text
            assert [f["name"] for f in outbox.current_files()] == ["报告.pdf"]
            # 超出本轮上限的写进“提示信息”
            with _setattrs(config, DELIVERY_MAX_FILES_PER_TURN=1):
                outbox.begin()
                over = _run_result(files=[_sf("a.csv"), _sf("b.csv")])
                text = code_tools._run_code(lambda: _StubSandbox(over), "print(1)", workspace_hint=False)
                assert "已向用户交付文件：a.csv" in text and "b.csv：本轮已交付 1 个文件" in text, text

        with _setattrs(config, DEPLOY_MODE="desktop"):
            outbox.begin()
            res = _run_result(other_files=[("data.csv", 5)], notes=["非图片产物未导出：data.csv (5 字节)"])
            text = code_tools._run_code(lambda: _StubSandbox(res), "print(1)", workspace_hint=False)
            assert (
                "未导出的非图片产物: data.csv (5 字节)" in text
                and "已向用户交付" not in text
                and "未能交付" not in text
            ), text
            leaked = _run_result(files=[_sf("x.csv")])  # 即使有人塞了 files：desktop 下不推送
            code_tools._run_code(lambda: _StubSandbox(leaked), "print(1)", workspace_hint=False)
            assert outbox.current_files() == []

    contextvars.Context().run(inner)


# ══════════════════════════════════════════════════════════════════════════════
# E 中间件
# ══════════════════════════════════════════════════════════════════════════════


class _CountingSandbox:
    def __init__(self, sb):
        self.sb, self.calls = sb, 0

    def collect_new_outputs(self):
        self.calls += 1
        return self.sb.collect_new_outputs()


def _request(name: str, **args):
    return types.SimpleNamespace(tool_call={"name": name, "args": args, "id": "t1"})


def _tool_result(text="命令输出"):
    return lambda req: ToolMessage(content=text, name="x", tool_call_id="t1")


def test_e1_middleware_triggers():
    """E1 触发条件：execute 总是采集；write_file / edit_file 只在 cloud 且目标在 /work/outputs/ 下采集；
    //work/outputs/x 命中，/work/outputs/../x 与 /work/tmp/x 不命中；其他工具不采集。"""
    with _Env() as e, e.sandbox() as (sb, fs):
        counting = _CountingSandbox(sb)
        mw = code_agent.SandboxOutputsMiddleware(counting)
        for name, args, expect in (
            ("execute", {"command": "ls"}, 1),
            ("write_file", {"file_path": "/work/outputs/a.md", "content": "x"}, 1),
            ("edit_file", {"file_path": "/work/outputs/sub/a.md"}, 1),
            ("write_file", {"file_path": "//work/outputs/a.md"}, 1),
            ("write_file", {"file_path": "/work/tmp/a.md"}, 0),
            ("write_file", {"file_path": "/work/outputs/../a.md"}, 0),
            ("write_file", {"file_path": "/work/outputs"}, 0),
            ("write_file", {"file_path": "/work/outputsX/a.md"}, 0),
            ("write_file", {}, 0),
            ("write_file", {"file_path": 5}, 0),
            ("read_file", {"file_path": "/work/outputs/a.md"}, 0),
            ("ls", {"path": "/work/outputs"}, 0),
        ):
            before = counting.calls
            result = mw.wrap_tool_call(_request(name, **args), _tool_result())
            assert counting.calls - before == expect, (name, args, counting.calls - before)
            assert isinstance(result, ToolMessage) and result.content == "命令输出", "没有产物时原样返回"

        # 异步入口同样
        async def go():
            before = counting.calls

            async def handler(req):
                return ToolMessage(content="ok", name="x", tool_call_id="t1")

            await mw.awrap_tool_call(_request("write_file", file_path="/work/outputs/a.md"), handler)
            await mw.awrap_tool_call(_request("write_file", file_path="/work/other/a.md"), handler)
            await mw.awrap_tool_call(_request("execute", command="ls"), handler)
            return counting.calls - before

        assert asyncio.run(go()) == 2

    with _Env(cloud=False) as e, e.sandbox() as (sb, fs):
        counting = _CountingSandbox(sb)
        mw = code_agent.SandboxOutputsMiddleware(counting)
        mw.wrap_tool_call(_request("write_file", file_path="/work/outputs/a.md"), _tool_result())
        assert counting.calls == 0, "desktop 下 write_file 不触发采集（行为与改动前一致）"
        mw.wrap_tool_call(_request("execute", command="ls"), _tool_result())
        assert counting.calls == 1
    with _Env(CLOUD_FILE_DELIVERY_ENABLED=False) as e, e.sandbox() as (sb, fs):
        counting = _CountingSandbox(sb)
        code_agent.SandboxOutputsMiddleware(counting).wrap_tool_call(
            _request("write_file", file_path="/work/outputs/a.md"), _tool_result()
        )
        assert counting.calls == 0


def test_e2_middleware_notices():
    """E2 [系统提示]：交付成功列出名称与大小；没交付的列出原因；图片与文件提示同时出现；没有产物时原样；
    每轮上限生效；非 ToolMessage 的结果（如 Command）原样返回但交付照常；列表内容追加一段文字。"""

    def inner():
        with _Env(DELIVERY_MAX_FILES_PER_TURN=4) as e, e.sandbox() as (sb, fs):
            mw = code_agent.SandboxOutputsMiddleware(sb)
            outbox.begin()
            e.put(fs, "/work/outputs/报告.md", "# 标题".encode())
            e.put(fs, "/work/outputs/deck.pptx", b"PK")
            result = mw.wrap_tool_call(
                _request("write_file", file_path="/work/outputs/报告.md"), _tool_result("已写入")
            )
            assert isinstance(result.content, str) and result.content.startswith("已写入\n"), result.content
            assert (
                "[系统提示] 已向用户交付文件：报告.md (" in result.content
                and "同名文件每个版本只发一次" in result.content
            )
            assert "[系统提示] deck.pptx 的类型（.pptx）不在可交付范围" in result.content, result.content
            assert [f["name"] for f in outbox.current_files()] == ["报告.md"]
            same = mw.wrap_tool_call(_request("execute", command="ls"), _tool_result("无变化"))
            assert same.content == "无变化", "指纹没变：不追加任何东西"

            # 图片 + 文件同时：content 变成 [文本块, 图片块...]，文本里带两类提示
            e.put(fs, "/work/outputs/c.png", _png())
            e.put(fs, "/work/outputs/d.csv", b"1,2")
            mixed = mw.wrap_tool_call(_request("execute", command="python x.py"), _tool_result("done"))
            assert isinstance(mixed.content, list) and mixed.content[0]["type"] == "text", mixed.content
            text = mixed.content[0]["text"]
            assert "已向用户发送 1 张图片（c.png）" in text and "已向用户交付文件：d.csv (3 B)" in text, text
            assert any(b.get("type") == "image_url" for b in mixed.content[1:])

            # 只有文件、内容是列表：追加一个文字块
            e.put(fs, "/work/outputs/e.csv", b"9")
            listy = mw.wrap_tool_call(
                _request("execute", command="x"),
                lambda req: ToolMessage(content=[{"type": "text", "text": "原文"}], name="x", tool_call_id="t1"),
            )
            assert (
                listy.content[0] == {"type": "text", "text": "原文"}
                and "已向用户交付文件：e.csv" in listy.content[1]["text"]
            ), listy.content

            # 非 ToolMessage：交付照常发生，返回值原样
            e.put(fs, "/work/outputs/f.csv", b"7")
            sentinel = object()
            assert mw.wrap_tool_call(_request("execute", command="x"), lambda req: sentinel) is sentinel
            assert "f.csv" in [f["name"] for f in outbox.current_files()]

    contextvars.Context().run(inner)

    def caps():
        with _Env(DELIVERY_MAX_FILES_PER_TURN=2) as e, e.sandbox() as (sb, fs):
            mw = code_agent.SandboxOutputsMiddleware(sb)
            outbox.begin()
            e.put(fs, "/work/outputs/a.csv", b"1")
            e.put(fs, "/work/outputs/b.csv", b"2")
            mw.wrap_tool_call(_request("execute", command="x"), _tool_result())
            e.put(fs, "/work/outputs/c.csv", b"3")
            third = mw.wrap_tool_call(_request("execute", command="x"), _tool_result())
            assert "[系统提示] c.csv：本轮已交付 2 个文件，达到每轮上限 2 个" in third.content, third.content
            assert [f["name"] for f in outbox.current_files()] == ["a.csv", "b.csv"]
            e.put(fs, "/work/outputs/a.csv", b"1-new")  # 同名新版本：替换，不占新名额
            fourth = mw.wrap_tool_call(_request("execute", command="x"), _tool_result())
            assert "已向用户交付文件：a.csv" in fourth.content
            cur = outbox.current_files()
            assert [(f["name"], f["data"]) for f in cur] == [("b.csv", b"2"), ("a.csv", b"1-new")]

    contextvars.Context().run(caps)

    def many_reasons():
        with _Env() as e, e.sandbox() as (sb, fs):
            mw = code_agent.SandboxOutputsMiddleware(sb)
            outbox.begin()
            for i in range(12):
                e.put(fs, f"/work/outputs/x{i}.pptx", b"PK")
            res = mw.wrap_tool_call(_request("execute", command="x"), _tool_result())
            assert res.content.count("[系统提示]") == 9 and "另有 4 条类似说明已省略" in res.content, res.content

    contextvars.Context().run(many_reasons)

    # 采集本身抛异常：只打印警告，原样返回
    class _Boom:
        def collect_new_outputs(self):
            raise RuntimeError("boom")

    buf = io.StringIO()
    with _setattrs(config, DEPLOY_MODE="cloud"), contextlib.redirect_stdout(buf):
        got = code_agent.SandboxOutputsMiddleware(_Boom()).wrap_tool_call(
            _request("execute", command="x"), _tool_result("原样")
        )
    assert got.content == "原样" and "SandboxOutputsMiddleware warning" in buf.getvalue()


def test_e3_codeagent_tool_set_untouched():
    """E3 CodeAgent 的工具集合不变：SANDBOX_FS_TOOLS 仍是 7 个，加上 execute_python_code 一共 8 个（不新增任何工具）。"""
    assert code_agent.SANDBOX_FS_TOOLS == ["ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute"]
    assert "delete" not in code_agent.SANDBOX_FS_TOOLS


# ══════════════════════════════════════════════════════════════════════════════
# F 服务层
# ══════════════════════════════════════════════════════════════════════════════


class _FakeAgent:
    def __init__(self, messages):
        self._messages = messages

    async def aget_state(self, cfg):
        return types.SimpleNamespace(values={"messages": self._messages}, interrupts=(), tasks=(), next=())


class _Store:
    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="deliv-store-")
        self.store = SessionStore(os.path.join(self.dir, "sessions.db"))
        session_store.set_store(self.store)
        self.sid = self.store.create_session("t", user_id="owner").id

    def close(self):
        session_store.close_store()
        self.store.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def payloads(self):
        return [ev.payload for ev in self.store.get_events(self.sid, limit=100, types=["assistant_message"])]


def _finalize(st: _Store, final_text: str):
    agent = _FakeAgent([HumanMessage(content="做个报告"), AIMessage(content=final_text)])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return asyncio.run(cs._finalize_round(st.sid, "owner", agent, {}, time.perf_counter(), None))


def test_f1_finalize_round_with_files():
    """F1 _finalize_round：有文件时回复带 files 与 atomic_files=False，事件日志只记张数 / 文件名（不含字节）；
    没有文件时回复与事件载荷与改动前完全一致；空文字时的兜底。"""
    st = _Store()
    try:

        def with_files():
            outbox.begin()
            outbox.push({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}})
            outbox.push_file({"name": "报告.pdf", "data": b"%PDF-body", "mime": "application/pdf"})
            outbox.push_file({"name": "a.csv", "data": b"1,2", "mime": "text/csv; charset=utf-8"})
            return _finalize(st, "报告已生成，请查收。")

        reply = contextvars.Context().run(with_files)
        assert reply.text == "报告已生成，请查收。" and reply.atomic_files is False and not reply.awaiting_approval
        assert [(f.filename, f.data, f.mime) for f in reply.files] == [
            ("报告.pdf", b"%PDF-body", "application/pdf"),
            ("a.csv", b"1,2", "text/csv; charset=utf-8"),
        ], reply.files
        assert all(isinstance(f, cs.OutgoingFile) for f in reply.files) and len(reply.images) == 1
        payload = st.payloads()[-1]
        assert payload == {
            "text": "报告已生成，请查收。",
            "image_count": 1,
            "file_count": 2,
            "file_names": ["报告.pdf", "a.csv"],
        }, payload
        assert "%PDF" not in json.dumps(payload, ensure_ascii=False)

        def without_files():
            outbox.begin()
            return _finalize(st, "只有文字")

        reply = contextvars.Context().run(without_files)
        assert reply.files == [] and reply.atomic_files is True and reply.text == "只有文字"
        assert st.payloads()[-1] == {"text": "只有文字", "image_count": 0}, (
            "没有文件：事件载荷与以前逐字相同（不含 file_count / file_names）"
        )

        def empty_text_with_files():
            outbox.begin()
            outbox.push_file({"name": "a.csv", "data": b"1", "mime": "text/csv"})
            outbox.push_file({"name": "b.csv", "data": b"2", "mime": "text/csv"})
            return _finalize(st, "")

        reply = contextvars.Context().run(empty_text_with_files)
        assert reply.text == "已为你生成 2 个文件。" and len(reply.files) == 2 and reply.atomic_files is False

        def empty_text_no_files():
            outbox.begin()
            return _finalize(st, "")

        assert contextvars.Context().run(empty_text_no_files).text == "（没有生成回复）"
    finally:
        st.close()


def test_f2_reply_defaults_and_replace():
    """F2 ChatReply.atomic_files 默认 True（/export 的原子语义不变）；dataclasses.replace 改写文字时 files 与 atomic_files 原样带过去；_command_reply 保持原子。"""
    plain = cs.ChatReply("x", [])
    assert plain.atomic_files is True and plain.files == []
    exported = cs._command_reply("已导出", 0.0, files=[cs.OutgoingFile("a.md", b"x")])
    assert exported.atomic_files is True and len(exported.files) == 1
    delivered = cs.ChatReply("x", [], files=[cs.OutgoingFile("a.pdf", b"x")], atomic_files=False)
    rewritten = dataclasses.replace(delivered, text="前缀：" + delivered.text)
    assert rewritten.text == "前缀：x" and rewritten.files == delivered.files and rewritten.atomic_files is False
    fields = [f.name for f in dataclasses.fields(cs.ChatReply)]
    assert fields == ["text", "images", "awaiting_approval", "files", "atomic_files", "persisted"], "新字段只追加在最后"
    assert plain.persisted is False


# ══════════════════════════════════════════════════════════════════════════════
# G QQ 插件
# ══════════════════════════════════════════════════════════════════════════════


def _load_chat_plugin():
    """不启动 NoneBot：把 on_message / get_driver 换成桩后，按文件路径加载 plugins/chat.py，拿到真实的 handle_chat（同 smoke_session_archive）。"""
    import importlib.util

    import nonebot

    class _Driver:
        def on_startup(self, func):
            return func

        def on_shutdown(self, func):
            return func

    class _MatcherFactory:
        def handle(self):
            return lambda func: func

    orig = (nonebot.on_message, nonebot.get_driver)
    nonebot.on_message = lambda *a, **k: _MatcherFactory()
    nonebot.get_driver = lambda: _Driver()
    try:
        spec = importlib.util.spec_from_file_location("chat_plugin_delivery_under_test", ROOT / "plugins" / "chat.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        nonebot.on_message, nonebot.get_driver = orig
    return mod


class _PluginEnv:
    """装好插件模块、假 process_message，并提供假 bot / matcher / event 的工厂。log 是它们共用的调用记录（用来核对先后顺序）。
    asyncio.sleep 换成记账的假实现（不真等 0.5 秒）。"""

    def __init__(self, files=(), text="报告已生成。", *, atomic=False, images=()):
        from nonebot.adapters.qq import Bot as QQBot
        from nonebot.adapters.qq import exception as qq_exc
        from nonebot.adapters.qq.event import C2CMessageCreateEvent
        from nonebot.adapters.qq.message import Message, MessageSegment
        from nonebot.adapters.qq.models import FriendAuthor
        from nonebot.drivers import URL, Response
        from nonebot.exception import FinishedException

        self.QQBot, self.qq_exc, self.Response, self.URL = QQBot, qq_exc, Response, URL
        self.FinishedException, self.Message, self.MessageSegment = FinishedException, Message, MessageSegment
        self.C2C, self.FriendAuthor = C2CMessageCreateEvent, FriendAuthor
        self.mod = _load_chat_plugin()
        self.log: list = []
        self.sleeps: list = []
        self.reply = cs.ChatReply(text, list(images), files=list(files), atomic_files=atomic)

        env = self

        async def fake_sleep(seconds):
            env.sleeps.append(seconds)
            env.log.append(("sleep", seconds))

        self.mod.asyncio = types.SimpleNamespace(sleep=fake_sleep)  # 插件里只用 asyncio.sleep

    def event(self, openid=OPENID, text="帮我做个报告"):
        sub = type("C2CEvt", (self.C2C,), {"get_message": lambda s: self.Message([self.MessageSegment.text(text)])})
        return sub.model_construct(id="evt-1", author=self.FriendAuthor.model_construct(id=openid, user_openid=openid))

    def matcher(self, event):
        env = self

        class FakeMatcher:
            async def send(self, message=None):
                event._reply_seq += 1  # 模拟适配器 Bot.send 对 C2C 事件的做法
                env.log.append(
                    (
                        "send",
                        event._reply_seq,
                        message.extract_plain_text() if hasattr(message, "extract_plain_text") else message,
                    )
                )

            async def finish(self, message=None):
                if message is not None:
                    event._reply_seq += 1
                env.log.append(
                    (
                        "finish",
                        event._reply_seq,
                        message.extract_plain_text() if hasattr(message, "extract_plain_text") else message,
                    )
                )
                raise env.FinishedException()

        return FakeMatcher()

    def response_error(self, status: int, code: int, message: str = "拒绝"):
        return self.qq_exc.ActionFailed(
            self.Response(status, content=json.dumps({"code": code, "message": message}).encode("utf-8"))
        )

    def bot(self, *, upload_errors=None, send_fail_at=None):
        """upload_errors: {第几次上传请求: 要抛的异常}（第几次按所有上传请求累计，zip 重试也算一次）。"""
        env = self
        upload_errors = upload_errors or {}

        class FakeBot(self.QQBot):
            async def _request(self, request):
                env.log.append(("upload", request))
                n = sum(1 for e in env.log if e[0] == "upload")
                if n in upload_errors:
                    raise upload_errors[n]
                return {"file_uuid": f"u{n}", "file_info": f"FILE-INFO-{n}", "ttl": 0}

            async def post_c2c_messages(self, **kwargs):
                env.log.append(("post_c2c", kwargs))
                n = sum(1 for e in env.log if e[0] == "post_c2c")
                if send_fail_at == n:
                    raise env.qq_exc.ActionFailed(
                        env.Response(500, content=json.dumps({"code": 1, "message": "发送失败"}).encode("utf-8"))
                    )
                return {"id": f"m{n}"}

        bot = FakeBot.__new__(FakeBot)
        bot.adapter = types.SimpleNamespace(get_api_base=lambda: self.URL("https://api.sgroup.qq.com"))
        return bot

    async def run(self, bot=None, event=None):
        """跑一次 handle_chat，返回 (event, 是否 finish, 标准输出)。"""
        event = event or self.event()
        matcher = self.matcher(event)
        out = io.StringIO()

        async def fake_process(text, image_url=None, *, identity):
            return self.reply

        orig = (self.mod.chat_service.process_message, self.mod.chat_service.is_initialized)
        self.mod.chat_service.process_message = fake_process
        self.mod.chat_service.is_initialized = lambda: True
        finished = False
        try:
            with contextlib.redirect_stdout(out):
                try:
                    await self.mod.handle_chat(matcher, event, bot=bot)
                except self.FinishedException:
                    finished = True
        finally:
            self.mod.chat_service.process_message, self.mod.chat_service.is_initialized = orig
        return event, finished, out.getvalue()

    def kinds(self):
        return [e[0] for e in self.log]

    def uploads(self):
        return [e[1] for e in self.log if e[0] == "upload"]

    def posts(self):
        return [e[1] for e in self.log if e[0] == "post_c2c"]

    def sends(self):
        return [(e[1], e[2]) for e in self.log if e[0] == "send"]


def _out_files(*names, size=20):
    return [cs.OutgoingFile(n, (f"内容-{n}-".encode() * 10)[:size], files.guess_mime(n)) for n in names]


def _run_plugin(env, bot=None):
    return asyncio.run(env.run(bot))


def test_g1_delivery_order_and_seq():
    """G1 全部成功：先预上传，再发一条文字（msg_seq 1），再逐个以 msg_type=7 发文件（msg_seq 2、3、4），每个文件前间隔 0.5 秒；
    上传请求体与超时；日志卫生。"""
    fl = _out_files("报告.pdf", "数据.xlsx", "脚本.py")
    env = _PluginEnv(fl, text="已为你生成 3 个文件。")
    bot = env.bot()
    event, finished, out = _run_plugin(env, bot)
    assert finished
    assert env.kinds() == ["upload"] * 3 + [
        "send",
        "sleep",
        "post_c2c",
        "sleep",
        "post_c2c",
        "sleep",
        "post_c2c",
        "finish",
    ], env.kinds()
    for request, f in zip(env.uploads(), fl):
        assert request.method == "POST" and str(request.url) == f"https://api.sgroup.qq.com/v2/users/{OPENID}/files", (
            request.url
        )
        assert request.json == {
            "file_type": 4,
            "file_data": base64.b64encode(f.data).decode("ascii"),
            "file_name": f.filename,
            "srv_send_msg": False,
        }
        assert request.timeout == 90.0, "交付用 90 秒上传超时"
    assert env.sends() == [(1, "已为你生成 3 个文件。")]
    posts = env.posts()
    assert [p["msg_seq"] for p in posts] == [2, 3, 4] and env.sleeps == [0.5, 0.5, 0.5]
    assert all(p["msg_type"] == 7 and p["openid"] == OPENID and p["msg_id"] == "evt-1" for p in posts)
    assert [p["media"].file_info for p in posts] == ["FILE-INFO-1", "FILE-INFO-2", "FILE-INFO-3"]
    assert env.log[-1] == ("finish", 4, None) and event._reply_seq == 4
    assert OPENID not in out and base64.b64encode(fl[0].data).decode() not in out and "内容-" not in out, out


def test_g2_passive_reply_budget():
    """G2 被动回复配额：最多发 QQ_PASSIVE_REPLY_LIMIT - 1 个文件，多出的不上传、不发，并在文字里说明；调大上限后多发。"""
    fl = _out_files("a.csv", "b.csv", "c.csv", "d.csv", "e.csv")
    with _setattrs(config, QQ_PASSIVE_REPLY_LIMIT=4):
        env = _PluginEnv(fl, text="文件来了")
        _, finished, _ = _run_plugin(env, env.bot())
        assert finished and len(env.uploads()) == 3 and len(env.posts()) == 3
        text = env.sends()[0][1]
        assert text.startswith("文件来了") and "另有 2 个文件超出单次回复能发送的数量" in text, text
        assert [p["media"].file_info for p in env.posts()] == ["FILE-INFO-1", "FILE-INFO-2", "FILE-INFO-3"]
        assert [p["msg_seq"] for p in env.posts()] == [2, 3, 4]
    with _setattrs(config, QQ_PASSIVE_REPLY_LIMIT=5):
        env = _PluginEnv(fl, text="文件来了")
        _run_plugin(env, env.bot())
        assert len(env.posts()) == 4 and "另有 1 个文件" in env.sends()[0][1]
        assert [p["msg_seq"] for p in env.posts()] == [2, 3, 4, 5]
    with _setattrs(config, QQ_PASSIVE_REPLY_LIMIT=2):
        env = _PluginEnv(fl[:2], text="文件来了")
        _run_plugin(env, env.bot())
        assert len(env.posts()) == 1 and "另有 1 个文件" in env.sends()[0][1]


def test_g3_partial_failures_keep_text_and_other_files():
    """G3 部分上传失败：文字照发（失败说明并进同一条文字，不额外占被动回复），成功的文件照发；5xx / 超时 / 网络错误不 zip 重试。"""
    fl = _out_files("a.csv", "b.csv", "c.csv")
    for error_factory in (
        lambda e: e.response_error(500, 850012, f"内部错误 {OPENID}"),
        lambda e: e.qq_exc.NetworkError("API request failed " + OPENID),
        lambda e: TimeoutError(),
    ):
        env = _PluginEnv(fl, text="三个文件")
        bot = env.bot(upload_errors={2: error_factory(env)})
        event, finished, out = _run_plugin(env, bot)
        assert finished and len(env.uploads()) == 3, "第 2 个失败后：不重试，继续上传第 3 个"
        sends = env.sends()
        assert len(sends) == 1 and sends[0][0] == 1 and sends[0][1].startswith("三个文件"), sends
        assert "有文件没能发送成功，可以稍后让我重新发送。" in sends[0][1]
        assert [p["media"].file_info for p in env.posts()] == ["FILE-INFO-1", "FILE-INFO-3"] and [
            p["msg_seq"] for p in env.posts()
        ] == [2, 3]
        assert OPENID not in out and OPENID[:8] in out, out
        assert not re.search(r"\.[A-Za-z]{2,5}", sends[0][1].replace("三个文件", "")), (
            "失败说明里不得出现带后缀的文件名"
        )
    env = _PluginEnv(fl[:1], text="一个文件")
    _, finished, out = _run_plugin(env, env.bot(upload_errors={1: env.response_error(500, 850012)}))
    assert "status=500" in out and "code=850012" in out, out


def test_g4_all_failed_and_no_bot():
    """G4 全部上传失败 / 取不到 bot：只发文字 + 失败说明，不发任何文件，也不抛。"""
    fl = _out_files("a.csv", "b.csv")
    env = _PluginEnv(fl, text="两个文件")
    bot = env.bot(upload_errors={1: RuntimeError("x"), 2: RuntimeError("y")})
    _, finished, _ = _run_plugin(env, bot)
    assert finished and env.posts() == [] and env.kinds() == ["upload", "upload", "send", "finish"], env.kinds()
    assert env.sends()[0][1] == "两个文件\n\n有文件没能发送成功，可以稍后让我重新发送。"
    assert env.log[-1] == ("finish", 1, None)

    env = _PluginEnv(fl, text="两个文件")
    _, finished, out = _run_plugin(env, None)
    assert finished and env.kinds() == ["send", "finish"] and "有文件没能发送成功" in env.sends()[0][1], env.log
    assert OPENID not in out


def test_g5_zip_retry():
    """G5 4xx 才打成同名 zip 重试一次：先核对过 ActionFailed.status_code 才是 HTTP 状态码（e.code 是业务码）；
    401 / 408 / 429、5xx、网络错误、.zip 本身、打包后仍超限都不重试；重试也失败算失败。"""
    from nonebot.adapters.qq import exception as qq_exc

    probe = qq_exc.ActionFailed(
        _PluginEnv([]).Response(400, content=json.dumps({"code": 40034105, "message": "m"}).encode())
    )
    assert probe.status_code == 400 and probe.code == 40034105, (probe.status_code, probe.code)

    py_file = cs.OutgoingFile("脚本.py", "print('你好')\n".encode() * 20, "text/x-python; charset=utf-8")
    env = _PluginEnv([py_file], text="脚本")
    bot = env.bot(upload_errors={1: env.response_error(400, 40034105, "不支持的文件类型")})
    _, finished, out = _run_plugin(env, bot)
    ups = env.uploads()
    assert finished and len(ups) == 2 and len(env.posts()) == 1, env.kinds()
    assert ups[0].json["file_name"] == "脚本.py" and ups[1].json["file_name"] == "脚本.zip"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(ups[1].json["file_data"]))) as zf:
        assert zf.namelist() == ["脚本.py"] and zf.read("脚本.py") == py_file.data
    assert ups[1].json["file_type"] == 4 and ups[1].json["srv_send_msg"] is False and ups[1].timeout == 90.0
    assert env.posts()[0]["media"].file_info == "FILE-INFO-2" and "有文件没能发送成功" not in env.sends()[0][1]
    assert "zip 重试" in out and OPENID not in out

    # 重试也失败
    env = _PluginEnv([py_file], text="脚本")
    bot = env.bot(upload_errors={1: env.response_error(400, 1), 2: env.response_error(400, 2)})
    _, finished, _ = _run_plugin(env, bot)
    assert len(env.uploads()) == 2 and env.posts() == [] and "有文件没能发送成功" in env.sends()[0][1]

    # 这些情况一律只上传一次
    for label, error_factory, file in (
        ("401", lambda e: e.response_error(401, 1), py_file),
        ("408", lambda e: e.response_error(408, 1), py_file),
        ("429", lambda e: e.response_error(429, 1), py_file),
        ("500", lambda e: e.response_error(500, 850012), py_file),
        ("network", lambda e: e.qq_exc.NetworkError("断线"), py_file),
        ("timeout", lambda e: TimeoutError(), py_file),
        (
            "zip 本身",
            lambda e: e.response_error(400, 1),
            cs.OutgoingFile("包.zip", b"PK-not-really", "application/zip"),
        ),
    ):
        env = _PluginEnv([file], text="x")
        _, finished, _ = _run_plugin(env, env.bot(upload_errors={1: error_factory(env)}))
        assert finished and len(env.uploads()) == 1 and env.posts() == [], label
        assert "有文件没能发送成功" in env.sends()[0][1], label

    # 打包后仍超过单文件上限：不重试
    big = cs.OutgoingFile("随机.csv", os.urandom(int(1.5 * MIB)), "text/csv")
    with _setattrs(config, DELIVERY_MAX_FILE_MB=1):
        env = _PluginEnv([big], text="x")
        _, finished, out = _run_plugin(env, env.bot(upload_errors={1: env.response_error(400, 1)}))
        assert len(env.uploads()) == 1 and "仍超过单文件上限" in out, out


def test_g6_send_stage_failure():
    """G6 上传都成功但某个文件发送异常：只记日志，其余文件照发；被动回复次数还有余量才补一句通用提示，没有余量就不补。"""
    env = _PluginEnv(_out_files("a.csv", "b.csv"), text="两个文件")
    _, finished, out = _run_plugin(env, env.bot(send_fail_at=1))
    assert finished and len(env.posts()) == 2
    sends = env.sends()
    assert sends[0] == (1, "两个文件") and sends[1][1] == "有文件没能发送成功，可以稍后让我重新发送。", sends
    assert [p["msg_seq"] for p in env.posts()] == [2, 3] and sends[1][0] == 4
    assert OPENID not in out and "status=500" in out and "code=1" in out, out

    env = _PluginEnv(_out_files("a.csv", "b.csv", "c.csv"), text="三个文件")  # 1 + 3 = 4 次，没有余量
    _, finished, _ = _run_plugin(env, env.bot(send_fail_at=2))
    assert finished and len(env.posts()) == 3 and len(env.sends()) == 1, env.sends()

    env = _PluginEnv(_out_files("a.csv", "b.csv"), text="两个文件")  # 上传阶段已有失败：说明已并进文字，发送阶段不再补
    _, finished, _ = _run_plugin(env, env.bot(upload_errors={2: RuntimeError("x")}, send_fail_at=1))
    assert finished and len(env.sends()) == 1 and "有文件没能发送成功" in env.sends()[0][1]


def test_g7_atomic_path_unchanged():
    """G7 atomic_files=True（/export）仍走原来的流程：上传超时 60 秒、任一失败只发失败提示、不 sleep、不改文字。"""
    fl = [cs.OutgoingFile("会话_abcd1234_标题.md", "# 记录\n".encode())]
    env = _PluginEnv(fl, text="已导出会话 abcd1234，正在发送文件。", atomic=True)
    _, finished, _ = _run_plugin(env, env.bot())
    assert finished and env.kinds() == ["upload", "send", "post_c2c", "finish"], env.kinds()
    assert (
        env.uploads()[0].timeout == 60.0
        and env.sends() == [(1, "已导出会话 abcd1234，正在发送文件。")]
        and env.sleeps == []
    )
    env = _PluginEnv(fl, text="已导出会话 abcd1234，正在发送文件。", atomic=True)
    _, finished, _ = _run_plugin(env, env.bot(upload_errors={1: env.response_error(400, 1)}))
    assert env.sends() == [(1, "导出文件发送失败，请稍后重试。")] and len(env.uploads()) == 1, "原子路径不做 zip 重试"
    # 文件名脱敏只用于对话交付，不动 /export 的文字
    env = _PluginEnv(fl, text="文件 会话_abcd1234_标题.md 在这里", atomic=True)
    _run_plugin(env, env.bot())
    assert env.sends()[0][1] == "文件 会话_abcd1234_标题.md 在这里"


def test_g8_filename_defang_and_urls():
    """G8 正文里已交付的文件名脱敏（精确文件名、中文紧挨着也命中、围栏与不相关文字不动）；链接仍照旧过 _strip_urls；
    QQ_FILE_SAFE_NAMES=False 关闭脱敏；没有文件的回复不受影响；文字里没有的名字不报错。"""
    fl = _out_files("项目方案对比.docx", "report.pdf")
    text = "已生成项目方案对比.docx，另见 report.pdf。链接 https://example.com/report.pdf 与 other.txt\n```\nreport.pdf\n```"
    with _setattrs(config, QQ_FILE_SAFE_NAMES=True):
        env = _PluginEnv(fl, text=text)
        _run_plugin(env, env.bot())
        sent = env.sends()[0][1]
        assert "项目方案对比[.]docx，另见 report[.]pdf。" in sent, sent
        assert "https://example.com" not in sent and "（链接已省略）" in sent, sent
        assert "other.txt" in sent and "\nreport.pdf\n" in sent, "不相关的名字与围栏里的内容不动"
    with _setattrs(config, QQ_FILE_SAFE_NAMES=False):
        env = _PluginEnv(fl, text="已生成项目方案对比.docx")
        _run_plugin(env, env.bot())
        assert env.sends()[0][1] == "已生成项目方案对比.docx"
    with _setattrs(config, QQ_FILE_SAFE_NAMES=True):
        env = _PluginEnv([], text="普通回复 report.pdf https://example.com/x", atomic=False)
        _, finished, _ = _run_plugin(env, env.bot())
        assert finished and env.kinds() == ["finish"] and env.log[0][2] == "普通回复 report.pdf （链接已省略）", env.log
        env = _PluginEnv(_out_files("a.csv"), text="")  # 文字为空：不拼空串，也不抛
        _, finished, _ = _run_plugin(env, env.bot())
        assert finished and len(env.posts()) == 1


# ══════════════════════════════════════════════════════════════════════════════
# H 端到端
# ══════════════════════════════════════════════════════════════════════════════


def test_h1_end_to_end():
    """H1 真 ModalSandbox + 真中间件 + 真 _finalize_round：模型用 write_file 写 /work/outputs/ 与 run_python 各产出文件，
    收尾回复带齐文件、MIME 正确；desktop 形态下同样的动作不会产生任何文件。"""
    st = _Store()
    try:

        def cloud_turn():
            with _Env() as e, e.sandbox() as (sb, fs):
                outbox.begin()
                mw = code_agent.SandboxOutputsMiddleware(sb)
                e.put(fs, "/work/outputs/项目方案对比.md", "# 方案\n内容".encode())
                mw.wrap_tool_call(
                    _request("write_file", file_path="/work/outputs/项目方案对比.md"), _tool_result("已写入")
                )
                e.put(fs, "/work/outputs/销售表.xlsx", b"PK\x03\x04-fake-xlsx")
                text = code_tools._run_code(lambda: sb, "print(1)", workspace_hint=False)
                assert "已向用户交付文件：销售表.xlsx" in text, text
                return _finalize(st, "文档和表格都做好了。")

        reply = contextvars.Context().run(cloud_turn)
        assert [f.filename for f in reply.files] == ["项目方案对比.md", "销售表.xlsx"], [
            f.filename for f in reply.files
        ]
        assert reply.files[0].mime.startswith("text/markdown") and reply.files[1].mime.endswith("spreadsheetml.sheet")
        assert reply.files[0].data == "# 方案\n内容".encode() and reply.atomic_files is False

        def desktop_turn():
            with _Env(cloud=False) as e, e.sandbox() as (sb, fs):
                outbox.begin()
                mw = code_agent.SandboxOutputsMiddleware(sb)
                e.put(fs, "/work/outputs/项目方案对比.md", b"x")
                result = mw.wrap_tool_call(_request("execute", command="ls"), _tool_result("无"))
                assert result.content == "无" or "[系统提示] 已向用户交付" not in str(result.content)
                text = code_tools._run_code(lambda: sb, "print(1)", workspace_hint=False)
                assert "已向用户交付" not in text
                return _finalize(st, "桌面形态")

        reply = contextvars.Context().run(desktop_turn)
        assert reply.files == [] and reply.atomic_files is True
    finally:
        st.close()


# ══════════════════════════════════════════════════════════════════════════════
# 汇总
# ══════════════════════════════════════════════════════════════════════════════

SCENARIOS = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]


def main():
    print("=" * 70)
    print("开始运行文件成果交付（PR 2：采集 -> 发件箱 -> QQ 发送）离线冒烟测试...")
    print("=" * 70)
    passed = failed = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e!r}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
