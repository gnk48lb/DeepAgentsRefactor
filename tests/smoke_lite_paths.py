"""
tests/smoke_lite_paths.py

Milvus Lite 跨系统路径修复的离线冒烟测试：不需要 API Key / Docker / 网络 / 真实数据库，只在临时目录里造 Lite 目录。
  L1 扫描与判断：find_unfixed / scan_lite_dir 对各种 manifest.json 的分类（路径、其它、坏 JSON、多分区、不认识的写法）
  L2 修复：预演不写、写入的备份与逐字节保留、整批拒绝、幂等、备份目录的限制
  L3 守卫：get_client 在非 Windows 上遇到没修的 manifest 拒绝打开，修好后放行；Windows、远程地址、目录不存在都不扫描
  L4 静态：新代码里没有破坏性关键字、lite_manifest 只用标准库、fix_lite_paths 的 --help 很轻
  L5 真 Lite 端到端：真的 MilvusClient 建库、改成 Windows 写法、守卫拒绝、修复、再打开条数一致（只在 Linux / macOS 上跑）
自成一体：夹具照抄 smoke_cloud_data.py 的写法，不 import 其它 smoke 模块。
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

_PLACEHOLDER_KEYS = (
    "GEMINI_API_KEY",
    "SILICON_FLOW_API_KEY",
    "HUGGINGFACEHUB_API_TOKEN",
    "AMAP_API_KEY",
    "MAGPIE_API_KEY",
    "TAVILY_API_KEY",
)
for _k in _PLACEHOLDER_KEYS:
    os.environ[_k] = "dummy"  # 占位值:本测试绝不应使用真实 key
# 本机 .env 里可能有真实的 Modal 令牌 / 定时任务开关 / DEPLOY_MODE=cloud：load_dotenv 不覆盖已有的环境变量，所以下面几行能压过它。
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DEPLOY_MODE"] = "desktop"

from app import config  # noqa: E402
from app.infra import lite_manifest, milvus_client  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS: dict = {}
_FORBIDDEN = ("remove", "unlink", "rmtree", "delete", "drop", "truncate")  # 小写后做子串匹配
_HEAVY = ("pymilvus", "pymysql", "neo4j", "app.infra.milvus_client", "app.infra.models")


class Skip(Exception):
    """场景无法在当前环境运行：不算失败，但要在输出里写明原因。"""


def _load_script(name):
    """scripts/ 不是包：按文件路径加载。"""
    if name not in _SCRIPTS:
        spec = importlib.util.spec_from_file_location(f"_script_{name}", ROOT / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SCRIPTS[name] = mod
    return _SCRIPTS[name]


@contextlib.contextmanager
def _patched(obj, **attrs):
    """临时替换对象属性，退出时还原。"""
    old = {k: getattr(obj, k) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def _capture(fn, *args, **kwargs):
    """跑 fn 并截获 stdout 与 stderr，返回 (返回值, 输出文本)。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rv = fn(*args, **kwargs)
    return rv, buf.getvalue()


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as e:
        return e
    raise AssertionError(f"应当抛出 {exc_type.__name__}，实际没有抛")


# ───────────────────────── 夹具：贴近真实的 Windows 生成的 Lite 目录 ─────────────────────────


def _write_bytes(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _write_text(path, text):
    _write_bytes(path, text.encode("utf-8"))  # 逐字写，不做换行转换


def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _manifest_obj(listed, extra=(), slashes=False):
    """listed: {分区: [数据文件名]}。路径默认是 Windows 的反斜杠写法（解析后的字符串里是一个反斜杠）。"""
    sep = "/" if slashes else "\\"
    parts = {}
    for name, files in listed.items():
        parts[name] = {
            "data_files": [f"data{sep}{f}" for f in files] + list(extra),
            "delta_files": [f"delta{sep}delta_000001.parquet"],
        }
    return {
        "active_wal_number": 3,
        "current_seq": 165,
        "index_specs": {"vector": {"index_type": "AUTOINDEX", "metric_type": "COSINE"}},
        "manifest_format_version": 2,
        "partitions": parts,
        "schema_version": 1,
        "version": 2,
    }


def _write_manifest(db, collection, listed, *, extra=(), newline="\n", ensure_ascii=True, slashes=False, indent=2):
    text = json.dumps(_manifest_obj(listed, extra, slashes), indent=indent, ensure_ascii=ensure_ascii)
    if newline != "\n":
        text = text.replace("\n", newline)
    coll = os.path.join(db, "collections", collection)
    _write_text(os.path.join(coll, "manifest.json"), text)
    _write_text(os.path.join(coll, "manifest.json.prev"), text)  # .prev 里同样有反斜杠，但绝不能被动
    return text


def _build_lite(
    base, collections=("knowledge", "av_works"), *, partitions=None, data_name="data_000001_000165.parquet", **kw
):
    """<base>/lite.db/collections/<集合>/{manifest.json, manifest.json.prev, schema.json, wal/, partitions/<分区>/{data,delta,indexes}/}，
    另有 LOCK。partitions: {分区: [磁盘上真实存在的数据文件名]}，manifest 里默认列出同样的文件。返回 Lite 目录。"""
    partitions = partitions or {"_default": [data_name]}
    db = os.path.join(base, "lite.db")
    _write_bytes(os.path.join(db, "LOCK"), b"")
    for name in collections:
        coll = os.path.join(db, "collections", name)
        for part, files in partitions.items():
            pdir = os.path.join(coll, "partitions", part)
            for f in files:
                _write_bytes(os.path.join(pdir, "data", f), b"PAR1-data-" + f.encode("utf-8") + b"-" + name.encode())
            _write_bytes(os.path.join(pdir, "delta", "delta_000001.parquet"), b"PAR1-delta")
            _write_bytes(os.path.join(pdir, "indexes", "idx_000001.bin"), b"index")
        _write_bytes(os.path.join(coll, "wal", "000001.log"), b"wal")
        _write_text(os.path.join(coll, "schema.json"), json.dumps({"name": name, "note": "a\\b"}))
        _write_manifest(db, name, partitions, **kw)
    return db


def _mpath(db, collection):
    return os.path.join(db, "collections", collection, "manifest.json")


def _digest(root):
    """目录里每个文件的 sha256，加上每个子目录（能发现多出来的目录或临时文件）。"""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            out[os.path.relpath(os.path.join(dirpath, d), root).replace(os.sep, "/") + "/"] = ""
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            out[os.path.relpath(p, root).replace(os.sep, "/")] = hashlib.sha256(_read_bytes(p)).hexdigest()
    return out


def _slashed(node):
    """把解析后的结构里所有字符串值的反斜杠换成斜杠（夹具的 manifest 里只有路径字符串带反斜杠）。"""
    if isinstance(node, str):
        return node.replace("\\", "/")
    if isinstance(node, list):
        return [_slashed(i) for i in node]
    if isinstance(node, dict):
        return {k: _slashed(v) for k, v in node.items()}
    return node


# ───────────────────────── L1 扫描与判断 ─────────────────────────


def test_l1_scan_and_judge():
    both = [("collections/av_works/manifest.json", "av_works"), ("collections/knowledge/manifest.json", "knowledge")]
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        assert lite_manifest.find_unfixed(db) == both, lite_manifest.find_unfixed(db)
        reports = lite_manifest.scan_lite_dir(db)
        assert [r.rel for r in reports] == [rel for rel, _ in both], "只扫名叫 manifest.json 的文件，.prev 不动"
        for r in reports:
            assert len(r.to_convert) == 2 and r.needs_fix and not r.has_problem and r.new_text, r
            assert all(partition == "_default" for _, partition in r.to_convert)
        msg = lite_manifest.unfixed_message(lite_manifest.find_unfixed(db))
        assert (
            "\n" not in msg
            and "fix_lite_paths.py" in msg
            and "knowledge" in msg
            and "av_works" in msg
            and "2 个集合" in msg
        ), msg

    # 没有反斜杠的目录（Linux 上生成的）：判断为空，也没有要转换的
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, slashes=True)
        assert lite_manifest.find_unfixed(db) == []
        assert all(not r.needs_fix and not r.has_problem for r in lite_manifest.scan_lite_dir(db))

    # 目录不存在：返回空，不抛异常
    with tempfile.TemporaryDirectory() as tmp:
        nope = os.path.join(tmp, "nope")
        assert lite_manifest.find_unfixed(nope) == [] and lite_manifest.scan_lite_dir(nope) == []
        assert not os.path.exists(nope), "判断不该建出目录"

    # 带盘符冒号、带空格的反斜杠字符串是「其它」，见到就算问题；只有「其它」的 manifest 不算「没修」
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",), extra=["C:\\Users\\x\\a.parquet", "with space\\a.parquet"])
        r = lite_manifest.scan_lite_dir(db)[0]
        assert (
            r.others == ["C:\\Users\\x\\a.parquet", "with space\\a.parquet"]
            and r.has_problem
            and len(r.to_convert) == 2
        ), r
        assert lite_manifest.find_unfixed(db) == [("collections/c/manifest.json", "c")]
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",), slashes=True, extra=["C:\\Users\\x\\a.parquet"])
        r = lite_manifest.scan_lite_dir(db)[0]
        assert len(r.others) == 1 and not r.to_convert and r.has_problem
        assert lite_manifest.find_unfixed(db) == [], "只有「其它」的 manifest 没有可转换的路径"
        # 字典的键里带反斜杠也算「其它」（键不会被转换，不能悄悄放过）
        obj = _manifest_obj({"_default": ["data_000001_000165.parquet"]}, slashes=True)
        obj["index_specs"]["bad\\key"] = 1
        _write_text(_mpath(db, "c"), json.dumps(obj))
        assert lite_manifest.scan_lite_dir(db)[0].others == ["bad\\key"]

    # 坏 JSON：记为问题，不抛异常；判断里忽略它（Lite 自己会报错）
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",))
        _write_text(_mpath(db, "c"), '{"x": "a\\\\b"')
        r = lite_manifest.scan_lite_dir(db)[0]
        assert r.error and r.has_problem and not r.new_text, r
        assert lite_manifest.find_unfixed(db) == []
        _write_bytes(_mpath(db, "c"), b'{"x": "\xff\xfe"}')  # 不是 UTF-8
        r = lite_manifest.scan_lite_dir(db)[0]
        assert r.error and r.has_problem
        assert lite_manifest.find_unfixed(db) == []

    # 多分区：基准目录是各自的分区目录；一个分区里列了只存在于另一个分区的文件，算找不到
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",), partitions={"p1": ["a.parquet"], "p2": ["b.parquet"]})
        r = lite_manifest.scan_lite_dir(db)[0]
        assert len(r.to_convert) == 4 and not r.missing and not r.has_problem, r
        assert sorted({p for _, p in r.to_convert}) == ["p1", "p2"]
        _write_manifest(db, "c", {"p1": ["a.parquet"], "p2": ["a.parquet"]})
        r = lite_manifest.scan_lite_dir(db)[0]
        assert r.missing == ["data\\a.parquet"] and r.has_problem, r

    # 顶层（不在 partitions 之下）的路径以 manifest 所在目录为基准
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",))
        coll = os.path.join(db, "collections", "c")
        obj = _manifest_obj({"_default": ["data_000001_000165.parquet"]})
        obj["index_specs"]["vector"]["index_file"] = "indexes\\idx_top.bin"
        _write_text(_mpath(db, "c"), json.dumps(obj, indent=2))
        r = lite_manifest.scan_lite_dir(db)[0]
        assert r.missing == ["indexes\\idx_top.bin"], "只存在于分区目录下的文件，不能算顶层路径的文件"
        _write_bytes(os.path.join(coll, "indexes", "idx_top.bin"), b"i")
        r = lite_manifest.scan_lite_dir(db)[0]
        assert not r.missing and (("indexes\\idx_top.bin", None) in r.to_convert), r

    # 绝对路径与上跳的写法一律当作找不到（不会去检查 Lite 目录之外的东西）
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",), extra=["..\\..\\lite.db\\LOCK", "\\\\server\\share\\a.parquet"])
        r = lite_manifest.scan_lite_dir(db)[0]
        assert len(r.missing) == 2 and r.has_problem, r

    # 原文里用了别的写法（\u005c 表示反斜杠）：解析后是路径、文件也存在，但没法原样转换，必须拒绝而不是漏改
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",))
        _write_text(
            _mpath(db, "c"), '{"partitions": {"_default": {"data_files": ["data\\u005cdata_000001_000165.parquet"]}}}'
        )
        r = lite_manifest.scan_lite_dir(db)[0]
        assert len(r.to_convert) == 1 and not r.missing and r.unwritable == ["data\\data_000001_000165.parquet"], r
        assert r.has_problem and not r.new_text
        before = _digest(db)
        e = _raises(lite_manifest.LiteManifestError, lite_manifest.apply_fixes, db, os.path.join(tmp, "bk"))
        assert _digest(db) == before and not os.path.exists(os.path.join(tmp, "bk")), str(e)


# ───────────────────────── L2 修复 ─────────────────────────


def _run_fix(*argv):
    rc, out = _capture(_load_script("fix_lite_paths").main, list(argv))
    return rc, out


def test_l2_fix():
    colls = ("knowledge", "av_works")

    # 1. 预演：所有文件的字节摘要不变；--write 缺 --backup-dir、目录不存在都是退出码 2
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        before = _digest(db)
        bk = os.path.join(tmp, "bk")
        rc, out = _run_fix("--db", db)
        assert rc == 0 and "未修改任何文件（预演，确认无误后加 --write）" in out, out
        for c in colls:
            line = f"collections/{c}/manifest.json: 需转换 2 条, 转换后找不到文件 0 条, 原文里找不到写法 0 条, 其它含反斜杠 0 条, 例: ["
            assert line in out, out
        assert _digest(db) == before
        rc, out = _run_fix("--db", db, "--backup-dir", bk)
        assert rc == 0 and "预演" in out and not os.path.exists(bk) and _digest(db) == before, (
            "不带 --write 不写、不建备份目录"
        )
        rc, out = _run_fix("--db", db, "--write")
        assert rc == 2 and "--backup-dir" in out and _digest(db) == before, (rc, out)
        rc, out = _run_fix("--db", os.path.join(tmp, "nope"))
        assert rc == 2, (rc, out)
        rc, out = _run_fix("--db", os.path.join(tmp, "nope"), "--backup-dir", bk, "--write")
        assert rc == 2 and not os.path.exists(bk), (rc, out)

    # 2. 写入：备份逐字节相同、只有两个 manifest.json 变了、换行与缩进与权限位保持、解析后的结构只有路径字符串变了
    for newline, indent in (("\n", 2), ("\r\n", 4)):
        with tempfile.TemporaryDirectory() as tmp:
            db = _build_lite(tmp, newline=newline, indent=indent)
            if os.name != "nt":
                os.chmod(_mpath(db, "knowledge"), 0o640)
            orig = {c: _read_bytes(_mpath(db, c)) for c in colls}
            before = _digest(db)
            bk = os.path.join(tmp, "bk")
            rc, out = _run_fix("--db", db, "--backup-dir", bk, "--write")
            assert rc == 0, out
            for c in colls:
                assert f"已转换 collections/{c}/manifest.json" in out, out
                new = _read_bytes(_mpath(db, c))
                assert new == orig[c].replace(b"\\\\", b"/"), f"{c}: 只该把路径里转义的反斜杠换成斜杠，其余字节不动"
                assert _read_bytes(os.path.join(bk, "collections", c, "manifest.json")) == orig[c], (
                    "备份要与原文件逐字节相同"
                )
                assert json.loads(new) == _slashed(json.loads(orig[c]))
                if newline == "\r\n":
                    assert b"\r\n" in new and b"\n" not in new.replace(b"\r\n", b""), "CRLF 要保持原样"
            after = _digest(db)
            assert set(after) == set(before), f"不该多出或少掉文件: {set(after) ^ set(before)}"
            changed = {k for k in before if before[k] != after[k]}
            assert changed == {"collections/knowledge/manifest.json", "collections/av_works/manifest.json"}, changed
            if os.name != "nt":
                assert stat.S_IMODE(os.stat(_mpath(db, "knowledge")).st_mode) == 0o640, "权限位要保持"

            # 再跑一次：没有需要转换的，不产生新备份；守卫的判断也已为空
            bk2 = os.path.join(tmp, "bk2")
            rc, out = _run_fix("--db", db, "--backup-dir", bk2, "--write")
            assert rc == 0 and "没有需要转换的" in out and not os.path.exists(bk2) and _digest(db) == after, out
            assert lite_manifest.find_unfixed(db) == []

    # 3. 整批拒绝：一个集合有问题，另一个好集合也不被修改、不建备份目录，退出码 1
    def rewrite_missing(db):
        _write_manifest(db, "av_works", {"_default": ["data_000001_000165.parquet", "ghost.parquet"]})

    def rewrite_other(db):
        _write_manifest(db, "av_works", {"_default": ["data_000001_000165.parquet"]}, extra=["C:\\Users\\x\\a.parquet"])

    def rewrite_corrupt(db):
        _write_text(_mpath(db, "av_works"), '{"partitions": ')

    for label, rewrite in (
        ("文件缺失", rewrite_missing),
        ("其它含反斜杠", rewrite_other),
        ("JSON 损坏", rewrite_corrupt),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            db = _build_lite(tmp)
            rewrite(db)
            before = _digest(db)
            bk = os.path.join(tmp, "bk")
            rc, out = _run_fix("--db", db, "--backup-dir", bk, "--write")
            assert rc == 1 and "有问题，已拒绝写入" in out, (label, out)
            assert _digest(db) == before, f"{label}: 好集合也不能被改"
            assert not os.path.exists(bk), f"{label}: 不该建备份目录"
            rc, out = _run_fix("--db", db)  # 预演同样退出码 1
            assert rc == 1 and "未修改任何文件" in out, (label, out)
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        rewrite_missing(db)
        rc, out = _run_fix("--db", db)
        assert "av_works/manifest.json: 需转换 3 条, 转换后找不到文件 1 条" in out and "ghost.parquet" in out, out

    # 4. 备份目标已存在：整批拒绝，不覆盖旧备份，两个集合都不动
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        bk = os.path.join(tmp, "bk")
        _write_bytes(os.path.join(bk, "collections", "knowledge", "manifest.json"), b"OLD-BACKUP")
        before = _digest(db)
        rc, out = _run_fix("--db", db, "--backup-dir", bk, "--write")
        assert rc == 1 and "备份目标已存在" in out and "未修改任何文件" in out, out
        assert _digest(db) == before
        assert _read_bytes(os.path.join(bk, "collections", "knowledge", "manifest.json")) == b"OLD-BACKUP"
        assert not os.path.exists(os.path.join(bk, "collections", "av_works")), "拒绝要发生在复制任何备份之前"

    # 5. 备份目录不能放在 Lite 目录里面
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        before = _digest(db)
        rc, out = _run_fix("--db", db, "--backup-dir", os.path.join(db, "bk"), "--write")
        assert rc == 1 and "备份目录不能放在 Lite 目录里面" in out and _digest(db) == before, out

    # 6. 文件名含中文：原样 UTF-8 写在 manifest 里与 \uXXXX 转义两种写法，都要正确转换，绝不能报告成功却漏改
    for ensure_ascii in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            db = _build_lite(tmp, ("c",), data_name="数据_000001.parquet", ensure_ascii=ensure_ascii)
            orig = _read_bytes(_mpath(db, "c"))
            assert (b"\\u6570" in orig) == ensure_ascii
            rc, out = _run_fix("--db", db, "--backup-dir", os.path.join(tmp, "bk"), "--write")
            assert rc == 0, (ensure_ascii, out)
            new = _read_bytes(_mpath(db, "c"))
            assert json.loads(new) == _slashed(json.loads(orig)), "解析后的结构要与预期一致"
            assert b"\\\\" not in new, "路径里不能还留着转义的反斜杠"
            assert lite_manifest.find_unfixed(db) == []

    # 7. 同一个字符串在别处也出现（不是路径位置的值也一样按字面量整体替换，不会碰到其它字符串的一部分）
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, ("c",))
        obj = _manifest_obj({"_default": ["data_000001_000165.parquet"]})
        obj["note"] = "see data\\data_000001_000165.parquet later"  # 含空格：「其它」，会让整批被拒绝
        _write_text(_mpath(db, "c"), json.dumps(obj, indent=2))
        before = _digest(db)
        rc, out = _run_fix("--db", db, "--backup-dir", os.path.join(tmp, "bk"), "--write")
        assert rc == 1 and _digest(db) == before, out


# ───────────────────────── L3 守卫 ─────────────────────────


class _TripClient:
    """假的 MilvusClient：被构造就记录下来。"""

    created: list = []

    def __init__(self, uri=None, **kwargs):
        _TripClient.created.append(uri)


@contextlib.contextmanager
def _guard_env(db, *, windows=False):
    _TripClient.created = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(config, MILVUS_DB_PATH=db))
        stack.enter_context(_patched(lite_manifest, host_is_windows=lambda: windows))
        stack.enter_context(_patched(milvus_client, MilvusClient=_TripClient, client=None))
        yield


def _boom(*args, **kwargs):
    raise AssertionError("这种情况下不该扫描 manifest")


def test_l3_guard():
    # 1. 非 Windows + 没修的 manifest：拒绝，不构造客户端，单例保持 None，再调一次还拒绝；守卫只读
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        before = _digest(db)
        with _guard_env(db):
            for _ in range(2):
                e = _raises(lite_manifest.LiteManifestError, milvus_client.get_client)
                msg = str(e)
                assert "fix_lite_paths.py" in msg and "knowledge" in msg and "av_works" in msg and "5b" in msg, msg
                assert _TripClient.created == [] and milvus_client.client is None, "拒绝时不该构造客户端"
        assert _digest(db) == before, "守卫只读，不改任何文件"

        # 2. 修复之后放行：构造一次客户端，单例就位
        assert lite_manifest.apply_fixes(db, os.path.join(tmp, "bk")) != []
        with _guard_env(db):
            c1 = milvus_client.get_client()
            assert isinstance(c1, _TripClient) and _TripClient.created == [db], _TripClient.created
            assert milvus_client.get_client() is c1 and _TripClient.created == [db], "单例只构造一次"

    # 3. Windows：不扫描（扫描函数一碰就失败），没修的目录也照常打开
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp)
        with _guard_env(db, windows=True), _patched(lite_manifest, find_unfixed=_boom):
            assert isinstance(milvus_client.get_client(), _TripClient) and _TripClient.created == [db]

    # 4. http(s) 地址：不扫描，也不建目录
    for uri in ("http://127.0.0.1:19530", "https://localhost:19530"):
        with _guard_env(uri), _patched(lite_manifest, find_unfixed=_boom):
            assert isinstance(milvus_client.get_client(), _TripClient) and _TripClient.created == [uri]

    # 5. 目录不存在：不报错，照旧交给 MilvusClient（它会建库）；已有的 makedirs 行为不变
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "sub", "fresh.db")
        with _guard_env(db), _patched(lite_manifest, find_unfixed=_boom):
            assert isinstance(milvus_client.get_client(), _TripClient) and _TripClient.created == [db]
        assert os.path.isdir(os.path.join(tmp, "sub")), "原来的 makedirs（建父目录）行为要保留"

    # 6. 全斜杠的目录（Linux 上生成的）：放行
    with tempfile.TemporaryDirectory() as tmp:
        db = _build_lite(tmp, slashes=True)
        with _guard_env(db):
            assert isinstance(milvus_client.get_client(), _TripClient)


# ───────────────────────── L4 静态 ─────────────────────────

_HELP_PROBE = (
    "import runpy, sys\n"
    "script = sys.argv[1]\n"
    "sys.argv = [script, '--help']\n"
    "try:\n"
    "    runpy.run_path(script, run_name='__main__')\n"
    "except SystemExit as e:\n"
    "    print('EXIT', e.code)\n"
    f"heavy = [m for m in {_HEAVY!r} if m in sys.modules]\n"
    "print('HEAVY', heavy)\n"
)


def test_l4_static():
    import ast

    manifest_path = ROOT / "app" / "infra" / "lite_manifest.py"
    fix_path = ROOT / "scripts" / "fix_lite_paths.py"

    # 1. 两个新文件里没有这些词（包括注释和提示文字，大小写都算）
    for path in (manifest_path, fix_path):
        low = path.read_text(encoding="utf-8").lower()
        for word in _FORBIDDEN:
            assert word not in low, f"{path.name} 里不该出现 {word!r}"

    # 2. lite_manifest 只 import 标准库
    tree = ast.parse(manifest_path.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module, "不用相对导入"
            roots.add(node.module.split(".")[0])
    assert roots and roots <= set(sys.stdlib_module_names), (
        f"lite_manifest 只能 import 标准库，实际: {sorted(roots - set(sys.stdlib_module_names))}"
    )

    # 3. fix_lite_paths 的 --help：退出码 0，没有为此 import 重依赖
    env = dict(os.environ)
    env.update({"PYTHONIOENCODING": "utf-8"})
    res = subprocess.run(
        [sys.executable, "-c", _HELP_PROBE, str(fix_path)],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert res.returncode == 0, f"--help 失败:\n{res.stdout}\n{res.stderr}"
    assert "EXIT 0" in res.stdout and "usage" in res.stdout.lower() and "HEAVY []" in res.stdout, res.stdout
    direct = subprocess.run(
        [sys.executable, str(fix_path), "--help"],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert direct.returncode == 0 and "--backup-dir" in direct.stdout and "--write" in direct.stdout, direct.stderr


# ───────────────────────── L5 真 Lite 端到端 ─────────────────────────


def test_l5_real_lite():
    if os.name == "nt":
        raise Skip(
            "Windows 上真 Lite 写出来的本来就是反斜杠写法，「Linux 上读不到」这件事只有在 Linux / macOS 上才成立"
        )
    try:
        from pymilvus import MilvusClient
    except Exception as e:
        raise Skip(f"没有可用的 pymilvus（{type(e).__name__}）")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = os.path.join(tmp, "real.db")
        try:
            c = MilvusClient(uri=db)
            c.create_collection(collection_name="t", dimension=4)
            c.insert(collection_name="t", data=[{"id": i, "vector": [0.1 * i, 0.2, 0.3, 0.4]} for i in range(5)])
            if hasattr(c, "flush"):
                c.flush("t")
            c.close()
        except Exception as e:
            raise Skip(f"这台机器上 pymilvus 打不开本地 Lite（{type(e).__name__}: {str(e)[:100]}）")

        # 把 manifest 里的数据文件清单改成 Windows 的反斜杠写法（模拟从 Windows 复制过来）
        manifest = _mpath(db, "t")
        obj = json.loads(Path(manifest).read_text(encoding="utf-8"))
        converted = 0
        for body in obj.get("partitions", {}).values():
            for key in ("data_files", "delta_files"):
                files = body.get(key) or []
                body[key] = [f.replace("/", "\\") for f in files]
                converted += sum("\\" in f for f in body[key])
        if converted == 0:
            raise Skip("真 Lite 的 manifest.json 里没有 data_files / delta_files 可以改成反斜杠，没法模拟")
        _write_text(manifest, json.dumps(obj, indent=2))
        before = _digest(db)

        with _guard_env(db):
            milvus_client.MilvusClient = MilvusClient  # 这一项要用真的 MilvusClient
            e = _raises(lite_manifest.LiteManifestError, milvus_client.get_client)
            assert "fix_lite_paths.py" in str(e) and milvus_client.client is None
        assert _digest(db) == before, "守卫拒绝时不该动 Lite 目录里的任何文件（包括真实的数据文件）"

        rc, out = _run_fix("--db", db, "--backup-dir", os.path.join(tmp, "bk"), "--write")
        assert rc == 0, out
        rc, out = _run_fix("--db", db)
        assert rc == 0 and "没有需要转换的" in out, out

        with _guard_env(db):
            milvus_client.MilvusClient = MilvusClient
            client = milvus_client.get_client()  # 修好之后守卫放行，打开的是真 Lite
            try:
                assert client.has_collection("t")
                client.load_collection("t")
                rows = client.query(collection_name="t", filter="id >= 0", output_fields=["count(*)"])
                assert int(rows[0]["count(*)"]) == 5, rows
            finally:
                milvus_client.close_client()


SCENARIOS = [
    ("L1 扫描与判断", test_l1_scan_and_judge),
    ("L2 修复", test_l2_fix),
    ("L3 守卫", test_l3_guard),
    ("L4 静态", test_l4_static),
    ("L5 真 Lite 端到端", test_l5_real_lite),
]


def main():
    print("=" * 70)
    print("开始运行 Milvus Lite 跨系统路径修复的离线冒烟测试...")
    print("=" * 70)
    passed = failed = skipped = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Skip as e:
            print(f"  [SKIP] {name}: {e}")
            skipped += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, SKIP: {skipped}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
