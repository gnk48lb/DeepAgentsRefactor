"""
tests/smoke_cloud_data.py

云端数据工具（图谱重建与数据校验）的离线冒烟测试：不需要 API Key / Docker / 网络 / 真实数据库。
  D1 权重：compute_graph_weights 只执行两条 Cypher，与改动前的原文逐字相同；_compute_graph_weights 只是委托
  D2 重建行为：rebuild_graph_from_file 的顺序、计数、driver 的开关、坏输入的报错、脚本入口的退出码
  D3 只写 Neo4j：重建不碰 Milvus、嵌入模型与 BM25 文件，执行过的语句里没有破坏性关键字
  D4 校验脚本的纯函数：compare_counts / mysql_grants_read_only / count_work_rows / find_missing_metadata_files
  D5 校验脚本的流程（假后端）：退出码、skip 与 no-compare 开关、锁错误提示、不写数据库、不泄露密码
  D6 静态检查：新代码与两个脚本里没有破坏性关键字、重建函数不引用 Milvus 与模型、两个脚本 --help 正常且很轻
  D7 校验脚本的加固：没修路径的 Lite 不打开（一条 FAIL、不提示锁、其余项照常）、知识库 0 条判 FAIL、没有可检查的行时元数据路径一项不报 PASS
自成一体：夹具照抄自 smoke_cloud_service.py 与 smoke_units.py 的写法，不 import 其它 smoke 模块。
"""

import ast
import contextlib
import importlib.util
import inspect
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import traceback
from pathlib import Path
from unittest import mock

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
# 数据库连接信息（NEO4J_* / MYSQL_*）只在用到的地方由 monkeypatch 改成哨兵值；所有后端都是假的，不会连任何真实库。
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DEPLOY_MODE"] = "desktop"

from app import config  # noqa: E402
from app.infra import lite_manifest, milvus_client, models  # noqa: E402
from app.knowledge.media import builder  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SENT_NEO4J = "SENTINEL-NEO4J-pw-4f8a21"  # 哨兵密码：任何输出里都不许出现
SENT_MYSQL = "SENTINEL-MYSQL-pw-9c2d57"
ALL_OUTPUTS: list = []  # 所有脚本入口跑出来的输出，D5 末尾统一查哨兵
_SCRIPTS: dict = {}

# 改动前 MediaDataBuilder._compute_graph_weights 里两条 Cypher 的原文（含缩进），作为 golden
_GOLDEN_CO_STAR = """
            MATCH (p1)-[:ACTED_IN]->(w:Work)<-[:ACTED_IN]-(p2)
            WHERE (p1:Actress OR p1:Actor) AND (p2:Actress OR p2:Actor) AND elementId(p1) < elementId(p2)
            WITH p1, p2, count(w) AS co_star_count
            MERGE (p1)-[r:CO_STARRED_WITH]-(p2)
            SET r.co_star_count = co_star_count
            """
_GOLDEN_KNOWN_FOR_TAG = """
            MATCH (a:Actress)-[:ACTED_IN]->(w:Work)-[:HAS_TAG]->(t:Tag)
            WITH a, t, count(w) AS weight
            MERGE (a)-[r:KNOWN_FOR_TAG]->(t)
            SET r.weight = weight
            """
_FORBIDDEN = ("delete", "detach", "drop", "truncate", "remove", "rmtree", "unlink")  # 小写后做子串匹配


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


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


# ───────────────────────── 假 Neo4j driver（照 smoke_units 的写法扩展） ─────────────────────────


class FakeResult:
    def __init__(self, value):
        self._value = value

    def single(self):
        return [self._value]


class FakeTx:
    def __init__(self, events):
        self.events = events

    def run(self, stmt, **kw):
        assert isinstance(kw.get("batch"), list), "tx.run 应带 batch 参数"
        self.events.append(("tx", stmt))


class FakeSession:
    def __init__(self, drv):
        self.drv = drv

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def run(self, stmt, **kw):
        self.drv.events.append(("run", stmt))
        return FakeResult(self.drv.answer(stmt))

    def execute_write(self, fn, batch):
        self.drv.writes += 1
        if self.drv.fail_write_at and self.drv.writes == self.drv.fail_write_at:
            raise RuntimeError("boom: simulated write failure")
        self.drv.events.append(("write", fn, [r.get("code") for r in batch]))
        fn(FakeTx(self.drv.events), batch)


class FakeDriver:
    """session() / run() / execute_write(fn, batch) / verify_connectivity() / close()；answers 决定只读查询的返回值。"""

    def __init__(self, *, verify_error=None, fail_write_at=0, answers=()):
        self.events: list = []
        self.closed = False
        self.writes = 0
        self.verify_error = verify_error
        self.fail_write_at = fail_write_at
        self.answers = list(answers)

    def answer(self, stmt):
        for key, value in self.answers:
            if key in stmt:
                return value
        return 0

    def verify_connectivity(self):
        self.events.append(("verify",))
        if self.verify_error is not None:
            raise self.verify_error

    def session(self):
        return FakeSession(self)

    def close(self):
        self.closed = True
        self.events.append(("close",))


def _kinds(drv, *kinds):
    return [e[0] for e in drv.events if e[0] in kinds]


# ───────────────────────── D1 权重 ─────────────────────────


def test_d1_weights():
    d = FakeDriver()
    handler_records = []

    class _H(logging.Handler):
        def emit(self, record):
            handler_records.append(record.getMessage())

    lg = logging.getLogger(builder.__name__)
    h, old_level = _H(), lg.level
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        builder.compute_graph_weights(d)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old_level)

    assert d.events == [("run", _GOLDEN_CO_STAR), ("run", _GOLDEN_KNOWN_FOR_TAG)], (
        f"compute_graph_weights 应按顺序只执行两条原文 Cypher，实际: {[e[0] for e in d.events]}"
    )
    assert handler_records == ["Computing graph weights...", "Graph weights computed."], handler_records
    assert d.closed is False, "compute_graph_weights 不该关闭调用方的 driver"

    # 方法版只是委托：同一个假 driver 上的语句序列与直接调用完全一致
    b = builder.MediaDataBuilder.__new__(builder.MediaDataBuilder)
    d2 = FakeDriver()
    b.neo4j_driver = d2
    b._compute_graph_weights()
    assert d2.events == d.events, "_compute_graph_weights 与 compute_graph_weights 的语句序列必须一致"

    fn = ast.parse(textwrap.dedent(inspect.getsource(builder.MediaDataBuilder._compute_graph_weights))).body[0]
    body = [n for n in fn.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]  # 去掉文档字符串
    assert len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call), (
        "方法体应是一行委托"
    )
    call = body[0].value
    assert isinstance(call.func, ast.Name) and call.func.id == "compute_graph_weights", ast.dump(call)


# ───────────────────────── D2 重建行为 ─────────────────────────


def _row(code, **extra):
    base = {
        "code": code,
        "title": f"标题 {code}",
        "actresses": ["甲"],
        "actors": [],
        "tags": ["标签"],
        "series": None,
        "year": 2020,
    }
    base.update(extra)
    return json.dumps(base, ensure_ascii=False)


def _sample_jsonl(tmp):
    """5 条有效行 + 空行 + 空白行 + 3 条没有非空 code 的行（缺 code、code 为空串、不是对象）。"""
    lines = [
        _row("A-1"),
        "",
        json.dumps({"title": "没有 code"}, ensure_ascii=False),
        _row("A-2"),
        "   ",
        json.dumps({"code": "", "title": "空 code"}, ensure_ascii=False),
        "[1, 2]",
        _row("A-3"),
        _row("A-4"),
        _row("A-5"),
    ]
    return _write(os.path.join(tmp, "work.jsonl"), "\n".join(lines) + "\n")


@contextlib.contextmanager
def _own_driver(fake):
    """让 rebuild_graph_from_file 自己建 driver 时拿到 fake；返回调用记录。"""
    calls = []

    def factory(uri, auth=None, **kw):
        calls.append((uri, auth))
        return fake

    with mock.patch.object(builder.GraphDatabase, "driver", new=factory):
        yield calls


def test_d2_rebuild_behavior():
    with tempfile.TemporaryDirectory() as tmp:
        path = _sample_jsonl(tmp)

        # 1. 计数与执行顺序（调用方传入 driver）
        d = FakeDriver()
        stats = builder.rebuild_graph_from_file(path, batch_size=2, driver=d)
        assert stats == {"rows": 5, "skipped": 3, "batches": 3}, stats
        assert _kinds(d, "verify", "run", "write") == ["verify"] + ["run"] * 6 + ["write"] * 3 + ["run"] * 2, (
            f"顺序应为 verify → 6 条约束 → 3 批 → 2 条权重，实际: {_kinds(d, 'verify', 'run', 'write')}"
        )
        runs = [e[1] for e in d.events if e[0] == "run"]
        assert runs[:6] == builder.GRAPH_SCHEMA_STATEMENTS, "前 6 条应是 GRAPH_SCHEMA_STATEMENTS，且逐条执行"
        assert runs[6:] == [_GOLDEN_CO_STAR, _GOLDEN_KNOWN_FOR_TAG], "最后两条应是权重 Cypher"
        writes = [e for e in d.events if e[0] == "write"]
        assert [w[2] for w in writes] == [["A-1", "A-2"], ["A-3", "A-4"], ["A-5"]], [w[2] for w in writes]
        assert all(w[1] is builder.MediaDataBuilder._neo4j_merge_batch for w in writes), "每批应交给 _neo4j_merge_batch"
        txs = [e[1] for e in d.events if e[0] == "tx"]
        assert len(txs) == 3 and all("MERGE (w:Work {code: row.code})" in t for t in txs), (
            "_neo4j_merge_batch 应在每批里执行"
        )
        assert d.closed is False, "调用方传入的 driver 不该被关闭"

        # 2. 默认批大小 500：一批写完；重复运行得到同样的结果与同样的语句（幂等，只有 MERGE/SET）
        d_a, d_b = FakeDriver(), FakeDriver()
        s_a = builder.rebuild_graph_from_file(path, driver=d_a)
        s_b = builder.rebuild_graph_from_file(path, driver=d_b)
        assert s_a == s_b == {"rows": 5, "skipped": 3, "batches": 1}, (s_a, s_b)
        assert [e for e in d_a.events if e[0] != "write"] == [e for e in d_b.events if e[0] != "write"]

        # 3. 自己建的 driver 用 config 里的连接信息，结束时关闭；传入的不关
        d3 = FakeDriver()
        with _patched(
            config, NEO4J_URI="bolt://neo4j.test.invalid:7687", NEO4J_USER="tester", NEO4J_PASSWORD=SENT_NEO4J
        ):
            with _own_driver(d3) as calls:
                builder.rebuild_graph_from_file(path, batch_size=2)
        assert calls == [("bolt://neo4j.test.invalid:7687", ("tester", SENT_NEO4J))], calls
        assert d3.closed is True and d3.events[-1] == ("close",), "自己建的 driver 结束时必须关闭"

        # 4. 抛异常时：自己建的也关闭，传入的不关
        d4 = FakeDriver(fail_write_at=2)
        with _own_driver(d4):
            e = _raises(RuntimeError, builder.rebuild_graph_from_file, path, batch_size=2)
        assert "boom" in str(e) and d4.closed is True, "写入失败要原样抛出，并关闭自己建的 driver"
        assert _kinds(d4, "write") == ["write"], "第 2 批失败后不再继续写"
        assert not [e for e in d4.events if e[0] == "run" and e[1] in (_GOLDEN_CO_STAR, _GOLDEN_KNOWN_FOR_TAG)], (
            "失败后不该计算权重"
        )
        d4b = FakeDriver(fail_write_at=1)
        _raises(RuntimeError, builder.rebuild_graph_from_file, path, batch_size=2, driver=d4b)
        assert d4b.closed is False

        # 5. 坏 JSON：ValueError，信息里有行号，没有行内容
        secret_line = "this-line-has-secret-content {broken"
        bad = _write(os.path.join(tmp, "bad.jsonl"), _row("B-1") + "\n\n" + secret_line + "\n")
        d5 = FakeDriver()
        with _own_driver(d5):
            e = _raises(ValueError, builder.rebuild_graph_from_file, bad)
        assert "第 3 行" in str(e), str(e)
        assert "secret-content" not in str(e) and "broken" not in str(e), "错误信息不该带行内容"
        assert d5.closed is True

        # 6. batch_size < 1：ValueError，而且还没建 driver
        for bad_size in (0, -3):
            d6 = FakeDriver()
            with _own_driver(d6) as calls:
                _raises(ValueError, builder.rebuild_graph_from_file, path, batch_size=bad_size)
            assert calls == [] and d6.events == [], f"batch_size={bad_size} 应在建 driver 之前就抛错"

        # 7. verify_connectivity 抛错：原样抛出，没有任何写入，自己建的 driver 仍关闭
        d7 = FakeDriver(verify_error=ConnectionError("neo4j is down"))
        with _own_driver(d7):
            _raises(ConnectionError, builder.rebuild_graph_from_file, path)
        assert _kinds(d7, "run", "write", "tx") == [] and d7.closed is True, d7.events
        d7b = FakeDriver(verify_error=ConnectionError("neo4j is down"))
        _raises(ConnectionError, builder.rebuild_graph_from_file, path, driver=d7b)
        assert _kinds(d7b, "run", "write", "tx") == [] and d7b.closed is False

        # 8. 脚本入口：退出码与输出
        _check_rebuild_script_main(tmp, path)


def _check_rebuild_script_main(tmp, path):
    rebuild = _load_script("rebuild_av_graph")
    patches = dict(NEO4J_URI="bolt://neo4j.test.invalid:7687", NEO4J_USER="tester", NEO4J_PASSWORD=SENT_NEO4J)

    with _patched(config, **patches):
        # 源文件不存在：退出码 2，打印原因
        missing = os.path.join(tmp, "nope.jsonl")
        rc, out = _capture(rebuild.main, ["--file", missing])
        ALL_OUTPUTS.append(out)
        assert rc == 2 and "不存在" in out and missing in out, (rc, out)

        # 成功：退出码 0，打印目标 / 源文件 / 有效行数 / rows skipped batches / 库内总数；不打印密码
        d = FakeDriver(answers=[("MATCH (n) RETURN", 381), ("MATCH ()-[r]->()", 1682)])
        with _own_driver(d) as calls:
            rc, out = _capture(rebuild.main, ["--file", path, "--batch-size", "2"])
        ALL_OUTPUTS.append(out)
        assert rc == 0, out
        assert "bolt://neo4j.test.invalid:7687" in out and "tester" in out and path in out, out
        assert "有效行数" in out and ": 5" in out, out
        assert "rows=5 skipped=3 batches=3" in out, out
        assert "节点 381 个" in out and "关系 1682 条" in out, out
        assert SENT_NEO4J not in out, "输出里不许出现密码"
        assert d.closed is True and calls[0][1] == ("tester", SENT_NEO4J)

        # 任何异常：只打印一行（类名加截断后的信息），退出码 1，没有 traceback，密码被抹掉
        long_msg = f"auth failed for {SENT_NEO4J} " + "x" * 500
        d = FakeDriver(verify_error=RuntimeError(long_msg))
        with _own_driver(d):
            rc, out = _capture(rebuild.main, ["--file", path])
        ALL_OUTPUTS.append(out)
        assert rc == 1, out
        err_lines = [ln for ln in out.splitlines() if ln.startswith("❌")]
        assert len(err_lines) == 1 and "RuntimeError" in err_lines[0], out
        assert len(err_lines[0]) <= len("❌ 图谱重建失败: RuntimeError: ") + 200, "异常信息要截断到 200 字符"
        assert "Traceback" not in out and SENT_NEO4J not in out, out
        assert d.closed is True

        # 坏 JSON 也是退出码 1，不带行内容
        bad = _write(os.path.join(tmp, "bad2.jsonl"), _row("C-1") + "\nsecret-content {broken\n")
        d = FakeDriver()
        with _own_driver(d):
            rc, out = _capture(rebuild.main, ["--file", bad])
        ALL_OUTPUTS.append(out)
        assert rc == 1 and "第 2 行" in out and "secret-content" not in out, out
        assert d.events == [], "统计有效行数时就发现坏 JSON，不该碰 Neo4j"


# ───────────────────────── D3 只写 Neo4j ─────────────────────────


class _Trip:
    """一碰就失败的绊线。"""

    def __init__(self, what):
        self._what = what

    def __getattr__(self, name):
        raise AssertionError(f"重建不该碰 {self._what}.{name}")

    def __call__(self, *a, **kw):
        raise AssertionError(f"重建不该调用 {self._what}")


def test_d3_neo4j_only():
    with tempfile.TemporaryDirectory() as tmp:
        path = _sample_jsonl(tmp)
        storage = os.path.join(tmp, "storage")
        os.makedirs(storage)

        def trip_init(self, *a, **kw):
            raise AssertionError("重建不该构造 MediaDataBuilder")

        had_ef = "av_bm25_ef" in models.__dict__
        had_emb = "av_embeddings" in models.__dict__
        old_ef, old_emb = models.__dict__.get("av_bm25_ef"), models.__dict__.get("av_embeddings")
        # 模块级 __getattr__ 会惰性构造模型：绊线直接塞进模块字典，不触发构造
        models.av_bm25_ef = _Trip("models.av_bm25_ef")
        models.av_embeddings = _Trip("models.av_embeddings")
        try:
            with (
                _patched(
                    config,
                    STORAGE_DIR=storage,
                    AV_BM25_MODEL_PATH=os.path.join(storage, "av_bm25_model.json"),
                    BM25_MODEL_PATH=os.path.join(storage, "bm25_model.json"),
                ),
                _patched(builder, get_client=_Trip("builder.get_client")),
                _patched(milvus_client, get_client=_Trip("milvus_client.get_client")),
                _patched(builder.MediaDataBuilder, __init__=trip_init),
            ):
                d = FakeDriver()
                stats = builder.rebuild_graph_from_file(path, batch_size=2, driver=d)
        finally:
            if had_ef:
                models.av_bm25_ef = old_ef
            else:
                del models.av_bm25_ef
            if had_emb:
                models.av_embeddings = old_emb
            else:
                del models.av_embeddings
        assert stats == {"rows": 5, "skipped": 3, "batches": 3}, stats
        assert os.listdir(storage) == [], f"重建不该往 STORAGE_DIR 写任何文件，实际: {os.listdir(storage)}"

        statements = [e[1] for e in d.events if e[0] in ("run", "tx")]
        assert statements, "应该执行过语句"
        for stmt in statements:
            low = stmt.lower()
            for word in ("delete", "detach", "drop", "remove", "truncate"):
                assert not re.search(rf"\b{word}\b", low), f"执行过的语句里不该有 {word}: {stmt[:80]!r}"
        merged = " ".join(statements)
        assert "MERGE" in merged and "SET" in merged


# ───────────────────────── D4 校验脚本的纯函数 ─────────────────────────


def test_d4_verify_pure_functions():
    v = _load_script("verify_cloud_data")

    # compare_counts
    st, msg = v.compare_counts("knowledge", 165, 165)
    assert st == "PASS" and "165" in msg, (st, msg)
    st, msg = v.compare_counts("knowledge", 160, 165)
    assert st == "FAIL" and "160" in msg and "165" in msg, (st, msg)
    assert v.compare_counts("knowledge", None, 165)[0] == "FAIL"

    # mysql_grants_read_only：root、只读、带写权限
    ok, hits = v.mysql_grants_read_only(
        [
            "GRANT ALL PRIVILEGES ON *.* TO `root`@`localhost` WITH GRANT OPTION",
            "GRANT PROXY ON ''@'' TO `root`@`localhost` WITH GRANT OPTION",
        ]
    )
    assert ok is False and "ALL PRIVILEGES" in hits and "GRANT OPTION" in hits, (ok, hits)
    ok, hits = v.mysql_grants_read_only(
        [
            "GRANT USAGE ON *.* TO `ro`@`%`",
            "GRANT SELECT ON `av_db`.* TO `ro`@`%`",
        ]
    )
    assert ok is True and hits == [], (ok, hits)
    ok, hits = v.mysql_grants_read_only(
        [
            "GRANT USAGE ON *.* TO `u`@`%`",
            "GRANT SELECT, INSERT ON `av_db`.* TO `u`@`%`",
        ]
    )
    assert ok is False and hits == ["INSERT"], (ok, hits)
    assert v.mysql_grants_read_only([])[0] is True
    assert v.mysql_grants_read_only(["grant select, update on `av_db`.* to `u`@`%`"]) == (False, ["UPDATE"]), (
        "大小写不敏感"
    )
    # 库名表名里带权限词不算（只看 ON 之前的权限部分）
    assert v.mysql_grants_read_only(["GRANT SELECT ON `profile`.`file` TO `ro`@`%`"]) == (True, [])
    # 11 个写类权限词逐个都能识别（DELETE / DROP 在测试里现拼，和脚本里的拆写一致）
    for word in (
        "ALL PRIVILEGES",
        "INSERT",
        "UPDATE",
        "DEL" + "ETE",
        "CREATE",
        "DR" + "OP",
        "ALTER",
        "SUPER",
        "SHUTDOWN",
        "FILE",
    ):
        ok, hits = v.mysql_grants_read_only([f"GRANT SELECT, {word} ON *.* TO `u`@`%`"])
        assert ok is False and word in hits, (word, ok, hits)
    ok, hits = v.mysql_grants_read_only(["GRANT SELECT ON `av_db`.* TO `u`@`%` WITH GRANT OPTION"])
    assert ok is False and hits == ["GRANT OPTION"], (ok, hits)

    with tempfile.TemporaryDirectory() as tmp:
        # count_work_rows 忽略空行和无 code 的行
        p = _write(
            os.path.join(tmp, "work.jsonl"),
            "\n".join(
                [
                    _row("A-1"),
                    "",
                    "  ",
                    json.dumps({"title": "无 code"}),
                    json.dumps({"code": ""}),
                    "[1]",
                    _row("A-2"),
                ]
            )
            + "\n",
        )
        assert v.count_work_rows(p) == 2
        e = _raises(
            ValueError, v.count_work_rows, _write(os.path.join(tmp, "bad.jsonl"), _row("A-1") + "\nsecret {oops\n")
        )
        assert "第 2 行" in str(e) and "secret" not in str(e), str(e)

        # find_missing_metadata_files：反斜杠相对路径能解析，缺失的被列出，绝对路径与盘符路径判缺失
        data = os.path.join(tmp, "data")
        _write(os.path.join(data, "source", "文章A.md"), "正文")
        _write(os.path.join(data, "pipeline", "images", "a.png"), "png")
        rows = [
            {"source_path": "source\\文章A.md", "image_path": "pipeline\\images\\a.png"},
            {"source_path": "source/文章A.md", "image_path": ""},  # 与上一行同一个文件（斜杠写法）
            {"source_path": "source\\缺失.md", "image_path": None},
            {"source_path": "C:\\Users\\someone\\a.md", "image_path": ""},
            {"source_path": "/etc/passwd", "image_path": ""},
            {"source_path": "..\\outside.md", "image_path": ""},
            {"source_path": "", "image_path": ""},
            {"text": "没有这两个字段"},
        ]
        with _patched(config, DATA_DIR=data):
            missing, out = _capture(v.find_missing_metadata_files, rows)
            assert missing == ["source\\缺失.md", "C:\\Users\\someone\\a.md", "/etc/passwd", "..\\outside.md"], missing
            assert out == "", f"find_missing_metadata_files 不该往外打印: {out!r}"
            assert v.find_missing_metadata_files([rows[0], rows[1]]) == []
            assert v.find_missing_metadata_files([]) == []


# ───────────────────────── D5 校验脚本的流程（假后端） ─────────────────────────


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql):
        self.conn.statements.append(sql)
        s = sql.strip().upper()
        if s.startswith("SELECT COUNT(*) FROM "):
            table = sql.strip().split()[-1]
            self._rows = [(self.conn.counts[table],)]
        elif s.startswith("SHOW GRANTS"):
            self._rows = [(g,) for g in self.conn.grants]
        else:
            raise AssertionError(f"校验脚本对 MySQL 只该执行 SELECT COUNT 与 SHOW GRANTS，实际: {sql!r}")

    def fetchone(self):
        return self._rows[0]

    def fetchall(self):
        return list(self._rows)


class FakeConn:
    def __init__(self, counts, grants):
        self.counts = dict(counts)
        self.grants = list(grants)
        self.statements: list = []
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


class FakeMilvus:
    """count_mode: query（count(*) 可用）/ stats（只有 get_collection_stats）/ none（两种都失败）。"""

    def __init__(self, collections, rows, count_mode="query"):
        self.collections = dict(collections)
        self.rows = list(rows)
        self.count_mode = count_mode
        self.events: list = []

    def has_collection(self, name):
        self.events.append(("has", name))
        return name in self.collections

    def load_collection(self, name):
        self.events.append(("load", name))

    def query(self, collection_name, filter="", output_fields=None, limit=None, **kw):
        self.events.append(("query", collection_name, tuple(output_fields or ())))
        if list(output_fields or ()) == ["count(*)"]:
            if self.count_mode != "query":
                raise RuntimeError("count(*) is not supported")
            return [{"count(*)": self.collections[collection_name]}]
        return list(self.rows)

    def get_collection_stats(self, name):
        if self.count_mode == "none":
            raise RuntimeError("stats unavailable")
        return {"row_count": self.collections[name]}


_SNAPSHOT_MYSQL = {"works": 99, "actresses": 71, "work_actress": 112}
_SNAPSHOT_NEO4J = [
    ("MATCH (n:Work)", 99),
    ("MATCH (n) RETURN", 381),
    ("MATCH ()-[r]->()", 1682),
    ("SHOW PROCEDURES", 450),
    ("SHOW CONSTRAINTS", 6),
]
_READ_ONLY_GRANTS = ["GRANT USAGE ON *.* TO `ro`@`%`", "GRANT SELECT ON `av_db`.* TO `ro`@`%`"]
_KEEP = object()


class VerifyEnv:
    """临时的 data / storage 目录与四个假后端；配置里的路径与数据库密码都指向这里（密码用哨兵）。"""

    def __init__(self, *, work_rows=99, with_lite=True):
        self.stack = contextlib.ExitStack()
        self.tmp = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.data = os.path.join(self.tmp, "data")
        storage = os.path.join(self.tmp, "storage")
        self.work = os.path.join(self.data, "graphrag", "work.jsonl")
        lines = [_row(f"T-{i:03d}") for i in range(work_rows)] + [
            "",
            json.dumps({"title": "没有 code"}, ensure_ascii=False),
        ]
        _write(self.work, "\n".join(lines) + "\n")
        _write(
            os.path.join(self.data, "graphrag", "actresses.jsonl"),
            json.dumps({"name": "甲"}, ensure_ascii=False) + "\n",
        )
        _write(os.path.join(storage, "bm25_model.json"), "{}")
        _write(os.path.join(storage, "av_bm25_model.json"), "{}")
        self.lite = os.path.join(storage, "milvus_lite.db")
        if with_lite:
            _write(os.path.join(self.lite, "collections", "marker"), "x")
        self.sessions = os.path.join(storage, "sessions.db")
        for rel in ("source/a.md", "pipeline/summaries/b.md", "pipeline/images/b.png"):
            _write(os.path.join(self.data, *rel.split("/")), "x")
        self.names = None
        self.conn = FakeConn(_SNAPSHOT_MYSQL, _READ_ONLY_GRANTS)
        self.driver = FakeDriver(answers=_SNAPSHOT_NEO4J)
        self.stack.enter_context(
            _patched(
                config,
                MEDIA_SOURCE_FILE=self.work,
                DATA_DIR=self.data,
                BM25_MODEL_PATH=os.path.join(storage, "bm25_model.json"),
                AV_BM25_MODEL_PATH=os.path.join(storage, "av_bm25_model.json"),
                MILVUS_DB_PATH=self.lite,
                SESSIONS_DB_PATH=self.sessions,
                NEO4J_PASSWORD=SENT_NEO4J,
                MYSQL_PASSWORD=SENT_MYSQL,
            )
        )
        self.verify = _load_script("verify_cloud_data")
        names = self.verify.milvus_collection_names()
        self.names = names
        self.client = FakeMilvus(
            {names["knowledge"]: 165, names["av_works"]: 99, names["user_memory"]: 2, names["user_memory_v2"]: 2},
            [
                {"source_path": "source\\a.md", "image_path": ""},
                {"source_path": "pipeline\\summaries\\b.md", "image_path": "pipeline\\images\\b.png"},
            ],
        )
        self.calls = {"mysql": 0, "neo4j": 0, "milvus_open": 0, "milvus_close": 0}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()
        return False

    def run(self, argv=(), *, mysql=_KEEP, neo4j=_KEEP, milvus=_KEEP):
        """跑 main；mysql / neo4j / milvus 可以是替换用的假对象，也可以是要在连接时抛出的异常。"""
        backends = {
            "mysql": self.conn if mysql is _KEEP else mysql,
            "neo4j": self.driver if neo4j is _KEEP else neo4j,
            "milvus_open": self.client if milvus is _KEEP else milvus,
        }

        def opener(key):
            def _open():
                self.calls[key] += 1
                obj = backends[key]
                if isinstance(obj, BaseException):
                    raise obj
                return obj

            return _open

        def close_milvus():
            self.calls["milvus_close"] += 1

        v = self.verify
        with _patched(
            v,
            _connect_mysql=opener("mysql"),
            _connect_neo4j=opener("neo4j"),
            _open_milvus=opener("milvus_open"),
            _close_milvus=close_milvus,
        ):
            rc, out = _capture(v.main, list(argv))
        ALL_OUTPUTS.append(out)
        return rc, out


def _lines(out, status):
    return [ln for ln in out.splitlines() if ln.startswith(f"[{status}]")]


def test_d5_verify_flow():
    # 1. 全部一致：退出码 0（用仓库里真实的 expected_counts.json，并且切到别的工作目录，验证不依赖 cwd）
    with VerifyEnv() as env:
        old_cwd = os.getcwd()
        os.chdir(env.tmp)
        try:
            rc, out = env.run()
        finally:
            os.chdir(old_cwd)
        assert rc == 0, out
        assert not _lines(out, "FAIL") and "汇总: PASS" in out and "FAIL 0" in out, out
        for needle in (
            "work.jsonl",
            "MySQL works: 99",
            "MySQL 账号只读",
            "Neo4j 节点: 381",
            "Neo4j 关系: 1682",
            "APOC",
            "约束: 6",
            "Milvus knowledge: 165",
            "av_works: 99",
            "知识库元数据路径",
        ):
            assert needle in out, f"输出里应有 {needle!r}:\n{out}"
        assert env.calls == {"mysql": 1, "neo4j": 1, "milvus_open": 1, "milvus_close": 1}, env.calls
        assert env.conn.closed and env.driver.closed, "连接用完要关"
        assert all(s.strip().upper().startswith(("SELECT COUNT", "SHOW GRANTS")) for s in env.conn.statements), (
            env.conn.statements
        )
        for e in env.driver.events:
            if e[0] == "close":
                continue
            assert e[0] == "run" and e[1].lstrip().upper().startswith(("MATCH", "SHOW")), f"Neo4j 只该执行只读查询: {e}"
        ev = env.client.events
        for key in ("knowledge", "av_works", "user_memory", "user_memory_v2"):
            name = env.names[key]
            assert ev.index(("load", name)) < ev.index(("query", name, ("count(*)",))), (
                f"{name} 要先 load_collection 再取条数"
            )
        assert not os.path.exists(env.sessions), "校验脚本不写 storage/"
        assert any(ln.startswith("[INFO]") and "sessions.db" in ln for ln in out.splitlines())

        # 1b. count(*) 不可用时退到 get_collection_stats；两种都失败就记 FAIL，不悄悄跳过
        env.client.count_mode = "stats"
        rc, out = env.run()
        assert rc == 0 and "Milvus knowledge: 165" in out, out
        env.client.count_mode = "none"
        rc, out = env.run()
        assert rc == 1 and any("knowledge" in ln and "取不到条数" in ln for ln in _lines(out, "FAIL")), out
        assert len([ln for ln in _lines(out, "FAIL") if "取不到条数" in ln]) == 4, "四个集合都该各记一条 FAIL"
        env.client.count_mode = "query"

    # 2. Neo4j 节点数与快照不一致：退出码 1，写出实际值与期望值
    with VerifyEnv() as env:
        env.driver.answers = [("MATCH (n) RETURN", 380)] + [a for a in _SNAPSHOT_NEO4J if a[0] != "MATCH (n) RETURN"]
        rc, out = env.run()
        assert rc == 1 and any("Neo4j 节点: 实际 380，期望 381" in ln for ln in _lines(out, "FAIL")), out

    # 2b. Neo4j 是空的：FAIL，并提示用重建脚本
    with VerifyEnv() as env:
        env.driver.answers = [("MATCH (n) RETURN", 0), ("MATCH (n:Work)", 0)] + _SNAPSHOT_NEO4J[2:]
        rc, out = env.run()
        assert rc == 1 and "rebuild_av_graph.py" in out, out

    # 3. MySQL 授权里有写权限：退出码 1，只打印命中的权限词，不打印授权原文
    with VerifyEnv() as env:
        env.conn.grants = [
            "GRANT USAGE ON *.* TO `u`@`%` IDENTIFIED BY PASSWORD '*DEADBEEF'",
            "GRANT SELECT, INSERT ON `av_db`.* TO `u`@`%`",
        ]
        rc, out = env.run()
        assert rc == 1 and any("不是只读" in ln and "INSERT" in ln for ln in _lines(out, "FAIL")), out
        assert "DEADBEEF" not in out, "不打印授权原文"

    # 4. Milvus 打开抛锁错误：退出码 1，提示先停 bot；之后不再检查 Milvus
    with VerifyEnv() as env:
        rc, out = env.run(milvus=RuntimeError("Open local milvus failed: the lock is held by another process"))
        assert rc == 1 and "systemctl stop gnk48-bot" in out, out
        assert env.calls["milvus_open"] == 1 and not any(e[0] == "has" for e in env.client.events)

    # 5. Lite 目录不存在：FAIL，而且绝不调用打开 Milvus 的入口（否则会凭空建出一个空库）
    with VerifyEnv(with_lite=False) as env:
        rc, out = env.run()
        assert rc == 1 and any("Milvus Lite 目录不存在" in ln for ln in _lines(out, "FAIL")), out
        assert env.calls["milvus_open"] == 0 and env.calls["milvus_close"] == 0, env.calls
        assert not os.path.exists(env.lite), "不该凭空建出 Lite 目录"

    # 6. --skip-*：对应的连接一次都不建，输出 SKIP；其余照做
    for flag, key, label in (
        ("--skip-mysql", "mysql", "MySQL"),
        ("--skip-neo4j", "neo4j", "Neo4j"),
        ("--skip-milvus", "milvus_open", "Milvus"),
    ):
        with VerifyEnv() as env:
            rc, out = env.run([flag])
            assert rc == 0, out
            assert env.calls[key] == 0, f"{flag} 不该建连接: {env.calls}"
            assert any(label in ln for ln in _lines(out, "SKIP")), out
            assert sum(1 for k, c in env.calls.items() if c and k != "milvus_close") == 2, env.calls
    with VerifyEnv() as env:
        rc, out = env.run(["--skip-mysql", "--skip-neo4j", "--skip-milvus"])
        assert rc == 0 and len(_lines(out, "SKIP")) == 3 and sum(env.calls.values()) == 0, (rc, out, env.calls)

    # 7. --no-compare：不比快照（数量不同不算失败），但 work.jsonl 互相印证与只读账号检查照做
    with VerifyEnv() as env:
        env.conn.counts["actresses"] = 70
        env.driver.answers = [("MATCH (n) RETURN", 380)] + [a for a in _SNAPSHOT_NEO4J if a[0] != "MATCH (n) RETURN"]
        env.client.collections[env.names["knowledge"]] = 160
        rc, out = env.run(["--no-compare"])
        assert rc == 0, out
        assert "MySQL actresses: 70（未和快照比较）" in out and "--no-compare" in out, out
    with VerifyEnv() as env:
        env.conn.counts["works"] = 98
        rc, out = env.run(["--no-compare"])
        assert rc == 1 and any(
            "MySQL works 与 work.jsonl 有效行数不一致" in ln and "98" in ln and "99" in ln for ln in _lines(out, "FAIL")
        ), out
    with VerifyEnv() as env:
        env.conn.grants = ["GRANT SELECT, UPDATE ON `av_db`.* TO `u`@`%`"]
        rc, out = env.run(["--no-compare"])
        assert rc == 1 and "不是只读" in out, out

    # 8. 与 work.jsonl 互相印证（不随使用变化，没有 --no-compare 也一样）：三处各自不一致就各自 FAIL
    with VerifyEnv(work_rows=98) as env:
        env.conn.counts["works"] = 99
        rc, out = env.run(["--no-compare"])
        fails = _lines(out, "FAIL")
        assert rc == 1 and len(fails) == 3, out
        assert (
            any("MySQL works" in ln for ln in fails)
            and any("Neo4j Work" in ln for ln in fails)
            and any("av_works" in ln for ln in fails)
        ), out

    # 9. memory 两个集合数量不同只是 INFO
    with VerifyEnv() as env:
        env.client.collections[env.names["user_memory"]] = 5
        env.client.collections[env.names["user_memory_v2"]] = 7
        rc, out = env.run()
        assert rc == 0, out
        infos = _lines(out, "INFO")
        assert any(f"Milvus {env.names['user_memory']}: 实际 5，期望 2" in ln for ln in infos), out
        assert any(f"Milvus {env.names['user_memory_v2']}: 实际 7，期望 2" in ln for ln in infos), out

    # 10. 知识库元数据里有找不到的文件：FAIL，列出例子（只打印元数据里的相对路径）
    with VerifyEnv() as env:
        env.client.rows.append({"source_path": "source\\不存在的文章.md", "image_path": "C:\\Users\\x\\img.png"})
        rc, out = env.run()
        assert rc == 1, out
        line = [ln for ln in _lines(out, "FAIL") if "知识库元数据路径" in ln][0]
        assert "2 个在 DATA_DIR 下找不到文件" in line and "source\\不存在的文章.md" in line and env.data not in line, (
            line
        )

    # 11. 期望值文件读不了：FAIL，但其余检查照做；--no-compare 时不读它
    with VerifyEnv() as env:
        rc, out = env.run(["--expected", os.path.join(env.tmp, "nope.json")])
        assert rc == 1 and any("期望数量文件读不了" in ln for ln in _lines(out, "FAIL")), out
        assert "MySQL works: 99（未和快照比较）" in out, "读不了期望值时仍应做其余检查"
        rc, out = env.run(["--no-compare", "--expected", os.path.join(env.tmp, "nope.json")])
        assert rc == 0, out

    # 12. 连接失败路径：报错信息只有类名加截断后的信息，密码被抹掉（每个后端各一遍）
    with VerifyEnv() as env:
        long_tail = "y" * 400
        rc, out = env.run(
            mysql=RuntimeError(f"Access denied using password {SENT_MYSQL} {long_tail}"),
            neo4j=RuntimeError(f"Unauthorized {SENT_NEO4J} {long_tail}"),
            milvus=RuntimeError(f"lock held {SENT_NEO4J}"),
        )
        assert rc == 1 and "MySQL: 连接失败" in out and "Neo4j: 连接失败" in out and "Milvus: 打不开" in out, out
        for ln in out.splitlines():
            assert len(ln) < 330, f"一行输出过长（异常信息应截断到 200 字符）: {len(ln)}"
        assert "***" in out

    # 汇总：所有输出（含失败路径与重建脚本的）都不含哨兵密码
    assert ALL_OUTPUTS, "应当收集到输出"
    for out in ALL_OUTPUTS:
        assert SENT_NEO4J not in out and SENT_MYSQL not in out, "输出里出现了密码"


# ───────────────────────── D6 静态检查 ─────────────────────────


def _function_source(path, name):
    src = Path(path).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node, ast.get_source_segment(src, node)
    raise AssertionError(f"{path} 里没有函数 {name}")


def test_d6_static():
    builder_path = ROOT / "app" / "knowledge" / "media" / "builder.py"
    rebuild_path = ROOT / "scripts" / "rebuild_av_graph.py"
    verify_path = ROOT / "scripts" / "verify_cloud_data.py"

    # 1. 新代码里没有破坏性关键字（大小写都算）
    sources = {
        "builder.compute_graph_weights": _function_source(builder_path, "compute_graph_weights")[1],
        "builder.rebuild_graph_from_file": _function_source(builder_path, "rebuild_graph_from_file")[1],
        "scripts/rebuild_av_graph.py": rebuild_path.read_text(encoding="utf-8"),
        "scripts/verify_cloud_data.py": verify_path.read_text(encoding="utf-8"),
    }
    for name, text in sources.items():
        low = text.lower()
        for word in _FORBIDDEN:
            assert word not in low, f"{name} 里不该出现 {word!r}"
        assert "os.remove" not in low

    # 2. 重建函数不引用 get_client / MediaDataBuilder(...) / models，也不碰 BM25 与嵌入
    node, text = _function_source(builder_path, "rebuild_graph_from_file")
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
    }
    for banned in (
        "get_client",
        "models",
        "av_bm25_ef",
        "av_embeddings",
        "bm25_ef",
        "client",
        "insert",
        "AV_BM25_MODEL_PATH",
        "BM25_MODEL_PATH",
    ):
        assert banned not in names, f"rebuild_graph_from_file 不该引用 {banned}"
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            assert n.func.id != "MediaDataBuilder", "不该构造 MediaDataBuilder"
    doc = (
        node.body[0].value
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
        else None
    )
    for n in ast.walk(node):
        if (
            isinstance(n, ast.Constant) and isinstance(n.value, str) and n is not doc
        ):  # 文档字符串里解释“不碰 Milvus”不算
            assert "bm25" not in n.value.lower() and "milvus" not in n.value.lower(), (
                f"重建函数里不该出现的字符串: {n.value[:40]!r}"
            )

    # 3. 重建脚本没有清库类选项
    rebuild_text = sources["scripts/rebuild_av_graph.py"]
    assert "--wipe" not in rebuild_text and "--force" not in rebuild_text

    # 4. 两个脚本的 --help：退出码 0，而且没有为此 import 重依赖
    env = dict(os.environ)
    for k in _PLACEHOLDER_KEYS:
        env[k] = "dummy"
    env.update(
        {"MODAL_DISABLED": "true", "SCHEDULER_ENABLED": "false", "DEPLOY_MODE": "desktop", "PYTHONIOENCODING": "utf-8"}
    )
    probe = (
        "import runpy, sys\n"
        "script = sys.argv[1]\n"
        "sys.argv = [script, '--help']\n"
        "try:\n"
        "    runpy.run_path(script, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    print('EXIT', e.code)\n"
        "heavy = [m for m in ('pymysql', 'pymilvus', 'neo4j', 'app.tools.knowledge_tools', 'app.infra.models', 'app.knowledge') if m in sys.modules]\n"
        "print('HEAVY', heavy)\n"
    )
    for path in (rebuild_path, verify_path):
        res = subprocess.run(
            [sys.executable, "-c", probe, str(path)],
            env=env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert res.returncode == 0, f"{path.name} --help 失败:\n{res.stdout}\n{res.stderr}"
        assert "EXIT 0" in res.stdout and "usage" in res.stdout.lower(), res.stdout
        assert "HEAVY []" in res.stdout, f"{path.name} 的 --help 不该 import 重依赖: {res.stdout}"
        direct = subprocess.run(
            [sys.executable, str(path), "--help"],
            env=env,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert direct.returncode == 0 and "usage" in direct.stdout.lower(), (
            f"{path.name} --help 退出码 {direct.returncode}:\n{direct.stderr}"
        )


# ───────────────────────── D7 校验脚本的加固（Lite 路径、空知识库、没有可检查的行） ─────────────────────────

_WIN_MANIFEST = json.dumps(
    {"partitions": {"_default": {"data_files": ["data\\data_000001_000165.parquet"], "delta_files": []}}}, indent=2
)


def _make_lite_unfixed(env):
    """给 VerifyEnv 的 Lite 目录加上两个带 Windows 反斜杠路径的 manifest.json（knowledge 与 av_works）。"""
    for key in ("knowledge", "av_works"):
        _write(os.path.join(env.lite, "collections", env.names[key], "manifest.json"), _WIN_MANIFEST)


def _tree_bytes(root):
    return {
        os.path.relpath(os.path.join(d, f), root): Path(d, f).read_bytes()
        for d, _dirs, files in os.walk(root)
        for f in files
    }


def test_d7_verify_hardening():
    def off_windows():
        return _patched(lite_manifest, host_is_windows=lambda: False)

    # 1. 非 Windows + 没修路径的 Lite：只有一条 FAIL（说明哪些集合、为什么没打开、怎么修），不调用打开入口，不提示锁，其余项照常，退出码 1
    with VerifyEnv() as env, off_windows():
        _make_lite_unfixed(env)
        before = _tree_bytes(env.lite)
        rc, out = env.run()
        assert rc == 1, out
        fails = _lines(out, "FAIL")
        assert len(fails) == 1, out
        line = fails[0]
        for needle in ("没有打开 Lite", env.names["knowledge"], env.names["av_works"], "fix_lite_paths.py", "5b"):
            assert needle in line, f"FAIL 行里应有 {needle!r}: {line}"
        assert "systemctl stop gnk48-bot" not in out and "同一时刻只允许一个进程" not in out, (
            "这不是锁的问题，不该提示停 bot"
        )
        assert env.calls["milvus_open"] == 0 and env.calls["milvus_close"] == 0, env.calls
        assert not env.client.events, "没打开就不该有任何 Milvus 调用"
        assert "MySQL works: 99" in out and "Neo4j 节点: 381" in out, "其余检查项要照常运行"
        assert _tree_bytes(env.lite) == before, "校验脚本只读，不碰 Lite 目录"

        # 1b. --skip-milvus 时不扫描、不报错
        rc, out = env.run(["--skip-milvus"])
        assert rc == 0 and not _lines(out, "FAIL"), out

    # 2. Windows 上不扫描：同样的目录照常打开（Windows 上的 Lite 本来就是反斜杠写法）
    with VerifyEnv() as env, _patched(lite_manifest, host_is_windows=lambda: True):
        _make_lite_unfixed(env)
        rc, out = env.run()
        assert rc == 0 and env.calls["milvus_open"] == 1, (rc, out, env.calls)

    # 3. 没有反斜杠路径的 Lite（修好之后）：照常打开
    with VerifyEnv() as env, off_windows():
        for key in ("knowledge", "av_works"):
            _write(
                os.path.join(env.lite, "collections", env.names[key], "manifest.json"),
                _WIN_MANIFEST.replace("\\\\", "/"),
            )
        rc, out = env.run()
        assert rc == 0 and env.calls["milvus_open"] == 1, (rc, out, env.calls)

    # 4. 打开入口（get_client 的守卫）自己抛出 LiteManifestError：同样的提示，不带锁的说明
    with VerifyEnv() as env, off_windows():
        rc, out = env.run(milvus=lite_manifest.LiteManifestError("守卫拒绝了：先看第 5b 节"))
        assert rc == 1 and env.calls["milvus_open"] == 1, out
        line = _lines(out, "FAIL")[0]
        assert "没有打开 Lite" in line and "守卫拒绝了" in line, out
        assert "systemctl stop gnk48-bot" not in out, "不是锁的问题，不该提示停 bot"
        assert len(_lines(out, "FAIL")) == 1, out

    # 5. 知识库 0 条：即使不比快照（--no-compare）也判 FAIL，并指向路径修复
    with VerifyEnv() as env:
        env.client.collections[env.names["knowledge"]] = 0
        rc, out = env.run(["--no-compare"])
        assert rc == 1, out
        fails = [ln for ln in _lines(out, "FAIL") if "knowledge" in ln]
        assert len(fails) == 1 and "迁移后的知识库不该是空的" in fails[0] and "5b" in fails[0], out
        # 5b. 比较快照时同样是一条 FAIL（0 与快照不一致），不重复出两条
        rc, out = env.run()
        fails = [ln for ln in _lines(out, "FAIL") if f"Milvus {env.names['knowledge']}" in ln]
        assert rc == 1 and len(fails) == 1 and "实际 0" in fails[0] and "迁移后的知识库不该是空的" in fails[0], out
    # 5c. 不是 0：输出照旧；memory 集合为 0 不判 FAIL（会随使用变化）
    with VerifyEnv() as env:
        env.client.collections[env.names["user_memory"]] = 0
        rc, out = env.run(["--no-compare"])
        assert rc == 0 and f"Milvus {env.names['knowledge']}: 165" in out and not _lines(out, "FAIL"), out

    # 6. 没有可检查的行：知识库元数据路径一项不能报 PASS（读到 0 行，或者读到的行里都没有路径），记 INFO
    for rows in ([], [{"source_path": "", "image_path": ""}]):
        with VerifyEnv() as env:
            env.client.rows = rows
            rc, out = env.run()
            assert rc == 0, out
            assert not [ln for ln in _lines(out, "PASS") if "知识库元数据路径" in ln], (
                f"没有可检查的行时不该 PASS:\n{out}"
            )
            assert [ln for ln in _lines(out, "INFO") if "知识库元数据路径" in ln and "没有可检查的行" in ln], out


SCENARIOS = [
    ("D1 权重", test_d1_weights),
    ("D2 重建行为", test_d2_rebuild_behavior),
    ("D3 只写 Neo4j", test_d3_neo4j_only),
    ("D4 校验脚本的纯函数", test_d4_verify_pure_functions),
    ("D5 校验脚本的流程（假后端）", test_d5_verify_flow),
    ("D6 静态检查", test_d6_static),
    ("D7 校验脚本的加固", test_d7_verify_hardening),
]


def main():
    print("=" * 70)
    print("开始运行云端数据工具（图谱重建与数据校验）离线冒烟测试...")
    print("=" * 70)
    passed = failed = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
