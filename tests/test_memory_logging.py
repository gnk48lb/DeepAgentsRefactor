"""记忆模块（app/memory）改成 logging 之后的级别与内容（原生 pytest，共享道）。
不连 Milvus（milvus-lite 不支持 Windows）：store.get_client 换成内存里的假 client，embedding 换成固定向量；
用 caplog 收记录（测试里临时打开 app 的 propagate）。

  1  store：ADD / UPDATE / DELETE / RESTORE 成功各一条 INFO，文本与改动前一致（只去掉 ANSI）；各种"丢弃"是 INFO
  2  store：逐候选打分（采用 / 丢弃）是 DEBUG，不是 INFO
  3  store：失败后返回空 / False / None / 0 的 8 处是 ERROR 且带 exc_info，返回值不变
  4  store：「记忆更新失败，已回滚」是 WARNING、不带 exc_info（异常照常上抛，由 extractor 外层记 ERROR）
  5  store：吞掉异常后继续执行的 WARNING 带 exc_info（集合枚举失败、清空记忆异常、迁移清理残留跳过）；
     不是异常的 WARNING（旧记忆不合规置为 deleted）不带；初始化 / 清理 / 迁移 / 物理清除是 INFO
  6  任何记录里都没有 ANSI 转义
  7  extractor：结构化解析失败是 WARNING 带 exc_info；阶段 1 / 2 的 fail-closed 是 WARNING（不带）；消息过长跳过是 INFO；
     护栏拦截 / 提取完成未发现 / 无候选撤回丢弃 / 对账 NONE 是 INFO；后台兜底是 ERROR 带 exc_info；
     UPDATE 回滚时整条链只有一条 ERROR（store 的 WARNING + extractor 外层的 ERROR）
  8  extractor 的两条 INFO 摘要：阶段 1 护栏放行 N 条事实、M 条撤回；阶段 2 对账计划 ADD / UPDATE / DELETE / NONE 计数；
     整条链「护栏拦截 → 阶段1 摘要 → 阶段2 计划 → 写入」按顺序出现
"""

import logging
import re
from types import SimpleNamespace

import pytest

from app import config
from app.infra import models
from app.memory import extractor, store
from app.memory.extractor import (
    ExtractionResult,
    FactStatement,
    ReconcileAction,
    ReconcileResult,
    RetractionStatement,
)

OWNER = "owner"
_CLAUSE = re.compile(r'^(\w+) (==|>=) ("[^"]*"|-?\d+)$')


# ── 假 Milvus client：只实现 store 用到的那几个方法与过滤表达式 ──


class _Builder:
    """create_schema / prepare_index_params 的返回值：add_field / add_index 什么都不做。"""

    def add_field(self, **kw):
        pass

    def add_index(self, **kw):
        pass


def _match(row: dict, expr: str | None) -> bool:
    if not expr:
        return True
    for clause in expr.split(" and "):
        m = _CLAUSE.match(clause.strip())
        assert m, f"假 client 不认识的过滤表达式: {expr}"
        field, op, raw = m.groups()
        want = raw[1:-1] if raw.startswith('"') else int(raw)
        got = row.get(field)
        if op == "==" and got != want:
            return False
        if op == ">=" and (got is None or got < want):
            return False
    return True


class FakeClient:
    def __init__(self) -> None:
        self.rows: dict[str, dict[int, dict]] = {}
        self.fail: set[str] = set()  # 这些方法被调用时抛 RuntimeError
        self.scores: dict[str, float] = {}  # search 时每条文本的相似度

    def _maybe_fail(self, op: str) -> None:
        if op in self.fail:
            raise RuntimeError(f"fake {op} failed")

    def has_collection(self, name):
        self._maybe_fail("has_collection")
        return name in self.rows

    def load_collection(self, collection_name):
        pass

    def list_collections(self):
        self._maybe_fail("list_collections")
        return list(self.rows)

    def create_schema(self, **kw):
        return _Builder()

    def prepare_index_params(self):
        return _Builder()

    def create_collection(self, collection_name, **kw):
        self.rows.setdefault(collection_name, {})

    def flush(self, name):
        pass

    def insert(self, collection_name, data):
        self._maybe_fail("insert")
        for row in data:
            self.rows[collection_name][row["id"]] = dict(row)

    def upsert(self, collection_name, data, partial_update=False):
        self._maybe_fail("upsert")
        for row in data:
            self.rows[collection_name].setdefault(row["id"], {}).update(row)

    def delete(self, collection_name, filter=None, pks=None):
        self._maybe_fail("delete")
        coll = self.rows[collection_name]
        doomed = [i for i, r in coll.items() if (pks is not None and i in pks) or (pks is None and _match(r, filter))]
        for i in doomed:
            del coll[i]

    def query(self, collection_name, filter=None, output_fields=None, limit=None, offset=0):
        self._maybe_fail("query")
        hits = [r for _, r in sorted(self.rows[collection_name].items()) if _match(r, filter)]
        hits = hits[offset:] if limit is None else hits[offset : offset + limit]
        return [{k: r.get(k) for k in output_fields} if output_fields else dict(r) for r in hits]

    def search(self, collection_name, data, filter=None, limit=10, output_fields=None, search_params=None):
        self._maybe_fail("search")
        rows = [r for r in self.rows[collection_name].values() if _match(r, filter)]
        hits = [
            {"id": r["id"], "distance": self.scores.get(r["text"], 0.0), "entity": {"text": r["text"]}} for r in rows
        ]
        return [sorted(hits, key=lambda h: h["distance"], reverse=True)[:limit]]


class _Embeddings:
    def embed_query(self, text):
        return [0.0] * 4


# ── 夹具与辅助 ──


@pytest.fixture
def fake(monkeypatch, tmp_path):
    client = FakeClient()
    client.rows[store.collection_name(OWNER)] = {}
    monkeypatch.setattr(store, "get_client", lambda: client)
    monkeypatch.setitem(models._cache, "embeddings", _Embeddings())
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(config, "CLEAR_MEMORY_ON_STARTUP", False, raising=False)
    return client


@pytest.fixture
def logs(caplog, monkeypatch):
    """项目 logger 在测试里 propagate=False（测试支撑 handler 直接打到 stdout），这里临时打开，让 caplog 收得到。"""
    monkeypatch.setattr(logging.getLogger("app"), "propagate", True)
    caplog.set_level(logging.DEBUG, logger="app.memory")
    return caplog


def records_of(caplog, name: str = "app.memory.store") -> list[logging.LogRecord]:
    recs = [r for r in caplog.records if r.name == name]
    for r in recs:
        assert "\x1b" not in r.getMessage(), r.getMessage()
    return recs


def at(recs, level: int) -> list[logging.LogRecord]:
    return [r for r in recs if r.levelno == level]


def add_owner_row(client, mem_id: int, text: str, status: str = "active") -> None:
    client.rows[store.collection_name(OWNER)][mem_id] = {"id": mem_id, "text": text, "kind": "fact", "status": status}


# ── 1 写入成功与丢弃 ──


def test_add_update_delete_restore_each_log_one_info(fake, logs):
    old = store.add_memory("用户住在台北", evidence="台北", user_id=OWNER)
    new = store.supersede_memory(old, "用户住在桃园", evidence="桃园", user_id=OWNER)
    assert store.retire_memory(new, evidence="忘掉", user_id=OWNER) is True
    assert store.restore_memory(new, user_id=OWNER) is True

    recs = records_of(logs)
    assert [r.levelno for r in recs] == [logging.INFO] * 4, [(r.levelname, r.getMessage()) for r in recs]
    assert [r.getMessage() for r in recs] == [
        f"🧠 [记忆写入] ADD 成功 (id={old}): 用户住在台北",
        f"🧠 [记忆写入] UPDATE 成功 (old_id={old} -> new_id={new}): 用户住在桃园",
        f"🧠 [记忆写入] DELETE 成功 (id={new}, evidence='忘掉')",
        f"🧠 [记忆写入] RESTORE 成功 (id={new})",
    ]
    assert all(r.exc_info is None for r in recs)


@pytest.mark.parametrize(
    "action, expected_return, label",
    [
        (lambda: store.add_memory("用户住在台北", evidence="台北", user_id=OWNER), None, "ADD 丢弃"),
        (lambda: store.supersede_memory(999, "用户住在桃园", evidence="桃园", user_id=OWNER), None, "UPDATE 丢弃"),
        (lambda: store.supersede_memory(1, "用户住在台北", evidence="台北", user_id=OWNER), None, "UPDATE 丢弃"),
        (lambda: store.retire_memory(999, user_id=OWNER), False, "DELETE 丢弃"),
        (lambda: store.restore_memory(1, user_id=OWNER), False, "RESTORE 丢弃"),
    ],
    ids=["add-duplicate", "update-missing", "update-duplicate", "delete-missing", "restore-not-deleted"],
)
def test_dropped_writes_are_info(fake, logs, action, expected_return, label):
    add_owner_row(fake, 1, "用户住在台北")
    assert action() == expected_return
    (rec,) = records_of(logs)
    assert rec.levelno == logging.INFO and rec.getMessage().startswith(f"🧠 [记忆写入] {label}"), rec.getMessage()


# ── 2 逐候选打分是 DEBUG ──


def test_candidate_scores_are_debug(fake, logs):
    add_owner_row(fake, 1, "用户住在台北")
    add_owner_row(fake, 2, "用户喜欢冰美式")
    fake.scores = {"用户住在台北": 0.9, "用户喜欢冰美式": 0.1}
    assert store.search_memory("我住哪", top_k=3, min_score=0.5, user_id=OWNER) == ["用户住在台北"]
    recs = records_of(logs)
    assert [r.levelno for r in recs] == [logging.DEBUG, logging.DEBUG]
    assert [r.getMessage() for r in recs] == [
        "🧠 [记忆检索] 采用 (score=0.900 ≥ 0.5): 用户住在台北",
        "🧠 [记忆检索] 丢弃 (score=0.100 < 0.5): 用户喜欢冰美式",
    ]


# ── 3 失败：ERROR + exc_info，返回值不变 ──


@pytest.mark.parametrize(
    "action, failing, expected_return, label",
    [
        (lambda: store.init_memory_collection(), "has_collection", None, "记忆集合初始化失败"),
        (lambda: store.search_memory("问", user_id=OWNER), "search", [], "搜索记忆失败"),
        (lambda: store.recall_similar("问", user_id=OWNER), "search", [], "候选记忆召回失败"),
        (lambda: store.add_memory("用户住在台北", evidence="台北", user_id=OWNER), "query", None, "添加记忆失败"),
        (lambda: store.retire_memory(1, user_id=OWNER), "query", False, "删除记忆失败"),
        (lambda: store.restore_memory(1, user_id=OWNER), "query", False, "恢复记忆失败"),
        (lambda: store.list_memories(user_id=OWNER), "query", [], "列出记忆失败"),
        (lambda: store.purge_memories([1], user_id=OWNER), "delete", 0, "物理清除记忆失败"),
    ],
    ids=["init", "search", "recall", "add", "retire", "restore", "list", "purge"],
)
def test_failures_are_error_with_the_exception(fake, logs, action, failing, expected_return, label):
    fake.fail.add(failing)
    assert action() == expected_return
    recs = records_of(logs)
    problems = [r for r in recs if r.levelno >= logging.WARNING]
    assert len(problems) == 1, [(r.levelname, r.getMessage()) for r in problems]
    (rec,) = problems
    assert rec.levelno == logging.ERROR
    assert rec.getMessage() == f"❌ [{label}]: fake {failing} failed"
    assert rec.exc_info is not None and rec.exc_info[0] is RuntimeError


# ── 4 更新失败已回滚：WARNING，不带 exc_info，异常照常上抛 ──


def test_rolled_back_update_is_a_warning_without_traceback_and_still_raises(fake, logs):
    add_owner_row(fake, 1, "用户住在台北")
    fake.fail.add("upsert")
    with pytest.raises(RuntimeError, match="fake upsert failed"):
        store.supersede_memory(1, "用户住在桃园", evidence="桃园", user_id=OWNER)
    assert list(fake.rows[store.collection_name(OWNER)]) == [1], "补偿删除了刚插入的新行"
    recs = records_of(logs)
    assert [(r.levelno, r.getMessage()) for r in recs] == [
        (logging.WARNING, "❌ [记忆更新失败 - 已回滚新行]: fake upsert failed")
    ]
    assert recs[0].exc_info is None


# ── 5 启动：清理模式 / 迁移 ──


def test_clear_on_startup_failures_are_warnings_with_the_exception(fake, logs, monkeypatch):
    monkeypatch.setattr(config, "CLEAR_MEMORY_ON_STARTUP", True, raising=False)
    owner_coll = store.collection_name(OWNER)
    fake.rows[f"{owner_coll}_u_0123456789abcdef"] = {}
    fake.fail.add("delete")
    store.init_memory_collection()
    recs = records_of(logs)
    infos = [r.getMessage() for r in at(recs, logging.INFO)]
    assert len(infos) == 2 and all(m.startswith("--- [清理模式]") for m in infos), infos
    warns = at(recs, logging.WARNING)
    assert [r.getMessage() for r in warns] == ["⚠️ [清空记忆异常]: fake delete failed"] * 2
    assert all(r.exc_info is not None and r.exc_info[0] is RuntimeError for r in warns)
    assert not at(recs, logging.ERROR)


def test_member_enumeration_failure_is_a_warning_with_the_exception(fake, logs, monkeypatch):
    monkeypatch.setattr(config, "CLEAR_MEMORY_ON_STARTUP", True, raising=False)
    fake.fail.add("list_collections")
    store.init_memory_collection()
    (warn,) = at(records_of(logs), logging.WARNING)
    assert warn.getMessage() == "⚠️ [记忆集合枚举失败]: fake list_collections failed"
    assert warn.exc_info is not None and warn.exc_info[0] is RuntimeError


def test_migration_logs_info_and_the_right_warnings(fake, logs):
    old = config.MEMORY_COLLECTION_NAME
    fake.rows[old] = {
        1: {"id": 1, "text": "用户住在台北", "vector": [0.0] * 4},
        2: {"id": 2, "text": "含<尖括号>的旧记忆", "vector": [0.0] * 4},
    }
    fake.fail.add("delete")  # 只影响开头那次"清理残留 legacy 行"
    store.init_memory_collection()
    recs = records_of(logs)
    warns = at(recs, logging.WARNING)
    assert len(warns) == 2, [r.getMessage() for r in warns]
    cleanup, invalid = warns
    assert cleanup.getMessage() == "⚠️ [记忆迁移] 清理残留 legacy 行跳过: fake delete failed"
    assert cleanup.exc_info is not None and cleanup.exc_info[0] is RuntimeError  # 吞掉异常后继续
    assert invalid.getMessage().startswith("⚠️ [记忆迁移] 旧记忆 (id=2) 文本不合规")
    assert invalid.exc_info is None  # 不是异常
    infos = [r.getMessage() for r in at(recs, logging.INFO)]
    assert infos[0].startswith("--- [记忆迁移] 检测到旧集合") and infos[-1].startswith(
        "✅ [记忆迁移完成] 共迁移 2 条记录"
    )
    assert not at(recs, logging.ERROR)


def test_collection_creation_and_purge_are_info(fake, logs):
    member = "MEMBERAAA0001"
    store.add_memory("用户喜欢冰美式", evidence="冰美式", user_id=member)  # member 集合惰性创建
    assert store.purge_memories([1, 2], user_id=OWNER) == 2
    msgs = [(r.levelno, r.getMessage()) for r in records_of(logs)]
    member_coll = store.collection_name(member)
    assert msgs[0] == (logging.INFO, f"--- [初始化] 正在创建长期记忆集合 '{member_coll}' ---")
    assert msgs[1] == (logging.INFO, f"✅ 长期记忆集合 '{member_coll}' 初始化成功！")
    assert msgs[-1] == (logging.INFO, "⚠️ [记忆物理清除] 已物理删除 2 条记录: [1, 2]")


@pytest.mark.parametrize("module", [store, extractor], ids=["store", "extractor"])
def test_source_has_no_print_and_no_ansi(module):
    src = open(module.__file__, encoding="utf-8").read()
    assert "print(" not in src and "\\033" not in src


# ── 7 extractor ──


def memory_records(caplog) -> list[logging.LogRecord]:
    """store 与 extractor 两个 logger 的记录，按发生顺序。"""
    recs = [r for r in caplog.records if r.name in ("app.memory.store", "app.memory.extractor")]
    for r in recs:
        assert "\x1b" not in r.getMessage(), r.getMessage()
    return recs


def script(monkeypatch, *results) -> list:
    """阶段 1 / 阶段 2 的结构化输出依次取 results（None 表示解析失败）；返回剩余队列，便于断言调用次数。"""
    queue = list(results)

    async def fake_invoke(prompt, schema):
        return queue.pop(0)

    monkeypatch.setattr(extractor, "_invoke_structured", fake_invoke)
    return queue


def facts(*pairs) -> ExtractionResult:
    return ExtractionResult(facts=[FactStatement(text=t, evidence=e) for t, e in pairs], retractions=[])


class _UnparseableLLM:
    async def ainvoke(self, prompt, config=None):
        return SimpleNamespace(content="这不是 JSON")


@pytest.fixture
def roomy(monkeypatch):
    monkeypatch.setattr(config, "MEMORY_EXTRACT_MAX_USER_CHARS", 2000)
    monkeypatch.setattr(config, "MEMORY_MAX_STATEMENTS_PER_TURN", 5)


async def test_unparseable_output_is_a_warning_with_the_exception_then_fail_closed(fake, logs, roomy, monkeypatch):
    monkeypatch.setitem(models._cache, "extractor_llm", _UnparseableLLM())
    await extractor.extract_and_store_memory("我住在台北市信义路", user_id=OWNER)
    recs = memory_records(logs)
    parse, closed = at(recs, logging.WARNING)
    assert parse.name == "app.memory.extractor" and parse.getMessage().startswith("⚠️ [结构化解析失败]: ")
    assert parse.exc_info is not None  # 异常在 _invoke_structured 里被吞掉
    assert closed.getMessage() == "--- 🧠 [记忆提取失败]: 阶段1 LLM 解析失败，fail-closed 本轮不记录 ---"
    assert closed.exc_info is None
    assert not at(recs, logging.ERROR) and fake.rows[store.collection_name(OWNER)] == {}


async def test_too_long_message_is_skipped_at_info(fake, logs, monkeypatch):
    monkeypatch.setattr(config, "MEMORY_EXTRACT_MAX_USER_CHARS", 5)
    queue = script(monkeypatch)  # 不该调用 LLM：调了就 pop 空队列 -> 落入兜底 -> ERROR
    await extractor.extract_and_store_memory("这是一段很长的第三方文本", user_id=OWNER)
    (rec,) = memory_records(logs)
    assert rec.levelno == logging.INFO and rec.getMessage().startswith("--- 🧠 [记忆提取跳过]: 用户消息过长 (12 > 5)")
    assert queue == []


async def test_guard_rejections_and_nothing_found_are_info(fake, logs, roomy, monkeypatch):
    script(
        monkeypatch,
        ExtractionResult(
            facts=[FactStatement(text="用户住在台北", evidence="不存在的原话")],
            retractions=[RetractionStatement(text="用户对海鲜过敏", evidence="也不存在")],
        ),
    )
    await extractor.extract_and_store_memory("我住在台北", user_id=OWNER)
    recs = memory_records(logs)
    assert [r.levelno for r in recs] == [logging.INFO] * 3, [(r.levelname, r.getMessage()) for r in recs]
    fact, retraction, done = (r.getMessage() for r in recs)
    assert fact.startswith("🧠 [记忆护栏拦截] fact '用户住在台北' 丢弃: 证据护栏未通过")
    assert retraction.startswith("🧠 [记忆护栏拦截] retraction '用户对海鲜过敏' 丢弃: 证据护栏未通过")
    assert done == "--- 🧠 [记忆提取完成]: 未发现符合条件的长期事实或撤回请求 ---"


async def test_no_candidates_adds_facts_and_drops_retractions_at_info(fake, logs, roomy, monkeypatch):
    script(
        monkeypatch,
        ExtractionResult(
            facts=[FactStatement(text="用户住在台北", evidence="住在台北")],
            retractions=[RetractionStatement(text="用户的电话号码", evidence="忘掉我的电话")],
        ),
    )
    await extractor.extract_and_store_memory("我住在台北，忘掉我的电话", user_id=OWNER)
    msgs = [(r.name, r.levelno, r.getMessage()) for r in memory_records(logs) if r.levelno >= logging.INFO]
    assert ("app.memory.extractor", logging.INFO, "🧠 [记忆对账] 无候选旧记忆，撤回操作丢弃: 用户的电话号码") in msgs
    added = [m for m in msgs if m[0] == "app.memory.store" and "ADD 成功" in m[2]]
    assert len(added) == 1 and added[0][1] == logging.INFO and added[0][2].endswith(": 用户住在台北")
    assert not [m for m in msgs if m[1] >= logging.WARNING]


async def test_stage_two_fail_closed_is_a_warning_and_writes_nothing(fake, logs, roomy, monkeypatch):
    add_owner_row(fake, 1, "用户住在新北")
    script(monkeypatch, facts(("用户住在台北", "住在台北")), None)
    await extractor.extract_and_store_memory("我住在台北", user_id=OWNER)
    recs = memory_records(logs)
    (warn,) = at(recs, logging.WARNING)
    assert warn.getMessage() == "--- 🧠 [记忆对账失败]: 阶段2 LLM 解析失败，fail-closed 本轮不执行写操作 ---"
    assert warn.exc_info is None and not at(recs, logging.ERROR)
    assert list(fake.rows[store.collection_name(OWNER)]) == [1]


async def test_reconcile_none_is_info(fake, logs, roomy, monkeypatch):
    add_owner_row(fake, 1, "用户住在台北")
    script(
        monkeypatch,
        facts(("用户住在台北", "住在台北")),
        ReconcileResult(actions=[ReconcileAction(statement="S1", op="NONE")]),
    )
    await extractor.extract_and_store_memory("我住在台北", user_id=OWNER)
    recs = memory_records(logs)
    nones = [r for r in recs if "对账判定为 NONE" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in nones] == [(logging.INFO, "🧠 [记忆对账] S1 对账判定为 NONE，跳过")]
    assert not [r for r in recs if r.levelno >= logging.WARNING]


async def test_rolled_back_update_counts_as_one_error(fake, logs, roomy, monkeypatch):
    add_owner_row(fake, 1, "用户住在新北")
    fake.fail.add("upsert")
    script(
        monkeypatch,
        facts(("用户住在台北", "住在台北")),
        ReconcileResult(actions=[ReconcileAction(statement="S1", op="UPDATE", target="M1")]),
    )
    await extractor.extract_and_store_memory("我搬家了，现在住在台北", user_id=OWNER)  # fail-closed：不向外抛
    recs = memory_records(logs)
    (warn,) = at(recs, logging.WARNING)
    assert warn.name == "app.memory.store" and warn.exc_info is None
    (err,) = [r for r in recs if r.levelno >= logging.ERROR]
    assert err.name == "app.memory.extractor" and err.getMessage() == "⚠️ [后台记忆处理异常]: fake upsert failed"
    assert err.exc_info is not None and err.exc_info[0] is RuntimeError


async def test_background_failure_is_error_with_the_exception(fake, logs, monkeypatch):
    def boom(text):
        raise ValueError("strip failed")

    monkeypatch.setattr(extractor, "strip_memory_block", boom)
    assert await extractor.extract_and_store_memory("我住在台北", user_id=OWNER) is None
    (rec,) = memory_records(logs)
    assert rec.levelno == logging.ERROR and rec.getMessage() == "⚠️ [后台记忆处理异常]: strip failed"
    assert rec.exc_info is not None and rec.exc_info[0] is ValueError


# ── 8 两条 INFO 摘要 ──


def info_messages(caplog) -> list[str]:
    return [r.getMessage() for r in memory_records(caplog) if r.levelno == logging.INFO]


async def test_stage_one_summary_counts_what_the_guards_let_through(fake, logs, roomy, monkeypatch):
    script(
        monkeypatch,
        ExtractionResult(
            facts=[
                FactStatement(text="用户住在台北", evidence="住在台北"),
                FactStatement(text="用户喜欢冰美式", evidence="冰美式"),
                FactStatement(text="用户是程序员", evidence="原话里没有"),
            ],
            retractions=[RetractionStatement(text="用户的电话号码", evidence="忘掉我的电话")],
        ),
    )
    await extractor.extract_and_store_memory("我住在台北，喜欢冰美式，忘掉我的电话", user_id=OWNER)
    msgs = info_messages(logs)
    summary = "🧠 [记忆提取] 阶段1 护栏放行 2 条事实、1 条撤回（模型产出 3 条事实、1 条撤回）"
    assert msgs.count(summary) == 1, msgs
    i = msgs.index(summary)
    assert msgs[i - 1].startswith("🧠 [记忆护栏拦截] fact '用户是程序员'")  # 护栏之后
    assert all("ADD 成功" not in m for m in msgs[:i]), "摘要在写入之前"
    assert sum("ADD 成功" in m for m in msgs[i:]) == 2


async def test_stage_two_summary_counts_the_validated_plan(fake, logs, roomy, monkeypatch):
    add_owner_row(fake, 1, "用户住在新北")
    add_owner_row(fake, 2, "用户对海鲜过敏")
    script(
        monkeypatch,
        ExtractionResult(
            facts=[
                FactStatement(text="用户住在台北", evidence="住在台北"),
                FactStatement(text="用户喜欢冰美式", evidence="冰美式"),
            ],
            retractions=[RetractionStatement(text="用户对海鲜过敏", evidence="不再对海鲜过敏")],
        ),
        ReconcileResult(
            actions=[
                ReconcileAction(statement="S1", op="UPDATE", target="M1"),
                ReconcileAction(statement="S3", op="DELETE", target="M2"),
                ReconcileAction(statement="S9", op="ADD"),  # 别名不存在：护栏丢弃，不计入
            ]
        ),
    )
    await extractor.extract_and_store_memory("我住在台北，喜欢冰美式，我不再对海鲜过敏", user_id=OWNER)
    msgs = info_messages(logs)
    stage1 = "🧠 [记忆提取] 阶段1 护栏放行 2 条事实、1 条撤回（模型产出 2 条事实、1 条撤回）"
    stage2 = (
        "🧠 [记忆对账] 阶段2 对账计划 ADD 0 / UPDATE 1 / DELETE 1 / NONE 0（3 条陈述、2 条候选，其余 1 条视作 NONE）"
    )
    assert stage1 in msgs and stage2 in msgs, msgs
    i1, i2 = msgs.index(stage1), msgs.index(stage2)
    update = next(i for i, m in enumerate(msgs) if "UPDATE 成功" in m)
    delete = next(i for i, m in enumerate(msgs) if "DELETE 成功" in m)
    assert i1 < i2 < update < delete, msgs  # 提取 → 护栏 → 对账计划 → 写入
    assert not [r for r in memory_records(logs) if r.levelno >= logging.WARNING]
