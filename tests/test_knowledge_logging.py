"""知识库模块（app/knowledge）改成 logging 之后的级别与内容（原生 pytest，共享道；Phase 6 Commit A）。

不连 Milvus / Neo4j / 模型：依赖换成假的。记录直接用挂在 app.knowledge 上的 handler 收（不用 caplog，理由见 test_services_logging.py）。

  1  可预期的环境问题（Neo4j 未启动、Reranker 不可用）是 WARNING，不带栈，保留原文里的 {e}
  2  失败后放弃的点是 ERROR + 栈：知识库 / 专有媒体库初始化失败、单个文件处理失败、生成 summary 失败
  3  意外异常后降级继续的是 WARNING + 栈：Query Router 出错、关闭 Neo4j driver 异常（两处）
  4  逐文件明细是 DEBUG；初始化 / 加载是 INFO；配置或数据缺失是 WARNING
  5  这五个文件里不再有 print / traceback
"""

import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import config
from app.infra import models
from app.knowledge import knowledge_base, loader, query_transform, search
from app.knowledge.media import builder

KNOWLEDGE = Path(__file__).resolve().parent.parent / "app" / "knowledge"
FILES = ("knowledge_base.py", "loader.py", "media/builder.py", "query_transform.py", "search.py")


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def of(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if r.name == name]


@pytest.fixture
def logs():
    handler = _ListHandler()
    target = logging.getLogger("app.knowledge")
    target.addHandler(handler)
    yield handler
    target.removeHandler(handler)


def _one(handler, name: str) -> logging.LogRecord:
    [rec] = handler.of(name)
    return rec


def _boom(*a, **k):
    raise RuntimeError("boom")


# ── 1 可预期的环境问题 ──


def test_reranker_unavailable_is_a_warning_without_traceback(logs, monkeypatch):
    class Reranker:
        def predict(self, pairs):
            raise models.RerankerUnavailable("Connection refused")

    monkeypatch.setattr(
        search, "models", SimpleNamespace(reranker=Reranker(), RerankerUnavailable=models.RerankerUnavailable)
    )
    assert search.rerank_candidates("q", ["a", "b"], ["h1", "h2"], top_k=1) == [(None, "h1")]
    rec = _one(logs, "app.knowledge.search")
    assert (rec.levelno, rec.exc_info) == (logging.WARNING, None)
    assert rec.getMessage() == "⚠️ 警告：Reranker 服务不可用 (Connection refused)，退回输入顺序。"


def test_neo4j_constraint_failure_is_a_warning_without_traceback(logs):
    class Driver:
        def session(self):
            raise RuntimeError("Couldn't connect to localhost:7687")

    builder.ensure_graph_schema(Driver())
    rec = _one(logs, "app.knowledge.media.builder")
    assert (rec.levelno, rec.exc_info) == (logging.WARNING, None)
    assert rec.getMessage() == "⚠️ 警告：Neo4j 约束创建失败或服务不可用 (非致命): Couldn't connect to localhost:7687"


# ── 2 失败后放弃：ERROR + 栈 ──


def _error_with_trace(rec: logging.LogRecord, message: str) -> None:
    assert rec.levelno == logging.ERROR and rec.exc_info and str(rec.exc_info[1]) == "boom"
    assert rec.getMessage() == message


def test_knowledge_base_init_failure_is_an_error_with_traceback(logs, monkeypatch):
    monkeypatch.setattr(config, "REFRESH_COLLECTION", False, raising=False)
    monkeypatch.setattr(knowledge_base, "get_client", _boom)
    assert knowledge_base.init_knowledge_base("/nowhere") is None
    _error_with_trace(_one(logs, "app.knowledge.knowledge_base"), "❌ [初始化失败]: boom")


def test_media_init_failure_is_an_error_with_traceback(logs, monkeypatch):
    monkeypatch.setattr(builder, "MediaDataBuilder", _boom)
    builder.init_av_graph_rag()
    _error_with_trace(_one(logs, "app.knowledge.media.builder"), "❌ [专有媒体库初始化失败]: boom")


def test_single_file_failure_is_an_error_with_traceback(logs, monkeypatch, tmp_path):
    (tmp_path / "a.md").write_text("# t\nx", encoding="utf-8")

    class Splitter:
        def __init__(self, **kw):
            pass

        def split_text(self, text):
            raise RuntimeError("boom")

    monkeypatch.setattr(loader, "process_pdfs_and_images", lambda *a, **k: set())
    monkeypatch.setattr(loader, "MarkdownHeaderTextSplitter", Splitter)
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path))
    assert loader.load_and_split_markdown(data_dir=str(tmp_path)) == []
    path = os.path.join(str(tmp_path), "a.md")
    _error_with_trace(_one(logs, "app.knowledge.loader"), f"Error processing file {path}: boom")


def test_vlm_summary_failure_is_an_error_and_per_file_steps_are_debug(logs, monkeypatch, tmp_path):
    src, img, summ = tmp_path / "src", tmp_path / "img", tmp_path / "sum"
    src.mkdir()
    (src / "p.png").write_bytes(b"png-bytes")
    monkeypatch.setattr(config, "PIPELINE_IMAGES_DIR", str(img))
    monkeypatch.setattr(config, "PIPELINE_SUMMARIES_DIR", str(summ))
    monkeypatch.setattr(loader, "compress_image_to_base64", lambda path: "eA==")
    monkeypatch.setattr(loader, "models", SimpleNamespace(ingestion_vlm=SimpleNamespace(invoke=_boom)))
    loader.process_pdfs_and_images(str(src))
    recs = logs.of("app.knowledge.loader")
    assert [r.levelno for r in recs] == [logging.DEBUG, logging.DEBUG, logging.ERROR]
    assert recs[0].getMessage().startswith("Copied image to ")
    assert recs[1].getMessage().startswith("Generating VLM summary for ")
    assert recs[2].getMessage().startswith("❌ Failed to generate summary for ") and recs[2].getMessage().endswith(
        ": boom"
    )
    assert recs[2].exc_info and str(recs[2].exc_info[1]) == "boom"


# ── 3 意外异常后降级：WARNING + 栈 ──


def test_query_router_error_is_a_warning_with_traceback(logs, monkeypatch):
    monkeypatch.setattr(query_transform, "models", SimpleNamespace(utility_llm=SimpleNamespace(invoke=_boom)))
    assert query_transform.route_query("q") == "none"
    rec = _one(logs, "app.knowledge.query_transform")
    assert rec.levelno == logging.WARNING and rec.exc_info and rec.getMessage() == "[Query Router Error] boom"


def test_neo4j_driver_close_failure_is_a_warning_with_traceback(logs):
    b = builder.MediaDataBuilder.__new__(builder.MediaDataBuilder)
    b.neo4j_driver = SimpleNamespace(close=_boom)
    b.close()
    assert b.neo4j_driver is None
    rec = _one(logs, "app.knowledge.media.builder")
    assert rec.levelno == logging.WARNING and rec.exc_info and rec.getMessage() == "关闭 Neo4j driver 异常: boom"


def test_both_neo4j_close_warnings_carry_exc_info():
    tree = ast.parse((KNOWLEDGE / "media" / "builder.py").read_text(encoding="utf-8"))
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "warning"
        and n.args
        and "关闭 Neo4j driver 异常" in ast.unparse(n.args[0])
    ]
    assert len(calls) == 2 and all(any(k.arg == "exc_info" for k in c.keywords) for c in calls)


# ── 4 初始化 / 加载 INFO，数据缺失 WARNING ──


def test_empty_knowledge_dir_logs_info_then_warning(logs, monkeypatch, tmp_path):
    client = SimpleNamespace(has_collection=lambda name: True, load_collection=lambda **k: None, query=lambda **k: [])
    monkeypatch.setattr(config, "REFRESH_COLLECTION", False, raising=False)
    monkeypatch.setattr(knowledge_base, "get_client", lambda: client)
    monkeypatch.setattr(knowledge_base.data_loader, "load_and_split_markdown", lambda **k: [])
    knowledge_base.init_knowledge_base(str(tmp_path))
    recs = logs.of("app.knowledge.knowledge_base")
    assert [(r.levelno, r.getMessage(), r.exc_info) for r in recs] == [
        (logging.INFO, f"--- [加载] 知识库为空，准备从 {tmp_path} 目录递归挂载知识 ---", None),
        (logging.WARNING, f"⚠️ 警告：{tmp_path} 目录下未找到有效的 Markdown 文档。", None),
    ]


# ── 5 不再有 print ──


@pytest.mark.parametrize("name", FILES)
def test_no_print_left(name):
    source = (KNOWLEDGE / name).read_text(encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "print" for n in calls), name
    assert "traceback" not in source, name
