"""工具层（app/tools）改成 logging 之后的级别与内容（原生 pytest，共享道；Phase 6 Commit B）。

不连 Milvus / 沙箱 / MySQL / 浏览器：依赖换成假的。记录直接用挂在 app.tools 上的 handler 收（不用 caplog，理由见 test_services_logging.py）。

  1  每一处日志调用的级别与是否带栈（按源码 AST 钉住）：与回调重复的 [Tool Call: …]、Query Transform、stdout 预览、带正文的 Reranked context 是 DEBUG；
     RAG 最终摘要是 INFO；权限拒绝与数据异常是 WARNING；失败后返回错误的是 ERROR（故意脱敏的 schedule_tools 不带栈）
  2  行为：rag 的检索失败 / 低于阈值 / 正常返回 / 查询改写；沙箱未预期异常；av_graph_rag 失败；schedule_tools 存储失败；
     execute_sql / get_current_time 的 Tool Call；BrowserAgent 工具无请求上下文被拒
  3  日志文本不以换行开头；这些文件里不再有 print / traceback
"""

import ast
import logging
from pathlib import Path

import pytest

from app import config
from app.tools import browser_tools, code_tools, knowledge_tools, media_tools, schedule_tools, sql_tools

TOOLS_DIR = Path(__file__).resolve().parent.parent / "app" / "tools"
FILES = (
    "knowledge_tools.py",
    "code_tools.py",
    "media_tools.py",
    "schedule_tools.py",
    "browser_tools.py",
    "markitdown_tool.py",
    "sql_tools.py",
)
LEAK_MARK = "do-not-log-this-detail"

# (文件, 日志文本里的片段, logger 方法, 是否带 exc_info)；片段在该文件里必须恰好命中一处日志调用
EXPECTED = [
    ("knowledge_tools.py", "不是相对路径", "warning", False),
    ("knowledge_tools.py", "越出了数据目录", "warning", False),
    ("knowledge_tools.py", "Failed to read full summary", "warning", True),
    ("knowledge_tools.py", "[Tool Call: rag]", "debug", False),
    ("knowledge_tools.py", "[Query Transform]", "debug", False),
    ("knowledge_tools.py", "HyDE Document", "debug", False),
    ("knowledge_tools.py", "Step-Back Query", "debug", False),
    ("knowledge_tools.py", "Alt Query", "debug", False),
    ("knowledge_tools.py", "No relevant context found", "info", False),
    ("knowledge_tools.py", "[RAG Rerank]", "info", False),
    ("knowledge_tools.py", "低于阈值", "info", False),
    ("knowledge_tools.py", "context (Multimodal", "info", False),
    ("knowledge_tools.py", "context: {context", "debug", False),
    ("knowledge_tools.py", "Search failed", "exception", False),
    ("knowledge_tools.py", "[Tool Call: get_current_time]", "debug", False),
    ("knowledge_tools.py", "[Tool Call: web_search]", "debug", False),
    ("code_tools.py", "[Tool Call: execute_python_code]", "debug", False),
    ("code_tools.py", "沙箱执行遇到未预期异常", "exception", False),
    ("code_tools.py", "stdout:", "debug", False),
    ("code_tools.py", "stderr:", "debug", False),
    ("code_tools.py", "images:", "debug", False),
    ("media_tools.py", "[Tool Call: av_graph_rag]", "debug", False),
    ("media_tools.py", "av_graph_rag 检索失败", "exception", False),
    ("schedule_tools.py", "[schedule_tools] {action}失败", "error", False),
    ("schedule_tools.py", "记录首次提示失败", "warning", False),
    ("schedule_tools.py", "[Tool Call: create_scheduled_task]", "debug", False),
    ("schedule_tools.py", "[Tool Call: list_scheduled_tasks]", "debug", False),
    ("schedule_tools.py", "[Tool Call: cancel_scheduled_task]", "debug", False),
    ("browser_tools.py", "已拒绝（用户", "warning", False),
    ("markitdown_tool.py", "已拒绝（用户", "warning", False),
    ("sql_tools.py", "[Tool Call: execute_sql]", "debug", False),
]


def _logger_calls(name: str) -> list[ast.Call]:
    tree = ast.parse((TOOLS_DIR / name).read_text(encoding="utf-8"))
    return [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "logger"
        and n.args
    ]


@pytest.mark.parametrize(("name", "needle", "method", "exc"), EXPECTED, ids=[f"{e[0]}:{e[1]}" for e in EXPECTED])
def test_level_and_traceback_of_each_call(name, needle, method, exc):
    hits = [c for c in _logger_calls(name) if needle in ast.unparse(c.args[0])]
    assert len(hits) == 1, (name, needle, [ast.unparse(c) for c in hits])
    call = hits[0]
    assert call.func.attr == method, (needle, call.func.attr)
    assert any(k.arg == "exc_info" for k in call.keywords) == exc, needle


def test_every_logger_call_is_pinned():
    for name in FILES:
        pinned = [e for e in EXPECTED if e[0] == name]
        assert len(_logger_calls(name)) == len(pinned), name


# ── 2 行为 ──


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def rows(self, name: str) -> list[tuple[int, str, bool]]:
        return [(r.levelno, r.getMessage(), r.exc_info is not None) for r in self.records if r.name == name]


@pytest.fixture
def logs():
    handler = _ListHandler()
    target = logging.getLogger("app.tools")
    target.addHandler(handler)
    yield handler
    target.removeHandler(handler)


def _boom(*a, **k):
    raise RuntimeError("boom")


KT = "app.tools.knowledge_tools"
HIT = {"id": 1, "entity": {"text": "t", "source_path": "", "chunk_id": "c1", "content_type": "text", "image_path": ""}}


@pytest.fixture
def rag_env(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_QUERY_TRANSFORM", False, raising=False)
    monkeypatch.setattr(config, "RAG_MIN_RERANK_SCORE", 0.5)
    monkeypatch.setattr(knowledge_tools, "get_client", lambda: object())
    monkeypatch.setattr(knowledge_tools, "execute_hybrid_search", lambda q, c, n: [HIT])
    return monkeypatch


def test_rag_failure_is_an_error_with_traceback(logs, monkeypatch):
    monkeypatch.setattr(knowledge_tools, "get_client", _boom)
    assert knowledge_tools.rag.invoke({"query": "q"}) == "Error searching knowledge base: boom"
    assert logs.rows(KT) == [
        (logging.DEBUG, "[Tool Call: rag] Original Query: q", False),
        (logging.ERROR, "[Tool Error] Search failed: boom", True),
    ]


def test_rag_below_threshold_logs_info_summary(logs, rag_env):
    rag_env.setattr(knowledge_tools, "rerank_candidates", lambda q, c, h, top_k: [(0.01, HIT)])
    assert knowledge_tools.rag.invoke({"query": "q"}) == "No relevant information found in the knowledge base."
    assert logs.rows(KT)[1:] == [
        (logging.INFO, "[RAG Rerank] Top-1 分数: ['0.0100'] (阈值: 0.5)", False),
        (logging.INFO, "[Tool Result] 最高重排分数低于阈值 0.5，判定为无相关知识。", False),
    ]


def test_rag_text_context_is_debug(logs, rag_env):
    rag_env.setattr(knowledge_tools, "rerank_candidates", lambda q, c, h, top_k: [(0.9, HIT)])
    assert knowledge_tools.rag.invoke({"query": "q"}) == "(c1): t"
    assert logs.rows(KT)[-1] == (logging.DEBUG, "[Tool Result] Reranked Top-3 context: (c1): t...", False)


def test_rag_query_transform_is_debug_and_no_hits_is_info(logs, monkeypatch):
    monkeypatch.setattr(config, "ENABLE_QUERY_TRANSFORM", True, raising=False)
    monkeypatch.setattr(knowledge_tools, "get_client", lambda: object())
    monkeypatch.setattr(knowledge_tools, "execute_hybrid_search", lambda q, c, n: [])
    monkeypatch.setattr(knowledge_tools.query_transform, "route_query", lambda q: "hyde")
    monkeypatch.setattr(knowledge_tools.query_transform, "generate_hyde", lambda q: "假设文档")
    knowledge_tools.rag.invoke({"query": "q"})
    assert logs.rows(KT)[1:] == [
        (logging.DEBUG, "--> [Query Transform] Strategy selected: hyde", False),
        (logging.DEBUG, "    - HyDE Document: 假设文档...", False),
        (logging.INFO, "[Tool Result] No relevant context found in Milvus.", False),
    ]


def test_absolute_metadata_path_is_a_plain_warning(logs):
    assert knowledge_tools._data_file("/etc/passwd") == ""
    assert logs.rows(KT) == [
        (logging.WARNING, "[Tool Warn] 知识库元数据里的路径不是相对路径，已忽略: '/etc/passwd'", False)
    ]


def test_get_current_time_call_is_debug(logs):
    knowledge_tools.get_current_time.invoke({"placeholder": "default"})
    assert logs.rows(KT) == [(logging.DEBUG, "[Tool Call: get_current_time]", False)]


def test_sandbox_unexpected_error_is_an_error_with_type_name_only(logs):
    def broken():
        raise RuntimeError(LEAK_MARK)

    out = code_tools._run_code(broken, "print(1)", workspace_hint=False)
    assert out == f"沙箱执行遇到未预期异常：RuntimeError: {LEAK_MARK}", "返回给模型的文本不变"
    assert logs.rows("app.tools.code_tools") == [
        (logging.DEBUG, "[Tool Call: execute_python_code] 代码长度: 8 字符", False),
        (logging.ERROR, "[Tool Error] execute_python_code 沙箱执行遇到未预期异常: RuntimeError", True),
    ]


def test_av_graph_rag_failure_is_an_error_with_type_name_only(logs, monkeypatch):
    def broken():
        raise RuntimeError(LEAK_MARK)

    monkeypatch.setattr(media_tools, "get_media_retriever", broken)
    assert media_tools.av_graph_rag.invoke({"query": "q"}) == f"Error executing AV graph search: {LEAK_MARK}"
    assert logs.rows("app.tools.media_tools") == [
        (logging.DEBUG, "[Tool Call: av_graph_rag] Query: q", False),
        (logging.ERROR, "[Tool Error] av_graph_rag 检索失败: RuntimeError", True),
    ]


def test_schedule_store_error_is_an_error_without_traceback(logs):
    text = schedule_tools._store_error("创建", RuntimeError(LEAK_MARK))
    assert text == "创建失败：定时任务存储暂时不可用，请稍后再试。"
    assert logs.rows("app.tools.schedule_tools") == [(logging.ERROR, "[schedule_tools] 创建失败: RuntimeError", False)]


def test_execute_sql_call_is_debug(logs):
    assert sql_tools.execute_sql.invoke({"sql_query": "DELETE FROM t"}).startswith("Error: Security Check Failed")
    assert logs.rows("app.tools.sql_tools") == [(logging.DEBUG, "[Tool Call: execute_sql] SQL: DELETE FROM t", False)]


async def test_browser_action_refusal_is_a_plain_warning(logs):
    out = await browser_tools.execute_complex_browser_action.ainvoke({"instruction": "点一下"})
    assert out == "Error: execute_complex_browser_action 仅管理员可用，已拒绝执行。"
    [(level, message, exc)] = logs.rows("app.tools.browser_tools")
    assert (level, exc) == (logging.WARNING, False)
    assert message.startswith("🚫 [execute_complex_browser_action] 已拒绝（用户 无请求上下文）: ")


# ── 3 文本与残留 ──


@pytest.mark.parametrize("name", FILES)
def test_no_message_starts_with_a_newline(name):
    for call in _logger_calls(name):
        first = call.args[0]
        head = first.values[0] if isinstance(first, ast.JoinedStr) and first.values else first
        if isinstance(head, ast.Constant) and isinstance(head.value, str):
            assert not head.value.startswith("\n"), (name, ast.unparse(call))


@pytest.mark.parametrize("name", FILES)
def test_no_print_left(name):
    source = (TOOLS_DIR / name).read_text(encoding="utf-8")
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    assert not any(isinstance(n.func, ast.Name) and n.func.id == "print" for n in calls), name
    assert "traceback" not in source, name
