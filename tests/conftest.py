"""pytest 全局配置。只依赖标准库与 pytest；模块顶层不要 import app.*（环境变量必须先钉好）。"""

import atexit
import inspect
import os
import shutil
import tempfile

import pytest

# 与 smoke_orchestrator.py 一致：本机 .env 里可能有真实 DEPLOY_MODE / SCHEDULER_ENABLED /
# MODAL_* / 模型配置，而 load_dotenv 不覆盖已有环境变量。必须在任何测试模块 import app.config 之前钉死，
# 避免共享道中靠前的测试先导入 app.config 导致后续 smoke_orchestrator 等被污染。
for _k in (
    "GEMINI_API_KEY",
    "SILICON_FLOW_API_KEY",
    "HUGGINGFACEHUB_API_TOKEN",
    "AMAP_API_KEY",
    "MAGPIE_API_KEY",
    "TAVILY_API_KEY",
):
    os.environ[_k] = "dummy"
os.environ["MODAL_DISABLED"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DEPLOY_MODE"] = "desktop"
# 阶段性进度汇报默认开（cloud 下才生效）。旧的 cloud 图装配 / 提示词断言（smoke_cloud_mode 等）的基线是“没有进度”，这里钉成关；
# 进度本身由 test_progress_*.py 用 monkeypatch.setattr(config, "PROGRESS_ENABLED", True) 打开
os.environ["PROGRESS_ENABLED"] = "false"
os.environ["WEB_ENABLED"] = "false"
# 运行时数据一律指到进程私有的临时目录：测试再也不会往真实 storage/、workspace/ 里写东西（审计日志、LLM 指标……）。
# 必须赋值而不是 setdefault：本机 .env 里写了这些变量也要被盖住（load_dotenv 不覆盖已有环境变量）；
# 子进程（run_tests.py 起的每个 pytest、测试里的 subprocess）继承 os.environ，各自再覆盖成自己的临时目录。
_TEST_RUNTIME_DIR = tempfile.mkdtemp(prefix="gnk48-test-")
atexit.register(shutil.rmtree, _TEST_RUNTIME_DIR, ignore_errors=True)
_TEST_STORAGE_DIR = os.path.join(_TEST_RUNTIME_DIR, "storage")
os.environ["STORAGE_DIR"] = _TEST_STORAGE_DIR
os.environ["WORKSPACE_DIR"] = os.path.join(_TEST_RUNTIME_DIR, "workspace")
os.environ["LLM_METRICS_PATH"] = os.path.join(_TEST_STORAGE_DIR, "llm_metrics.jsonl")
os.environ["MODAL_AUDIT_LOG"] = os.path.join(_TEST_STORAGE_DIR, "modal_audit.log")
# 应用日志目录同理：就算哪个测试装了文件 handler，也只写进临时目录，不会弄脏仓库里的 logs/
os.environ["APP_LOG_DIR"] = os.path.join(_TEST_RUNTIME_DIR, "logs")
os.makedirs(_TEST_STORAGE_DIR, exist_ok=True)  # LLM 指标写入不会自己建目录；建好它，指标写入才真正被测试覆盖到
for _k, _fname in {
    "SESSIONS_DB_PATH": "sessions.db",
    "CHECKPOINT_DB_PATH": "checkpoints.db",
    "SCHEDULES_DB_PATH": "schedules.db",
    "WEB_DB_PATH": "web.db",
    "MILVUS_DB_PATH": "milvus.db",
}.items():  # 双保险：这几个现在没有测试写，但以后新增写入也不会落到真实 storage/
    os.environ[_k] = os.path.join(_TEST_STORAGE_DIR, _fname)
for _role in ("WORKER_LLM", "ORCHESTRATOR_LLM", "KNOWLEDGE_LLM", "INGESTION_VLM", "BROWSER_VLM", "DESKTOP_VLM"):
    os.environ[f"{_role}_PROVIDER"] = "magpie"
    os.environ.pop(f"{_role}_MODEL", None)

import _lanes  # noqa: E402  tests/ 在 sys.path 里，和 _support 的用法一样

# 隔离道与忽略的文件不进默认收集；显式指定路径（pytest tests/smoke_xxx.py）时不受此限，可以单独跑。
collect_ignore = list(_lanes.ISOLATED) + list(_lanes.IGNORED)


def pytest_report_header(config):
    return f"隔离道 {len(_lanes.ISOLATED)} 个文件不在默认收集里，每个要单独起进程；跑全量请用 tests/run_tests.py"


@pytest.fixture(scope="session", autouse=True)
def _project_log_handler():
    """日志支撑：项目 logger 的输出落到当前 sys.stdout（旧测试靠 redirect_stdout / capsys 断言日志文本），
    并让 setup_logging 在测试进程里成为空操作（见 _support.block_logging_setup）。
    conftest 顶层不能 import app.*，所以这里延迟 import。"""
    import _support
    from app import logging_config

    handler = _support.install_test_log_handler()
    previous_state = _support.block_logging_setup()
    yield
    logging_config._state = previous_state
    _support.uninstall_test_log_handler(handler)


# ---------------------------------------------------------------------------
# 旧 runner 兼容层：复刻旧 main() 隐式做的事。某个文件原生化之后，删掉它对应的条目。
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
async def _legacy_teardown(request):
    """旧 _run() 在每个场景后 `await _teardown()`（清事件循环绑定的锁、关 sqlite、删临时目录）。"""
    yield
    td = getattr(request.module, "_teardown", None)
    if td is not None:
        result = td()
        if inspect.isawaitable(result):
            await result


# 旧 main() 用 `with owner_context(): fn()` 包住每个场景
_OWNER_CONTEXT_MODULES = {"smoke_file_agent", "smoke_budget"}


@pytest.fixture(autouse=True)
def _legacy_owner_context(request):
    if request.module.__name__ in _OWNER_CONTEXT_MODULES:
        from _support import owner_context

        with owner_context():
            yield
    else:
        yield


@pytest.fixture(autouse=True, scope="module")
def _legacy_build_prelude(request):
    """smoke_orchestrator：旧 main() 先调一次 _build()。它会永久替换真实模块里的函数，
    模块结束时必须还原，否则后面的 smoke_cloud_mode 会拿到被替换的 create_deep_agent。"""
    if request.module.__name__ == "smoke_orchestrator":
        from app.agents import orchestrator
        from app.infra import mcp_service

        saved = (orchestrator.create_deep_agent, mcp_service.initialize_mcp, mcp_service.get_tools_by_server)
        request.module._build()
        yield
        orchestrator.create_deep_agent, mcp_service.initialize_mcp, mcp_service.get_tools_by_server = saved
    else:
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """旧 runner 用自定义的 Skip 异常表示跳过（smoke_cloud_assets / smoke_lite_paths / smoke_delivery_tools）；翻译成 pytest.skip。"""
    try:
        return (yield)
    except Exception as exc:
        if type(exc).__name__ == "Skip":
            pytest.skip(f"{item.nodeid} — {exc}")
        raise
