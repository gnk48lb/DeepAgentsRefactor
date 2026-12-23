"""全局配置模块，负责加载环境变量与解析路径常量 (L0)"""

import math
import os
import re

from dotenv import load_dotenv

# Project Root (absolute path string)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_path(value: str) -> str:
    """含 :// 或已是绝对路径 -> 原样返回，否则相对 PROJECT_ROOT 规范化"""
    if not value:
        return value
    if "://" in value or os.path.isabs(value):
        return value
    return os.path.normpath(os.path.join(PROJECT_ROOT, value))


# Load environment variables from .env file located at PROJECT_ROOT
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# API Configuration
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
AMAP_API_KEY = os.getenv("AMAP_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
SILICON_FLOW_API_KEY = os.getenv("SILICON_FLOW_API_KEY")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_EMBEDDING_MODEL = os.getenv("CLOUDFLARE_EMBEDDING_MODEL") or "@cf/baai/bge-m3"
JINA_API_KEY = os.getenv("JINA_API_KEY")  # 已废弃，网页提取已全面迁移至 Tavily Extract API

# CLI Logger / Debug Configuration
CLI_DEBUG = os.getenv("CLI_DEBUG", "1")
CLI_DEBUG_MAX_CHARS = os.getenv("CLI_DEBUG_MAX_CHARS", "600")
# LLM 指标埋点：独立于 CLI_DEBUG，关掉彩色终端输出时也能继续攒真实数据
# （每行一条 JSON，见 app/runtime/cli_logger.py；storage/ 已被 git 忽略）
CLI_METRICS = os.getenv("CLI_METRICS", "1")
LLM_METRICS_PATH = _resolve_path(os.getenv("LLM_METRICS_PATH") or "storage/llm_metrics.jsonl")

# Workspace / Filesystem MCP 配置
WORKSPACE_DIR = _resolve_path(os.getenv("WORKSPACE_DIR") or os.path.join(PROJECT_ROOT, "workspace"))
os.makedirs(WORKSPACE_DIR, exist_ok=True)

# 路径常量（全部绝对路径 str）
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
STORAGE_DIR = _resolve_path(
    os.getenv("STORAGE_DIR") or os.path.join(PROJECT_ROOT, "storage")
)  # 测试用它隔离运行时数据，见 tests/conftest.py
SOURCE_DIR = os.path.join(PROJECT_ROOT, "data", "source")
PENDING_DIR = os.path.join(PROJECT_ROOT, "data", "pending")
PIPELINE_IMAGES_DIR = os.path.join(PROJECT_ROOT, "data", "pipeline", "images")
PIPELINE_SUMMARIES_DIR = os.path.join(PROJECT_ROOT, "data", "pipeline", "summaries")
MEDIA_SOURCE_FILE = os.path.join(PROJECT_ROOT, "data", "graphrag", "work.jsonl")
BM25_MODEL_PATH = os.path.join(PROJECT_ROOT, "storage", "bm25_model.json")
AV_BM25_MODEL_PATH = os.path.join(PROJECT_ROOT, "storage", "av_bm25_model.json")
BROWSER_PROFILE_DIR = os.path.join(PROJECT_ROOT, "storage", "browser_profile")
OUTBOX_DEBUG_DIR = os.path.join(PROJECT_ROOT, "storage", "outbox_debug")

# 设置环境变量供 Hugging Face 和 Tavily 等库自动识别
if HUGGINGFACEHUB_API_TOKEN:
    os.environ["HF_TOKEN"] = HUGGINGFACEHUB_API_TOKEN
if TAVILY_API_KEY:
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

# Milvus Configuration
KNOWLEDGE_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME") or "knowledge"
MEDIA_COLLECTION_NAME = os.getenv("MILVUS_MEDIA_COLLECTION_NAME") or "av_works"
MEMORY_COLLECTION_NAME = os.getenv("MILVUS_MEMORY_COLLECTION_NAME") or "user_memory"

# Milvus Local DB Path
MILVUS_DB_PATH = _resolve_path(os.getenv("MILVUS_DB_PATH") or "storage/gnk48_agent_collection.db")

# 长期记忆配置 (Schema v2 两阶段版本化记忆)
MEMORY_SCHEMA_VERSION = 2
MEMORY_MIN_SCORE = 0.45
MEMORY_TOP_K = 3  # 每轮最多注入的长期记忆条数
MEMORY_RECALL_TOP_K = 5  # 阶段2对账候选召回 top-k
MEMORY_TEXT_MAX_CHARS = 200  # 单条记忆最大字符数
MEMORY_EXTRACT_MAX_USER_CHARS = 800  # 用户单轮原话提取上限，超过视为粘贴文本不提取
MEMORY_MAX_STATEMENTS_PER_TURN = 4  # 单轮最多提取并处理的陈述条数

# MySQL Configuration
MYSQL_HOST = os.getenv("MYSQL_HOST") or "localhost"
MYSQL_PORT = os.getenv("MYSQL_PORT") or "8964"
MYSQL_USER = os.getenv("MYSQL_USER") or "root"
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD") or "8964"
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE") or "av_db"

MYSQL_URL = f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"

# Neo4j Configuration
NEO4J_URI = os.getenv("NEO4J_URI") or "bolt://localhost:7687"
NEO4J_USER = os.getenv("NEO4J_USER") or "neo4j"
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD") or "password"

# Model Configuration
EMBEDDING_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RAG_MIN_RERANK_SCORE = float(os.getenv("RAG_MIN_RERANK_SCORE", "0.1"))

# Magpie 本地网关（Anthropic Messages 协议；SDK 自动拼接 /v1/messages）
MAGPIE_BASE_URL = os.getenv("MAGPIE_BASE_URL") or "http://127.0.0.1:3425"
MAGPIE_API_KEY = os.getenv("MAGPIE_API_KEY") or "local"
MAGPIE_MODEL = os.getenv("MAGPIE_MODEL") or "minimax-code/MiniMax-M3.1-Flash"
MAGPIE_MAX_TOKENS = int(os.getenv("MAGPIE_MAX_TOKENS", "16384"))
MAGPIE_TIMEOUT_SECONDS = float(os.getenv("MAGPIE_TIMEOUT_SECONDS", "600"))
MAGPIE_MAX_RETRIES = int(os.getenv("MAGPIE_MAX_RETRIES", "2"))


def _llm_provider(env_name: str) -> str:
    return (os.getenv(env_name) or "magpie").strip().lower()


def _role_model(env_name: str, provider: str, gemini_default: str) -> str:
    """未显式覆盖模型时，让 provider 回退自动选回对应的 Gemini 型号。"""
    return os.getenv(env_name) or (MAGPIE_MODEL if provider == "magpie" else gemini_default)


# 原硬编码 Gemini 配置（保留用于迁移对照）：
# WORKER_LLM_MODEL = "gemini-3.5-flash-lite"
# ORCHESTRATOR_LLM_MODEL = "gemini-3.5-flash-lite"
# BROWSER_VLM_MODEL = "gemini-3.5-flash-lite"
# DESKTOP_VLM_MODEL = "gemini-3.5-flash-lite"

# 重任务：主管与各工具型专家（Anthropic / Magpie，可逐角色回退 Gemini）
WORKER_LLM_PROVIDER = _llm_provider("WORKER_LLM_PROVIDER")
WORKER_LLM_MODEL = _role_model("WORKER_LLM_MODEL", WORKER_LLM_PROVIDER, "gemini-3.5-flash-lite")

ORCHESTRATOR_LLM_PROVIDER = _llm_provider("ORCHESTRATOR_LLM_PROVIDER")
ORCHESTRATOR_LLM_MODEL = _role_model("ORCHESTRATOR_LLM_MODEL", ORCHESTRATOR_LLM_PROVIDER, "gemini-3.5-flash-lite")

KNOWLEDGE_LLM_PROVIDER = _llm_provider("KNOWLEDGE_LLM_PROVIDER")
KNOWLEDGE_LLM_MODEL = _role_model("KNOWLEDGE_LLM_MODEL", KNOWLEDGE_LLM_PROVIDER, "gemini-3.5-flash-lite")

INGESTION_VLM_PROVIDER = _llm_provider("INGESTION_VLM_PROVIDER")
INGESTION_VLM_MODEL = _role_model("INGESTION_VLM_MODEL", INGESTION_VLM_PROVIDER, "gemini-3.5-flash-lite")

BROWSER_VLM_PROVIDER = _llm_provider("BROWSER_VLM_PROVIDER")
BROWSER_VLM_MODEL = _role_model("BROWSER_VLM_MODEL", BROWSER_VLM_PROVIDER, "gemini-3.5-flash-lite")

DESKTOP_VLM_PROVIDER = _llm_provider("DESKTOP_VLM_PROVIDER")
DESKTOP_VLM_MODEL = _role_model("DESKTOP_VLM_MODEL", DESKTOP_VLM_PROVIDER, "gemini-3.5-flash-lite")

# 轻量、低延迟调用：固定保留 Gemini
UTILITY_LLM_MODEL = os.getenv("UTILITY_LLM_MODEL") or "gemini-3.5-flash-lite"

# 记忆提取模型 (Memory Extraction)：后台结构化任务，固定保留 Gemini
EXTRACTOR_LLM_MODEL = os.getenv("EXTRACTOR_LLM_MODEL") or "gemini-3.5-flash-lite"

# SiliconFlow 相关配置 (暂时注释)
SILICON_FLOW_BASE_URL = "https://api.siliconflow.cn/v1"

# Gemini 相关配置
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# Advanced RAG Configurations
ENABLE_QUERY_TRANSFORM = False

# Docker Sandbox Configuration
DOCKER_IMAGE_NAME = "python-ds:latest"
DOCKER_MAX_MEM = os.getenv("DOCKER_MAX_MEM", "1g")
DOCKER_PIDS_LIMIT = int(os.getenv("DOCKER_PIDS_LIMIT", "128"))
DOCKER_NANO_CPUS = int(os.getenv("DOCKER_NANO_CPUS", "1000000000"))
SANDBOX_TIMEOUT_SECONDS = int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "60"))
SANDBOX_MAX_TIMEOUT_SECONDS = int(os.getenv("SANDBOX_MAX_TIMEOUT_SECONDS", "300"))
SANDBOX_IDLE_TTL_SECONDS = int(os.getenv("SANDBOX_IDLE_TTL_SECONDS", "1800"))
SANDBOX_MAX_STDOUT_CHARS = int(os.getenv("SANDBOX_MAX_STDOUT_CHARS", "8000"))
SANDBOX_MAX_STDERR_CHARS = int(os.getenv("SANDBOX_MAX_STDERR_CHARS", "3000"))
SANDBOX_EXECUTE_MAX_OUTPUT_CHARS = int(os.getenv("SANDBOX_EXECUTE_MAX_OUTPUT_CHARS", "2000000"))
SANDBOX_WORK_TMPFS_MB = int(os.getenv("SANDBOX_WORK_TMPFS_MB", "256"))
SANDBOX_MOUNT_WORKSPACE = os.getenv("SANDBOX_MOUNT_WORKSPACE", "true").lower() in ("1", "true", "yes")
SANDBOX_IMAGE_VERSION = os.getenv("SANDBOX_IMAGE_VERSION", "3")
SANDBOX_MAX_IMAGES = int(os.getenv("SANDBOX_MAX_IMAGES", "4"))
SANDBOX_MAX_IMAGE_MB = int(os.getenv("SANDBOX_MAX_IMAGE_MB", "10"))
SANDBOX_USER_IMAGE_MAX_SIDE = int(os.getenv("SANDBOX_USER_IMAGE_MAX_SIDE", "1600"))
SANDBOX_MODEL_IMAGE_MAX_SIDE = int(os.getenv("SANDBOX_MODEL_IMAGE_MAX_SIDE", "768"))


# ── Modal 云端沙箱（member 的 CodeAgent，见 app/infra/modal_sandbox.py）──
# 下面的数值写错时一律回退或夹紧，不能让一个写错的数字把 import 搞崩。
# 令牌 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET 只在宿主机 .env 里，由 modal SDK 自己从环境变量读取；
# 这里只记一个“是否都配了”的布尔值，绝不读取、保存或打印令牌本身。
def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, "")).strip())
    except ValueError:
        return default


def _env_pos_int(name: str, default: int) -> int:
    """非数字、零、负数一律回退到默认值。"""
    value = _env_int(name, default)
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    """非数字、非有限值、非正数一律回退到默认值。"""
    try:
        value = float(str(os.getenv(name, "")).strip())
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


MODAL_DISABLED = os.getenv("MODAL_DISABLED", "false").strip().lower() in ("1", "true", "yes")
MODAL_TOKENS_PRESENT = bool(os.getenv("MODAL_TOKEN_ID")) and bool(os.getenv("MODAL_TOKEN_SECRET"))
MODAL_APP_NAME = (os.getenv("MODAL_APP_NAME") or "").strip() or "gnk48-code-sandbox"
MODAL_IMAGE_NAME = (
    os.getenv("MODAL_IMAGE_NAME") or ""
).strip() or "gnk48-python-ds:v2"  # v2 带文件交付用的 pandoc / WeasyPrint / pymupdf 与 /opt/delivery 脚本
MODAL_CPU_LIMIT = _env_float("MODAL_CPU_LIMIT", 4.0)
MODAL_CPU_REQUEST = min(_env_float("MODAL_CPU_REQUEST", 0.25), MODAL_CPU_LIMIT)
MODAL_MEMORY_MB_LIMIT = max(
    256, _env_int("MODAL_MEMORY_MB_LIMIT", 4096)
)  # MiB，至少 256；WeasyPrint / 大表 / 高清渲染防 OOM（exit 137）
MODAL_MEMORY_MB_REQUEST = min(_env_pos_int("MODAL_MEMORY_MB_REQUEST", 512), MODAL_MEMORY_MB_LIMIT)
MODAL_IDLE_TIMEOUT_SECONDS = max(60, _env_int("MODAL_IDLE_TIMEOUT_SECONDS", 900))  # 空闲超时，至少 60
MODAL_EXEC_MAX_TIMEOUT_SECONDS = max(1, _env_int("MODAL_EXEC_MAX_TIMEOUT_SECONDS", 300))  # 单次 exec 上限
MODAL_EXEC_TIMEOUT_SECONDS = min(max(1, _env_int("MODAL_EXEC_TIMEOUT_SECONDS", 120)), MODAL_EXEC_MAX_TIMEOUT_SECONDS)
MODAL_MAX_LIFETIME_SECONDS = max(  # 沙箱最长存活
    MODAL_EXEC_MAX_TIMEOUT_SECONDS + 60, _env_int("MODAL_MAX_LIFETIME_SECONDS", 3600)
)
MODAL_STARTUP_TIMEOUT_SECONDS = max(1, _env_int("MODAL_STARTUP_TIMEOUT_SECONDS", 120))  # 创建沙箱（含冷启动）的整体超时
MODAL_MAX_SANDBOXES_PER_USER = max(1, _env_int("MODAL_MAX_SANDBOXES_PER_USER", 2))
MODAL_MAX_SANDBOXES_TOTAL = max(MODAL_MAX_SANDBOXES_PER_USER, _env_int("MODAL_MAX_SANDBOXES_TOTAL", 8))
MODAL_BLOCK_NETWORK = os.getenv("MODAL_BLOCK_NETWORK", "false").strip().lower() in ("1", "true", "yes")
MODAL_AUDIT_LOG = _resolve_path(os.getenv("MODAL_AUDIT_LOG") or "storage/modal_audit.log")
# 中止方式（/stop、卡住的命令）：soft 只杀沙箱里我们自己起的命令进程、保留 /work，失败自动回退 terminate；
# terminate 直接终止沙箱（/work 丢失）。其余值按 soft 处理。
MODAL_INTERRUPT_MODE = (os.getenv("MODAL_INTERRUPT_MODE") or "").strip().lower()
if MODAL_INTERRUPT_MODE not in ("soft", "terminate"):
    MODAL_INTERRUPT_MODE = "soft"

# ── 部署形态（见 .env.example）──
# desktop（默认）：Windows 本机，owner 有全部 7 个专家，member 只有 Knowledge / Media / Map（配了 Modal 令牌时多一个云端 CodeAgent）。
# cloud：Linux 云主机，只编译一张主图，owner 与 member 共用：Knowledge / Media / Map（Modal 可用时再加云端 CodeAgent），
#        不构建 FileAgent / DesktopAgent / BrowserAgent，不加载本机 MCP，不碰本机 Docker 沙箱与宿主机命令。
# 与上面的数值配置不同，这里写错必须报错而不是回退：静默当成 desktop 会在云主机上拉起宿主机相关的专家。
# 取值只在 import 时解析；云端分支要在调用时用 is_cloud_mode() 现读，不要缓存它的结果（测试靠 monkeypatch DEPLOY_MODE 切换）。
DEPLOY_MODES = ("desktop", "cloud")
DEPLOY_MODE = (os.getenv("DEPLOY_MODE") or "desktop").strip().lower()
if DEPLOY_MODE not in DEPLOY_MODES:
    raise ValueError(
        f"DEPLOY_MODE 的值不合法: {DEPLOY_MODE!r}，合法取值只有 {' / '.join(DEPLOY_MODES)}（留空等于 desktop）"
    )


def is_cloud_mode() -> bool:
    """当前是不是云主机形态；每次读模块属性，不缓存。"""
    return DEPLOY_MODE == "cloud"


# 宿主机命令执行（FileAgent 的 run_host_command，见 app/infra/host_shell.py）。
# 这是在用户真实机器上跑命令，没有任何沙箱：防线只有 人工授权 + 环境变量白名单 + 提示词约束。
HOST_SHELL_TIMEOUT_SECONDS = int(os.getenv("HOST_SHELL_TIMEOUT_SECONDS", "60"))
HOST_SHELL_MAX_TIMEOUT_SECONDS = int(os.getenv("HOST_SHELL_MAX_TIMEOUT_SECONDS", "180"))
HOST_SHELL_MAX_OUTPUT_CHARS = int(
    os.getenv("HOST_SHELL_MAX_OUTPUT_CHARS", "30000")
)  # 返回给模型的上限：头 60% + 尾 40%
HOST_SHELL_HARD_CAP_BYTES = int(
    os.getenv("HOST_SHELL_HARD_CAP_BYTES", str(16 * 1024 * 1024))
)  # 内存里最多缓存的原始输出，超过即终止进程
HOST_SHELL_MAX_COMMAND_CHARS = int(os.getenv("HOST_SHELL_MAX_COMMAND_CHARS", "2000"))
# 额外放行给命令子进程的环境变量名（逗号分隔，不区分大小写），如 "JAVA_HOME,GOPATH"
HOST_SHELL_ENV_ALLOW = tuple(n.strip().upper() for n in os.getenv("HOST_SHELL_ENV_ALLOW", "").split(",") if n.strip())
# 免授权命令：整条命令（空白折叠、忽略大小写）必须与某一项完全一致；只收无副作用的只读查询，
# 要加新的就在这里按“整条命令”加。含 & | < > ^ % ! ; ` $ ( ) 引号 的条目会被运行时忽略。
HOST_SHELL_AUTO_APPROVE_COMMANDS = (
    "whoami",
    "hostname",
    "ver",
    "git --version",
    "python --version",
    "pip --version",
    "uv --version",
    "node --version",
    "npm --version",
    "git status",
    "git status -s",
    "git status --short",
    "git status -sb",
    "git diff",
    "git diff --stat",
    "git diff --name-only",
    "git diff --cached",
    "git diff --cached --stat",
    "git log --oneline",
    "git log --oneline -n 10",
    "git log --oneline -n 20",
    "git log -n 5",
    "git branch",
    "git branch -a",
    "git branch -vv",
    "git branch --show-current",
    "git remote -v",
)

REFRESH_COLLECTION = False
CLEAR_MEMORY_ON_STARTUP = False
REFRESH_BM25 = False

# QQ 回复最大字符数限制
QQ_MAX_REPLY_CHARS = 10000

# ── QQ 文件接收（见 app/services/file_staging.py 与 README「QQ 文件接收」）──
# 非法值回落默认，越界值夹紧；bool 写法同其他开关。
QQ_FILE_ENABLED = os.getenv("QQ_FILE_ENABLED", "true").strip().lower() in ("1", "true", "yes")
QQ_FILE_MEMBER_ENABLED = os.getenv("QQ_FILE_MEMBER_ENABLED", "true").strip().lower() in ("1", "true", "yes")
QQ_FILE_MAX_MB_OWNER = min(max(1, _env_int("QQ_FILE_MAX_MB_OWNER", 20)), 100)  # owner 单文件上限（MiB）
QQ_FILE_MAX_MB_MEMBER = min(max(1, _env_int("QQ_FILE_MAX_MB_MEMBER", 10)), 50)  # member 单文件上限（MiB）
QQ_FILE_DOWNLOAD_TIMEOUT_SECONDS = min(
    max(5, _env_int("QQ_FILE_DOWNLOAD_TIMEOUT_SECONDS", 30)), 300
)  # 单个文件下载的总期限
QQ_FILE_MAX_PER_MESSAGE = min(max(1, _env_int("QQ_FILE_MAX_PER_MESSAGE", 5)), 20)  # 单条事件最多处理几个文件
QQ_FILE_MAX_PER_SESSION = min(
    max(1, _env_int("QQ_FILE_MAX_PER_SESSION", 20)), 200
)  # 每会话（自上次 /reset 起）最多接收几个文件
QQ_FILE_MAX_CONCURRENT = min(max(1, _env_int("QQ_FILE_MAX_CONCURRENT", 3)), 10)  # 全局并发落地数
QQ_INBOX_TTL_DAYS = max(0, _env_int("QQ_INBOX_TTL_DAYS", 7))  # owner inbox 保留天数，0 = 不自动清理
QQ_FILE_INJECT_MAX_ITEMS = min(max(1, _env_int("QQ_FILE_INJECT_MAX_ITEMS", 10)), 50)  # 单次注入的清单最多列几个文件
# 回执 / 清单里把文件名中的 "." 显示成 "[.]"，防止 QQ 把 a.py、README.md 之类当域名拒收（未经真机验证的防御假设）
QQ_FILE_SAFE_NAMES = os.getenv("QQ_FILE_SAFE_NAMES", "true").strip().lower() in ("1", "true", "yes")


# ── 文件成果交付（仅 cloud 形态生效：云端 CodeAgent 把 /work/outputs/ 顶层的成品文件经 QQ 私聊发给用户）──
# 写法同上：非法值回落默认，越界值夹紧。desktop 形态下这些值都不起作用，行为与提示词保持原样。
CLOUD_FILE_DELIVERY_ENABLED = (os.getenv("CLOUD_FILE_DELIVERY_ENABLED") or "true").strip().lower() in (
    "1",
    "true",
    "yes",
)  # 留空等于默认（开）
# 单文件上限（MiB）。QQ 真机实测 2、5 MiB 上传与发送都成功，8 MiB 返回 HTTP 500 code=850012（原因未定，只测了一次），所以默认 5
DELIVERY_MAX_FILE_MB = min(max(1, _env_int("DELIVERY_MAX_FILE_MB", 5)), 10)
# 每轮最多交付几个文件：QQ 单聊被动回复对同一条入站消息有次数上限，文字消息先占 1 次，所以默认 3、至多 4
DELIVERY_MAX_FILES_PER_TURN = min(max(1, _env_int("DELIVERY_MAX_FILES_PER_TURN", 3)), 4)
DELIVERY_MAX_TOTAL_MB = min(max(2, _env_int("DELIVERY_MAX_TOTAL_MB", 15)), 30)  # 每轮合计（MiB）
# 单聊被动回复条数上限（含文字那一条）。取保守值：平台文档摘录写 5 次、开源实现按 4 次；实际不同就在 .env 里调
QQ_PASSIVE_REPLY_LIMIT = min(max(2, _env_int("QQ_PASSIVE_REPLY_LIMIT", 4)), 5)


def _env_ext_set(name: str) -> frozenset:
    """逗号分隔的扩展名列表 -> 小写、带点的 frozenset；缺点自动补上，非法项（含路径符、多段后缀、过长）直接忽略。"""
    result = set()
    for part in os.getenv(name, "").split(","):
        item = part.strip().lower()
        if item and not item.startswith("."):
            item = "." + item
        if item and re.fullmatch(r"\.[a-z0-9][a-z0-9_+-]{0,15}", item):
            result.add(item)
    return frozenset(result)


DELIVERY_EXTRA_EXTS = _env_ext_set("DELIVERY_EXTRA_EXTS")  # 加进可交付白名单
DELIVERY_DENY_EXTS = _env_ext_set("DELIVERY_DENY_EXTS")  # 从白名单里剔除（真机发现某个后缀被 QQ 拒收时用）


def file_delivery_active() -> bool:
    """文件交付是否生效：cloud 形态且开关为真。每次读模块属性，不缓存（测试靠 monkeypatch DEPLOY_MODE 切换）。"""
    return is_cloud_mode() and CLOUD_FILE_DELIVERY_ENABLED


# ── 主管原生识图（见 app/services/image_intake.py、app/runtime/image_stash.py 与 README 2.15）──
# 写法同上：非法值回落默认，越界值夹紧。图片只存在于进程内存（暂存），不进 sessions.db / checkpoints.db。
QQ_IMAGE_MAX_MB = min(max(1, _env_int("QQ_IMAGE_MAX_MB", 10)), 50)  # 单张图片下载体积上限（MiB）
QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS = min(
    max(5, _env_int("QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS", 15)), 120
)  # 一条消息里全部图片的下载总期限
QQ_IMAGE_MAX_PER_MESSAGE = min(max(1, _env_int("QQ_IMAGE_MAX_PER_MESSAGE", 4)), 9)  # 单条消息最多张数，超过整条拒绝
VISION_IMAGE_MAX_SIDE = min(max(512, _env_int("VISION_IMAGE_MAX_SIDE", 1600)), 4096)  # 缩放后长边（像素）
VISION_IMAGE_QUALITY = min(max(50, _env_int("VISION_IMAGE_QUALITY", 85)), 95)  # 重编码 JPEG 质量
VISION_STASH_MAX_ITEMS = min(max(4, _env_int("VISION_STASH_MAX_ITEMS", 64)), 1024)  # 进程内最多暂存张数（LRU）
VISION_STASH_TTL_SECONDS = min(max(60, _env_int("VISION_STASH_TTL_SECONDS", 1800)), 86400)  # 空闲多久丢弃（用到即续期）
VISION_HYDRATE_RECENT_MESSAGES = min(
    max(1, _env_int("VISION_HYDRATE_RECENT_MESSAGES", 2)), 5
)  # 发给模型时还原最近几条带图消息
VISION_HYDRATE_MAX_IMAGES = min(max(1, _env_int("VISION_HYDRATE_MAX_IMAGES", 8)), 16)  # 还原的图片总数上限


# ── 多用户（见 README「多用户模式」）──
def _parse_id_set(raw: str) -> frozenset:
    """逗号分隔，去空白、去空项。"""
    return frozenset(p.strip() for p in (raw or "").split(",") if p.strip())


# owner = 命中这些平台 openid 的 QQ 用户 + 本地 CLI；其余用户都是 member（没有文件 / 命令 / 桌面 / 浏览器能力；代码只能在云端沙箱里跑）。
# openid 只在当前机器人 AppID 范围内有效：先让主号私聊机器人发 /whoami 取得 ID，再写进 .env 并重启
OWNER_USER_IDS = _parse_id_set(os.getenv("OWNER_USER_IDS", ""))
# member 同时在跑的轮数上限（owner 不占用）。至少为 1：0 会让信号量永远阻塞
MAX_CONCURRENT_MEMBER_TURNS = max(1, int(os.getenv("MAX_CONCURRENT_MEMBER_TURNS", "3")))
# 运行中插话（steering，见 app/runtime/steering.py）：仅 cloud 形态生效，两个条件都在每次调用时现读，不要缓存。
# 用户在上一条还没收到回复时又发来补充，补充并入正在跑的这一轮，最终只回一条；写错的数字回落到默认值或夹紧
STEERING_ENABLED = os.getenv("STEERING_ENABLED", "true").strip().lower() in ("1", "true", "yes")
# 发前复查最多补跑几次；0 = 只做步骤边界并入
STEERING_MAX_FOLLOWUPS = min(max(0, _env_int("STEERING_MAX_FOLLOWUPS", 3)), 10)
# 同一用户同时在等的补充条数上限，超过回原忙提示
STEERING_MAX_QUEUED = min(max(1, _env_int("STEERING_MAX_QUEUED", 5)), 50)

# 阶段性进度汇报（见 app/runtime/progress.py 与 README 2.17）：仅 cloud 形态生效，开关在调用时现读，不要缓存。
# 主管委派较慢的任务时，经 QQ 主动消息先发一句简短进度；快任务静默。写错的数字回落默认值或夹紧。
PROGRESS_ENABLED = (os.getenv("PROGRESS_ENABLED") or "true").strip().lower() in (
    "1",
    "true",
    "yes",
)  # 留空等于默认（开）
PROGRESS_FALLBACK_ENABLED = (os.getenv("PROGRESS_FALLBACK_ENABLED") or "true").strip().lower() in (
    "1",
    "true",
    "yes",
)  # 模型没写 / 写得不合格时用模板兜底
PROGRESS_DELAY_SECONDS = min(
    max(0, _env_int("PROGRESS_DELAY_SECONDS", 8)), 60
)  # 每一条都要先熬过这么久才发；到期前委派已结束就撤销（快任务 0 噪音）
PROGRESS_MIN_INTERVAL_SECONDS = min(max(5, _env_int("PROGRESS_MIN_INTERVAL_SECONDS", 20)), 300)  # 相邻两条的最小间隔
PROGRESS_MAX_PER_TURN = min(max(0, _env_int("PROGRESS_MAX_PER_TURN", 2)), 3)  # 单轮最多条数；0 = 等于关
PROGRESS_MAX_CHARS = min(max(20, _env_int("PROGRESS_MAX_CHARS", 60)), 120)  # 单条最大字数


def progress_active() -> bool:
    """阶段性进度汇报是否生效：cloud 形态且开关为真。每次读模块属性，不缓存（测试靠 monkeypatch DEPLOY_MODE 切换）。"""
    return is_cloud_mode() and PROGRESS_ENABLED


# 新 member 的第一条回复前附带一次
MEMBER_WELCOME_TEXT = os.getenv("MEMBER_WELCOME_TEXT") or (
    "你好，这是个人机器人。你的对话内容与长期记忆保存在运营者的电脑上；"
    "可用 /new 新建会话，/reset 清空当前会话的上下文。"
)

# ── 定时任务与主动推送（见 README「定时任务与主动推送」，实现见 app/services/scheduler_service.py）──
# 默认关闭：关闭时不创建 schedules.db、不编译无人值守的 scheduled 图、不挂 schedule 工具、不追加提示词段、不启动调度器。
# 非法值回落默认，越界值夹紧，不能让一个写错的数字把 import 搞崩。
# DEFAULT_TIMEZONE 只存字符串（IANA 时区名）；ZoneInfo 对象由 app/utils/schedule_time.py 惰性创建，import 时不读时区库。
DEFAULT_TIMEZONE = (os.getenv("DEFAULT_TIMEZONE") or "").strip() or "Asia/Taipei"
SCHEDULER_ENABLED = os.getenv("SCHEDULER_ENABLED", "false").strip().lower() in ("1", "true", "yes")
SCHEDULES_DB_PATH = _resolve_path(os.getenv("SCHEDULES_DB_PATH") or "storage/schedules.db")
SCHEDULER_MAX_JOBS_OWNER = min(
    _env_pos_int("SCHEDULER_MAX_JOBS_OWNER", 30), 1000
)  # 每个用户最多几个任务（active 与 paused 一起算）
SCHEDULER_MAX_JOBS_MEMBER = min(_env_pos_int("SCHEDULER_MAX_JOBS_MEMBER", 5), 1000)
SCHEDULER_MIN_INTERVAL_MINUTES = min(
    max(1, _env_int("SCHEDULER_MIN_INTERVAL_MINUTES", 30)), 1440
)  # 重复任务相邻两次触发的最小间隔
SCHEDULER_MISFIRE_GRACE_SECONDS = min(
    max(30, _env_int("SCHEDULER_MISFIRE_GRACE_SECONDS", 900)), 86400
)  # 到点后多久内还算“按时”，超过记为错过
SCHEDULER_LOCK_WAIT_SECONDS = min(
    max(1, _env_int("SCHEDULER_LOCK_WAIT_SECONDS", 60)), 3600
)  # 无人值守任务等用户锁的最长时间，超时按 busy 重试
SCHEDULER_MAX_CONCURRENT_RUNS = min(max(1, _env_int("SCHEDULER_MAX_CONCURRENT_RUNS", 2)), 16)  # 同时在跑的定时任务数
SCHEDULER_PUSH_MAX_CHARS = min(
    max(100, _env_int("SCHEDULER_PUSH_MAX_CHARS", 1500)), 4000
)  # 单条推送正文上限（tests/live_qq_push.py 实测 4000 字可发）
SCHEDULER_PUSH_MIN_INTERVAL_SECONDS = min(
    _env_float("SCHEDULER_PUSH_MIN_INTERVAL_SECONDS", 0.5), 60.0
)  # 全局相邻两条推送的最小间隔
SCHEDULER_MAX_CONSECUTIVE_FAILURES = min(
    max(1, _env_int("SCHEDULER_MAX_CONSECUTIVE_FAILURES", 3)), 100
)  # 连续失败几次后暂停该任务
SCHEDULER_RETRY_MAX = min(max(0, _env_int("SCHEDULER_RETRY_MAX", 3)), 10)  # busy / 临时推送错误的最多重试次数
SCHEDULER_RETRY_DELAY_SECONDS = min(max(1, _env_int("SCHEDULER_RETRY_DELAY_SECONDS", 30)), 600)

# Agent 执行 recursion_limit
AGENT_RECURSION_LIMIT = 60

# 会话层持久化（见 README「会话与事件日志」）：两个独立的 SQLite 文件，均位于被 git 忽略的 storage/
# sessions.db 存会话 / 事件日志 / 挂起态；checkpoints.db 存 LangGraph checkpoint（模型上下文续跑用）
SESSIONS_DB_PATH = _resolve_path(os.getenv("SESSIONS_DB_PATH") or "storage/sessions.db")
CHECKPOINT_DB_PATH = _resolve_path(os.getenv("CHECKPOINT_DB_PATH") or "storage/checkpoints.db")
SESSION_LIST_LIMIT = 10  # /sessions 默认列出的会话数
SESSION_TITLE_MAX_CHARS = 28  # 自动标题长度
SESSION_EVENT_TEXT_MAX_CHARS = 20000  # 写入事件日志的单段文本上限
SESSION_TOOL_OUTPUT_MAX_CHARS = 6000  # 回溯工具返回给模型的总字符上限
SESSION_TOOL_EVENT_MAX_CHARS = 1500  # 回溯工具里单条事件的字符上限
# /export 导出的 Markdown 文件大小上限（字节）。默认 2 MiB：QQ 真机只实测过 2 MB 的直传，更大的没验证过；写错的值回落默认，越界夹紧到 [64 KiB, 10 MiB]
SESSION_EXPORT_MAX_BYTES = min(max(64 * 1024, _env_int("SESSION_EXPORT_MAX_BYTES", 2 * 1024 * 1024)), 10 * 1024 * 1024)
# 每轮正常结束后清理子专家嵌套命名空间的 checkpoint（截图 base64 会让它们迅速膨胀；根命名空间永不清理）
CHECKPOINT_PRUNE_NESTED = os.getenv("CHECKPOINT_PRUNE_NESTED", "true").lower() in ("1", "true", "yes")

# 专家独立停止条件：每个专家在“一次 task 委派”内最多可调用的工具次数（实现见 app/agents/budget.py）。
# 第 N+1 次起的工具调用不再执行（软停止，提示模型立即收尾汇报）；模型仍不收手则在第 N+2 次模型调用后强制结束（硬停止）。
# 这些是“止损阈值”而不是常规用量：按各专家真实流程留足余量，调参只改这里。
# 约束：DesktopAgent 是手写子图，没有自己的 recursion_limit，继承 AGENT_RECURSION_LIMIT，
# 且每个工具步骤占 2 个 superstep，所以必须满足 2 * N + 4 <= AGENT_RECURSION_LIMIT（tests/smoke_budget.py 会校验）。
SUBAGENT_TOOL_LIMIT_DEFAULT = 8
SUBAGENT_TOOL_LIMITS = {
    "KnowledgeAgent": 5,
    "MediaAgent": 7,
    "MapAgent": 7,
    "CodeAgent": 20,
    "BrowserAgent": 6,
    "FileAgent": 20,
    "DesktopAgent": 20,
}

# 单轮 Agent 运行总时限（秒）
AGENT_TURN_TIMEOUT_SECONDS = 600

# /stop 等待被取消的那一轮真正收尾的时限（秒）；超时后回复“任务还在收尾”，不会再次取消那一轮
AGENT_STOP_WAIT_SECONDS = 15

# MCP 单次工具调用超时（秒）
MCP_CALL_TIMEOUT_SECONDS = 60

# MarkItDown MCP 配置
MARKITDOWN_ALLOW_HTTP = os.getenv("MARKITDOWN_ALLOW_HTTP", "false").lower() in ("1", "true", "yes")
MARKITDOWN_MAX_FILE_MB = 50
MCP_CALL_TIMEOUT_SECONDS_BY_SERVER = {"markitdown": 180}
MCP_STARTUP_TIMEOUT_SECONDS = 180

# 网页抓取文本上限
WEBPAGE_MAX_CHARS = 30000


# ── 日志体系（app/logging_config.py 装配；变量说明见 .env.example）──
# 只在这里读环境变量。级别与是否落盘随运行模式（cli / server / script）有不同默认值，这里只做规范化：
# 空串 / "auto" 表示没指定，由 logging_config 按模式解析。非法值一律回落或夹紧，不在 import 时崩溃。
# 变量名不叫 LOG_LEVEL：会撞 NoneBot 自己的 log_level（VPS 的 .env 里已经有 LOG_LEVEL=INFO）。
_APP_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _env_log_level(name: str) -> str:
    """规范成 DEBUG / INFO / WARNING / ERROR / CRITICAL 之一（WARN 当 WARNING）；空或非法返回 ""，表示按运行模式取默认。"""
    value = (os.getenv(name) or "").strip().upper()
    if value == "WARN":
        value = "WARNING"
    return value if value in _APP_LOG_LEVELS else ""


def _env_log_file(name: str) -> str:
    """规范成 "1" / "0" / "auto"；空或非法按 auto。"""
    value = (os.getenv(name) or "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return "1"
    if value in ("0", "false", "no", "off"):
        return "0"
    return "auto"


def _env_clamped_int(name: str, default: int, low: int, high: int) -> int:
    """非数字回退到默认值，数字夹紧到 [low, high]。"""
    return min(max(_env_int(name, default), low), high)


def _env_log_record_max(name: str, default: int) -> int:
    """0 = 不限；负数与非数字回退到默认值；过小的正数夹到 100（再小连截断标记都放不下）。"""
    value = _env_int(name, default)
    if value < 0:
        return default
    return 0 if value == 0 else max(value, 100)


def _env_name_list(name: str) -> tuple[str, ...]:
    """逗号分隔的名字列表：去空白、去空项、去重，保持书写顺序。"""
    seen: dict[str, None] = {}
    for part in (os.getenv(name) or "").split(","):
        part = part.strip()
        if part:
            seen.setdefault(part)
    return tuple(seen)


APP_LOG_LEVEL = _env_log_level("APP_LOG_LEVEL")  # "" = cli 取 DEBUG，server / script 取 INFO
APP_LOG_FILE = _env_log_file("APP_LOG_FILE")  # auto：server 落盘，cli / script 不落盘
# 日志目录相对项目根；不放 storage/（会被 backup.sh 打包）
APP_LOG_DIR = _resolve_path((os.getenv("APP_LOG_DIR") or "").strip() or "logs")
APP_LOG_RETENTION_DAYS = _env_clamped_int("APP_LOG_RETENTION_DAYS", 30, 1, 365)
APP_LOG_MAX_TOTAL_MB = _env_clamped_int("APP_LOG_MAX_TOTAL_MB", 200, 10, 10240)
APP_LOG_RECORD_MAX_CHARS = _env_log_record_max("APP_LOG_RECORD_MAX_CHARS", 200000)  # 文件里单条记录的字符上限，0 = 不限
APP_LOG_THINKING = (os.getenv("APP_LOG_THINKING") or "0").strip().lower() in ("1", "true", "yes", "on")
APP_LOG_VERBOSE = _env_name_list("APP_LOG_VERBOSE")  # 排障用：把这些第三方 logger 放开到 DEBUG

# ── 结构化轨迹（app/runtime/trace_recorder.py；文件在 APP_LOG_DIR/traces/YYYY-MM-DD/HHMMSS-<turn>.jsonl）──
# 默认开启；写盘或脱敏异常只 WARNING 一次、绝不影响回合。保留天数与总容量上限独立于 prune_logs。
APP_TRACE = (os.getenv("APP_TRACE") or "1").strip().lower() not in ("0", "false", "no", "off")
APP_TRACE_RETENTION_DAYS = _env_clamped_int("APP_TRACE_RETENTION_DAYS", 30, 1, 365)
APP_TRACE_MAX_TOTAL_MB = _env_clamped_int("APP_TRACE_MAX_TOTAL_MB", 500, 10, 10240)
APP_TRACE_FIELD_MAX_CHARS = _env_clamped_int("APP_TRACE_FIELD_MAX_CHARS", 20000, 200, 2000000)


# ── 网页登录（第 0 步：仅 cloud 形态挂载，见 README 2.19）──
# 非法值平滑回落到默认值，不得在 import 时崩溃；登录码有效期与会话时长为服务层常量，不暴露成配置。
def _env_bool(name: str, default: bool) -> bool:
    """1/true/yes/on -> True；0/false/no/off -> False；空或非法值回落默认值。"""
    value = (os.getenv(name) or "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return default


WEB_ENABLED = _env_bool("WEB_ENABLED", False)
WEB_DB_PATH = _resolve_path((os.getenv("WEB_DB_PATH") or "").strip() or "storage/web.db")
WEB_COOKIE_SECURE = _env_bool("WEB_COOKIE_SECURE", True)
WEB_TRUST_PROXY = _env_bool("WEB_TRUST_PROXY", False)
