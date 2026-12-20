# AGENTS.md

本文件只写"在这个仓库里怎么动手"，所有编码代理（Claude Code、Antigravity、Codex 等）共用；`CLAUDE.md` 只是一个导入本文件的垫片，请只改本文件。**功能与架构的权威说明是 [README.md](README.md)**，这里不复制原文，细节一律用"见 README 第 X 节"指引。

## 1. 项目是什么

GNK48-Agent 是基于 deepagents + LangGraph 的多智能体 QQ 机器人助理：声明式主 Agent 用 `task` 工具把子任务委派给七类领域专家，敏感专家走 HITL 人工授权。介绍见 README 第 1 节，架构总览见第 2 节（2.1–2.19 按功能分节）。

## 2. 目录地图与分层（只能向下 import）

规则全文见 README 2.1；违反会被 `tests/smoke_architecture.py` 的场景 B 判红。

| 层 | 目录 | 职责 |
| --- | --- | --- |
| L5 Services | `app/services/` | 业务流程：`startup` / `chat_service`（门面）及拆出的 `chat_types` / `chat_state` / `chat_commands` / `chat_scheduled` / `chat_round` / `chat_steering` / `session_log` / `scheduler_service` / `task_commands` / `web_auth` / `image_intake` / `file_staging` |
| L4 Agents | `app/agents/` | 编排与专家：`spec` / `prompts` / `orchestrator` / `budget` / `skills` / `experts/*` |
| L3 Tools | `app/tools/` | `*_tools.py` 工具与适配器、`amap/` |
| L2 Knowledge & Memory | `app/knowledge/`、`app/memory/` | 知识库检索与构建；跨会话长期记忆 |
| L1 Runtime & Infra | `app/runtime/`、`app/infra/` | 运行时辅助（`outbox` / `hitl` / `steering` / `progress` / `image_stash` / `cli_logger`）；基础设施（`models` / `sandbox` / `modal_sandbox`（门面与池）及拆出的 `modal_support` / `modal_box` / `host_shell` / `session_store` / `schedule_store` / `web_store` / `sqlite_base` / `checkpointer` / `mcp_service` / `browser_service`） |
| L0 Config & Utils | `app/config.py`、`app/utils/` | 全局配置；纯工具函数 |

同样由 `smoke_architecture.py` 校验的补充规则：

- `app.config` 任何层都能 import，但只能 `import app.config`：禁止 `from app.config import X`、禁止裸 `import config`、禁止相对导入。
- 同层平级子包互不 import（`runtime` ↔ `infra`、`knowledge` ↔ `memory`）；`tools/*_tools.py` 之间、`agents/experts/*` 之间互不 import。
- `app/` 内部禁止 import `app.bootstrap`，它只由 `main.py` / `bot.py` 在最顶层调用。
- `app/` 内部同样禁止 import `app.logging_config`（顶层单文件，与 `bootstrap.py` 同级、不在分层表里）：日志装配只由入口调用（`bot.py`、`main.py`、调用 `bootstrap.apply()` 的运维脚本）；业务模块只写 `logger = logging.getLogger(__name__)`，日志上下文用 `app/utils/logctx.py` 的 `log_scope`，级别规则见 README 2.18。
- `mcp_servers/` 独立，禁止 import `app.*`。
- 除 `app/tools/amap/__init__.py` 外，子包 `__init__.py` 必须为空。

其它顶层目录：

- `plugins/`：NoneBot2 接入层（`chat.py`、`web.py` 与纯 FastAPI 模块 `_web_app.py`）；`bot.py` 是 QQ 生产入口，`main.py` 是本地 CLI 入口（见 README 第 5 节）。
- `web/`：网页聊天前端工程（React + Vite + TypeScript + Tailwind CSS + shadcn/ui，构建输出 `web/dist/`，见 README 2.19 与 `docs/web_api_v1.md`）。
- `scripts/` 运维脚本；`deploy/` 部署与沙箱镜像；`skills/`、`skills_member/` 专家技能（后者只读且物理分离，见 README 2.7）。
- `tests/` 离线测试（pytest；见下面第 3、4 节）。
- `data/`、`storage/`、`workspace/`、`scratch/`、`logs/`：运行时数据，已被 git 忽略（`logs/` 是应用日志，见 README 2.18）。

## 3. 常用命令

```bash
uv sync --locked --group test                                     # 按 uv.lock 同步依赖（含测试组）
uv run --group test python tests/run_tests.py                     # 一键跑全部离线测试（共享道 + 隔离道）
uv run --group test python tests/run_tests.py --cov               # 带覆盖率的全量运行：打印汇总、生成 htmlcov/（不是门禁，用来规划重构）
uv run --group test pytest tests/smoke_scheduler.py -k a1         # 只跑一个文件 / 一个用例；任何测试文件同理
uv run --group test python tests/run_tests.py --check-collection  # 逐文件核对用例收集数，防止静默漏收集
uvx ruff@0.17.7 check app plugins scripts tests bot.py main.py mcp_servers      # 规则与忽略项在 pyproject.toml 的 [tool.ruff]；版本与 CI 钉在同一个
uvx ruff@0.17.7 format .                                          # 格式化（line-length 120，只管 .py）；CI 跑的是 format --check .
uv run --group test --with mypy==2.4.1 mypy                      # 类型检查：只查 pyproject.toml [tool.mypy] files 里的白名单；--with 临时带上 mypy，不改 uv.lock
```

- CI（`.github/workflows/ci.yml`）只有一个 `test` job：`uv sync --locked --group test` → 上面两条 ruff（`check`、`format --check .`）→ mypy → `--check-collection` → `run_tests.py`。提交前至少把这几步跑一遍。
- 代码格式一律交给 `ruff format`，不要手工对齐、也不要改 `line-length`。确实要保留手排版式的地方（对齐的数据表、故意拆开的字符串字面量）用 `# fmt: off` / `# fmt: on` 包住并写明原因，例子见 `scripts/verify_cloud_data.py`。纯机械的大批量提交（格式化、安全自动修复）登记到 `.git-blame-ignore-revs`。
- mypy 只卡白名单（`[tool.mypy] files`），默认严格度。改到白名单里的文件要保持 0 错误；白名单外的报错不用管，某个目录顺手清零了再单独一个 commit 把它加进 files。修 `None` 相关的报错先判断 None 是否真的可达：可达就按该模块已有的出错约定处理（如高德工具返回 `{"error": ...}`），不可达就让代码按值本身判空（`if x is None:`）来收窄；不要为了过检查随手加 `cast` / `assert` / `# type: ignore`，确需忽略时写成 `# type: ignore[错误码]  # 原因`。第三方库没有类型时加进 overrides 的 `ignore_missing_imports` 列表，不装 stubs 包。
- 测试依赖放在非默认的 `test` 依赖组里：生产机的 `uv sync --locked` 不会装 pytest，不要给它加 `--group test`；反过来，开发机不带 `--group test` 的 `uv sync` 会把 pytest 卸掉，所以日常一律带上。
- 测试分两道，清单在 `tests/_lanes.py`：共享道在同一个 pytest 进程里跑；隔离道（import 时会替换 `sys.modules` 或改写全局 config 的文件）每个文件单独起进程。直接 `pytest` 只收集共享道，隔离道文件要显式指定路径。
- `tests/conftest.py` 会在 import 任何 `app.*` 之前把测试环境钉死（`DEPLOY_MODE=desktop`、`SCHEDULER_ENABLED=false`、`MODAL_DISABLED=true`、占位 key、`*_PROVIDER=magpie`），本机 `.env` 不会影响结果。但测试里**起子进程**时，想让某个变量"没有"，要把它置成空串 `""` 而不是 `pop`——子进程里的 `load_dotenv()` 会把缺失的变量从 `.env` 补回来。
- `tests/live_*.py` 不在一键运行里，需要 `--live` 且有真实副作用（发 QQ 消息、花 Modal 费用、连 Docker），只由用户本人运行。
- 开发机是 Windows（Defender 实时扫描会让冷导入很慢，全量要几分钟），CI 是 Linux。单用例超时上限是 `pyproject.toml` 里的 `timeout`（现为 300 秒），不要因为个别用例慢就随手改它。Windows 下直接跑 pytest 建议先 `$env:PYTHONUTF8 = "1"`。
- 覆盖率口径是语句覆盖，数据来自全部 pytest 调用的合并；测试里另起子进程跑的检查不计入。`--cov` 会让共享道慢约三成，日常不要带。

## 4. 约定

1. **新增测试写成原生 pytest。** 放在 `tests/`，文件名 `test_*.py`，用 `def test_*()` / `async def test_*()`；准备与清理用 fixture 和 `monkeypatch`，不要在模块顶层改 `os.environ` / `sys.modules` / `config`，不要新增 `smoke_*.py`、`SCENARIOS`、`main()`。新文件不需要登记；只有确实要独占进程（import 时必须替换真实模块或改写全局配置）才加进 `tests/_lanes.py` 的 `ISOLATED`。`smoke_markitdown_e2e.py` 这类 e2e / live 测试有意放在 `IGNORED`。
2. **增删旧 `smoke_*.py` 的用例，要同步改 `tests/_lanes.py` 的 `EXPECTED_CASES`**：`--check-collection` 会拦截收集数的任何偏差，确需减少要在旁边写明原因。旧文件里的 `SCENARIOS` / `main()` 是遗留写法，不要往上扩展；某个文件迁完，就删掉 `tests/conftest.py` 兼容层里它对应的条目。
3. **改提示词后必须重定基线哈希。** 提示词常量被字节级 sha256 钉死，改了会直接变红：
   - `app/agents/prompts.py` 的主管提示词 → `tests/smoke_orchestrator.py` 的 `_MAIN_PROMPT_SHA256` / `_STAGE1_MEMBER_PROMPT_SHA256`，以及 `tests/smoke_cloud_mode.py` 的 `_PRE_*_SHA256`；
   - `execute_python_code` 的工具描述 → `tests/smoke_sandbox.py` 的 `_OWNER_TOOL_DESCRIPTION_SHA256`。
   只有**有意**的改动才重算哈希，并在常量旁写清改了什么、为什么；优先"追加新段落、不改写旧常量"，这样旧基线仍能证明其余部分逐字节未动。
4. **功能改动同步更新 README 对应小节**：第 2 节按功能分 2.1–2.18，第 3 节是目录结构，第 8 节列测试套件，第 9 节列已知限制。保持别处"见 README 第 X 节"的引用仍然有效。
5. 改配置项时同步改 `.env.example`（含默认值与取值范围注释），并让非法值回落或夹紧而不是在 import 时崩溃。

## 5. 禁止项

- **不得修改 `.env`、`storage/`、`data/`。** `.env` 含密钥，三个目录都是运行时数据且已被 git 忽略；要加配置就改 `.env.example` 并在 README 4.2 说明。
- **不得让 `app/` 里任何模块 import `app.bootstrap`。**
- 不得让 `app/` 里任何模块 import `app.logging_config`。
- 不得在 `app/`、`plugins/`、`bot.py` 里用 `print` 或 `traceback.print_exc()` 写日志，一律用 `logging.getLogger(__name__)`。`print` 由 ruff 的 T20 拦住；`print_exc` T20 拦不住，靠评审。`main.py` 的 CLI 界面、`scripts/`、`mcp_servers/`、`deploy/` 里的 `print` 是用户可见输出，已在 `pyproject.toml` 里豁免。
- 不得在 `app/` 内用相对导入、`from app.config import X` 或裸 `import config`；不得让 `mcp_servers/` import `app.*`。
- 不得违反 L0–L5 单向依赖与同层隔离（见第 2 节）。

## 6. 大文件提醒

`app/infra/sandbox.py` 约 1000 行，`app/infra/modal_box.py` 约 950 行。改动前先用 Grep 定位相关函数、只读那几段，不要整文件通读；改完至少用 `uv run --group test pytest <文件>` 跑对应的 `tests/smoke_chat_service.py` / `tests/smoke_modal.py` / `tests/smoke_sandbox.py`，改动涉及分层或导入时再跑 `tests/smoke_architecture.py`。`tests/smoke_chat_service.py` 单文件跑可以加 `-n 4`（场景互相独立，时间主要花在等待上）。

`app/services/chat_service.py` 是门面：入口、生命周期、命令分发、`/reset` `/block` `/stop` 与中止逻辑留在这里，并 re-export 其余旧名字。
实现分散在同目录的 `chat_types.py`（数据类型）、`chat_state.py`（进程内状态）、`chat_commands.py`（斜杠命令）、`chat_scheduled.py`（定时回合）、`chat_round.py`（wake 与回合执行）、`chat_steering.py`（运行中插话排队）。
子模块只能向下 import，不得 import `chat_service`。
`_initialized` / `_agents` / `_checkpointer` / `_member_code_enabled` / `_member_sem` 会被整体重新赋值，只在 `chat_state` 里定义，别处一律写 `chat_state.X`；它们不从 `chat_service` re-export，测试也要经 `cs.chat_state.X` 读写。

门面与各 `chat_*` 的 re-export 用 `# noqa: F401` 标注，只为旧测试兼容：**re-export 层已冻结**，不再往里加新名字；新测试直接从定义名字的模块 import。
给搬走的函数打补丁，要打在**查找这个名字的模块**上，也就是调用方所在的模块，而不是定义它的模块。
例：`_member_semaphore` 定义在 `chat_state`，调用它的回合代码在 `chat_round`，所以打在 `chat_round`；`_queue_followup` 定义在 `chat_steering`，调用它的 `_process_unblocked` 在门面里，所以打在 `chat_service`。
`tests/smoke_cloud_service.py` 的 S6 静态检查扫描整个 chat 家族（`chat_service.py` 与六个 `chat_*`），本机资源的 import / 调用只能出现在非 cloud 分支或 `_kill_side_effects` 里；改完跑 `tests/smoke_chat_service.py`（可加 `-n 4`）与 `tests/smoke_cloud_service.py`。

`app/infra/modal_sandbox.py` 是门面与池：`ModalSandboxPool` / `ModalRoutedSandbox`、模块级单例与 `load_modal`，并 re-export 旧名字；
单个沙箱的实现在 `modal_box.py`（`ModalSandbox`），脱敏、失败解释与审计日志在 `modal_support.py`。依赖方向只能是 modal_support <- modal_box <- modal_sandbox。
审计三件套 `_audit_logger` / `_audit_disabled` / `_audit_warned` 会被整体重新赋值，不从 `modal_sandbox` re-export。
`tests/smoke_modal.py` 的 N 静态扫描覆盖这三个文件；改 modal 相关代码后跑 `tests/smoke_modal.py`。

做较大的结构调整（拆文件、挪函数）之前，先跑一次 `run_tests.py --cov`，看目标文件的覆盖率和"未覆盖最多的函数"：覆盖低的部分先补测试再动；动完用对应测试文件保持绿，收尾再跑一次 `--cov`，对应目录的覆盖率不应下降。

## 7. 工作方式

- **先给计划，等确认后再改。** 动手前说清要改哪些文件、怎么验证，等用户确认后再开始。
- **一次只做一件事，对应一个 commit。** 不把互不相关的改动混进同一个提交；提交信息沿用 `feat(xxx):` / `test+docs(xxx):` 的格式，括号里是模块名，后面用中文写做了什么。
- **完成后贴出相关测试和 ruff 的结果。**
- **每个子步骤验收通过后可以直接 commit**（一件事一个 commit）；**不要 `git push`、不要开 PR、不要改远端分支**，推送由用户来做。改动涉及 `.github/workflows/` 时，在汇报里提醒用户先把分支推上去看 Actions 结果，再合入 main。
