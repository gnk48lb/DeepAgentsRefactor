# CLAUDE.md

本文件只写"在这个仓库里怎么动手"。**功能与架构的权威说明是 [README.md](README.md)**，这里不复制原文，细节一律用"见 README 第 X 节"指引。

## 1. 项目是什么

GNK48-Agent 是基于 deepagents + LangGraph 的多智能体 QQ 机器人助理：声明式主 Agent 用 `task` 工具把子任务委派给七类领域专家，敏感专家走 HITL 人工授权。介绍见 README 第 1 节，架构总览见第 2 节（2.1–2.16 按功能分节）。

## 2. 目录地图与分层（只能向下 import）

规则全文见 README 2.1；违反会被 `tests/smoke_architecture.py` 的场景 B 判红。

| 层 | 目录 | 职责 |
| --- | --- | --- |
| L5 Services | `app/services/` | 业务流程：`startup` / `chat_service` / `session_log` / `scheduler_service` / `task_commands` / `image_intake` / `file_staging` |
| L4 Agents | `app/agents/` | 编排与专家：`spec` / `prompts` / `orchestrator` / `budget` / `skills` / `experts/*` |
| L3 Tools | `app/tools/` | `*_tools.py` 工具与适配器、`amap/` |
| L2 Knowledge & Memory | `app/knowledge/`、`app/memory/` | 知识库检索与构建；跨会话长期记忆 |
| L1 Runtime & Infra | `app/runtime/`、`app/infra/` | 运行时辅助（`outbox` / `hitl` / `steering` / `image_stash` / `cli_logger`）；基础设施（`models` / `sandbox` / `modal_sandbox` / `host_shell` / `session_store` / `schedule_store` / `checkpointer` / `mcp_service` / `browser_service`） |
| L0 Config & Utils | `app/config.py`、`app/utils/` | 全局配置；纯工具函数 |

同样由 `smoke_architecture.py` 校验的补充规则：

- `app.config` 任何层都能 import，但只能 `import app.config`：禁止 `from app.config import X`、禁止裸 `import config`、禁止相对导入。
- 同层平级子包互不 import（`runtime` ↔ `infra`、`knowledge` ↔ `memory`）；`tools/*_tools.py` 之间、`agents/experts/*` 之间互不 import。
- `app/` 内部禁止 import `app.bootstrap`，它只由 `main.py` / `bot.py` 在最顶层调用。
- `mcp_servers/` 独立，禁止 import `app.*`。
- 除 `app/tools/amap/__init__.py` 外，子包 `__init__.py` 必须为空。

其它顶层目录：

- `plugins/`：NoneBot2 接入层（`chat.py`）；`bot.py` 是 QQ 生产入口，`main.py` 是本地 CLI 入口（见 README 第 5 节）。
- `scripts/` 运维脚本；`deploy/` 部署与沙箱镜像；`skills/`、`skills_member/` 专家技能（后者只读且物理分离，见 README 2.7）。
- `tests/` 离线冒烟测试（见下面第 3、4 节）。
- `data/`、`storage/`、`workspace/`、`scratch/`：运行时数据，已被 git 忽略。

## 3. 常用命令

```bash
uv sync --locked                            # 按 uv.lock 同步依赖
uv run python tests/run_smoke.py            # 一键跑全部离线冒烟
uv run python tests/smoke_architecture.py   # 只跑一个套件；任何 tests/smoke_*.py 同理
uvx ruff check --select F821,F811,F401 app plugins scripts tests bot.py main.py mcp_servers
```

- CI（`.github/workflows/ci.yml`）只做三件事：`uv sync --locked` → 上面那条 ruff → `tests/run_smoke.py`。提交前至少把这三步跑一遍。
- `run_smoke.py` 会把子进程环境统一压成 `DEPLOY_MODE=desktop`。单独跑某个套件时，本机 `.env` 里的 `DEPLOY_MODE` / `SCHEDULER_ENABLED` 会生效，个别断言可能因环境差异变红——先确认是不是这个原因，再怀疑代码。
- `tests/live_*.py` 不在一键运行里，需要 `--live` 且有真实副作用（发 QQ 消息、花 Modal 费用、连 Docker），只由用户本人运行。

## 4. 约定

1. **新增冒烟测试必须登记到 `tests/run_smoke.py` 的 `SMOKES` 列表**，否则不会进 CI。注意 `smoke_markitdown_e2e.py` 这类 e2e / live 测试有意不登记。
2. **改提示词后必须重定基线哈希。** 提示词常量被字节级 sha256 钉死，改了会直接变红：
   - `app/agents/prompts.py` 的主管提示词 → `tests/smoke_orchestrator.py` 的 `_MAIN_PROMPT_SHA256` / `_STAGE1_MEMBER_PROMPT_SHA256`，以及 `tests/smoke_cloud_mode.py` 的 `_PRE_*_SHA256`；
   - `execute_python_code` 的工具描述 → `tests/smoke_sandbox.py` 的 `_OWNER_TOOL_DESCRIPTION_SHA256`。
   只有**有意**的改动才重算哈希，并在常量旁写清改了什么、为什么；优先"追加新段落、不改写旧常量"，这样旧基线仍能证明其余部分逐字节未动。
3. **功能改动同步更新 README 对应小节**：第 2 节按功能分 2.1–2.16，第 3 节是目录结构，第 8 节列测试套件，第 9 节列已知限制。保持别处"见 README 第 X 节"的引用仍然有效。
4. 改配置项时同步改 `.env.example`（含默认值与取值范围注释），并让非法值回落或夹紧而不是在 import 时崩溃。

## 5. 禁止项

- **不得修改 `.env`、`storage/`、`data/`。** `.env` 含密钥，三个目录都是运行时数据且已被 git 忽略；要加配置就改 `.env.example` 并在 README 4.2 说明。
- **不得让 `app/` 里任何模块 import `app.bootstrap`。**
- 不得在 `app/` 内用相对导入、`from app.config import X` 或裸 `import config`；不得让 `mcp_servers/` import `app.*`。
- 不得违反 L0–L5 单向依赖与同层隔离（见第 2 节）。

## 6. 大文件提醒

`app/services/chat_service.py` 与 `app/infra/modal_sandbox.py` 都超过 1500 行，`app/infra/sandbox.py` 约 1000 行。改动前先用 Grep 定位相关函数、只读那几段，不要整文件通读；改完至少跑对应的 `tests/smoke_chat_service.py` / `tests/smoke_modal.py` / `tests/smoke_sandbox.py`，改动涉及分层或导入时再跑 `tests/smoke_architecture.py`。

## 7. 工作方式

- **先给计划，等确认后再改。** 动手前说清要改哪些文件、怎么验证，等用户确认后再开始。
- **一次只做一件事，对应一个 commit。** 不把互不相关的改动混进同一个提交；提交信息沿用 `feat(xxx):` / `test+docs(xxx):` 的格式，括号里是模块名，后面用中文写做了什么。
- **完成后贴出相关 smoke 测试和 ruff 的结果。**
- **没有明确要求就不要 commit。** 改完停在工作区，由用户决定何时提交。
