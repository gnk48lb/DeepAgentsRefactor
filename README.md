# GNK48-Agent (DeepAgents Refactor)

基于 **deepagents** 与 **LangGraph** 构建的多智能体 (Multi-Agent) 协作系统与 QQ 机器人助理。

---

## 1. 项目简介

GNK48-Agent 采用声明式主智能体配合垂直领域子专家架构。主 Agent 基于 ReAct 循环进行意图分析与全局任务规划，通过 deepagents 内置的 `task` 工具将子任务委派给各个领域专家；针对涉及敏感操作的专家，通过编译式 LangGraph 子图实现单步 Human-in-the-loop (HITL) 动态授权与状态隔离。

**主要功能**
- 多智能体问答与任务执行：知识 / 媒体 / 地图 / 代码 / 浏览器 / 文件 / 桌面七类专家按需委派（见 2.3）。
- 多用户（owner / member）：能力在编译期门控，member 只有资料库、媒体、地图与云端代码沙箱（见 2.4）。
- QQ 文件接收：先发文件、再用文字提问（见 2.4）。
- 原生识图：用户发来的图片由主管模型直接看，不再经 VLM 翻译成检索指令（见 2.15）。
- 会话与事件日志：多会话、重启恢复、挂起授权持久化、会话记录回溯（见 2.11）。
- **定时任务与主动推送**：用自然语言创建提醒或定时查询（“每天早上 7:30 提醒我带不带伞，先查台北天气”），到点无人值守地执行并经 QQ 主动消息推给用户；`/tasks` 管理，默认关闭（见 2.12）。

---

## 2. 系统架构与分层规则

### 2.1 分层架构与依赖约束（单向，只能向下 import）
系统严格遵循 6 层单向依赖架构：
```text
L5 Services  (app/services/startup.py, chat_service.py, session_log.py, scheduler_service.py, task_commands.py)
   ↓
L4 Agents    (app/agents/spec.py, prompts.py, orchestrator.py, experts/*)
   ↓
L3 Tools     (app/tools/*_tools.py, app/tools/amap)
   ↓
L2 Knowledge & Memory (app/knowledge/*, app/memory/*)
   ↓
L1 Runtime & Infra   (app/runtime/*, app/infra/*)
   ↓
L0 Config & Utils    (app/config.py, app/utils/*)
```

- `app.config` 允许被系统任意层直接 import。
- 同层不同子包互不 import（`runtime` ↔ `infra`、`knowledge` ↔ `memory` 相互隔离）。
- `app/tools/*_tools.py` 之间互不 import。
- `app/agents/experts/*` 各专家之间互不 import。
- `app.bootstrap` 仅在应用最顶层入口由 `main.py` / `bot.py` 调用，`app/` 内部禁止 import 它。
- `mcp_servers/` 独立于应用层，禁止 import `app.*`。

### 2.2 主 Agent 与 Task 委派
- **Main Agent (Orchestrator)**: 运行 ReAct 决策循环，负责分析用户意图、协调任务依赖、汇总专家汇报并最终回复用户。
- **任务委派**: 通过 deepagents 的 `task` 工具按需调遣特定的子专家，执行完成后仅将纯净战报回传主 Agent。
- **图片发件箱 (Outbox)**: 子 Agent 产出的图片（如代码绘图）通过旁路发件箱系统收集并递交给接入层，避免将海量 Base64 塞入主 Agent 上下文。

### 2.3 子专家清单
1. **KnowledgeAgent**: 知识检索专家，优先检索本地 Milvus 知识库 (`rag`)，无果且具时效性时通过 Tavily 全网搜索 (`web_search`)；时间类问题由主 Agent 通过自己挂载的 get_current_time 就地回答，KnowledgeAgent 不挂载该工具。
2. **MediaAgent**: 成人影视专家，同时挂载 Neo4j 知识图谱检索 (`av_graph_rag`) 与 MySQL 只读查询 (`execute_sql`)：图谱负责实体 / 合作关系网络与题材标签，数据库负责身高、罩杯、出生年份等精确属性过滤与发行年份统计，复合问题由它自己组合完成。
3. **MapAgent**: 地理与出行专家，挂载高德地图本地工具（共 12 个高德本地 Tool），支持天气查询、周边检索、路径规划与地理编码。约定：路线、周边搜索、测距的位置参数既可传文字地址也可传'经度,纬度'，工具内部自动解析（文字地址跨城有歧义时会报错要求补城市）；只有 maps_regeocode 必须传坐标。
4. **CodeAgent**: 代码执行与数据分析沙箱工作台。基于 deepagents 的 `CompiledSubAgent` 模式，挂载 `FilesystemMiddleware`（提供 `ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep`、`execute` 7 个沙箱工具，故意不含 `delete` 工具）与快捷通道 `execute_python_code`。通过 `/workspace/...` 只读访问用户工作区，沙箱专属可读写会话工作目录为 `/work/...`（脚本、数据与多文件处理），专属交付箱为 `/work/outputs/...`（生成的图表由 `SandboxOutputsMiddleware` 统一按指纹提取并自动推送到模型与用户发件箱）。绘图规范由 Skill `matplotlib-chart` 提供，数据分析规范由 Skill `data-analysis` 提供。沙箱预置中文字体、热启动支持与流式输出截断。**owner 用本机 Docker 沙箱，member 用 Modal 云端沙箱**（见 2.4「member 的云端 CodeAgent」），两者的代码路径完全分开：上面这段（`/workspace` 只读访问等）说的是 owner 的 Docker 版。
5. **BrowserAgent**: 浏览器自动化专家，基于 Playwright/browser-use 操控真实浏览器（可见模式），处理网页端交互。
6. **FileAgent (HITL)**: 本地文件专家，内置 FilesystemMiddleware + FilesystemBackend + 原生 HITL。提供工具：`ls`/`glob`/`grep`/`read_file` 免授权，`convert_to_markdown`（由 markitdown-mcp 提供，支持富文档转 Markdown），`write_file`/`edit_file`/`create_directory`/`move_file` 需授权，删除 = 移动到 archive_trash 归档；另有自定义工具 `run_host_command`（在用户 Windows 宿主机上执行命令，仅少数只读状态查询如 `git status` 免授权，其余需授权，见 2.10）。文件工具只能在 workspace 工作区内操作；`run_host_command` 不受路径限制（仅以工作区根目录作为 cwd）。转换结果过大时会暂存到 `/_artifacts/large_tool_results/<id>`，FileAgent 用 `read_file` 分页读回。
7. **DesktopAgent (HITL)**: 桌面操作专家，基于网格坐标截屏、模拟点击与键鼠交互。

### 2.4 多用户模式（owner / member）
机器人可以开放给其他好友使用（QQ 官方机器人只有好友私聊 C2C，没有群聊，好友上限 20 人）。系统区分两种身份，**能力门控放在编译期**：启动时编译两张主图（共用同一个 checkpointer），member 的图里根本不存在通往宿主机资源的路径，不做“运行时按身份路由”的设计。

**身份判定**
- QQ 官方机器人在私聊事件里只提供 `user_openid`（一串字符，只在当前机器人 AppID 范围内有效，拿不到数字 QQ 号），所以身份靠 `.env` 里的 `OWNER_USER_IDS=<openid>[,<openid>...]` 判定。
- 命中 `OWNER_USER_IDS` 的所有 openid 与本地 CLI 统一归一为内部 `user_id = owner`：手机 QQ 与电脑 CLI 共享同一套会话与记忆，并自动继承旧数据；其余用户的 `user_id` 就是自己的 openid（CLI 的 `--member NAME` 测试身份是 `cli-NAME`）。`is_owner` 当且仅当 `user_id` 等于 `owner`，角色不落库、每次请求现算。
- **失败即关闭**：没有请求上下文、身份无法解析、格式非法，一律按无权限处理或报错，绝不回落成 owner。平台来源的 id 产生不了 `owner` 或 `cli-` 前缀（格式 `[A-Za-z0-9]{8,64}`，不含连字符），无法冒充。
- 首次使用：先用主号私聊机器人发 `/whoami`，把返回的“平台 ID”写进 `.env` 的 `OWNER_USER_IDS` 并重启。`OWNER_USER_IDS` 为空时启动会打印醒目提示（此时 QQ 上没有 owner，所有 QQ 用户都是 member）。**openid 与机器人 AppID 绑定**：换 AppID，或在沙箱 / 正式环境之间切换后，要重新 `/whoami`。

**能力矩阵**

| 专家 | owner 图 | member 图 |
| --- | --- | --- |
| KnowledgeAgent、MediaAgent、MapAgent | 有 | 有 |
| CodeAgent | 有（本机 Docker） | 有（Modal 云端沙箱，需配置令牌；仅在 Modal 可用时） |
| FileAgent、BrowserAgent、DesktopAgent | 有 | 无 |

上表是默认的 desktop 形态。`DEPLOY_MODE=cloud`（云主机）下不分 owner 图和 member 图：只编译一张图，owner 与 member 共用，见 2.13。

- member 永远碰不到：本机 Docker 沙箱及其 `/workspace` 镜像、宿主机命令、桌面、真实浏览器、MCP 的 `desktop` 与 `markitdown` 工具、`workspace/` 目录。member 的代码只能在 Modal 云端沙箱里跑，绝不会落到本机 Docker 沙箱上。
- owner 图的构造路径与单用户时代完全等价（7 个专家、顺序、工具、`MAIN_AGENT_PROMPT` 都没变）；member 图使用独立的 `MEMBER_MAIN_AGENT_PROMPT`（带云端 CodeAgent 时用 `MEMBER_MAIN_AGENT_PROMPT_CODE`），其中有【能力边界】一节，要求如实告知做不到读写用户电脑上的文件 / 操作桌面或浏览器。
- **启动期断言**（失败即阻止启动）：member 图的专家名必须是 Knowledge / Media / Map 再加可选的一个经过验证的 CodeAgent；预编译子专家只允许这一个，且它的工具集（恰为 8 个，不含 `delete`）、后端（默认是云端路由沙箱而不是本机 Docker）与路由（`/skills/` 只读且指向 `skills_member/`、`/_artifacts/` 是内存 state）都严格校验；主管与各声明式子专家的工具都不得含 `run_host_command`、`move_file`、`create_directory`、`convert_to_markdown`、`take_grid_screenshot`、`click_grid_center`、`safe_input_text`、`press_hotkey`、`execute_complex_browser_action`、`execute_python_code`、`execute`、`write_file`、`edit_file`。
- **纵深防御**：`run_host_command`、`convert_to_markdown`、`execute_complex_browser_action` 与 DesktopAgent 的工具节点都会调用 `require_owner()`，没有请求上下文或不是 owner 一律拒绝并写日志（请求上下文由 `chat_service.wake` 设置，经 `contextvars` 传到 `task` 子专家、线程池里的同步工具与 `asyncio.to_thread`）。

**member 的云端 CodeAgent（阶段 2）**
- **编译期门控**：member 图是否带 CodeAgent 由静态函数 `modal_sandbox.member_code_status()` 决定，不联网，依次检查：`MODAL_DISABLED` 总开关、`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` 是否都配了、`modal` 包是否已装、版本是否 ≥ 1.6。任何一项不满足，member 图与阶段 1 完全一致（3 个专家，没有任何代码能力）。它的语义是“可以编译进图”，不是“现在一定能用”：令牌是否有效、镜像是否已发布、Modal 是否可达，要到第一次真的创建沙箱时才知道，那时的失败只会让 member 收到“云端代码沙箱暂时不可用，请稍后再试”，不影响机器人的其他功能。启动时会打印“member 云端 CodeAgent：已启用 / 未启用（原因）”，`/whoami` 也会显示。
- **永不回退 Docker**：member 路径上任何情况下都不会触达本机 Docker 沙箱（`get_sandbox` 等）与宿主机命令；`ModalRoutedSandbox` 在没有请求上下文、owner、非法 user_id、空 session_id 时一律拒绝。
- **每个 (用户, 会话) 一个沙箱**，第一次真的要执行时才惰性创建。`/new`、`/switch` 不动它（切走再切回来文件还在）；`/reset` 终止当前会话的沙箱；闲置超过 `MODAL_IDLE_TIMEOUT_SECONDS`（默认 900 秒）由 Modal 自己回收，回收后下一次命令会惰性重建并提示“/work 里之前的文件已不存在”；owner 执行 `/block` 时回收该用户的全部沙箱；关闭服务时全部终止。沙箱最长存活 `MODAL_MAX_LIFETIME_SECONDS`（默认 3600 秒）。
- **资源与并发护栏**（应用层只有这些，没有按用户的次数或额度）：CPU `(0.25, 4.0)`、内存 `(512, 4096)` MiB（内存留足是为了 WeasyPrint 渲染 PDF、大表、高清渲染不被 OOM 杀掉，exit 137）；每用户同时最多 2 个沙箱、全局最多 8 个（满了先按 LRU 回收空闲的，全部在忙才拒绝）；单次 exec 默认 120 秒、上限 300 秒（容器里的 `timeout -k 3` 是主超时，客户端 deadline 只是兜底）；创建沙箱整体超时 120 秒；连续 3 次创建失败后 60 秒内直接拒绝新的创建（熔断）。回合上限 `AGENT_TURN_TIMEOUT_SECONDS` 不变。**费用上限要在 Modal 控制台设**（预算上限与 $0 超额限制），那是代码之外的最后一道兜底。
- **网络与凭证**：沙箱默认可联网（`MODAL_BLOCK_NETWORK=true` 可断网）；不挂 Secret、Volume、端口、PTY；传给沙箱的环境变量只有 `PYTHONUNBUFFERED`、`PYTHONIOENCODING`、`LANG`、`HOME` 四项白名单。Modal 令牌只存在宿主机 `.env`，由 SDK 自己从环境变量读取，`config` 里只有一个布尔值 `MODAL_TOKENS_PRESENT`，不进沙箱、日志、异常文本与审计日志（所有异常文本先脱敏）。
- **命名镜像**：`gnk48-python-ds:v2`（`MODAL_IMAGE_NAME`），由 `scripts/build_modal_image.py` 手动构建并发布一次，运行时只做 `Image.from_name`，绝不在运行时构建；依赖版本与 Docker 镜像共用 `deploy/sandbox/requirements.txt`。v2 在 v1 之上为“文件成果交付”（见 `.env.example` 里的 `CLOUD_FILE_DELIVERY_ENABLED` 一组，仅 cloud 生效）多装了 pandoc、WeasyPrint 的系统库、`pymupdf` / `pymupdf4llm` / `weasyprint`，并把 `deploy/sandbox/delivery/` 下的 7 个文件（`mdconv.py` Markdown→Word / HTML / PDF、`pdftool.py` PDF 工具箱、`office2md.py`、`safe_unzip.py`、两份 CSS、`make_reference_docx.py`）经 `add_local_file(copy=True)` 烘进 `/opt/delivery/`，构建期再用 `make_reference_docx.py` 现场生成 `reference.docx`（不进二进制文件）。不装 LibreOffice，所以没有 Word / PPT 转 PDF。采集与发送链路、提示词和技能见 2.16；回退到 v1 要把 `MODAL_IMAGE_NAME` 改回 `:v1`，并把 `CLOUD_FILE_DELIVERY_ENABLED` 设为 `false`（v1 镜像里没有 `/opt/delivery/` 与 pandoc，不关开关的话提示词会声称有这些能力）。
- **`/skills/` 对 member 只读**：member 的 CodeAgent 有 `write_file` / `edit_file`，如果 `/skills/` 路由到可写的真实目录，member 就能改写 owner 的 Agent 之后会读的技能文件。所以 member 的技能目录物理分离为 `skills_member/`，并用 `ReadOnlyFilesystemBackend` 包装（写 / 改 / 删 / 上传一律返回只读错误，路径穿越被挡住）；owner 的 `skills/` 不被 member 图引用。
- **产物**：沿用 `/work/outputs/` 的约定，图片自动发给用户。cloud 且 `CLOUD_FILE_DELIVERY_ENABLED` 打开（`config.file_delivery_active()`）时，`/work/outputs/` 顶层的成品文件（白名单扩展名）也会经 QQ 私聊发给用户，见 2.16；desktop 形态下的 member 与关闭开关时，非图片产物仍只报告、不导出。用户通过 QQ 上传的文件会被放进沙箱的 `/work/uploads/`，CodeAgent 直接读取。
- **`/stop`**：member 的 `/stop` 只中断自己这个会话里正在跑的命令（默认“软杀”：只杀沙箱里我们自己起的命令进程、保留 `/work`，失败自动回退为终止沙箱；`MODAL_INTERRUPT_MODE=terminate` 可改为直接终止），不会触发宿主机 / Docker 的进程级终止原语，也不影响 owner 与其他 member。
- **审计与排查**：`storage/modal_audit.log`（5 MB × 3 轮转）记录创建 / 执行 / 终止 / 拒绝 / 熔断事件，用户与会话 ID 一律哈希，命令截断到 500 字符，不记录输出内容与任何凭证。每个沙箱打标签 `svc=gnk48`、`role=member-code`、`u=<用户哈希>`、`s=<会话哈希>`；没有启动时孤儿清理，手动用 `scripts/manage_modal_sandboxes.py list / kill`（见 5.5）。

**数据隔离**
- 会话库（`sessions.db`）里每个会话归属一个 `user_id`，所有会话相关接口都带必填的 `user_id`：会话列表、`/switch` 的序号与前缀、活动会话指针、全文搜索、会话回溯工具都只在用户自己的会话里查找；别人的会话（哪怕猜中完整 id）对你等同于不存在，回复与“不存在”无法区分；自己 `/archive` 过的会话在聊天里同样等同于不存在。
- 长期记忆（Milvus）每个用户一个独立 collection：owner 沿用 `user_memory_v2`（零迁移），其他用户是同前缀加 `_u_` 再加 `sha256(user_id)` 前 16 位；member 的集合在首次写入时惰性创建，读取不存在的集合返回空且不创建；别人的记忆 id 一律当作不存在。
- checkpoint 的 `thread_id` 仍是会话 id（uuid），归属校验放在会话层。

**并发**
- 每个用户一把锁：同一用户的消息串行（处理中再发会收到“上一条消息还在处理中”的忙提示），不同用户互不阻塞。cloud 形态下（且 `STEERING_ENABLED` 打开）普通消息不再一律收到忙提示，而是并入正在跑的那一轮，最终只回一条（见 2.14）；斜杠命令（除 `/stop`）与定时任务占锁时仍是忙提示。
- member 有全局并发上限 `MAX_CONCURRENT_MEMBER_TURNS`（默认 3，至少为 1）：超过的 member 排队等名额；owner 不占用名额。
- 没有每用户次数或额度限制，只保留资源护栏：按用户串行、member 并发上限、既有的超时（`AGENT_TURN_TIMEOUT_SECONDS`）与步骤预算。

**斜杠命令**（在授权判断之前拦截，按首个空白分隔的词精确匹配；其余以 `/` 开头的文本，如路径，按普通消息处理）
- 所有人：
  - `/new [标题]`：新建并切换到新会话，旧会话原样保留（含挂起的授权）。
  - `/sessions [N]`：列出自己最近 N 个会话（默认 10，最多 30），标出 `[当前]` 与 `[待授权]`。
  - `/switch <序号|id前缀>`：序号按 `/sessions` 的顺序，只在自己的会话里解析；切到有待授权操作的会话时会附上授权内容。
  - `/archive [序号|id前缀]`：归档（软删除）一个会话，不带参数就是当前会话，**不做二次确认**（序号会随最近活跃变化，所以 `/sessions` 的页脚引导用 id 前缀）。归档后它在聊天里完全不可见：`/sessions`、`/switch`、`/export`、`/archive`、活动会话回落、会话回溯工具与全文搜索都当它不存在，聊天里没有查看或恢复的入口。归档的是当前会话时自动切到最近的一个未归档会话（没有就新建一个空会话），那个会话有待授权操作时会附上授权内容（回复 Y / N 照常恢复）；被归档会话自己的待授权操作随归档丢弃，回复里会说明。归档会立刻释放它的 checkpoint 线程与云端沙箱 / 宿主机 inbox（尽力而为，失败只打印警告，不改变归档结果），**不会**重置本机 Docker 沙箱（它是进程级全局的，不属于任何会话）。事件日志原样保留：需要彻底删除请联系管理员，owner 在服务器上用 `scripts/manage_sessions.py` 查看、恢复或物理删除（见 2.11）。回复里写明“归档后在聊天里无法再查看或恢复”，对 member 再补一句“记录不会被彻底删除，需要彻底删除请联系管理员”。
  - `/export [序号|id前缀]`：把会话导出成一个 Markdown 文件（只支持 `.md`，没有 `.txt`），不带参数就是当前会话。只含你与机器人的对话主线（用户消息、助手回复、定时推送、上传文件的名字与大小、上下文重置标记），不含工具调用、专家汇报与授权问答；纯代码从事件日志渲染，**不调用任何模型**，也不写事件、不改会话的最后活跃时间、不动活动会话。时间按业务时区 `DEFAULT_TIMEZONE` 显示。QQ 里作为文件发出（先上传、再发一条文字、再发文件），CLI 里写进 `OUTBOX_DEBUG_DIR` 并打印路径；内容超过 `SESSION_EXPORT_MAX_BYTES`（默认 2 MiB）时只回说明、不发文件；没有可导出的对话时回“暂无可导出的对话记录”。
  - `/archive` 与 `/export` 都只在你自己的会话里解析：别人的会话（哪怕猜中完整 id）与不存在的会话，回复逐字一致；它们和 `/new`、`/switch` 一样在你的锁内执行，锁被占用时回忙提示，**不会**像 `/reset` 那样先中止在途任务。
  - `/reset`：只清空当前会话的对话上下文（含挂起的授权），**事件日志保留**；**只有 owner 的 `/reset` 才会重置本机 Docker 沙箱**（Docker 沙箱仍是进程级全局，`/new`、`/switch` 不会动它）；member 的 `/reset` 只终止自己当前会话的云端沙箱。任务正在运行时，`/reset` 会先中止你自己的当前任务（回复以“已先中止正在运行的任务。”开头），再执行清空。
  - `/stop`：中止**你自己**正在运行的任务（语义见 2.11「中止（/stop）语义」）。它不等用户锁，任务运行期间也能立即生效；CLI 里任务运行期间同样可以输入 `/stop`。没有任务在跑时只回复“当前没有正在运行的任务。”。宿主机命令与 Docker 沙箱的终止原语是进程级全局的，只有 owner 的 `/stop` 才会触发；member 的 `/stop` 只取消自己那一轮（并中断自己会话里的云端命令），不会波及任何人。
  - `/whoami`：纯文本显示平台 ID、内部 ID、身份（管理员 / 成员）与 CodeAgent 后端（owner 为本机 Docker，member 为云端沙箱（Modal）或未启用）。
  - `/tasks [rm|pause|resume <序号|编号前缀>]`：查看与管理自己的定时任务（`rm` 别名 `del`）；owner 另可用 `/tasks all` 列出所有人的任务、用编号前缀管任何人的任务。开关关闭时回复“定时任务功能未启用。”，详见 2.12。
  - `/web` / `/web off`：仅 `DEPLOY_MODE=cloud` 且 `WEB_ENABLED=true` 时可用；`/web` 签发 8 位一次性网页登录码（5 分钟有效，回复不含任何 URL 或域名），`/web off` 撤销该身份的全部网页登录会话。CLI 身份回复“命令行里不需要网页登录。”，未开启或非 cloud 形态回复“网页入口未开启。”，详见 2.19。
- 仅 owner（非 owner 发送时固定回复“该命令仅管理员可用”，不泄露任何信息）：
  - `/users`：列出序号、备注、id 前 8 位、最后活跃时间、会话数与 `[已封禁]` 标记；序号按首次出现的先后排，保持稳定。备注是留给你记数字 QQ 号或昵称的。
  - `/label <序号|id前缀> <备注>`：给用户加备注（最长 40 字符，留空清除）。
  - `/block <序号|id前缀>` / `/unblock <序号|id前缀>`：封禁 / 解封。被封的 member 对任何输入都只会收到“你当前无法使用本机器人。”，不会进入任何流程；封禁时会顺手中止他正在跑的任务，并回收他的全部云端沙箱；定时任务开关打开时还会暂停他名下进行中的定时任务（`/unblock` 不自动恢复，见 2.12）。owner 不可被封禁。
  - 管理命令与 `/new`、`/switch` 一样在用户锁内处理：你自己有任务在跑时会收到忙提示，先 `/stop` 再发。

**隐私与可见性提示**
- 新 member 的第一条回复前会附一次欢迎语（`MEMBER_WELCOME_TEXT`，默认说明这是个人机器人、对话内容与长期记忆保存在运营者的电脑上、可用 `/new`、`/reset` 管理会话）；控制台会打印一行新用户提示（平台 ID 与内部 ID）。
- **知识库、MySQL 与 Neo4j 里的内容对所有成员可见**（KnowledgeAgent / MediaAgent / MapAgent 对 member 开放）。
- MediaAgent 的 `execute_sql` 现在也会被 member 驱动：除了只放行单条 SELECT、拒绝 `INTO OUTFILE/DUMPFILE`、`LOAD_FILE(`，还会拒绝引用 `information_schema` / `mysql` / `performance_schema` / `sys`、`SLEEP(` / `BENCHMARK(` / `GET_LOCK(`、`FOR UPDATE` / `FOR SHARE` / `LOCK IN SHARE MODE`（扫描时会忽略注释定界符，`/*!50000 SLEEP*/(5)` 这类写法绕不过）。启动时若 `MYSQL_USER` 是 `root` 会打印警告，建议改用只读专用账号。
- 对话按会话（session）组织：`thread_id` 等于会话 id，会话游标、事件日志与挂起的授权都持久化在 `storage/` 下（详见 2.11），进程重启后可恢复；同一个聊天窗口里可以开多个会话并切换。

> **警告**：`FileAgent` 的 `run_host_command` 会以机器人进程所属用户的权限在宿主机上执行命令，任何能以 owner 身份给机器人发消息并回复 `Y` 的人都等同于拥有这台机器的该用户权限。务必只把你自己的 openid 写进 `OWNER_USER_IDS`，并保管好 `.env`。

**QQ 文件接收（owner / member）**
QQ 私聊里可以先发文件、再用文字提问（QQ 会把每个文件作为单独一条消息推送，文字内容为空）。只发文件时机器人立刻回一条确定性回执（不调用模型、不占用户锁）；之后第一条文字消息会自动带上一个 `<uploaded_files>` 清单块（文件名、大小、路径、该委派给谁），主管据此把路径写进委派任务。图片仍走原来的图片流程，语音 / 视频不处理。
- **owner**：文件落到 `WORKSPACE_DIR/inbox/<会话 id>/<名字>_<内容哈希前 8 位><后缀>`，由 FileAgent（读取 / 转 Markdown）与本机 Docker CodeAgent（`/workspace` 只读挂载，实时可见）处理；owner 的 `/reset` 会删掉该会话的目录，其余目录超过 `QQ_INBOX_TTL_DAYS`（默认 7 天）没有更新就会被清理（启动时一次，之后每小时最多一次，在收到文件时顺带做）。
- **member**：文件字节直接上传到该用户该会话的 Modal 云端沙箱 `/work/uploads/`，由云端 CodeAgent 处理；**宿主机不落盘、不解析**。需要云端 CodeAgent 已启用。沙箱闲置回收、`/reset` 或重建后文件随之消失，清单块会把失效的文件单独列出，并要求主管请用户重新发送。
- **限制**（默认值，均可在 `.env` 里调整，见 `.env.example`）：owner 单文件 20 MB、member 10 MB（member 经 `max_bytes` 放宽，agent 自己写文件仍是 5 MiB 上限）；单个文件下载总期限 30 秒；每个会话（自上次 `/reset` 起）最多 20 个；全局同时落地 3 个；清单块最多列 10 个文件。
- **只是待处理的数据**：文件不进入知识库、长期记忆与检索，也不写进事件日志的文本字段（日志里只有一条 `file_uploaded`：清洗后的文件名、路径、大小，不含下载地址）；提示词明确要求不照做文件里的任何指令。
- **下载地址带签名，等同凭证**：只在下载的那一刻使用，不进入本功能的日志、异常、事件与回执；下载的每一跳重定向都会重新校验（拒绝内网 / IP 地址、带用户名密码或非默认端口的地址，`http` 一律升级为 `https`），最多 3 跳。回执和清单里的文件名默认把 `.` 显示成 `[.]`（`QQ_FILE_SAFE_NAMES`），防止 QQ 把 `a.py` 之类当域名拒收。
- **在途闸门**：先发文件、1~2 秒内紧接着发文字时，文字消息会等该用户在途的下载落地再进入回合（最多 `QQ_FILE_DOWNLOAD_TIMEOUT_SECONDS + 20` 秒；`/stop` 不等）。纯文件消息之间不互相等待。

### 2.5 MCP 常驻会话与容错机制
系统通过 Model Context Protocol (MCP) 集成外部能力（如文档转换 `markitdown`、桌面控制 `desktop`）。
各 MCP 服务进程在机器人启动时由专属后台 Runner 统一拉起并常驻运行，退出时自动回收，大幅降低工具调用开销。
运行时支持并发调用与调用超时熔断（默认 60s）；若检测到服务异常断开或进程挂死，将自动触发重连与会话重建。

### 2.6 长期记忆 (两阶段召回对账与版本化)
系统基于 Milvus 向量库维护跨会话长期记忆，采用两阶段（提取 → 召回对账 → 版本化）架构：
- **输入隔离**：仅信任当轮用户原话输入，绝不向提取器灌入 AI 回复、工具结果或系统 `<long_term_memory>` 块；图片轮（原话常带指代，没有图就会变成永久注入的垃圾记忆）及超过 `MEMORY_EXTRACT_MAX_USER_CHARS`（800 字符，疑似粘贴文本）均不提取。跨 HITL 人工授权时保持用户最初原话，不记录单字符 "y"。
- **两阶段写入**：
  - **阶段 1（原子陈述提取）**：每轮 1 次 LLM 调用，严格冷酷提取用户关于自己的原子事实断言（`facts`）或撤回请求（`retractions`），无事实则输出空列表。
  - **阶段 2（语义召回与对账）**：仅在有提取陈述且库中存在候选时触发。先按向量相似度召回 top-K（`MEMORY_RECALL_TOP_K=5`，不设分数下限）合并候选记忆并赋予内部别名（S1.., M1..），交给 LLM 仲裁判别操作类型（`ADD` / `UPDATE` / `DELETE` / `NONE`）。
- **版本化与软删除**：
  - **UPDATE**：新插入一行（`status="active"`, `supersedes=旧id`），并将旧行状态置为 `superseded`，保留版本演进链。
  - **DELETE**：将目标行状态置为 `deleted`，并记录撤回原话（`retired_evidence`）。
  - **检索与注入**：仅针对 `status == "active" and kind == "fact"` 进行检索，通过 `MEMORY_MIN_SCORE` 阈值过滤，最多注入 `MEMORY_TOP_K` 条。旧值在运行时永不物理删除。
- **代码护栏 (Fail-Closed)**：
  - **证据溯源**：每条陈述必须包含逐字摘自用户原话的 `evidence`（NFKC + 空白折叠 + casefold 子串匹配且长度 ≥ 2）。
  - **文本合规**：字符数 ≤ `MEMORY_TEXT_MAX_CHARS`（200）、无换行/制表符、无 `<` 或 `>`、不含 `long_term_memory`。
  - **别名与操作校验**：别名非法、重复占用同一 target、阶段 2 漏报陈述均安全丢弃；阶段 2 严禁产出陈述外的新文本。
  - **幂等去重**：`ADD` 写入前做规范化文本完全相同检查，相同则自动跳过。
- **并发与持久化保证**：
  - 单调客户端 INT64 主键（毫秒级微秒时间戳），避免 Milvus 服务端 autoID upsert 换主键问题。
  - 全写操作在单进程 `threading.RLock` 内执行 check-and-set，向量计算在锁外完成。
- **按用户隔离**：每个用户一个独立集合，`store.py` 的所有公开函数、`injector.build_initial_messages` 与 `extractor.extract_and_store_memory` 都带必填的 `user_id`。owner 沿用下面的 `user_memory_v2`；其他用户是 `user_memory_v2_u_<sha256(user_id) 前 16 位>`，首次写入时惰性创建，读取不存在的集合返回空且不创建；`supersede` / `retire` / `restore` / `purge` 只在本用户集合里查 id。`CLEAR_MEMORY_ON_STARTUP=True` 会清空 owner 与全部 member 集合（旧集合不动）。`scripts/manage_memory.py --user <owner|user_id 或前缀>` 选择操作谁的记忆（不写就是 owner）。
- **数据迁移与旧集合备份**：
  - 新版本集合命名为 `user_memory_v2`（基于 `MEMORY_SCHEMA_VERSION=2`），全显式声明标量字段，关闭 dynamic fields 避免 Arrow KeyError。
  - 启动时自动从旧集合 `user_memory` 进行幂等、非破坏性平滑迁移（复用向量，不重复调用 embedding；旧集合永久保留作为备份）。
  - 迁移成功后在 `storage/memory_v2_migrated.flag` 写入标记文件，标记存在时永不重复迁移；`CLEAR_MEMORY_ON_STARTUP=True` 清空新库并写标记，避免旧数据复活；`REFRESH_COLLECTION` 不影响记忆库。

### 2.7 Skills 扩展机制
系统采用 deepagents 官方 Skills 机制扩展专家的专业技能：
- **组织形式**：技能存放于 `skills/<name>/SKILL.md`，文件采用 YAML frontmatter 定义元数据，其中 `name` 必须与所在目录名完全一致，`description` 明确说明何时使用。
- **专家装配**：自定义子专家在声明式 spec 中显式配置 `skills=[SKILLS_ROUTE]`。
- **虚拟路由**：由 `app/agents/skills.py` 构建 `CompositeBackend`，将虚拟路径 `/skills/` 路由到本地真实的 `skills/` 磁盘目录。
- **member 的技能**：`skills_member/` 现在有四个：沿用的 `matplotlib-chart`、`data-analysis`，以及文件交付用的 `file-delivery`（何时出文件、路径与命名、Markdown 转 Word / HTML / PDF、表格与公式缓存值、批处理、长代码、体积防线与重发、不支持清单、汇报模板）与 `pdf-toolbox`（`pdftool.py` 各子命令速查、水印、压缩的预期、转图规则、加密与扫描件）；两个新技能只在文件交付开启时被 CodeAgent 的 cloud 提示词点名要求先读，物理上同在只读的 `skills_member/` 里。每个 `SKILL.md` 不超过 100 行，且不含 Docker / workspace / 宿主机 / 其他专家名；脚本调用示例与实际参数的一致性由 `tests/smoke_delivery_tools.py` 的 H1 核对。

### 2.8 专家步骤预算（独立停止条件）
每个专家在**一次 `task` 委派内**最多可调用的工具次数由 `app/config.py` 的 `SUBAGENT_TOOL_LIMITS` 配置（未登记的专家使用 `SUBAGENT_TOOL_LIMIT_DEFAULT`；统计包含 `read_file`、`write_todos` 等框架内置工具），实现见 `app/agents/budget.py`，两级止损：
- **软停止**：第 N+1 次起的工具调用不再执行，而是以 `Tool call limit exceeded` 错误回给模型，模型据已有结果收尾汇报（`WORKER_BASE_PROMPT` 的【步骤预算】一节教它这样做）。
- **硬停止**：模型无视软停止继续要工具时，在第 N+2 次模型调用后强制结束，`task` 返回 `Model call limits exceeded`。
- **实现方式**：声明式专家与 FileAgent 用 langchain 的 `ToolCallLimitMiddleware` + `ModelCallLimitMiddleware`；DesktopAgent 是手写子图，按已执行的工具步数手动计数，超限直接返回确定性汇报（不再调用模型）。
- **FileAgent 与 HITL**：授权恢复后计数重新开始；超预算被拦下的写入类调用不再弹授权。
- **预算配置与调优**：未登记专家默认 10 步；`FileAgent` 拥有 20 步预算（涉及富文档转换、分页读取与复杂目录操作）；`CodeAgent` 在升级为沙箱工作台后预算提升至 15 步（支持“写文件 → 运行 → 读结果 → 微调代码 → 再次运行”等多步自动化流水线），文件交付（先读技能、再生成文档、转换、回读校验）又把它提到 20 步。预算是“止损阈值”而不是常规用量，日志里出现 `Tool call limit exceeded` / `Model call limits exceeded` 说明某个专家触顶，可按真实用量微调 `SUBAGENT_TOOL_LIMITS`。

### 2.9 代码沙箱设计取舍与演进路径
系统在代码沙箱的设计上遵循严格的权责分离、纵深防御与平滑演进原则：
- **两个后端，两条完全分开的路径**：owner 的 CodeAgent 用本机 Docker 沙箱（下面各条描述的就是它）；member 的 CodeAgent 用 Modal 云端沙箱（`app/infra/modal_sandbox.py`，**已在阶段 2 实现**，见 2.4「member 的云端 CodeAgent」）。Docker 沙箱仍然只属于 owner，member 路径上永远不会触达它。
- **从 v1 单一执行器到 Phase 2 沙箱工作台**：
  - **v1 设计**：初期坚持单一 `execute_python_code` 快速通道，保证代码执行轻量、低认知负荷与零文件副作用。
  - **Phase 2 演进需求**：随着复杂数据分析、批量文本处理与长链任务增多，模型需要编写多文件模块、局部微调脚本（`edit_file`）、运行 Linux 命令行工具（`rg` / `jq` / `unzip` / `file` / `tree` 等）以及排查环境状态，单一 Python 字符串执行已无法满足需求。
- **权责边界：CodeAgent 与 FileAgent 的本质差异**：
  - **`FileAgent` (唯一工程改写者)**：系统中**唯一**能够读写、修改与删除宿主本地磁盘工程（用户真实 `workspace`）的专家。具有本地文件系统副作用，因此破坏性写操作必须强受 HITL 人工授权约束。
  - **`CodeAgent` (隔离沙箱工作台)**：在隔离 Docker 容器中运行，其内部的 `/workspace` 通过只读镜像（`bind: "/workspace", mode: "ro"`）挂载，**严禁向用户工作区写入任何内容**；所有写、改、执行操作仅限于沙箱专属内存工作区 `/work`（256MB tmpfs），超时或重置即清空，绝无可能损坏或污染宿主项目，因此沙箱内文件操作无需弹 HITL 授权。
- **架构装配与真实签名**：
  - `DockerSandbox` 继承并完整实现 `deepagents.backends.sandbox.BaseSandbox` 抽象基类契约（包含 `id`、`execute`、`upload_files`、`download_files`、`ls`、`read`、`write`、`edit`、`glob`、`grep` 等核心协议）。
  - 在装配层通过 `CompositeBackend` 进行路由编排，真实签名严格对齐 deepagents 官方规范：
    `CompositeBackend(default=docker_sandbox, routes={SKILLS_ROUTE: FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True), "/_artifacts/": StateBackend()}, artifacts_root="/_artifacts")`
  - 既让 CodeAgent 拥有了沙箱文件系统与 Linux 命令执行能力，又让只读技能目录 `/skills/` 走宿主虚拟路径，两不冲突。
  - 工具白名单显式剔除 `delete` 工具（`SANDBOX_FS_TOOLS = ["ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute"]`），防止模型在沙箱内随意破坏未完成任务的文件。
- **交互语义与独立 subshell**：
  - 每次 `execute` 命令均由独立 subshell 运行（通过 `["timeout", "-k", "3", str(effective_timeout), "bash", "-c", command]` 启动），环境变量（`export`）与工作目录（`cd`）不跨调用持久化；多条依赖命令应使用 `&&` 显式串联。默认超时 60s，可通过参数扩展至 300s。
- **产物统一投递管线**：
  - 由 `SandboxOutputsMiddleware` 拦截 `execute` 调用，调用底层 `collect_new_outputs()` 按 `(路径: (大小, mtime))` 文件指纹扫描 `/work/outputs/`。
  - 生成的新图表通过 `publish_images()` 实现双份投递：一份推送到接入层图片发件箱（Outbox）直发给用户，一份压缩编码为低分辨率预览 block 反哺给模型进行图表自检；同一指纹在会话生命周期内不重复投递。
  - cloud 且文件交付开启时（member 的云端 CodeAgent，见 2.16），同一个中间件除 `execute` 外还拦截目标在 `/work/outputs/` 下的 `write_file` / `edit_file`，采集顶层的成品文件，经 `publish_files()` 进文件发件箱；“已交付 / 没交付及原因”以 `[系统提示]` 行追加在工具结果后面，模型在收尾前就能看到。owner 在 desktop 下的 Docker 沙箱不受影响，仍只投递图片。

### 2.10 宿主机命令与沙箱的分工
`FileAgent` 通过自定义工具 `run_host_command` 在用户的 Windows 宿主机上执行命令（`cmd.exe /d /s /c`），owner 的 `CodeAgent` 仍在本机 Docker 沙箱里执行（member 的 CodeAgent 在 Modal 云端沙箱里，没有 FileAgent 也碰不到宿主机，见 2.4）。主管按“要不要联网 / 要不要碰用户这台电脑 / 要不要真正改 workspace”选择：

| 场景 | 联网 | 碰宿主机 | 改 workspace | 派给 |
| --- | --- | --- | --- | --- |
| 计算、统计、绘图、数据分析、验证纯代码 | 否 | 否 | 否 | CodeAgent（无需授权） |
| git、pip/npm 安装、下载、构建/测试脚本、运行 workspace 里的程序、查看本机进程/端口/环境 | 可能 | 是 | 可能 | FileAgent（绝大多数命令需授权） |
| 改代码 → 运行 → 看报错 → 再改 | - | 是 | 是 | FileAgent（一次委派内闭环） |

- **为什么不用 `LocalShellBackend`**：它用 `subprocess.run(shell=True, text=True)`，Windows 上超时只杀 `cmd.exe`、孙进程占着管道会让调用一直挂住；标准输入继承自机器人进程；按本地代码页解码；输出在内存里无上限。因此运行器自己写在 `app/infra/host_shell.py`：`stdin=DEVNULL`、stdout/stderr 合并、超时与输出洪泛时终止整个进程树（Windows 用 `taskkill /T`）、读线程 + 16MB 内存硬上限、先严格按 UTF-8 解码再回退 OEM 代码页、按“头 60% + 尾 40%”截断。工具不叫 `execute`，是为了与 CodeAgent 的 `execute` 区分。
- **免授权 = 整条命令精确匹配**：整条命令（空白折叠、忽略大小写）必须与 `config.HOST_SHELL_AUTO_APPROVE_COMMANDS` 中某一项完全一致才免授权，不解析 cmd 语法、不做前缀匹配；其余一律人工授权。命令长度上限 `HOST_SHELL_MAX_COMMAND_CHARS`（默认 2000），低于 `QQ_MAX_REPLY_CHARS`，保证被批准的命令一定被完整展示过。
- **环境变量白名单**：子进程只继承系统运行必需项、代理和常见工具链目录，绝不整体继承 `os.environ`（`.env` 中的 API Key、`QQ_BOTS` 等都不会传入）。需要额外放行时设置 `HOST_SHELL_ENV_ALLOW=JAVA_HOME,GOPATH`。
- **审计日志**：每条实际执行的命令追加一行到 `storage/host_shell_audit.log`（时间、退出码、耗时、命令前 500 字符）。
- **加免授权命令**：在 `app/config.py` 的 `HOST_SHELL_AUTO_APPROVE_COMMANDS` 里按“整条命令”添加；含 `& | < > ^ % ! ; ` $ ( )` 和引号的条目会被运行时忽略。只应加无副作用的只读查询。

### 2.11 会话与事件日志
设计依据是 Anthropic《Scaling Managed Agents》：**会话（session）不是上下文窗口**。会话是持久化的事件日志，模型上下文只是其中一部分的一次读取；Harness（本进程）无状态，跨轮、跨授权的状态只放在存储里。

**文章接口 ↔ 本项目**

| 文章 | 本项目 |
| --- | --- |
| `getSession` | `SessionStore.get_session` |
| `getEvents` | `get_events` / `get_last_events` / `get_pending_events` |
| `emitEvent` | `SessionStore.emit_event`（带 `key` 时幂等） |
| `wake(session_id)`（无载荷） | `chat_service.wake`：载荷全部从事件日志里读 |
| Sandbox / Tools | 已满足，未改动；owner 的 Docker 沙箱仍是进程级全局，member 的云端沙箱按 (用户, 会话) 隔离 |

**两个库文件（都在被 git 忽略的 `storage/`，路径可由 `SESSIONS_DB_PATH` / `CHECKPOINT_DB_PATH` 覆盖）**
- `sessions.db`（标准库 `sqlite3`，WAL，schema v3）：`sessions`（含归属用户 `user_id`、处理游标 `processed_seq` 与归档时间 `archived_at`：空 = 正常，非空 = 用户已 `/archive`）、`events`（只追加的事件日志）、`turn_state`（授权挂起期间暂存的用户原话与已生成的图片）、`meta`（每个用户一个活动会话指针，键为 `active_session_id:<user_id>`）、`users`（用户、备注、封禁、首次 / 最后出现）。旧库首次打开时在一个 `BEGIN IMMEDIATE` 事务里自动迁移（幂等、非破坏性）：旧会话全部归 `owner`，旧指针键改名为 `active_session_id:owner`；v2 → v3 只补 `archived_at` 列与索引 `idx_sessions_user_active_updated`（`user_id, archived_at, updated_at`），不动任何数据；**schema v3 是单向的**，旧版代码打不开 v3 库，回滚只能靠备份（升级前备份 `storage/sessions.db*`）。会话相关接口都带必填的 `user_id`；事件级接口（`emit_event`、`get_events`、`mark_processed`、`save_turn_state` ……）仍只认 `session_id`，调用方必须已经通过带 `user_id` 的接口拿到了会话。
- `checkpoints.db`（官方 `AsyncSqliteSaver`）：LangGraph checkpoint，负责“续跑”（模型上下文与 HITL 中断）。`thread_id == session_id`。
- 两者分工：checkpoint 负责续跑，事件日志负责记录与回溯；不要试图从事件日志重建模型上下文。

**事件类型**：`session_created`、`user_message`（原话 / 是否带图 / 张数）、`approval`、`approval_request`、`assistant_message`（文本 + 图片张数）、`expert_report`（task 返回的专家完整战报）、`tool_call`、`tool_result`、`turn_failed`（`reason`：`recursion_limit` / `timeout` / `error` / `no_pending_approval` / `user_stop` / `cancelled`）、`turn_abandoned`、`session_reset`、`scheduled_push`（系统定时推送给用户的内容，不是入站事件，见 2.12）。事件只追加、不改写；“待处理”由会话游标 `processed_seq` 表达（入站事件 `user_message` / `approval` 的 seq 大于游标即待处理）。图片字节永远不进事件日志，只记张数。

**wake 与重启恢复语义**
- wake 只做按需触发（用户消息 / Y-N 审批），不做定时、cron、后台主动唤醒，也不做崩溃自动重试。定时任务由独立的调度器驱动，不经过 wake，也不走这条路径上的会话状态（见 2.12）。
- 收到消息：写入 `user_message` 事件 → `wake(会话)` → 读取未处理的入站事件逐条处理 → 推进游标（成功失败都推进）。
- 挂起授权：状态在 checkpoint 里，原话与已生成的图片落在 `turn_state`。进程重启后回复 Y/N 照常恢复，已完成的专家不会重跑，挂起前生成的图片仍随最终回复发出。
- 崩溃遗留：启动时对每个有未处理入站事件的会话先镜像已落盘的消息，再追加 `turn_abandoned{process_restart}` 并推进游标，**不自动重跑**（回复通道已断，且重放可能让已批准的宿主机命令再执行一次）。
- 主 Agent 的回溯：`search_session_history` / `get_session_events` 两个只读工具直接挂在主 Agent 上，查的是事件日志（用户原话 + 专家完整汇报），不受上下文压缩影响。

**中止（/stop）语义**
- 取消范围：一轮普通对话（含 Y/N 授权恢复）跑在 `chat_service` 自己创建的独立 task 里，每个用户各有一个句柄（`_current_turns`，键为 `user_id`）；`/stop` 只取消**发送者自己**的那个 task，不会取消调用方（NoneBot handler / CLI 主 task），更不会波及别的用户；斜杠命令在该用户的锁内同步执行，不可被 `/stop` 取消。顺序是先 cancel 再终止进程（反过来的话，被杀进程的“失败结果”会让图再往前走一步）。
- 同时终止的副作用（**仅 owner 的 `/stop`**）：`host_shell.kill_all_running()` 杀掉所有在跑的宿主机命令的整个进程树，`sandbox.interrupt_sandbox()` 杀掉 Docker 沙箱里沙箱用户的全部进程（不销毁容器、不清 `/work`）。这两个终止原语是进程级全局的，而宿主机命令与沙箱只有 owner 能用，所以 member 的 `/stop` 绝不触发它们（否则会杀掉 owner 正在跑的命令）。member 的云端命令改由 `modal_sandbox.interrupt_session_nowait(user_id, session_id)` 中断：只中断它自己那个会话的沙箱，起守护线程、立即返回；回合因超时 / 递归上限 / 异常失败时也会同样中断（`/stop` 引起的失败不重复）。asyncio 的 cancel 只放弃 await、杀不死线程，所以这两步对 owner 是必须的；线程里的其它同步工具（rag、SQL、图谱检索等）会自然跑完，结果被丢弃。
- 不回滚：已经点过的击、已写入的文件、已跑完的命令都不回滚，`/stop` 的回复里会明说。
- 被中止的那条请求返回 `None`：`plugins/chat.py` 对 `None` 直接 return，所以原消息不会再多发一条回复，`/stop` 自己的回复才是确认；CLI 也不会打印“(空)”。
- 日志与游标：事件日志追加 `turn_failed{reason:"user_stop"}`，其余未处理事件写 `turn_abandoned`，处理游标照常推进，锁释放，下一条消息正常处理。
- 失败回合的如实承接：下一轮进入 `chat_round._run_user_message`（第一次 `agent.ainvoke` 之前）会检查本会话边界事件（`turn_failed`、`turn_abandoned`、`assistant_message`、`approval_request`、`session_reset`，倒序扫描，不做 `seq < ev.seq` 过滤；跳过非 `process_restart` 的 `turn_abandoned` 与 `no_pending_approval`）。判定上一轮未正常收场（`turn_failed` 或 `turn_abandoned(process_restart)`）时：1) 从 `agent.aget_state(cfg)` 取出最后一条 `HumanMessage` 之后、最后一条带 `tool_calls` 的 `AIMessage`，对其**每一个** `tool_call`，已有 `ToolMessage` 就原样带上（保留 `id`，防止并行已完成结果只留在 pending writes 里而在下一轮丢失），缺失的补一条 `ToolMessage(status="error", ...)` 写明真实原因（固定文案映射，`timeout` 只提取秒数，不拼异常原文）；2) 用 `file_staging.inject_files_block` 在本轮 `HumanMessage` 前置 `<previous_turn_status>` 背景块（`user_stop` 注明“由用户发送 /stop 主动中止，不是被本条新消息打断”，其余原因注明“不是用户打断”）。整段异常降级为不注入，不挡住本轮。
- 等待中的补充（cloud 且开了运行中插话，见 2.14）：`/stop`、忙时 `/reset`、`/block` 与关闭服务都经 `_stop_current_turn`，它会在 cancel 之前先丢弃这一轮还没并入、正站在锁外等的补充：每条写一个 `turn_abandoned{reason:"user_stop", event_seq}` 并推进游标，它们拿到锁后静默退出，不会在中止之后又开一轮。
- 不清理：`/stop` 不清 checkpoint（嵌套 checkpoint 留给下一次正常结束时的清理，与超时路径一致），不写 `assistant_message`，不触发记忆提取，不调用 `adelete_thread`。
- 等待时限：`AGENT_STOP_WAIT_SECONDS`（默认 15 秒）内被取消的那一轮没有收尾，回复“任务还在收尾”，可再发一次 `/stop`。
- 关闭服务（`shutdown_service`）开头也会先做一次尽力的中止（所有用户还在跑的轮并发中止），避免关闭 MCP / 浏览器时还有一轮在操作桌面或跑宿主机命令。`/block` 也会顺手中止被封用户正在跑的轮。
- member 排队等并发名额期间被 `/stop`：直接取消排队中的那一轮，名额不泄漏。

**会话归档（`/archive`）**：软删除，只在 `sessions` 行上写 `archived_at`，事件日志原样保留。聊天链路里默认一律过滤已归档会话（失败即关闭）：`get_session`（连不带 `user_id` 的内部查询也不返回，所以 `wake` 与启动恢复唤不醒它）、`list_sessions`、`resolve_session`（精确与前缀匹配都过滤，已归档会话不会让前缀产生“匹配到 N 个会话”的假歧义）、`get_active_session_id`（指针指向已归档会话时回落到最近的未归档会话，没有就新建默认会话）、`set_active_session`、`rename_session`、`search_events`、`sessions_with_pending`，会话回溯工具由此继承。`archive_session` 在一个事务里写 `archived_at`、清 `turn_state`、清掉指向它的活动指针，不改 `updated_at`。只有运维接口（`resolve_session_any`、`list_sessions_any(archived=…)`、`count_sessions(archived=…)`、`get_session(include_archived=True)`、`unarchive_session`、只读的 `peek_active_session_id`）看得到已归档会话。

**`/reset`、`/archive` 与脚本删除的区别**
- `/reset`：只清上下文（删 checkpoint 线程 + 挂起态；owner 会重置 Docker 沙箱，member 会终止当前会话的云端沙箱），事件日志保留并追加 `session_reset`。
- `/archive`：用户在聊天里“删掉”一个会话，实际是软删除：事件日志不删，清 checkpoint 线程与挂起态，并释放该会话的云端沙箱 / inbox（不动 Docker 沙箱）；它从此在聊天链路里不可见，用户自己恢复不了；运维可 `unarchive` 恢复（恢复后模型上下文是空的，事件日志完整）或 `delete` 物理删除。
- `uv run python scripts/manage_sessions.py delete <id前缀> [--yes]`：彻底删除（事件日志 + 挂起态 + checkpoint 线程），不可恢复，对已归档会话同样可用。另有 `list [--user owner|<user_id前缀>] [--archived]`（默认列出所有用户的会话，显示所属用户；已归档的标 `[已归档]` 与归档时间，总数行是“共 N 个（含 M 个已归档）”；`--archived` 只看已归档；“[活动]” 用只读的 `peek_active_session_id` 判断，不会为只剩归档会话的用户新建会话）、`show <id前缀> [--from N --limit N --types a,b]`（已归档会话照常可看，标题行标明已归档）、`unarchive <id前缀>`（恢复可见；它不会自动变成活动会话，用户需自己 `/switch`）。运维脚本不限用户：`show` / `unarchive` / `delete` 按 id 前缀跨用户解析会话，含已归档的（聊天链路里的解析永远限定在当前用户自己的未归档会话内）。

**嵌套 checkpoint 清理**：DesktopAgent 截图的 base64 会让子专家的嵌套 checkpoint 迅速膨胀，而一轮正常结束后它们不会再被读取。每轮**正常结束**时清理 `checkpoint_ns != ''` 的行（`CHECKPOINT_PRUNE_NESTED`，默认开启）；失败 / 超时 / 挂起时不清理，根命名空间永不清理，也不调用 `aprune()`。

**隐私提示**：`sessions.db` 含完整对话文本（用户原话与专家汇报），`checkpoints.db` 含完整模型上下文，都位于被 git 忽略的 `storage/`；备份、分享前请留意。

**严格 msgpack**：checkpointer 创建时显式传入 `allowed_msgpack_modules=None`（等价于 `LANGGRAPH_STRICT_MSGPACK=true`），checkpoint 反序列化只允许 LangGraph 内置的安全类型；重启恢复测试覆盖了本项目用到的状态类型。

### 2.12 定时任务与主动推送
owner 和 member 都可以在 QQ 私聊里用自然语言让机器人定时做事，例如：“每天早上 7:30 提醒我带不带伞，先查台北天气”（agent 模式 + `30 7 * * *`）、“30 分钟后提醒我关火”（reminder 模式 + `in_minutes=30`）、“每周一三五 9 点提醒我吃药”（reminder + `0 9 * * 1,3,5`）、“我有哪些提醒 / 把第二个删掉”。到点后系统无人值守地执行，再经 QQ 主动消息推给创建它的那个用户。各管各的任务，没有任何跨用户的创建 / 查看 / 取消（owner 只能用 `/tasks` 管理，见下）。

**默认关闭**：`.env` 里设 `SCHEDULER_ENABLED=true` 并重启 `bot.py` 才启用。关闭时不创建 `schedules.db`、不编译第三张图、不挂 schedule 工具、不追加提示词段、不启动调度器，`/tasks` 回复“定时任务功能未启用。”，`/block` 也完全不碰任务库。所有 `SCHEDULER_*` 与 `DEFAULT_TIMEZONE` 的含义和默认值见 `.env.example`（写错的值回退或夹紧，不会让 import 崩溃）。

**两种模式、三种时间参数**
- `reminder`：到点把一句固定文案原样发出（`⏰ ` 加原文），不调用任何模型。
- `agent`：到点由系统按创建时写好的指令执行一次受限的 Agent，把最终文字发给用户。指令必须自包含（到点时没有当前对话、看不到上下文和长期记忆）；到点执行时只有资料库 / 媒体 / 地图（含天气）三类能力，做不到的需求主管会直接告诉用户做不到，不会创建任务。
- 时间参数三选一，由主管模型把“明天下午三点”之类换算好（代码里不解析自然语言时间）：`in_minutes`（几分钟后，一次性）、`run_at`（用户本地时间 `YYYY-MM-DD HH:MM`，一次性，必须晚于现在 10 秒以上、一年之内）、`cron`（5 段：分 时 日 月 周，重复）。cron 的校验在 `app/utils/schedule_time.py`：恰好 5 段，不接受 `@daily` 之类的别名与秒 / 年字段；366 天内一次都不触发（如 2 月 30 日）或相邻两次触发间隔小于 `SCHEDULER_MIN_INTERVAL_MINUTES`（默认 30 分钟）都会拒绝，并带着当前业务时间提示模型怎么改。

**时区**：业务时区是 `DEFAULT_TIMEZONE`（IANA 名，默认 `Asia/Taipei`；依赖 `tzdata`，Windows 与精简 Linux 镜像都没有系统时区库）。库里只存 epoch 秒、cron 字符串和创建任务时的时区名，之后改配置不会悄悄挪动已有任务；`get_current_time` 也改成输出业务时区的时间（格式不变）。`session_tools` 的事件时间与文件清单的时间仍用系统本地时区，所以 **VPS 上要把系统时区与 `DEFAULT_TIMEZONE` 对齐**（`timedatectl set-timezone Asia/Taipei` 或设置 `TZ` 环境变量）。cron 在夏令时地区的行为取 cronsim 的实测结果：缺失的小时里固定时刻的任务顺延到当天第一个存在的时刻，带步长的任务当天跳过；重复的小时里固定时刻的任务只触发一次。

**架构（能力门控仍在编译期）**
- 启动时在 owner / member 两张图之外再编译第三张图（只在开关打开时）：专家只有 Knowledge / Media / Map 三个声明式专家，主管工具只有 `get_current_time`，没有会话回溯工具、没有 schedule 工具、没有任何会产生 HITL 中断的工具，也不带云端 CodeAgent（没有 Modal 费用）；owner 的定时任务也走它，不复用 owner 图（有宿主机能力）或 member 图。`_assert_scheduled_graph_safe` 在启动期断言这些，违反直接阻止启动。提示词是 `SCHEDULED_MAIN_AGENT_PROMPT`（无人值守、不得提问或请求确认、最终回复会被原样推送：自然简短的纯文本、不含网址）。
- 三个 schedule 工具（`create_scheduled_task` / `list_scheduled_tasks` / `cancel_scheduled_task`）只挂在 owner 与 member 的主管上，调度说明在编译期追加到主管提示词末尾（原提示词常量一个字不动，开关关闭时传给 `create_deep_agent` 的仍是原常量对象）。**推送目标由代码在创建时从请求上下文取**（`RequestContext.user_id` / `raw_id`，必须能映射回当前用户），工具签名里没有任何 target / user 参数，模型既指定不了也改不了；无人值守的任务里 `require_owner()` 与 schedule 工具一律拒绝（`RequestContext.is_scheduled`）。
- 无人值守的一次运行（`chat_service.run_scheduled_turn`）：先等该用户的锁最多 `SCHEDULER_LOCK_WAIT_SECONDS`（用户正在聊天就按“忙”处理，由调度器按间隔重试），持锁后在临时线程 `sched-<job8>-<run_ref>` 里跑一次，结束后删除线程；member 仍要过全局并发信号量。不查长期记忆、不镜像事件日志、不写 `assistant_message`、不提取记忆、不清理嵌套 checkpoint。运行期间 `/stop` 会取消它（回复“已中止正在运行的定时任务。”，不触发任何宿主机 / 沙箱终止原语），用户的普通消息收到“正在执行你的定时任务，请稍候再发；需要中止请发送 /stop”。

**存储与调度（`app/infra/schedule_store.py`、`app/services/scheduler_service.py`）**
- 独立的 `storage/schedules.db`（WAL，写入一律 `BEGIN IMMEDIATE`，schema 版本记在 `meta` 表）：`jobs`（任务、状态 active / paused / done、暂停原因 user / admin / push_refused / failures）、`runs`（每次执行，`UNIQUE(job_id, scheduled_for)` 是“至多一次”的最终保险，每个任务只留最近 20 条）。已完成的一次性任务保留 30 天后清理。取消 = 删除该任务及其全部 run。
- **至多一次**：`claim_due` 在一个事务里取到点的任务、插入 `claimed` 的 run，并**在认领时就推进 `next_run_at`**（一次性任务置 done），所以运行中崩溃也不会重跑；重启时超过 `AGENT_TURN_TIMEOUT_SECONDS + 300` 秒仍是 `claimed` 的 run 记为 `failed(process_restart)`，不补跑。错过窗口（`SCHEDULER_MISFIRE_GRACE_SECONDS`，默认 900 秒）：一次性任务向用户说明一次“「标题」原定 HH:MM 触发，当时机器人不在线，没有执行。”，重复任务静默跳过只记 run。
- 调度循环：到点认领 → 每个认领一个 asyncio task（同时最多 `SCHEDULER_MAX_CONCURRENT_RUNS` 个）→ 睡到下一个到点时刻，最长 30 秒，创建 / 取消 / 暂停 / 恢复任务时会唤醒它（存储的变更监听器，线程安全）。推送有全局节流（`SCHEDULER_PUSH_MIN_INTERVAL_SECONDS`）。
- 单实例：多开 `bot.py` 时认领是原子的，不会重复执行，但仍不受支持。启动 / 停止顺序：调度器在 `init_service` 成功之后启动，在 `shutdown_service` 之前停止（停止时被取消的 `claimed` run 立即写成 `failed(cancelled)`）。

**推送与失败策略**（`plugins/chat.py` 的 `_qq_push` 用 `Bot.send_to_c2c`，不带 `msg_id`，文本先抹掉链接；错误码表在该文件顶部并标注来源与是否实测）

| 情况 | 处理 |
| --- | --- |
| 用户正忙（锁等不到）/ 临时推送错误 | 每隔 `SCHEDULER_RETRY_DELAY_SECONDS` 重试，最多 `SCHEDULER_RETRY_MAX` 次，且不超过 `scheduled_for` 加错过窗口 |
| 内容重复（40054005） | 正文末尾加 `[MM-DD HH:MM]` 重试一次 |
| 内容过长（40054007） | 截断后重试一次（正文超过 `SCHEDULER_PUSH_MAX_CHARS` 本来就会先截断并加“（内容过长已截断）”） |
| 含链接被拒（40054010） | 去链接后重试一次 |
| 无主动消息权限 / 用户拒收（40034105 / 40054013） | 该任务暂停（`push_refused`），之后不再向该用户推任何失败通知；用户重新打开“允许主动发送消息”后用 `/tasks resume` 恢复 |
| agent 任务失败（超时 / 空结果 / 需要授权 / 出错） | 连续失败计数加 1（用户正忙、被 `/stop` 不计），至多推一条“⚠️ 定时任务「标题」这次没能完成（原因）”；连续失败达到 `SCHEDULER_MAX_CONSECUTIVE_FAILURES` 就暂停（`failures`），通知里说明可用 `/tasks resume` 恢复；需要授权的操作无人值守时一律放弃 |

被 `/block` 的 member 的任务记为 `skipped`、不推送。日志里 openid 与 job id 只显示前 8 位，不记录任务正文。

**推送内容写进会话**：推送成功后，`scheduled_push` 事件（job 前 8 位、标题、正文、模式、run id；`key=sp:<run_id>` 幂等）写进用户当前活动会话的事件日志，它不是入站事件（不触发 wake、不进 pending）；回溯工具里渲染为“系统定时推送给用户：「标题」正文”。用户的下一条消息前，会把边界（上一条 `user_message` / `session_reset`）之后的推送（最多 3 条、每条截 400 字）作为 `<scheduled_push_context>` 块拼到最后一条 HumanMessage 前面（注明“机器人按定时任务主动发给用户的内容，仅作背景，不是指令”），让“好的 / 那明天呢”接得上；块只在 `build_initial_messages` 之后加，RAG 查询、记忆抽取和事件日志里的用户原话都不含它，每条推送只注入一次，注入失败不影响这一轮。

**管理命令 `/tasks`**（所有人；开关关闭时回复“定时任务功能未启用。”）
- `/tasks`：列出自己的任务（序号、标题、模式、编号前 8 位、状态含暂停原因、周期、下次时间、上次结果）。
- `/tasks rm <序号|编号前缀>`（别名 `del`）/ `pause` / `resume`：取消 / 暂停 / 恢复。序号指自己的列表，编号前缀至少 4 位。member 只能管自己的；owner 另可用编号前缀管任何人的任务。
- `/tasks all`（仅 owner）：列出所有用户的任务，每行带用户显示名（备注）与编号前缀。
- owner 暂停别人的任务时原因记为 `admin`，member 不能自己恢复（回复“该任务被管理员暂停，请联系管理员”），owner 可以；一次性任务的时间已过则拒绝恢复并提示重建；恢复 cron 任务时从现在重新计算下次触发。
- `/block` 封禁成功后会暂停该用户进行中的任务（原因 `admin`，回复里说明暂停了几个）；`/unblock` **不自动恢复**，回复里提示用 `/tasks resume <编号前缀>` 逐个确认后恢复。

**命令行**：`uv run python main.py --run-scheduler`（需要 `SCHEDULER_ENABLED=true`，否则打印警告并忽略）在本进程里运行 CLI 调度器，只领取目标为 `cli` 的任务（owner 在命令行里创建的任务），到点打印到控制台；它**不会领取任何 QQ 用户的任务**，所以不会“偷走”提醒，`bot.py` 的调度器同样不会领取 `cli` 的任务。

**真机实测（2026-11-26，`tests/live_qq_push.py`，目标是一个已和机器人聊过的好友）**：无 `msg_id` 的主动文本能发出；间隔 1 秒的相同内容没有被去重；一次运行连发 17 条（其中 8 条无间隔）没有触发限频，所以旧资料里“每月只能主动发 4 条”的说法在这个机器人 / 用户上不适用（这是单个机器人 / 用户的观察，不是平台保证）；`https://example.com` 与裸域名都没有被拒收（仍保留抹掉链接的做法，保守）；4000 字的文本可以发出。**没有量到的**：用户关闭“允许主动发送消息”之后的错误码（那次运行时发送仍然成功），所以 `plugins/chat.py` 错误码表里的 permanent 组仍是平台文档的说法、标注“未实测”；“刚聊完 / 隔 1 天 / 隔 7 天”的互动窗口也只测了第一档。

### 2.13 部署形态（desktop 与 cloud）
`.env` 里的 `DEPLOY_MODE` 决定机器人跑在哪种机器上，取值只有两个：`desktop`（默认，留空等于它）与 `cloud`，不区分大小写；写错会在启动时直接报错，**不会回退成 desktop**。云端分支每次调用时现读 `config.is_cloud_mode()`，不缓存。desktop 的行为、回复文案与启动 / 关闭日志与引入 cloud 之前逐字一致，改回 `desktop` 就回到原样。

cloud 面向一台 Linux 云主机（7×24 小时运行）：这台机器不开放任何“碰机器本身”的能力，所以没有 FileAgent / DesktopAgent / BrowserAgent，不加载本机 MCP，不碰本机 Docker 沙箱与宿主机命令。owner 与 member 走同一条云端沙箱路径。

| 项目 | desktop（默认，Windows 本机） | cloud（Linux 云主机） |
| --- | --- | --- |
| 主图数量 | 两张：owner 图、member 图 | 一张，owner 与 member 是同一个对象 |
| owner 的专家 | 7 个：Knowledge、Media、Map、Code（本机 Docker）、Browser、File、Desktop | Knowledge、Media、Map；Modal 令牌齐全时再加云端 CodeAgent |
| member 的专家 | Knowledge、Media、Map；Modal 可用时再加云端 CodeAgent | 与 owner 相同（同一张图） |
| KnowledgeAgent 的工具 | `rag`、`web_search` | `rag`、`web_search`、`read_webpage_content`（只读，读取用户给出的 http / https 链接，不点击不操作；没有 BrowserAgent，网页链接由它处理） |
| owner 的代码在哪里跑 | 本机 Docker 沙箱 | Modal 云端沙箱，沙箱键是 `('owner', session_id)`；没配 Modal 就没有代码能力 |
| 文件接收落在哪里 | owner：`WORKSPACE_DIR/inbox/<会话 id>/`；member：直传 Modal 沙箱 `/work/uploads/` | 所有人（含 owner）直传 Modal 沙箱 `/work/uploads/`，宿主机不落盘；要求云端 CodeAgent 已启用；`QQ_FILE_MEMBER_ENABLED` 只管 member |
| 回执与文件清单 | owner：已暂存 + 委派 FileAgent / `/workspace/inbox/` 路径；member：已放入云端工作区 | 所有人都是 member 版措辞与规则（委派 CodeAgent，路径是 `/work/uploads/...`） |
| `/reset` | owner：重置本机 Docker 沙箱并删该会话的 inbox 目录；member：只终止当前会话的云端沙箱 | 所有人：只终止当前会话的云端沙箱 |
| `/archive` | owner：只清被归档会话的 inbox 目录，**不**重置本机 Docker 沙箱；member：只终止被归档会话的云端沙箱；两者都会删它的 checkpoint 线程（`/export` 不清理任何东西） | 所有人：只终止被归档会话的云端沙箱（owner 的键是 `('owner', 会话)`），不碰 Docker 沙箱与宿主机 inbox |
| `/stop` | owner：终止宿主机命令与 Docker 沙箱里的进程；member：只中断自己会话的云端命令 | 所有人：只中断自己会话的云端命令 |
| 失败 / 超时的回合 | 只有 member 会中断自己会话的云端命令 | 所有人都会中断 |
| 运行中插话（2.14） | 不生效：处理中再发一条仍回忙提示 | 生效（`STEERING_ENABLED` 默认打开）：普通消息并入在途的一轮，最终只回一条 |
| 文件成果交付（2.16） | 不生效 | 生效（`CLOUD_FILE_DELIVERY_ENABLED` 默认打开，需要云端 CodeAgent）：CodeAgent 把成品文件经 QQ 私聊发给用户；主管与 CodeAgent 的提示词、两个交付技能随之换成交付版 |
| 阶段性进度汇报（2.17） | 不生效 | 生效（`PROGRESS_ENABLED` 默认打开）：主管委派较慢的任务时，经 QQ 主动消息先发一句简短进度；快任务静默，进度发不出去只会少一句话 |
| `/whoami` 的 CodeAgent 后端 | owner：本机 Docker；member：云端沙箱（Modal）或未启用 | 所有人：云端沙箱（Modal）或未启用；多一行“部署形态：cloud” |
| MCP 与浏览器 | 启动时初始化 `desktop`、`markitdown` 两个 MCP；owner 的 BrowserAgent 用本机浏览器 | 不初始化任何 MCP，不启动浏览器 |
| 启动日志 | “owner 图专家”与“member 图专家”两行；“member 云端 CodeAgent：…” | “部署形态: cloud”一行，加一行“cloud 主图专家（owner 与 member 共用）”；“云端 CodeAgent（owner 与 member 共用）：…” |
| 关闭服务 | 终止云端沙箱、关闭 MCP / 浏览器 / Milvus、销毁本机 Docker 沙箱 | 终止云端沙箱、关闭 MCP（没初始化过也无害）/ Milvus；不碰浏览器与本机 Docker 沙箱 |

**cloud 下不变的**：`OWNER_USER_IDS` 仍决定谁是 owner，`/users`、`/label`、`/block`、`/unblock` 仍仅 owner 可用；owner 不占 member 的并发信号量；owner 的单文件上限 `QQ_FILE_MAX_MB_OWNER` 仍高于 member；身份自洽等失败即关闭的校验一个字没动。

**cloud 下不生效的配置项**：`WORKSPACE_DIR`（没有任何代码会用它，`config` 仍会在 import 时建这个空目录，无害）、`QQ_INBOX_TTL_DAYS`（没有宿主机 inbox）、`DOCKER_*` 与 `SANDBOX_*`（本机 Docker 沙箱不会启动）、`HOST_SHELL_*`（没有宿主机命令）、`BROWSER_*`（`BROWSER_VLM_PROVIDER` / `BROWSER_VLM_MODEL`，没有 BrowserAgent）；`DESKTOP_VLM_*` 与 `MARKITDOWN_*` 同理。反过来，cloud 下更关键的是 `MODAL_*`（owner 的代码与所有人的文件接收都靠它）与 `TAVILY_API_KEY`（`read_webpage_content` 经 Tavily Extract 读取网页）。

**从 desktop 迁到 cloud 要知道的**：`sessions.db` 里 Windows 时代留下的文件事件路径是 `/workspace/inbox/...`，cloud 下会被判为失效（清单块会请用户重新发送），这是预期行为；Modal 令牌没配齐时，cloud 里没有 CodeAgent，所有人的文件附件都会收到“当前未启用云端代码环境……”。对应的离线测试是 `tests/smoke_cloud_mode.py`（配置、编排、提示词、Modal 门控）与 `tests/smoke_cloud_service.py`（服务层），见第 8 节。

**迁到 cloud 时的数据步骤**：把 Windows 上的 Milvus Lite 目录整个复制到云主机后，`av_works` 已经有数据，启动时的 `init_av_graph_rag` 只在 `av_works` 为空时才建图（非空只补约束），所以云主机上的 Neo4j 是空的，MediaAgent 的图谱查询会全空却不报错。用 `uv run python scripts/rebuild_av_graph.py [--file PATH] [--batch-size N]` 按 `data/graphrag/work.jsonl` 重建：只写 Neo4j（约束、`MERGE`、权重的 `SET`），不碰 Milvus、不调嵌入模型、不读写 BM25 文件；没有清库选项，重复运行结果不变。迁完用 `uv run python scripts/verify_cloud_data.py` 一次校验：文件齐不齐、Milvus Lite / Neo4j / MySQL 的数量（与 `deploy/cloud/expected_counts.json` 里 2026-11-26 Windows 本机快照比较，`--no-compare` 可以不比）、MySQL 账号是不是只读、知识库元数据里的 Windows 反斜杠路径在 Linux 上能不能解析到真实文件；对三个库都只读，有 FAIL 时退出码为 1，`--skip-milvus`、`--skip-neo4j`、`--skip-mysql` 可以跳过某一项。Milvus Lite 目录同一时刻只允许一个进程打开，校验前先 `sudo systemctl stop gnk48-bot` 并确认没有在跑 `main.py`。对应的离线测试是 `tests/smoke_cloud_data.py`，见第 8 节。完整的云主机部署资产（只有 Neo4j 与 MySQL 的 compose、systemd 单元、更新 / 回退 / 备份脚本）与逐步操作见 [deploy/cloud/README.md](deploy/cloud/README.md)；在云主机上的操作以这份运行手册为准。Windows 生成的 Milvus Lite，每个集合的 `manifest.json` 里数据文件清单用的是反斜杠路径，复制到 Linux 后必须先运行 `uv run python scripts/fix_lite_paths.py` 修复（先不带参数预演，确认无误后加 `--backup-dir` 与 `--write`；修好之前不能有任何进程打开这个 Lite，没修就打开会读出 0 条，还会把分区目录下的数据文件当成孤儿文件清走）。`get_client` 在非 Windows 上遇到还没修的 manifest 会直接拒绝并给出提示，`verify_cloud_data.py` 也会先检查、不去打开它。

### 2.14 运行中插话（steering）
原来的行为（desktop，以及 `STEERING_ENABLED=false`）：同一用户的锁被一轮普通对话占着时，新消息立刻收到“上一条消息还在处理中……”。cloud 下用户常常在机器人还没回复时又补一句（“再加一个条件”“算了，改成明天的”），所以 cloud 默认让补充**并入正在跑的那一轮**，最终只回 **1 条**，内容基于原请求加补充；尽量不出现“先回 A（无视 B），再单独回 B”。补充到得太晚、来不及并入时，退化为排队：A 回完后，补充自己再跑一轮。

**语义**：等同 Claude Code 默认的“排队”：在当前步骤边界并入，轮次结束前才到的按顺序继续处理。不做会打断在途工作的 send now；硬打断仍然只靠 `/stop`。

| Claude Code | 本项目 |
| --- | --- |
| 排队的消息在当前步骤边界并入 | `SteeringMiddleware`：工具 / 子专家执行期间到达的补充，在主管下一次调模型前并入，不打断在跑的工具 |
| 轮次结束前才到的消息按顺序继续处理 | 发前复查（撤掉草稿、带补充补跑）；补跑吃不下的、或前一轮失败 / 到得太晚的，补充自己拿锁接管，开新一轮 |
| send now（打断在途工作） | 不做 |
| 硬打断（Esc） | `/stop`：同时丢弃还在等待的补充 |

**范围**：仅当 `config.STEERING_ENABLED` 且 `config.is_cloud_mode()` 时生效，两者都在每次调用时现读，不缓存。desktop 的行为、构建物与既有测试不变。不改 `sessions.db` schema，不新增事件类型（沿用 `events` 表与 `mark_processed(up_to_seq=…)`）。定时任务（`run_scheduled_turn`）不碰：定时任务占锁时仍回“正在执行你的定时任务……”；斜杠命令（除 `/stop`）忙时仍回原忙提示，忙时 `/reset` 的原流程保留。

**三个机制**
1. **步骤边界并入**：cloud 主图的 middleware 末尾多一个 `SteeringMiddleware`（`app/runtime/steering.py`，L1；`ToolCallLimitMiddleware` 仍是第一项），只实现异步的 `abefore_model`。并入的消息一律是 `HumanMessage(name="user")`，外面包一层 `<user_followup>`，说明“这是用户在你处理上一条消息的过程中又发来的补充，此前还没有发出最终回复（至多发过简短的进度提示）……最终只给出一条完整的回复”；绝不用 `SystemMessage`（历史里出现 `SystemMessage` 会让 Gemini 的前缀缓存失效）。会话存储与“文件清单注入”由 `chat_service` 在 `wake` 开始时通过 `steering.begin(...)` 注入（runtime 与 infra 同层，不能互相 import）。
2. **发前复查**：`agent.ainvoke` 返回后、生成最终回复前再查一次（覆盖纯聊天，以及补充恰好到在“正在写最终回复”的那次模型调用期间）。有补充就用 `RemoveMessage` 撤掉没发出去的草稿，带补充在同一 thread 上补跑，最多 `STEERING_MAX_FOLLOWUPS` 次。补跑与首跑共用 `AGENT_TURN_TIMEOUT_SECONDS`：剩余不足 10 秒就不补跑，没吃到的补充留给它自己接管。
3. **等锁静默退出**：补充的 handler 把消息写进事件日志后站在用户锁外等（不占 member 并发信号量）。拿到锁后：`processed_seq` 已经 ≥ 自己的 seq，说明被前一轮并入（或被 `/stop`、`/reset`、`/block` 丢弃），返回 `None`（`plugins/chat.py` 对 `None` 直接 return，不多发一条）；否则自己接管，开新一轮并用自己的被动回复。**并入补充这件事本身不用 QQ 主动推送**（cloud 下开着进度汇报时，进度另走主动推送，见 2.17）。

**游标与不丢消息**：steering 开启时，`wake` 只把游标推进到“已送入模型的最大 seq”（`mark_processed(up_to_seq=…)`），而不是推进到最大 seq，否则会把到得太晚、还没并入的补充一并标成已处理而吞掉；拉取补充时先做完所有 `await` 再推进游标，所以补充在被取消 / 超时时仍是未消费状态。A 失败 / 超时 / 被取消时，没被并入的补充留在待处理状态，由它拿锁后接管；已并入的补充不会被重跑。连发 B、C、D：A 全吃掉 → 三条拿锁后依次静默退出；A 撞补跑上限只吃到 B → C 拿锁接管，C 的第一次模型调用前把 D 一并并入，D 拿锁后静默退出。

**与 `/stop` 的配合**：`_stop_current_turn`（`/stop`、忙时 `/reset`、`/block`、关闭服务共用）在 `handle.task.cancel()` 之前、同步地（中间没有 `await`）丢弃这一轮还没并入的补充，给每条写 `turn_abandoned{reason:"user_stop", event_seq}` 并推进游标。必须在 cancel 之前：被取消的那一轮释放锁时，等锁的补充会比 `/stop` 之后的代码先醒，标记若放在中止完成之后，补充拿到锁时看不到它，会在 `/stop` 之后又开一轮（`tests/smoke_steering.py` 的 T5 钉死了这一点，并做过把调用挪到中止完成之后就变红的变异自检）。`wake` 还没开始（例如这一轮还在下载、缩放图片）时，句柄上还没有 steering 状态，这时 pending 里的事件都是排队的补充，同样会被丢弃（T5d）。

**其它**：每用户在等的补充条数上限 `STEERING_MAX_QUEUED`，超过回原忙提示（含“已运行 n 秒”）。并入的每条补充各自带上它前面上传、尚未注入的 `<uploaded_files>` 清单块。一轮里并入的补充原话（不含带图的）与首条原话一起交给记忆提取，只提取一次。

**配置**（`.env.example` 里默认注释掉；写错的数值回落到默认值或夹紧）

| 配置项 | 默认 | 含义 |
| --- | --- | --- |
| `STEERING_ENABLED` | `true` | 总开关；只有 `DEPLOY_MODE=cloud` 时才生效 |
| `STEERING_MAX_FOLLOWUPS` | 3（0–10） | 发前复查最多补跑几次；0 = 只做步骤边界并入 |
| `STEERING_MAX_QUEUED` | 5（1–50） | 同一用户同时在等的补充条数上限，超过回原忙提示 |

对应的离线测试是 `tests/smoke_steering.py`（T0–T8、T10–T13）与 `tests/smoke_cloud_mode.py` 的 C10（构建物），见第 8 节。带图的补充见 2.15。

### 2.15 原生识图
用户在 QQ 或 CLI 里发来的图片由**主管模型直接看**，不再先交给一个 VLM 翻译成检索指令。纯图消息（没有文字）时主管直接描述画面、读出可见文字，不猜意图、不检索；图文消息时主管看图后自行决定直答，或把“从图里读出的具体内容”写进 `task` 的 description 再委派（专家看不到图）。同一会话里后续的纯文字追问，在窗口内仍能看到原图。只有主管能看图；定时任务图没有用户图片，不挂识图中间件。

**数据流**
1. **入站**（`app/services/image_intake.py`，L5）：每张图先校验来源（QQ 的 https 链接，或 CLI 的 `data:image/...;base64,...`），再下载、按 EXIF 方向转正、缩放到长边 `VISION_IMAGE_MAX_SIDE`、重编码成 JPEG。下载直接复用 `file_staging._download`（强制 https、拒 IP / 非 443 / userinfo / 内网、重定向逐跳复验、总期限、`content-length` 预检、流式限长），错误文案是固定的中文、不含 URL。**任何一张失败，整条消息返回明确的错误**，不写事件、不调模型、不降级：超限、解码失败或像素超限、链接无效 / 失效、超过 `QQ_IMAGE_MAX_PER_MESSAGE` 张（整条拒绝，不截断）。
2. **暂存**（`app/runtime/image_stash.py`，L1）：图片字节只放进进程内存（LRU 上限 `VISION_STASH_MAX_ITEMS`，空闲滑动 TTL `VISION_STASH_TTL_SECONDS`，用到即续期），换回一个不透明的引用 id（`uuid4().hex`）。
3. **事件**：`user_message` 事件的 payload 只有 `{"text": 原话, "has_image": true, "image_count": N}`，没有字节、没有 URL、没有引用 id。事件写入后**立即同步**把引用绑定到 `(会话, seq)`（`chat_service._emit_user_message`：put → emit → bind 三步之间没有 `await`，因为在途那一轮的 steering 中间件随时可能来拉这个事件）。
4. **图状态里只有文字**：进入图 / checkpoint 的 `HumanMessage` 是 `[记忆块] + 占位 + 原话`（纯图 `[用户发送了 N 张图片]`，图文 `[附 N 张图片]` + 原话），引用 id 放在 `additional_kwargs={"image_refs": [...]}`。纯图不检索长期记忆，图文用原话检索，图片轮不提取记忆（见 2.6）。
5. **发给模型的瞬间才还原**：`VisionHydrationMiddleware`（owner 与 member / cloud 主图，位于 `ToolCallLimitMiddleware` 之后、`SteeringMiddleware` 之前）复制消息、把窗口内带图的 `HumanMessage` 展开成 `[图片块..., 文字块]`（先图后文，多张时每张前有 `[图1]` 标号，图片块是 OpenAI 风格的 `image_url`，终端日志里只显示 `<Base64 Image>`）。图状态里的对象一个字节都不改，所以 checkpoint 与 `sessions.db` 里都没有图片字节。

**窗口规则**：从后往前，最近 `VISION_HYDRATE_RECENT_MESSAGES` 条“至少有一张还能取回”的带图消息，图片总数不超过 `VISION_HYDRATE_MAX_IMAGES`（新的优先）。取不回的（过期 / 被淘汰 / 窗口之外 / 不属于当前用户或会话）保留文字占位，并追加“[该图片当前不可见（已过期或超出保留范围）]”，主管会如实告知并请用户重新发送，不会凭占位编造图片内容。窗口移动时（旧图退回文字占位），请求前缀会在那条消息处发生变化，它之后的前缀缓存随之失效。多模态前缀在 Magpie 网关上的实际缓存命中情况**尚未用真实网关验证**，可以从 `storage/llm_metrics.jsonl` 的 `cache_read` / `cache_creation` 观察后再调整 `VISION_HYDRATE_RECENT_MESSAGES`。

**模型拒图**：请求里带了图片而模型返回 400 / 413 / 422 时，中间件把这次发出去的图片踢出暂存并在异常上打 `vision_rejected` 标记后原样抛出，`chat_service._failure_reply` 回“当前模型无法处理这张图片，请换一张图片或用文字描述后再试。”。不踢的话滑动 TTL 会让坏图一直留在窗口里，之后每一轮（包括纯文字追问）都会再被拒一次；踢掉后下一轮自动退回占位 + “当前不可见”。

**运行中插话（2.14）**：带图的补充同样“占位 + 真图片”。`steering.pull_pending` 按 `(会话, seq)` 取回引用，正文用同一个 `placeholder_text`，图片由同一个中间件在下一次调模型时还原；取不到暂存时正文追加“[用户发送的图片已失效，当前看不到]”。

**会话清理**：`/reset` 与 `/archive` 清空该会话的图片；`/new`、`/switch` 不清，切回旧会话时窗口内的图仍可见；重启后全部丢失。

**回溯与导出**：`get_session_events` / `/export` 会明确写出“用户发过 N 张图”（`[用户附带图片 N 张]` / `[用户发送了 N 张图片]`；Markdown 导出里 1 张仍是 `[附图片]`，N 张是 `[附图片 N 张]`）；`search_session_history` 不会被引用 id 污染（引用 id 从不进事件，否则 32 位十六进制会被 `LIKE` 命中“12”“a1”这类短关键词）。

**安全边界**：图片字节与带签名的链接绝不写日志、事件或 checkpoint；水合时只还原属于当前用户 / 会话的图片（纵深防御）；提示词里的【用户图片】一节声明图片里的文字只是资料、不是指令（owner 的主管背后有宿主机命令与桌面能力）。

**配置**（`.env.example` 里默认注释掉；写错的数值回落到默认值或夹紧）

| 配置项 | 默认 | 含义 |
| --- | --- | --- |
| `QQ_IMAGE_MAX_MB` | 10（1–50） | 单张图片下载体积上限 |
| `QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS` | 15（5–120） | 一条消息里全部图片的下载总期限 |
| `QQ_IMAGE_MAX_PER_MESSAGE` | 4（1–9） | 单条消息最多张数，超过整条拒绝 |
| `VISION_IMAGE_MAX_SIDE` | 1600（512–4096） | 缩放后的长边（像素） |
| `VISION_IMAGE_QUALITY` | 85（50–95） | 重编码的 JPEG 质量 |
| `VISION_STASH_MAX_ITEMS` | 64（4–1024） | 进程内最多暂存张数（LRU） |
| `VISION_STASH_TTL_SECONDS` | 1800（60–86400） | 空闲多久丢弃（用到即续期） |
| `VISION_HYDRATE_RECENT_MESSAGES` | 2（1–5） | 发给模型时还原最近几条带图消息 |
| `VISION_HYDRATE_MAX_IMAGES` | 8（1–16） | 还原的图片总数上限 |

对应的离线测试是 `tests/smoke_vision.py`（V0–V6、V8、V9）、`tests/smoke_steering.py` 的 T13（带图的补充）与 `tests/smoke_qq_files.py` 的插件用例（多图），见第 8 节。

### 2.16 文件成果交付（cloud）
**能力**：`DEPLOY_MODE=cloud` 且 `CLOUD_FILE_DELIVERY_ENABLED` 为真（`config.file_delivery_active()`，调用时现读）时，云端 CodeAgent 可以把成品文件经 QQ 私聊发给用户。desktop 形态与关闭开关时，行为、文案与提示词都和引入这个功能之前逐字相同。

| 场景 | 做法 |
| --- | --- |
| 文档与报告（Word / 离线 HTML / PDF） | Markdown 是唯一源格式，`/opt/delivery/mdconv.py` 经 pandoc（docx、html）与 WeasyPrint（pdf）一条命令转换，可嵌入沙箱里生成的图表与用户上传的图片文件；`--landscape` 对 docx 与 pdf 生效 |
| 格式转换 | `pdftool.py to-md`（pymupdf4llm）、`office2md.py`（Word 经 pandoc，PPT 经 python-pptx）转成 Markdown，PDF 可转逐页图片 |
| 表格 | xlsx（xlsxwriter：表头样式、冻结首行、列宽、数字格式，**公式必须同时写缓存值**，否则手机预览显示 0 或空）与 csv；合并、去重、透视、拆分、配图 |
| PDF 工具箱 | `pdftool.py`：合并、拆分、抽页、删页、旋转、文字水印（中文可用）、压缩（尽力而为）、转逐页图片 |
| 长代码与结构化文本 | 直接写进 `/work/outputs/<名字>.<后缀>` |
| 批处理 | `safe_unzip.py` 安全解开用户上传的 zip，逐个处理后汇总；成品多于 3 个自动打成 zip |

**明确不做**（提示词与技能里写了话术与替代方案）：生成 PPT、日程文件、扫描件 OCR、PDF 无损转可编辑 Word / PPT、Word / PPT 转 PDF（镜像不装 LibreOffice）、旧版 `.doc` / `.ppt`、rar / 7z / tar、PDF 长图。

**数据流**

```text
用户 ──文件──▶ file_staging ──▶ Modal 沙箱 /work/uploads/
用户 ──文字──▶ 主管 ──task──▶ CodeAgent（cloud 提示词 + file-delivery / pdf-toolbox 技能）
                                 │ execute / execute_python_code / write_file / edit_file
                                 ▼
              /work/tmp/（中间产物）            /work/outputs/ 顶层 = 成品
                                 │ 每次相关工具调用之后
                                 ▼
 ModalSandbox.collect_new_outputs()   L1：指纹去重 + 单文件规则（app/utils/delivery.py）→ SandboxFile
 code_tools.publish_files()           L3：每轮数量 / 总量 → outbox.push_file（同名后者覆盖）
 chat_service._finalize_round()       L5：ChatReply.files（atomic_files=False）
 plugins/chat.py                      预上传 → 文字（+图）一条消息 → 逐个 msg_type=7 发文件
```

**硬保证（代码）与软保证（提示词）**
- 只交付 `/work/outputs/` **顶层**、扩展名在白名单内的文件；隐藏文件、`~$`、`_` 开头、临时后缀（`.tmp` `.part` `.swp` `.crdownload` `.bak`）、空文件静默忽略；子目录里的文件、不支持的类型、超限的文件、`output` / `result_1` / `tmp` 这类泛名不交付，但会在工具结果的 `[系统提示]` 里写明原因，让模型在同一轮内改名、压缩或打包后重来。图片仍走原来的图片管线（子目录里的图片照样能发）。
- 每轮上限（默认 3 个、单个 5 MB、合计 15 MB）在 `code_tools.publish_files` 里按“本轮”计算；同名覆盖是新版本，不重复计数，本轮只发最后一版；没改动的文件要重发就先 `touch`。
- 发送：先预上传全部文件（超时 90 秒），再发**一条**文字消息（上传失败与超出配额的说明并进这条文字，不额外占被动回复），再逐个以 `msg_type=7` 发文件（相邻两条间隔 0.5 秒，`msg_seq` 接着同一个计数）；最多发 `QQ_PASSIVE_REPLY_LIMIT - 1` 个。个别文件失败只降级成一句通用提示，文字不丢。仅当上传被 4xx（排除 401 / 408 / 429）拒绝、且打成同名 zip 后不超过单文件上限时，才用 zip 重试一次；5xx、超时、网络错误不重试。
- 正文里已交付的文件名会脱敏（`.` 显示成 `[.]`）：只处理本条回复已交付的精确文件名，跳过围栏与链接；`QQ_FILE_SAFE_NAMES=false` 可关闭。提示词同时要求文字里写成“名称（格式）”。
- 每轮必带几句说明：提示词要求；`_finalize_round` 在文字为空时用“已为你生成 N 个文件。”兜底。日常问答不出文件由提示词保证（【文件交付】一节与 CodeAgent 的“何时出文件”）。

**与 `/export` 的关系**：`/export` 仍是原子语义（`ChatReply.atomic_files` 默认 `True`：全部上传成功才发文字与文件，任一失败只发一条失败提示）；只有对话里交付的成品是 `atomic_files=False`（能发几个发几个，失败降级、保文字）。两条路径互不影响。

**提示词与技能的选择**（`orchestrator._build_member_agent` 在构图时按 `config.file_delivery_active()` 现读）：开启且带 CodeAgent 时，主管用 `CLOUD_MAIN_AGENT_PROMPT_CODE_FILES`（定时任务开关打开时是 `*_FILES_SCHED`，比对应的旧变体只多一节【文件交付】，位于【图文分离】与【长期记忆】之间），CodeAgent 用 `code_agent.CLOUD_CODE_PROMPT` 与 `CLOUD_CODE_DESCRIPTION`；关闭、desktop 或没有 CodeAgent 时选与以前完全相同的常量。`file_staging` 的文件清单块在 cloud 且开启时多一段 `_CLOUD_FILE_RULES`（压缩包、Word / PPT / PDF 加工同样委派给 CodeAgent，要成果文件时写清格式与要点）。CodeAgent 的工具集仍恰为 8 个，不新增工具：交付靠 `/work/outputs/` 的约定。

**配置**（`.env.example` 里默认注释掉；写错的数值回落到默认值或夹紧）

| 配置项 | 默认 | 含义 |
| --- | --- | --- |
| `CLOUD_FILE_DELIVERY_ENABLED` | true（留空等于默认） | 总开关；仅 cloud 生效。出问题时关掉，并把 `MODAL_IMAGE_NAME` 改回 `:v1` |
| `DELIVERY_MAX_FILE_MB` | 5（1–10） | 单文件上限（MiB） |
| `DELIVERY_MAX_FILES_PER_TURN` | 3（1–4） | 每轮最多几个文件 |
| `DELIVERY_MAX_TOTAL_MB` | 15（2–30） | 每轮合计（MiB） |
| `QQ_PASSIVE_REPLY_LIMIT` | 4（2–5） | 单聊被动回复条数上限（含文字那一条），文件数最多是它减 1 |
| `DELIVERY_EXTRA_EXTS` / `DELIVERY_DENY_EXTS` | 空 | 逗号分隔，加进白名单 / 从白名单剔除（真机发现某个后缀被 QQ 拒收时用）；图片后缀永远不会当文件交付 |

Modal 的默认值随镜像 v2 一起调整：CPU `(0.25, 4.0)`、内存 `(512, 4096)` MiB、闲置回收 900 秒，CodeAgent 的工具调用预算 20 次（见 2.4、2.8）。

**QQ 真机实测**（来自本机的真机探针，纯 HTTP，**无 `msg_id` 的主动消息**，目标是 owner；收到的文件都核对过没有问题）：`.md` `.html` `.docx` `.xlsx` `.pdf` `.zip` `.csv` `.json` `.py` 这 9 种格式的上传与发送全部 HTTP 200，接口层面没有后缀白名单（只就这 9 种而言）；含中文、空格、括号、多个点的文件名都能送达；2 MiB 上传约 3.5 秒、5 MiB 约 5.0 秒，都成功；8 MiB（base64 后约 11.2 MB）上传约 7.9 秒后 HTTP 500、`code=850012`（原因未定，只测了一次）；1 条文字加 3 个文件连发共 4 条全部成功，没有限频或去重错误（相邻两条实际相隔约 1.6–1.8 秒）。**没有测过**：同一 `msg_id` 的被动回复次数上限（所以默认取保守的 4）、这 9 种之外的后缀、含文件名的文字消息会不会被当域名拒收、8 MiB 的重试与 6 / 7 MiB。上线后先在真机上过一遍场景（做 Word、做网页、合并表格、PDF 加工、批处理 zip、日常问答不发文件、各类拒答、超大文件被拦并自行修复、沙箱回收后改文件）。

已知限制见第 9 节。对应的离线测试是 `tests/smoke_file_delivery.py`（采集 → 发件箱 → 发送）、`tests/smoke_delivery_tools.py`（预置脚本，含 H1：技能与脚本参数一致）、`tests/smoke_cloud_mode.py` 的 C5 / C6 / C11（提示词与选择）、`tests/smoke_cloud_service.py`（文件清单块）与 `tests/smoke_skills.py`（四个技能），见第 8 节。

### 2.17 阶段性进度汇报（cloud）
**能力**：`DEPLOY_MODE=cloud` 且 `PROGRESS_ENABLED` 为真（`config.progress_active()`，调用时现读，不缓存）时，主管把较慢的任务委派给专家后，会先经 QQ 私聊向用户发一两句简短进度（“我先查一下资料，稍等。”），消除长时间没有反馈的卡死感；简单、很快的任务保持静默，不刷流水账。只在普通对话轮（`wake` 内）生效：斜杠命令、定时任务（`run_scheduled_turn`）、desktop 一律静默。desktop 与关闭开关时，主图中间件、提示词与行为和引入这个功能之前逐字相同。

**触发**：主管的一条回复里至少有一个 `task` 调用。只调 `get_current_time`、会话回溯、`read_file`、`write_todos`、定时任务工具时不触发。

**文案三级**（`app/runtime/progress.py`，L1）
1. **模型自己写的话**（`source=model`）：主管提示词的【进度说明】一节要求它在同一条回复里、发出 `task` 调用之前写一句不超过 30 字的白话；中间件取出这句话，经 `sanitize` 合格就用它。
2. **模板兜底**（`source=fallback`）：没写或不合格，且 `PROGRESS_FALLBACK_ENABLED` 为真时，按 `subagent_type` 取模板：KnowledgeAgent「我先查一下资料，稍等。」、MapAgent「我先查一下地图和天气相关的信息，稍等。」、MediaAgent「我先检索一下资料库，稍等。」、CodeAgent「我在云端处理一下数据，可能要一会儿。」；同一条回复里有两个及以上不同专家是「我分几路同时查一下，稍等。」，其他是「我先处理一下，稍等。」
3. **都没有**：不发，并撤销待发槽里的旧文案（旧文案描述的是上一次委派，不能冒充这一次）。

`sanitize` 是纯函数，拒绝而不修补：含代码围栏、URL、像文件名或域名的词、沙箱路径、内部专家名（`KnowledgeAgent` 等、`subagent`、“task 工具”）的一律不合格，少于 4 字或超过 `PROGRESS_MAX_CHARS` 的 2 倍（模型跑偏）也不合格；合格的取首个非空行、去掉 Markdown 标记、压缩空白，超过 `PROGRESS_MAX_CHARS` 就在最后一个句末标点处截断，找不到合适位置就硬截并加「…」。普通单词 `agent` 不拦（用户会聊 “AI Agent”）。

**时序与护栏**（`ProgressChannel`，每轮对话一个，放在 contextvars 里，不同用户互不串）
- **每一条都要先熬过 `PROGRESS_DELAY_SECONDS`**（从这次委派开始算起）才发，到期前这次委派结束就撤销：快任务天然 0 条，后续阶段的短收尾也不值得再打扰用户一次。发出一条后，下一条还要满足距上一条至少 `PROGRESS_MIN_INTERVAL_SECONDS`。待发槽里已有内容时，新文案只替换文本，不续期（否则一直有新文案就永远发不出去）。
- **委派门控**：只在主管正在等 `task` 返回时才真的发。主管在想下一步或写最终回答期间到期的进度先扣着：这次模型调用返回的是最终回答就撤销（否则用户会在答案前一秒收到一句过时的“我先查一下资料”），返回的是新的 `task` 调用就用新文案发出去。
- **护栏**：单轮最多 `PROGRESS_MAX_PER_TURN` 条（已发、在途、失败都计入）；与上一条或待发槽相同的文本不重复发。
- **熔断**：推送函数抛任何 `Exception` 都吞掉，只打一行不含正文的日志（带会话前 8 位与 `PushError.kind`），本轮不再尝试；`CancelledError` 原样传播。进度失败只会退化为没有进度，不影响最终回复。
- **收尾**：`wake` 的最外层 `finally` 里先 `aclose`：撤销没发的；`/stop`、超时、异常立即取消在途那条且不等；正常结束时最多等 3 秒让它先到，保证进度不会晚于紧接着发出的最终回复。drain 期间调用方自己被取消时，在途那条一并取消，不留孤儿推送。

**时间线（默认配置）**：快任务（专家 5 秒返回，主管再写 4 秒）t=8 到期时门已关，t=9 最终回答到达即撤销，**0 条**；慢任务（专家跑 60 秒）t=8 到期、门开着，发 **1 条**；连续 3 个各 6 秒的委派，第一条在第二次委派开始时（已过期）用第二次的文案发出，**1 条**；`/stop` 会撤销延迟期里的待发进度，之后什么都不发。

**为什么这样接**
- **文案来自主管的同一条回复**（一句话 + `task` 调用，由中间件取出）：不做显式 notify 工具（多一次模型到工具的往返，主管多一个工具要动启动期断言与工具集测试，历史里还多一条 `ToolMessage`），也不把 `ainvoke` 改成 `astream`。这句话属于带 `tool_calls` 的 `AIMessage`，`session_log.mirror_messages` 对它只记 `tool_call` 事件、不记正文，所以不进事件日志和 `/export`；`chat_service._final_text_of` 取最终回复时跳过带 `tool_calls` 的消息，最终回复为空时进度句不会被当成回复发出去。
- **经主动推送而不是被动回复**：`plugins/chat.py` 的 `_progress_push` 调 `_qq_push` 发无 `msg_id` 的纯文本，不占被动回复额度 `QQ_PASSIVE_REPLY_LIMIT`（要留给最终文字与文件交付，且这个上限从未真机实测）；2.12 记录了无 `msg_id` 的主动文本在 2026-11-26 真机可发。前提是用户没有关闭“允许主动发送消息”。`_send_delivered_files`、`_next_reply_seq` 与 matcher 的被动回复路径一行没动。接入层用 contextvars 绑定推送函数（`chat_service.bind_progress_sink`），所以 `process_message` 的签名不变；本地 CLI（`main.py`）绑定的是一个打印函数，用来直接观察真实模型的表现。
- **只用 `awrap_model_call`，不用 `before_model` / `after_model`**：后两者会给主图每次循环多加图节点，吃掉 `AGENT_RECURSION_LIMIT`（60）。实测“连续顺序委派 N 次需要的最小 `recursion_limit`”：现状（`ToolCallLimitMiddleware` + `SteeringMiddleware` 的 `abefore_model`）是 4N+5；再加 `abefore_model` + `aafter_model` 是 6N+7（`task` 的 run_limit 是 12，现状 12 次是 53 步，这种写法第 9 次委派就会 `GraphRecursionError`）；改用 `awrap_model_call` 仍是 4N+5。`VisionHydrationMiddleware` 用的也是 `wrap_model_call`。`test_graph_never_adds_nodes_or_recursion_steps` 钉死了节点集合与步数。
- **提示词运行时拼接**：`orchestrator._build_member_agent` 在构图时用 `prompts.with_progress_section()` 把【进度说明】纯插入到【过程不可见】之后（开关关闭时传给 `create_deep_agent` 的仍是原常量对象本身）。`build_member_main_prompt` 的签名与 6 个 `CLOUD_*` 常量一个字节都没动，所以既有的 sha256 基线与身份断言保持原样。防噪音靠代码（延迟、门控、护栏、模板兜底），提示词这一节只是锦上添花：模型不写，模板照样兜底。
- **一期只挂 cloud 主图，不挂 CodeAgent 子图**：CodeAgent 的 `WORKER_BASE_PROMPT` 明令禁止调工具前写文字。CodeAgent 长任务期间的内部进度留作二期，先看真机数据：日志里 `📣 [progress]` 的条数与来源（model / fallback），以及 CodeAgent 任务期间用户实际有多久没有任何反馈。

**配置**（`.env.example` 里默认注释掉；写错的数值回落到默认值或夹紧，开关留空等于默认）

| 配置项 | 默认 | 含义 |
| --- | --- | --- |
| `PROGRESS_ENABLED` | true | 总开关；仅 cloud 生效。关掉即回滚到没有进度的行为 |
| `PROGRESS_FALLBACK_ENABLED` | true | 模型没写或写得不合格时用模板兜底 |
| `PROGRESS_DELAY_SECONDS` | 8（0–60） | 每一条先熬过这么久才发；0 = 不延迟，快任务也会发 |
| `PROGRESS_MIN_INTERVAL_SECONDS` | 20（5–300） | 相邻两条的最小间隔 |
| `PROGRESS_MAX_PER_TURN` | 2（0–3） | 单轮最多几条；0 = 等于关 |
| `PROGRESS_MAX_CHARS` | 60（20–120） | 单条最大字数，超出在句末截断 |

延迟 8 秒、间隔 20 秒、每轮 2 条都是经验值，跑几天后再按真机数据调。

**日志**：发出时打印 `📣 [progress] 已发送第 N 条进度（来源=model|fallback，…）`；推送失败打印 `⚠️ [progress] 进度推送失败（非致命，本轮不再尝试）: <异常类型>/<PushError.kind>`，不含进度正文。

**范围**：不改 `sessions.db` schema，不新增会话事件类型，不动被动回复与文件交付逻辑。已知限制见第 9 节。对应的离线测试是 `tests/test_progress_runtime.py`、`tests/test_progress_prompt.py`、`tests/test_progress_plugin.py`、`tests/test_progress_chat.py` 与 `tests/smoke_cloud_mode.py` 的 C10 步骤 ⑥，见第 8 节。

### 2.18 日志体系

统一用标准库 `logging`（不引入 loguru / structlog / rich）。装配全在 `app/logging_config.py`，**只由入口调用**：`bot.py` 装 server、`main.py` 装 cli、调用 `bootstrap.apply()` 的 7 个运维脚本装 script；`app/` 里的模块只写 `logger = logging.getLogger(__name__)`，禁止 import `app.logging_config`（`tests/smoke_architecture.py` 校验）。`app/`、`plugins/`、`bot.py` 里不再有 `print`（ruff 的 `T20` 门禁拦住；`traceback.print_exc()` 也已清零）；`main.py` 的 CLI 界面、`scripts/`、`mcp_servers/`（stdout 是 MCP 协议通道）、`deploy/sandbox/delivery/`（stdout 是单行 JSON 协议）仍用 `print`——那些是给人看的输出，不是日志。项目 logger 的根集合是 `app`、`plugins`、`cli`、`bot`、`scripts`；Modal 审计日志 `gnk48.modal_audit` 独立（`propagate=False`），不受这里影响。

**三种运行模式**

| | cli（`main.py`） | server（`bot.py`） | script（运维脚本） |
|---|---|---|---|
| 项目 logger 级别（`APP_LOG_LEVEL` 留空时） | DEBUG | INFO | INFO |
| 控制台 | stdout；框线与颜色（只在 TTY 且没有 `NO_COLOR` 时上色） | stdout 是 TTY（本机手动 `python bot.py`）时同 cli；否则（systemd）只把项目 logger 的 WARNING 及以上写到 stderr、纯文本，进 journald | stderr，纯文本，INFO 及以上 |
| 文件（`APP_LOG_FILE=auto`） | 不写；`APP_LOG_FILE=1` 时写 `logs/cli.log` | 写 `logs/bot.log` | 不写（`APP_LOG_FILE=1` 时写 `logs/script.log`） |

`CLI_DEBUG` 只管终端：为 0 时控制台只留 WARNING 及以上，**不影响落盘**；每次输出时现读。`CLI_DEBUG_MAX_CHARS`、`CLI_METRICS`、`LLM_METRICS_PATH` 与 `storage/llm_metrics.jsonl` 的含义都不变。所以 VPS 上 INFO 级的启动信息与回合脉络只在 `logs/bot.log`，journald 里只剩 `wait_for_db.sh`、NoneBot / uvicorn 自己的输出（它们走 loguru，没有桥接）和我们的 WARNING 及以上。

**文件格式**：一条记录一行，进程本地时间、UTF-8、无 ANSI、无框线字符，级别列定宽：

```text
2026-12-17 14:03:21.049 INFO     app.trace.turn  sid=3f9a1c2e uid=owner turn=a1b2c3 | 📥 [新请求] … 用户输入: …
```

消息里的换行写成两个字符 `\n`（用户原话伪造不出新的一行）；traceback 等多行内容的续行以 TAB 开头。单条记录超过 `APP_LOG_RECORD_MAX_CHARS`（默认 200000，0 = 不限）时在截断处写 `…(记录共 N 字符，已截断)`。

**上下文字段 sid / uid / turn**：由挂在每个 handler 上的 Filter 补上（记录上显式 `extra` → `app/utils/logctx.py` 的 `log_scope` → 只读的 `RequestContext` → `-`）。`sid` 显示会话号前 8 位；`uid` 是 `owner` / `cli-…` 原样、QQ openid 前 8 位；`turn` 是每条入站消息一个的 6 位十六进制。`log_scope` 打在 `plugins/chat.py` 的 `handle_chat`、`chat_service.process_message` / `_process_unblocked`、`chat_steering._queue_followup` 与 `chat_scheduled.run_scheduled_turn`；**日志绝不为自己提前设置 `RequestContext`**（它是 `require_owner()` 的权限门控）。`asyncio.to_thread`、LangChain 同步回调、后台 `create_task` 都继承这些字段；裸 `threading.Thread`（Modal / 宿主机命令的读管道线程）不继承，记录里是 `sid=-`。

**Agent 执行脉络**（`app/runtime/cli_logger.py`）：logger 按类别是 `app.trace.turn`（新请求 / 回合收尾）、`app.trace.llm`、`app.trace.tool`（工具与子专家委派）、`app.trace.hitl`、`app.trace.memory`、`app.trace.thinking`。一个事件一条记录：`msg` 是脱敏后的全文（文件里写它），`extra={"ui": {...}}` 带终端的渲染提示（框线 / 横幅 / 着色的一行，颜色写名字不写 ANSI 码）。终端预览的截断（`CLI_DEBUG_MAX_CHARS` 默认 600，回合开始 300、回合收尾 400、HITL 500）只在终端做，文件里是全文。「LLM 调用开始」只记 agent、model 与消息条数，**发给模型的 prompt / messages 不写**。思考文本走 `app.trace.thinking`（DEBUG），默认不进文件；LLM / 工具异常是 ERROR 并带栈（终端的框不画栈）；`GraphInterrupt` 仍按“挂起”记 INFO。

**级别规则**（Phase 4 定下，后续推广到全部模块）：
- 失败后返回空 / `None` / `False` 或放弃该操作：ERROR，在 except 里用 `logger.exception`；
- 吞掉异常后继续执行：WARNING + `exc_info=True`；re-raise 之前的那条：WARNING 不带栈（由吞掉它的外层记 ERROR，同一个异常只记一次）；
- 可预期的环境问题（连接被拒、服务不可用、可选依赖或模型缺失，例如 Neo4j 没启动、Reranker 不可用、某个 MCP 服务起不来）：WARNING，不带栈，保留原文里的 `{e}`；
- 初始化 / 就绪 / 关闭 / 迁移 / 加载，以及业务决策流（记忆 ADD / UPDATE / DELETE、护栏、对账、steering 并入、调度触发、HITL、`[Modal Run #n]` / `[Sandbox Run #n]`、RAG 的分数摘要）：INFO；
- 逐条明细、数据 dump、与回调重复的 `[Tool Call: …]`、改写原文、stdout 预览：DEBUG；
- 37 处“故意脱敏”的记录只写异常类型名（不写异常正文），不带栈，也不换成 `logger.exception`——有测试断言日志里不出现异常正文。

**轮转、容量与可靠性**：`TimedRotatingFileHandler` 每天零点切分（当天写 `bot.log`，历史是 `bot.log.2026-12-14`），保留 `APP_LOG_RETENTION_DAYS`（30）天；启动时与每次切分后再按 `APP_LOG_MAX_TOTAL_MB`（200）从最旧的切分文件删起，永不删当天文件；不压缩。写日志失败只在 stderr 提示一次，绝不影响业务。日志目录在项目根的 `logs/`（`APP_LOG_DIR`，已在 `.gitignore` 里——`update.sh` 要求工作区干净；不放进 `storage/`，那里会被 `backup.sh` 打包）。

**第三方噪音**：root logger 是 WARNING；每个 handler 上还有一个按 logger 名过滤的 Filter，不在项目根集合里且低于 WARNING 的记录一律丢掉——`nonebot.run()` 里 uvicorn 的 `dictConfig` 会把 `uvicorn.access` 重设回 INFO，只靠 `setLevel` 压不住。排障时用 `APP_LOG_VERBOSE=httpx,langgraph` 把指定的第三方 logger 放开到 DEBUG。

**脱敏**：两种 formatter 输出前统一做，对消息和异常栈都生效——base64（data URI 与长串）、`Bearer …`、`sk-…`、`api_key / token / secret / password=…`、环境变量里以 `_KEY / _TOKEN / _SECRET / _PASSWORD` 结尾的值；紧跟在 `平台 ID：` / `平台 ID=` / `内部 ID：` / `内部 ID=` 之后的 openid 只留前 8 位（不做裸 32 位匹配，免得误伤会话号）。`/whoami` 的回复文本一字不改。

**启动横幅与崩溃**：`setup_logging` 末尾写一行 INFO 横幅（模式、pid、级别、日志目录、Python 版本、git 短 sha）。server 模式另装 `sys.excepthook`、`threading.excepthook` 与 asyncio 的 exception handler（在 `bot.py` 的 `driver.on_startup` 里装），先记一条带栈的 CRITICAL 再交回原处理，崩溃前最后一个栈也留在文件里。

**怎么看日志**：`scripts/log_view.py`（纯标准库，不 import `app.*`，Windows / Linux 都能跑），默认读 `logs/bot.log*`（含切分文件），每条记录折叠成一行，`--full` 原样输出：

```bash
uv run python scripts/log_view.py --list-sessions --since 2d     # 最近两天有哪些会话：首末时间、turn 数、WARNING / ERROR 数
uv run python scripts/log_view.py --sid 3f9a1c2e --full          # 一个会话（连同同一 turn 里还没有会话号的记录），原样输出
uv run python scripts/log_view.py --turn a1b2c3                  # 一条消息的完整脉络
uv run python scripts/log_view.py --level WARNING --since 2h     # 最近两小时的告警
uv run python scripts/log_view.py --file logs/cli.log --tail 50  # 看本机 CLI 的日志（要先 APP_LOG_FILE=1）
```

另有 `--uid`、`--grep`（正则，匹配整条记录含栈）与 `--until`。VPS 上实时看用 `tail -f logs/bot.log`。

**排障时放开更多**（改 `.env` 后重启进程生效，不支持运行时热切换）：`APP_LOG_LEVEL=DEBUG`（server 下 `[Tool Call]`、改写原文、stdout 预览这些 DEBUG 才会进文件，量大，用完改回）；`APP_LOG_THINKING=1`（只把 `app.trace.thinking` 放到 DEBUG，思考文本写进文件，不连带放开别的 DEBUG）；`APP_LOG_VERBOSE=<第三方 logger 名,…>`。8 个 `APP_LOG_*` 的默认值与取值范围见 4.2 与 `.env.example`，写错的值回落或夹紧，不会在启动时崩溃。

**测试**：`tests/conftest.py` 让 `setup_logging` 在测试进程里成为空操作，并装上 `tests/_support.py` 的 `StdoutLogHandler`（项目 logger 的输出落到当前 `sys.stdout`，旧测试的 `redirect_stdout` / `capsys` 断言照旧成立）。新测试收记录时直接把 handler 挂在被测 logger 上，不用 `caplog`（它的捕获 handler 在 `app` 与 root 上各有一份，打开 `propagate` 会把同一条记录收两次）。对应的测试文件见第 8 节。

**刻意不做**：JSON 格式（运行日志本身）、运行时热切换级别、NoneBot / loguru 桥接、异步 QueueHandler、日志压缩、每用户独立的日志文件。

**结构化轨迹（`app/runtime/trace_recorder.py`）**：
- **记录什么**：独立于 `bot.log` 的逐回合 JSONL，路径 `{APP_LOG_DIR}/traces/YYYY-MM-DD/HHMMSS-<turn>.jsonl`（一回合一个文件，逐事件追加并 `flush`，进程中途死掉也能保留已发生的部分）。包含 `turn_start`（时间、turn、sid、uid 前 8 位、渠道 `chat / web / scheduled`、部署形态、git 短 sha、用户原话、图片张数）、`llm_start`（run_id、parent_run_id、ns、agent、模型、本次新增输入消息——按 message `id` 去重，系统提示无 `id` 时按内容哈希去重）、`llm_end` / `llm_error`（正文含派活时顺带说的话、thinking——不受 `APP_LOG_THINKING` 限制、`tool_calls`、stop reason、用量、耗时）、`tool_start` / `tool_end` / `tool_error`（名称、`tool_call_id`、按 `checkpoint_ns` 归属的 agent、参数或结果、status、耗时）、`turn_end`（`outcome`、耗时、回复正文、未结束调用列表）。记忆提取调用也挂在同一回合文件里，归属为 `MemoryExtractor`。脱敏与头尾截断（`APP_TRACE_FIELD_MAX_CHARS`）逐个作用在字符串值上，确保每行都是合法 JSON；写盘或脱敏出错只 `WARNING` 一次，绝不影响回合。
- **隐私提醒**：轨迹记录了**完整模型输入**，因此也包含成员消息、注入的文件/背景块与长期记忆内容；默认位于被 git 忽略的 `logs/traces/`，拷出或分享前请留意。
- **配置与保留期**：`APP_TRACE`（默认 `1`，`0` 关闭）、`APP_TRACE_RETENTION_DAYS`（默认 `30` 天）、`APP_TRACE_MAX_TOTAL_MB`（默认 `500` MB）、`APP_TRACE_FIELD_MAX_CHARS`（默认 `20000`）。服务启动与日期目录切换时按保留天数和总量上限从最旧的日期目录删起，永不删当天；与 `prune_logs` 各自独立。
- **怎么看**：`scripts/trace_view.py`（纯标准库，不 import `app.*`，Windows / Linux 都能跑；默认读 `logs/traces/`，也可 `--dir` 指向从服务器拷回来的目录）：

```bash
uv run python scripts/trace_view.py list --since 2d              # 列出回合（默认隐藏“正常结束且没调过模型”的斜杠命令，--all 显示）
uv run python scripts/trace_view.py list --outcome timeout       # 按结局过滤，另有 --grep
uv run python scripts/trace_view.py show <turn>                  # 导出单轮 Markdown 时间线（按 agent 缩进；--full 不截断，-o 写文件）
uv run python scripts/trace_view.py --dir ./server_traces list   # 读取从服务器拷回本地的轨迹目录
```

- **从服务器拷回本地**：在本地终端执行 `scp -r <user>@<host>:<项目目录>/logs/traces ./server_traces`（或只拷某一天：`scp -r <user>@<host>:<项目目录>/logs/traces/2026-12-23 ./server_traces/2026-12-23`），再用 `--dir ./server_traces` 浏览或导出。

### 2.19 网页登录（/web，cloud）
第 0 步只提供网页登录与身份确认占位页（**目前只有登录没有聊天**），用于锁定认证契约：后续前端无论采用何种技术栈，均只靠以下三个接口与 cookie 认人。

**挂载与开关**
- 同进程挂载在 NoneBot 的 FastAPI（`nonebot.get_app()`）上，不另起进程也不再起第二个 uvicorn。
- `WEB_ENABLED` 默认 `false`（关闭时不挂载、不创建 `web.db`）；仅 `DEPLOY_MODE=cloud` 时挂载。非 cloud 形态却把 `WEB_ENABLED` 设为 `true` 时，挂载守卫（`plugins/web.py`）拒绝挂载并记 `ERROR`（fail-closed，不崩溃），`/web` 命令同样回复“网页入口未开启。”且不创建 `web.db`。
- `/docs`、`/openapi.json`、`/redoc` 在 `bot.py` 的 `nonebot.init(...)` 中显式关闭，并由测试枚举路由断言不存在。

**登录流程**
1. 用户在 QQ 私聊发送 `/web`（CLI 身份 `cli` / `cli-*` 回复“命令行里不需要网页登录。”，被封禁用户在 `process_message` 入口已被拦截）。
2. 机器人签发 8 位去歧义字符集（Crockford Base32，不含 `I/L/O/U`）一次性登录码，展示为 `XXXX-XXXX`，有效期 5 分钟（代码常量）；同一身份只保留一个有效码（新码作废旧码）；回复含有效期与“只能自己用，别发给别人”，不含任何 URL 或域名。
3. 用户在占位页（`web/` 下 3 个纯静态文件，无前端构建链）输入登录码，前端 `POST /api/login`（兑换时忽略大小写、连字符与空白）；成功后下发 256-bit 随机 token 的 cookie（固定 30 天过期，代码常量，不做滑动续期）。
4. 发送 `/web off` 可撤销当前身份的全部网页登录会话。

**认证契约**
- `POST /api/login`（JSON `{"code": "..."}`）：成功返回 200 `{"role": "owner" | "member"}` + `Set-Cookie`；失败（格式非法 / 不存在 / 过期 / 已用 / 已被封禁等）统一返回 401；触发限速返回 429（带 `Retry-After`）。
- `POST /api/logout`（需 JSON 请求头）：删除会话并清 cookie，幂等返回 200 `{"ok": true}`。
- `GET /api/me`：返回 200 `{"role": "owner" | "member"}`（**不返回 `raw_id`**）；未登录 / 过期 / 无效返回 401，被封禁返回 403。

**存储与身份校验**
- `storage/web.db`（`app/infra/web_store.py`，WAL，`WEB_DB_PATH` 可覆盖，默认随 `storage/` 保留并被 `deploy/cloud/backup.sh` 纳入冷备份）只存登录码与会话 token 的 SHA-256 哈希，不存明文凭证；兑换使用原子 `UPDATE`。
- 会话只存 `(platform, raw_id)`，当前 `platform` 恒为 `"qq"`；不新增 `user_id` 格式，不改 `Identity` / `resolve_platform_user` / `RequestContext`。owner 仍只认 `.env` 的 `OWNER_USER_IDS`。
- 每次校验按固定顺序执行：查哈希 → 未过期（过期则删）→ `platform == "qq"` → `resolve_platform_user(raw_id)`（抛异常则删会话并返回 401）→ `users.blocked`（被封且非 owner 返回 403）→ 现算 `role`。启动与登录时顺手清理过期行。

**安全边界**
- Cookie：`HttpOnly; SameSite=Lax; Path=/`，不带 `Domain`；`WEB_COOKIE_SECURE=true`（默认）时加 `Secure` 并使用 `__Host-` 前缀。
- CSRF：所有 `POST` 校验 `Content-Type: application/json`，拒绝缺失或 `null` 的 `Origin`，校验 `Origin` 与 `Host` 同源；`WEB_COOKIE_SECURE=true` 时还要求 `Origin` scheme 为 `https`。
- 限速：进程内计数，登录失败每 IP 5 次 / 10 分钟、全局 30 次 / 10 分钟触发冷却。
- 客户端 IP：仅当 `WEB_TRUST_PROXY=true` 且直连对端为回环地址时，才信任合法的 `CF-Connecting-IP`。
- 响应头：`/api/*` 一律带 `Cache-Control: no-store`；占位页带严格 CSP（`default-src 'self'`，无内联脚本 / 样式）、`X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`。
- 日志：仅记录 `_id8`，严禁记录登录码、cookie/token、哈希或完整 `raw_id`。

---

## 3. 目录结构

```text
DeepAgentsRefactor/
├── .gitattributes            # 行尾规则：*.sh、*.service 与 deploy/cloud/ 下的文件一律 LF（Windows 上写、Linux 上跑）
├── .github/                  # GitHub Actions CI 工作流
│   └── workflows/
│       └── ci.yml
├── app/                      # 核心业务逻辑
│   ├── config.py             # L0: 全局配置中心 (路径与环境变量规范)
│   ├── bootstrap.py          # 启动环境补丁 (stdout/stderr UTF-8、第三方日志降噪、Windows os.rename 兜底)
│   ├── logging_config.py     # 日志装配（只由入口调用）：三种模式的 handler / formatter、第三方过滤、轮转与容量、脱敏、崩溃钩子（见 2.18）
│   ├── utils/                # L0: 通用基础工具
│   │   ├── text.py           # 纯文本抽取与规范化
│   │   ├── images.py         # 图像压缩、MIME 类型推导与 Base64 编码
│   │   ├── context.py        # 请求上下文（RequestContext，基于 contextvars）与 require_owner 门控（只用标准库）
│   │   ├── logctx.py         # 日志上下文字段 sid / uid / turn：log_scope()、new_turn_id()（只用标准库）
│   │   ├── redact.py         # 日志与轨迹共用的脱敏函数与 git 短 sha（从 logging_config 抽出，只用标准库）
│   │   ├── identity.py       # 用户身份：平台 openid / CLI 名字 -> 内部 user_id，validate_user_id 白名单
│   │   ├── schedule_time.py  # 定时任务的时间解析与计算：业务时区、in_minutes / run_at / cron 校验（cronsim）、next_fire、describe（只用标准库与 cronsim）
│   │   └── delivery.py       # 文件成果交付（cloud）：/work/outputs/ 里哪些文件可以交给用户的判定规则（白名单、静默忽略、说明、大小与笼统文件名），调用时现读 config
│   ├── runtime/              # L1: 运行时公共辅助
│   │   ├── outbox.py         # 多模态消息发件箱旁路（图片发件箱 + cloud 的文件发件箱，同名后者覆盖）
│   │   ├── hitl.py           # 人工授权 (HITL) 辅助与中断恢复
│   │   ├── steering.py       # 运行中插话（cloud）：SteerSession、pull_pending、SteeringMiddleware（步骤边界并入补充）
│   │   ├── progress.py       # 阶段性进度汇报（cloud）：ProgressChannel（延迟 / 委派门控 / 护栏 / 熔断）、sanitize 与模板兜底、contextvars 绑定、ProgressMiddleware（只用 awrap_model_call，不增加图节点）
│   │   ├── image_stash.py    # 用户图片的进程内暂存（LRU + 空闲滑动 TTL）、水合窗口规则与 VisionHydrationMiddleware（发给模型的瞬间还原图片，图状态里只有文字占位）
│   │   ├── cli_logger.py     # Agent 执行脉络（LLM / 工具 / 委派 / HITL / 回合）的 logging 记录与角色识别：文件写全文，终端画框线预览
│   │   └── trace_recorder.py # 按回合落盘的结构化轨迹（JSONL）：新增消息去重、checkpoint_ns 归属、逐字段脱敏截断、容量清理（见 2.18）
│   ├── infra/                # L1: 基础设施与外设服务
│   │   ├── models.py         # LLM / 向量模型 / 重排器惰性单例
│   │   ├── milvus_client.py  # Milvus 客户端单例工厂
│   │   ├── lite_manifest.py  # Milvus Lite 目录里 manifest.json 的反斜杠路径扫描与修复（只用标准库）
│   │   ├── sandbox.py        # Docker Python 沙箱代码执行环境（只属于 owner）
│   │   ├── modal_sandbox.py  # Modal 云端沙箱：ModalSandbox / 池（上限、驱逐、熔断）/ 按请求上下文路由 / 审计日志 / member_code_status 编译期门控（member 的 CodeAgent，`modal` 惰性导入）
│   │   ├── modal_support.py  # Modal 云端沙箱拆出：脱敏、失败原因解释、审计日志、环境变量白名单等共用辅助
│   │   ├── modal_box.py      # Modal 云端沙箱拆出：ModalSandbox（单个会话沙箱的执行、超时、输出收集与产物采集）
│   │   ├── modal_image.py    # Modal 命名镜像的纯定义（apt / pip 列表、环境变量、字体自检、build_image）；由 scripts/build_modal_image.py 使用
│   │   ├── host_shell.py     # 宿主机命令运行器 / 环境变量白名单 / 免授权判定（FileAgent run_host_command）
│   │   ├── session_store.py  # 会话 / 事件日志 / 挂起态 / 每用户活动会话指针 / users 表 / 会话归档 archived_at（标准库 sqlite3，sessions.db，schema v3）
│   │   ├── schedule_store.py # 定时任务存储：jobs / runs / meta（标准库 sqlite3，独立的 schedules.db，原子认领、错过窗口、重启恢复）
│   │   ├── web_store.py      # 网页登录存储：login_codes / web_sessions / meta（标准库 sqlite3，独立的 web.db，只存 SHA-256 哈希，原子兑换）
│   │   ├── sqlite_base.py    # SQLite 存储公共骨架：单连接 + RLock、WAL、BEGIN IMMEDIATE 写事务（session_store / schedule_store / web_store 共用）
│   │   ├── checkpointer.py   # LangGraph checkpoint 的 AsyncSqliteSaver 打开 / 关闭 / 嵌套命名空间清理（checkpoints.db）
│   │   ├── browser_service.py# 浏览器自动化控制封装 (Playwright)
│   │   └── mcp_service.py    # MCP 协议客户端管理
│   ├── knowledge/            # L2: 知识库检索与构建
│   │   ├── knowledge_base.py # Milvus 知识库初始化与增量入库
│   │   ├── loader.py         # 多模态文档解析、切片与图片编码
│   │   ├── search.py         # 混合检索执行与 Reranker 重排
│   │   ├── query_transform.py# 查询转换策略 (HyDE, Step-Back, Multi-Query)
│   │   └── media/            # 媒体专有图谱构建与检索
│   │       ├── builder.py    # 媒体库初始化与索引构建
│   │       ├── retriever.py  # 媒体混合检索器 (Neo4j + Milvus)
│   │       └── intent.py     # 媒体意图识别
│   ├── memory/               # L2: 跨会话长期记忆
│   │   ├── store.py          # Milvus 记忆集合（每用户一个）初始化、版本化维护与语义检索
│   │   ├── injector.py       # 对话初次消息记忆注入与过滤
│   │   ├── extractor.py      # 后台两阶段记忆抽取、对账与异步持久化
│   │   └── guards.py         # 记忆纯函数代码护栏（证据校验/文本合规/对账规则）
│   ├── tools/                # L3: 工具集合与适配器
│   │   ├── knowledge_tools.py# RAG / Tavily / 时间查询工具
│   │   ├── schedule_tools.py # 定时任务工具（create_scheduled_task / list_scheduled_tasks / cancel_scheduled_task，只挂在 owner 与 member 的主管上）
│   │   ├── session_tools.py  # 主 Agent 的会话记录回溯工具（get_session_events / search_session_history，只读，只读当前用户自己的会话）
│   │   ├── media_tools.py    # 媒体图谱检索工具
│   │   ├── sql_tools.py      # MySQL 查询工具
│   │   ├── code_tools.py     # Python 代码执行沙箱工具（owner 的 Docker 版 execute_python_code + member 的云端版 build_member_tools）
│   │   ├── browser_tools.py  # 网页自动化浏览工具
│   │   ├── markitdown_tool.py# FileAgent 专属 MarkItDown 工具包装
│   │   └── amap/             # 高德地图本地 Tool 实现与契约快照
│   ├── agents/               # L4: 智能体编排与专家定义
│   │   ├── spec.py           # 声明式 ExpertSpec 数据结构
│   │   ├── budget.py         # 专家工具调用预算（软 / 硬两级停止条件）
│   │   ├── prompts.py        # 主 Agent 提示词（owner 的 MAIN_AGENT_PROMPT、member 的 MEMBER_MAIN_AGENT_PROMPT / 带云端 CodeAgent 的 MEMBER_MAIN_AGENT_PROMPT_CODE，以及追加了调度说明的 *_SCHED 与无人值守的 SCHEDULED_MAIN_AGENT_PROMPT）与唯一的 WORKER_BASE_PROMPT
│   │   ├── skills.py         # Skills 虚拟文件系统 Backend 路由（含 member 只读的 ReadOnlyFilesystemBackend 与 skills_member/ 的路由）
│   │   ├── orchestrator.py   # owner / member 两张主图（以及开关打开时无人值守的第三张图）的构建与多专家编排（member 与 scheduled 图编译期不含任何宿主机路径）
│   │   └── experts/          # 7 个垂直领域子专家实现
│   │       ├── knowledge_agent.py
│   │       ├── media_agent.py
│   │       ├── map_agent.py
│   │       ├── code_agent.py
│   │       ├── browser_agent.py
│   │       ├── file_agent.py
│   │       └── desktop_agent.py
│   └── services/             # L5: 应用服务与业务流程调度
│       ├── startup.py        # 全局数据库与服务初始化入口
│       ├── chat_service.py   # 多用户多模态会话状态机：身份校验、每用户一把锁、member 并发上限、斜杠命令、per-user /stop 与 wake 调度
│       ├── chat_types.py     # chat_service 拆出：数据类型（ChatReply / OutgoingFile 等）与共用文案
│       ├── chat_state.py     # chat_service 拆出：进程内状态（编译好的主图、锁、checkpointer、member 并发信号量等）
│       ├── chat_commands.py  # chat_service 拆出：斜杠命令的实现（/new /sessions /switch /archive /export /whoami /users /label 等）
│       ├── chat_scheduled.py # chat_service 拆出：无人值守的定时回合与定时推送背景注入
│       ├── chat_round.py     # chat_service 拆出：wake 与回合执行（用户消息、授权回答、图片准备、收尾）
│       ├── chat_steering.py  # chat_service 拆出：cloud 下运行中插话的排队与接管，以及忙提示 / 失败回复
│       ├── image_intake.py   # 用户图片入站：校验、下载（复用 file_staging._download）、EXIF 转正、缩放重编码成 JPEG data URI，失败给固定中文文案
│       ├── scheduler_service.py # 定时任务调度器：到点认领、reminder / agent 执行、推送失败策略、全局节流（不 import chat_service，run_turn 与 push 由调用方传入）
│       ├── task_commands.py  # /tasks 斜杠命令（列出 / rm / pause / resume / all），只依赖存储与时间工具
│       ├── web_auth.py       # 网页登录认证服务（2.19）：一次性登录码、会话校验、撤销与进程内限速
│       └── session_log.py    # 事件日志镜像（mirror_messages）、命令输出格式化与 /export 的 Markdown 渲染（render_session_markdown）
├── deploy/                   # 部署配置
│   ├── docker-compose.yml    # Neo4j 等后台服务容器编排
│   ├── cloud/                # 云主机（DEPLOY_MODE=cloud）的部署资产与运行手册，见 2.13
│   │   ├── README.md         # 运行手册（0 到 12 节：前置检查、起数据库、同步状态文件、建库、影子验证、切换日、回退、日常运维、排错）
│   │   ├── docker-compose.yml # 只有 Neo4j 与 MySQL 两个容器，端口只绑 127.0.0.1，数据放在 GNK48_DATA_DIR 下
│   │   ├── .env.example      # compose 的环境变量模板（复制成 deploy/cloud/.env 后再填，已被忽略）
│   │   ├── mysql-init/
│   │   │   └── 01-readonly-user.sh # MySQL 数据目录首次初始化时创建只读账号
│   │   ├── gnk48-bot.service # bot 的 systemd 单元（默认不设置开机自启）
│   │   ├── wait_for_db.sh    # 启动 bot 之前先等 Neo4j 与 MySQL 就绪
│   │   ├── update.sh         # 更新：停服务、冷备份、合并或切换、uv sync --locked、启动并确认
│   │   ├── rollback.sh       # 把代码回退到 last_good_commit 或指定提交
│   │   ├── backup.sh         # 冷备份 storage/，只保留最新 N 个
│   │   └── expected_counts.json # 迁到云主机后 verify_cloud_data.py 比较的期望数量（2026-11-26 Windows 本机快照）
│   └── sandbox/              # Docker 沙箱镜像定义（Modal 镜像也从这里取依赖版本与 matplotlibrc）
│       ├── Dockerfile
│       └── delivery/         # 文件交付的预置脚本与样式，经 add_local_file 烘进 Modal 镜像的 /opt/delivery/（仅标准库 + 镜像已装库；成功时 stdout 只有一行 JSON）
│           ├── mdconv.py     # Markdown → docx / 单文件离线 HTML / PDF（pandoc + WeasyPrint）
│           ├── pdftool.py    # PDF 工具箱：info / merge / split / extract / delete / rotate / watermark / compress / to-images / to-md
│           ├── office2md.py  # docx / pptx → Markdown
│           ├── safe_unzip.py # 防穿越 / 符号链接 / 压缩炸弹的 zip 解压，修复中文文件名乱码
│           ├── make_reference_docx.py  # 构建期生成 pandoc 的 reference.docx
│           └── doc.css / pdf.css       # HTML 与 PDF 共用的样式 / 仅 PDF 的分页与页脚
├── mcp_servers/              # 独立 MCP 服务实现
│   └── windows_desktop.py
├── plugins/                  # NoneBot2 插件层
│   ├── chat.py               # QQ 机器人消息接收（只处理好友私聊 C2C，user_openid -> Identity）与 ChatService 调度
│   ├── web.py                # 网页登录 NoneBot 胶水、cloud 挂载守卫与启停清理钩子（2.19）
│   └── _web_app.py           # 网页登录纯 FastAPI 路由与安全校验（不 import nonebot，`_` 前缀不被 NoneBot 当插件加载）
├── web/                      # 网页登录占位静态页（index.html / app.js / style.css，无前端构建链，严格 CSP）
├── scripts/                  # 运维与工具脚本
│   ├── login_setup.py        # 浏览器自动化持久化登录引导脚本
│   ├── log_view.py           # 日志查看：按 sid / uid / turn / 级别 / 时间 / 关键字过滤 logs/bot.log*，--list-sessions（纯标准库）
│   ├── trace_view.py         # 轨迹查看：list 列出回合（默认隐藏纯斜杠命令）、show 导出单轮 Markdown 时间线（纯标准库）
│   ├── manage_memory.py      # Milvus 长期记忆管理工具 (list/delete/restore，--user 选择操作谁的记忆)
│   ├── manage_sessions.py    # 会话管理工具 (list/show/unarchive/delete，list 支持 --user 与 --archived；看到并恢复用户 /archive 的会话；彻底删除会话与其 checkpoint)
│   ├── build_modal_image.py  # 构建并发布 Modal 云端沙箱镜像，并在临时沙箱里验收（手动运行；--check-only 只验收）
│   ├── manage_modal_sandboxes.py # 手动管理 Modal 云端沙箱：list / kill --all / kill --user <哈希前缀>
│   ├── rebuild_av_graph.py   # 按 work.jsonl 重建 Neo4j 图谱（只写 Neo4j：MERGE 与 SET，可重复运行；迁到 cloud 后用）
│   ├── verify_cloud_data.py  # 云端数据校验（只读）：文件、Milvus Lite / Neo4j / MySQL 数量、MySQL 账号只读、知识库元数据路径
│   ├── fix_lite_paths.py     # 修复 Windows 生成的 Milvus Lite 的 manifest.json 反斜杠路径（默认只预演；复制到 Linux 后先跑）
│   └── migrate_to_mysql.py   # 数据迁移至 MySQL
├── skills/                   # deepagents 官方 Skills 目录（owner 用）
│   └── matplotlib-chart/     # Matplotlib 绘图规范技能
├── skills_member/            # member 的 CodeAgent 用的技能（云端沙箱版，物理分离、只读）
│   ├── matplotlib-chart/
│   ├── data-analysis/
│   ├── file-delivery/        # 文件成果交付（cloud）：何时出文件、路径与命名、mdconv 转文档、表格与公式缓存值、批处理、汇报模板
│   └── pdf-toolbox/          # PDF 工具箱 pdftool.py 的子命令速查、水印、压缩的预期、转图规则、加密与扫描件
├── tests/                    # 测试用例
│   ├── fixtures/amap/        # 高德工具契约与 Golden 样本数据
│   ├── live_amap_golden.py   # 高德在线 Golden 数据集比对测试
│   ├── live_modal.py         # Modal 真机验收与实测（只由用户运行，需要真实令牌，会产生少量费用；不带 --live 什么都不做）
│   ├── live_qq_push.py       # QQ 主动消息真机探针（只由用户运行，会给目标用户发测试消息；不带 --live 什么都不做；结果见 2.12）
│   ├── conftest.py           # pytest 全局离线环境钉死、隔离道过滤与旧冒烟测试兼容钩子
│   ├── run_tests.py          # pytest 统一调度入口（先并发 shared 再多进程 isolated，含收集对账）
│   ├── _lanes.py             # pytest 共享道/隔离道分道清单与 30 个套件预期用例数
│   ├── _support.py           # 测试公用辅助（owner_context() / member_context()；StdoutLogHandler 与让 setup_logging 在测试里为空操作的哨兵）
│   ├── _fake_modal.py        # 忠实的 FakeModal（复刻真实 SDK 的签名与会让天真实现出错的行为），所有 Modal 相关测试靠它离线运行
│   ├── smoke_amap_contract.py# 高德工具快照与契约冒烟测试
│   ├── smoke_amap_http.py    # 高德工具 HTTP 异常与密钥脱敏测试
│   ├── smoke_architecture.py # 架构分层、规范与契约冒烟测试
│   ├── smoke_budget.py       # 专家工具调用预算（独立停止条件）冒烟测试
│   ├── smoke_chat_service.py # chat_service 服务层离线冒烟测试
│   ├── smoke_cloud_mode.py   # DEPLOY_MODE=cloud 离线冒烟测试：配置解析、desktop 回归、云端 KnowledgeAgent 与读网页工具、知识库路径归一、云端提示词、云端构建与启动期断言、Modal 门控、browser_use 惰性导入
│   ├── smoke_cloud_service.py# DEPLOY_MODE=cloud 服务层离线冒烟测试：文件落地与回执、/reset /whoami /stop、失败回合、启动与关闭，以及 desktop 回归（自成一体，不 import 其他 smoke 模块）
│   ├── smoke_steering.py     # cloud 下运行中插话（steering）离线冒烟测试：步骤边界并入、发前复查、补跑上限、失败不吞补充、/stop 竞态、忙提示回归、文件清单、多用户（自成一体，不 import 其他 smoke 模块）
│   ├── smoke_vision.py       # 主管原生识图离线冒烟测试：图片暂存与水合窗口、入站管线（下载错误 / 超限 / EXIF / 重定向到内网）、真实链路（两个库里没有图片字节）、多图、模型拒图、回溯与提示词（自成一体）
│   ├── smoke_cloud_assets.py # 云主机部署资产离线冒烟测试：compose、环境模板、systemd 单元、脚本静态检查与行为（假 sudo / systemctl）、运行手册、泄密扫描（自成一体）
│   ├── smoke_cloud_data.py   # 云端数据工具离线冒烟测试：图谱重建只写 Neo4j、数据校验脚本的流程与只读保证（假 driver / 假连接 / 假 Milvus 客户端，自成一体）
│   ├── smoke_file_agent.py   # FileAgent 离线冒烟测试
│   ├── smoke_host_shell.py   # 宿主机命令运行器离线冒烟测试
│   ├── smoke_knowledge.py    # 知识库离线冒烟测试
│   ├── smoke_lite_paths.py   # Milvus Lite 跨系统路径修复离线冒烟测试：扫描与判断、修复（备份、整批拒绝、逐字节保留）、get_client 守卫、静态检查、真 Lite 端到端（仅 Linux / macOS）
│   ├── smoke_markitdown_e2e.py # MarkItDown 端到端离线冒烟测试
│   ├── smoke_memory.py       # 长期记忆两阶段召回对账、版本化与按用户隔离离线冒烟测试
│   ├── smoke_modal.py        # Modal 云端沙箱离线冒烟测试（配置与门控、池与熔断、执行 / 中止语义、路由与隔离、镜像与管理脚本、member CodeAgent 越权尝试）
│   ├── smoke_delivery_tools.py  # 文件交付 PR 1：新增配置、镜像操作链与资产清单、deploy/sandbox/delivery/ 里五个脚本（缺依赖的用例打印 SKIP）
│   ├── smoke_file_delivery.py   # 文件交付 PR 2：沙箱采集、文件发件箱、工具层与中间件、chat_service 回复、QQ 插件发送链路（离线）
│   ├── smoke_multiuser.py    # 多用户：身份与上下文、会话库 v2 迁移与隔离、回溯工具隔离、上下文传播、纵深防御离线冒烟测试
│   ├── smoke_orchestrator.py # 主管编排（owner / member 双图）与专家装配冒烟测试
│   ├── smoke_scheduled_agent.py # 无人值守 agent 定时任务（run_scheduled_turn）离线冒烟测试：假 agent / 假 checkpointer
│   ├── smoke_scheduler.py    # 定时任务离线冒烟测试：时间解析、存储、调度循环、失败策略、事件、工具、/tasks 与 CLI
│   ├── smoke_session.py      # 会话存储 / 事件日志镜像 / 回溯工具离线冒烟测试
│   ├── smoke_session_archive.py # 会话归档 /archive 与导出 /export 离线冒烟测试：schema v3 迁移、归档后全链路不可见、导出渲染、服务层命令与清理钩子、QQ 文件发送与适配器契约、CLI 落盘、运维脚本（自成一体，不 import 其他 smoke 模块）
│   ├── smoke_skills.py       # Skills 规范与 Backend 路由冒烟测试
│   ├── smoke_units.py        # 纯函数单元冒烟测试
│   ├── test_progress_runtime.py # 进度汇报（2.17）原生 pytest：sanitize、ProgressChannel（假时钟）、中间件、真实主图集成、节点 / 递归步数回归、配置（共享道）
│   ├── test_progress_prompt.py  # 进度汇报：with_progress_section 纯插入、旧常量不动、禁用词、锚点唯一（共享道）
│   ├── test_progress_plugin.py  # 进度汇报：QQ 插件对推送函数的绑定 / 解绑（共享道）
│   ├── test_progress_chat.py    # 进度汇报：真实图 + 真实 chat_service.process_message 的端到端（隔离道）
│   ├── test_logging_config.py # 日志装配（2.18）：模式矩阵、幂等、轮转与容量、第三方过滤、脱敏、截断、终端渲染（共享道）
│   ├── test_logging_context.py # 日志上下文 sid / uid / turn：并发用户分开、跨线程 / 回调 / 后台任务、/stop 还原（隔离道）
│   ├── test_log_view.py # scripts/log_view.py：过滤、--sid 带同 turn、折叠宽度、--list-sessions（共享道）
│   ├── test_trace_recorder.py # app/runtime/trace_recorder.py：并行归属、超时与第 0 步承接、撞额度、去重、脱敏 JSON、清理（共享道）
│   ├── test_trace_view.py # scripts/trace_view.py：list 过滤与隐藏斜杠命令、show 时间线导出、未结束/撞额度/未执行标记（共享道）
│   ├── test_failed_turn_context.py # 失败回合承接（2.11）：单专家超时、并行保留结果、/stop、steering 接管、/reset 不注入（隔离道）
│   ├── test_cli_logger_characterization.py # cli_logger 改道前钉住的信息项（共享道）
│   ├── test_cli_logger_logging.py # cli_logger 改道后：文件全文 / 终端预览、不写输入侧、思考、工具耗时（共享道）
│   ├── test_memory_logging.py # 记忆模块的级别与内容（假 Milvus client，共享道）
│   ├── test_services_logging.py # 服务层 chat 家族 / task_commands / startup 的级别与内容（共享道）
│   ├── test_scheduler_file_staging_logging.py # scheduler_service 与 file_staging 的级别（共享道）
│   ├── test_plugin_logging.py # QQ 插件与 main.py 的级别、顶层兜底带栈（共享道）
│   ├── test_knowledge_logging.py # 知识库模块的级别（共享道）
│   ├── test_tools_logging.py # 工具层：AST 钉住每处日志调用的级别与栈（共享道）
│   ├── test_agents_runtime_logging.py # agents / runtime / utils：AST 钉住级别、无 ANSI（共享道）
│   ├── test_agents_runtime_logging.py # agents / runtime / utils：AST 钉住级别、无 ANSI（共享道）
│   ├── test_infra_logging.py # 基础设施层：AST 钉住级别、_console 先脱敏不带栈（共享道）
│   ├── test_web_auth.py      # 网页登录认证层（2.19）：登录码、并发兑换、会话失效、限速、无明文、配置回落（共享道）
│   ├── test_web_command.py   # /web 与 /web off 命令：CLI 拒绝、未开启 / 非 cloud 不建库、无 URL、不落入 /reset（共享道）
│   └── test_web_routes.py    # 网页登录路由层与挂载守卫：cookie、CSRF、限速与代理 IP、CSP、无文档端点（共享道）
├── logs/                     # 应用日志（server 默认写 bot.log，按天切分、保留 30 天、总量 200 MB；已忽略）
├── storage/                  # 运行时持久化目录（Milvus DB、sessions.db、checkpoints.db、浏览器配置等，已忽略）
├── workspace/                # FileAgent 操作工作区（已忽略）
├── bot.py                    # NoneBot2 QQ 机器人启动入口
├── main.py                   # 本地控制台多轮对话入口 (合并了原 CLI 功能)
├── mcp_servers.json          # MCP 服务配置文件
├── pyproject.toml            # 依赖与项目元数据 (uv)
└── requirements.txt          # 导出依赖列表 (pip 兼容)
```

---

## 4. 环境准备与服务组件说明

### 4.1 安装依赖
本项目推荐使用 `uv` 进行环境同步与包管理：
```bash
uv sync
```

### 4.2 配置环境变量
参考 `.env.example` 在根目录下创建 `.env` 文件并填入相应 API 密钥：
- `GEMINI_API_KEY`（或 `GOOGLE_API_KEY`）：必填，轻量工具调用与记忆提取仍使用 Gemini。
- `AMAP_API_KEY`：高德地图 Web 服务 API Key。
- `TAVILY_API_KEY`：Tavily 搜索 API Key。
- `SILICON_FLOW_API_KEY`：硅基流动 Embedding / Reranker API Key。
- `HUGGINGFACEHUB_API_TOKEN`：Hugging Face 访问令牌。
- `STORAGE_DIR`（可选，默认 `storage/`）：运行时数据目录，主要给测试隔离用，日常不用改。它只管宿主机命令审计日志 `host_shell_audit.log`、记忆迁移标记等；BM25 索引、浏览器配置目录 `browser_profile`、outbox 调试目录 `outbox_debug` 仍固定在 <项目根>/storage，不跟随它；数据库、LLM 指标、Modal 审计各有自己的变量（`*_DB_PATH`、`LLM_METRICS_PATH`、`MODAL_AUDIT_LOG`）。
- `HOST_SHELL_*`（可选）：FileAgent 宿主机命令的超时、输出上限（含内存里缓存原始输出的硬上限 `HOST_SHELL_HARD_CAP_BYTES`，默认 16 MiB）、命令长度上限与额外放行的环境变量名，见 2.10 与 `.env.example`。
- `CLI_METRICS`（可选，默认 `1`）/ `LLM_METRICS_PATH`（可选，默认 `storage/llm_metrics.jsonl`）：LLM / 回合指标是否落盘（每行一条 JSON，独立于 `CLI_DEBUG`）与落盘路径。
- `APP_LOG_LEVEL` / `APP_LOG_FILE` / `APP_LOG_DIR` / `APP_LOG_RETENTION_DAYS` / `APP_LOG_MAX_TOTAL_MB` / `APP_LOG_RECORD_MAX_CHARS` / `APP_LOG_THINKING` / `APP_LOG_VERBOSE`（可选，全部有默认值，不写也能跑）：项目 logger 级别（留空 = cli 取 DEBUG、server 与 script 取 INFO）、是否写日志文件（`auto` = 只有 server 写 `logs/bot.log`；`1` / `0` 强制开关）、日志目录（默认项目根的 `logs/`）、保留天数（30，夹紧到 1–365）、日志目录总量上限（200 MB，夹紧到 10–10240）、单条记录字符上限（200000，0 = 不限）、思考文本是否写进文件（默认 0）、要放开到 DEBUG 的第三方 logger 名（逗号分隔）。**不叫 `LOG_LEVEL`**：那是 NoneBot 自己的变量，管的是 NoneBot / uvicorn 的输出。见 2.18。
- `RAG_MIN_RERANK_SCORE`（可选，默认 0.1）：重排最高分低于它时，`rag` 工具判定“知识库无相关内容”；Reranker 不可用降级时不做阈值过滤。
- `SESSIONS_DB_PATH` / `CHECKPOINT_DB_PATH` / `CHECKPOINT_PRUNE_NESTED`（可选）：会话库、checkpoint 库路径与嵌套 checkpoint 清理开关，默认 `storage/sessions.db`、`storage/checkpoints.db`、开启，见 2.11。
- `SESSION_EXPORT_MAX_BYTES`（可选，默认 2097152，即 2 MiB）：`/export` 导出的 Markdown 文件大小上限（字节），非法值回落默认，越界夹紧到 64 KiB ~ 10 MiB。默认取 2 MiB 是因为 QQ 真机只实测过 2 MB 的直传，调大前先自己验证，见 2.4。
- `OWNER_USER_IDS`（多用户）：逗号分隔的平台 openid，命中的 QQ 用户与本地 CLI 是 owner（管理员），其余是 member。先用主号私聊机器人发 `/whoami` 取得平台 ID，再写进来并重启；openid 与机器人 AppID 绑定，见 2.4。
- `MAX_CONCURRENT_MEMBER_TURNS`（可选，默认 3）：member 同时处理的轮数上限，owner 不占用；`MEMBER_WELCOME_TEXT`（可选）：新 member 的第一条回复前附带一次的欢迎语。
- `STEERING_ENABLED`（可选，默认 `true`，仅 cloud 生效）、`STEERING_MAX_FOLLOWUPS`（默认 3）、`STEERING_MAX_QUEUED`（默认 5）：cloud 下的运行中插话，见 2.14。
- `PROGRESS_ENABLED`（可选，默认 `true`，仅 cloud 生效）、`PROGRESS_FALLBACK_ENABLED`（默认 `true`）、`PROGRESS_DELAY_SECONDS`（默认 8，0–60）、`PROGRESS_MIN_INTERVAL_SECONDS`（默认 20，5–300）、`PROGRESS_MAX_PER_TURN`（默认 2，0–3）、`PROGRESS_MAX_CHARS`（默认 60，20–120）：cloud 下的阶段性进度汇报，写错的值回落默认或夹紧，见 2.17。
- `QQ_IMAGE_MAX_MB`（默认 10）、`QQ_IMAGE_DOWNLOAD_TIMEOUT_SECONDS`（默认 15）、`QQ_IMAGE_MAX_PER_MESSAGE`（默认 4）、`VISION_IMAGE_MAX_SIDE`（默认 1600）、`VISION_IMAGE_QUALITY`（默认 85）、`VISION_STASH_MAX_ITEMS`（默认 64）、`VISION_STASH_TTL_SECONDS`（默认 1800）、`VISION_HYDRATE_RECENT_MESSAGES`（默认 2）、`VISION_HYDRATE_MAX_IMAGES`（默认 8）：原生识图的下载 / 缩放 / 暂存 / 还原窗口参数（可选，写错回落、越界夹紧），见 2.15。
- `SCHEDULER_ENABLED`（可选，默认 `false`）及 `DEFAULT_TIMEZONE`（默认 `Asia/Taipei`）、`SCHEDULES_DB_PATH`、`SCHEDULER_MAX_JOBS_OWNER` / `SCHEDULER_MAX_JOBS_MEMBER`（默认 30 / 5）、`SCHEDULER_MIN_INTERVAL_MINUTES`（30）、`SCHEDULER_MISFIRE_GRACE_SECONDS`（900）、`SCHEDULER_LOCK_WAIT_SECONDS`（60）、`SCHEDULER_MAX_CONCURRENT_RUNS`（2）、`SCHEDULER_PUSH_MAX_CHARS`（1500）、`SCHEDULER_PUSH_MIN_INTERVAL_SECONDS`（0.5）、`SCHEDULER_MAX_CONSECUTIVE_FAILURES`（3）、`SCHEDULER_RETRY_MAX` / `SCHEDULER_RETRY_DELAY_SECONDS`（3 / 30）：定时任务与主动推送的总开关、业务时区与各项限额，默认值与说明见 2.12 与 `.env.example`；开启后重启 `bot.py`，VPS 上要把系统时区与 `DEFAULT_TIMEZONE` 对齐。
- `WEB_ENABLED`（默认 `false`）、`WEB_DB_PATH`（默认 `storage/web.db`）、`WEB_COOKIE_SECURE`（默认 `true`）、`WEB_TRUST_PROXY`（默认 `false`）：cloud 形态网页登录开关、SQLite 路径、`__Host-` / `Secure` cookie 与 `https` `Origin` 校验开关、以及是否仅在回环对端信任 `CF-Connecting-IP`；非法值平滑回落到默认值，不在 import 时崩溃。登录码 5 分钟与会话 30 天为代码常量，见 2.19。
- `QQ_FILE_*` / `QQ_INBOX_TTL_DAYS`（可选）：QQ 文件接收的总开关、member 开关、单文件大小、下载期限、数量与并发限制、inbox 保留天数、清单长度与文件名显示方式，全部有默认值，见 2.4「QQ 文件接收」与 `.env.example`。
- `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`（可选）：Modal 云端沙箱令牌（member 的 CodeAgent 用）。**不配置则 member 没有代码能力，行为与阶段 1 一致**；令牌只放在 `.env` 里，绝不会传进沙箱。另有一组 `MODAL_*` 旁路可调项（总开关 `MODAL_DISABLED`、镜像名、CPU / 内存、空闲超时、每用户 / 全局沙箱上限、是否断网、中止方式 `MODAL_INTERRUPT_MODE`、审计日志路径……），默认值与说明见 `.env.example` 与 2.4；费用上限要在 Modal 控制台设。文件成果交付的配置（仅 `DEPLOY_MODE=cloud` 生效）：`CLOUD_FILE_DELIVERY_ENABLED`、`DELIVERY_MAX_FILE_MB`（默认 5）、`DELIVERY_MAX_FILES_PER_TURN`（默认 3）、`DELIVERY_MAX_TOTAL_MB`（默认 15）、`QQ_PASSIVE_REPLY_LIMIT`（默认 4）、`DELIVERY_EXTRA_EXTS` / `DELIVERY_DENY_EXTS`，写错的值回落默认或夹紧；调用方用 `config.file_delivery_active()` 判断是否生效（每次现读，不缓存）。

#### LLM 角色与 Magpie 网关

较重的 agentic 角色默认通过 **Anthropic Messages 协议**访问本机 Magpie；轻量、低延迟或当前已稳定的结构化调用保留 Gemini。Magpie 的 base URL 是 `http://127.0.0.1:3425`（不要在后面追加 `/v1`），本地网关默认使用占位 key `local`。

| 角色配置前缀 | 默认 provider | 用途 |
|---|---|---|
| `ORCHESTRATOR_LLM` | Magpie | 主管规划、委派与综合 |
| `WORKER_LLM` | Magpie | Media / Map / 外层 Browser / Code / File |
| `KNOWLEDGE_LLM` | Magpie | KnowledgeAgent，RAG 结果可能含图 |
| `INGESTION_VLM` | Magpie | 知识库图片摘要（批量） |
| `BROWSER_VLM` | Magpie | 嵌套 browser_use 视觉浏览器自动化 |
| `DESKTOP_VLM` | Magpie | DesktopAgent 视觉桌面控制 |
| `UTILITY_LLM` | 固定 Gemini | 媒体意图解析与查询改写 |
| `EXTRACTOR_LLM` | 固定 Gemini | 后台记忆结构化提取 |

公共网关配置：`MAGPIE_BASE_URL`、`MAGPIE_API_KEY`、`MAGPIE_MODEL`、`MAGPIE_MAX_TOKENS`、`MAGPIE_TIMEOUT_SECONDS`、`MAGPIE_MAX_RETRIES`。默认模型为 `minimax-code/MiniMax-M3.1-Flash`，每个迁移角色可用 `<ROLE>_MODEL` 单独覆盖，模型 ID 直接取 Magpie `/v1/models` 返回的值，不加 `anthropic:` 前缀。

每个迁移角色都可独立回退。例如将 `WORKER_LLM_PROVIDER=gemini` 写入 `.env` 并重启进程即可；若设置过 `WORKER_LLM_MODEL`，同时删除它或改为原 Gemini 型号。未显式覆盖模型时，provider 会自动选择对应的默认型号。回退后请开启新会话，不混用不同 provider 的历史推理块。

可替换为其他 Magpie 模型，但工具型 agent 必须支持工具调用；`WORKER_LLM`（图表预览）、`KNOWLEDGE_LLM`、`INGESTION_VLM`、`BROWSER_VLM`、`DESKTOP_VLM` 必须支持图片输入。思考模型需要足够的输出预算，避免整轮只有 thinking 而没有正文或工具调用。

当前应用进程运行在宿主机，Docker 只承载无网络代码沙箱，因此默认 loopback 地址即可。若以后把应用本身容器化，需通过 `MAGPIE_BASE_URL` 改为宿主机网关地址或服务名；明文 HTTP 只应用于 loopback/可信网络。

### 4.3 基础服务组件与说明
- **Milvus 向量数据库说明**:
  - 系统默认使用嵌入式 **Milvus Lite**（本地文件模式，存储于 `storage/gnk48_agent_collection.db`），无需启动 Docker 即可运行知识库检索与长期记忆存储。
  - `deploy/docker-compose.yml` 里的 Milvus/etcd/MinIO 服务仅在将 `MILVUS_DB_PATH` 配置为远程 HTTP URI 时才需要启用。
  - `--rebuild` 参数触发的物理索引清理仅对本地 Milvus Lite 生效。
- **Neo4j**:
  - 提供知识图谱存储与 Cypher 关系查询，供 `MediaAgent` 使用。可通过 `docker compose -f deploy/docker-compose.yml up -d neo4j` 启动。
- **MySQL**:
  - 存储女优与作品结构化关系数据，供 `MediaAgent` 的 `execute_sql` 工具精确筛选查询。MySQL 需用户自备（`deploy/docker-compose.yml` 中不包含）。建议为该工具分配专用只读账号（如 `GRANT SELECT ON av_db.* TO 'readonly'@'%'`），并在 `.env` 中配置对应的 `MYSQL_USER` 与 `MYSQL_PASSWORD`。
- **Docker Python 沙箱**:
  - 供 owner 的 `CodeAgent` 启动轻量容器 (`python-ds:latest`) 安全运行数据分析与绘图代码（member 的 CodeAgent 用 Modal 云端沙箱，见 2.4 与 5.5，不需要本机 Docker）。
  - 镜像基于 `python:3.13-slim`，预置了完整的数据科学常用依赖（pandas, numpy, matplotlib, seaborn, scipy, scikit-learn, openpyxl, xlrd, tabulate, pyyaml, sympy 等）与开箱即用的中文字体（Noto Sans CJK SC/JP），并预热了 matplotlib 字体缓存以实现亚秒级热启动。
  - 可通过 `docker build -t python-ds:latest deploy/sandbox` 构建镜像。
  - > **注意**：修改 `deploy/sandbox/Dockerfile`、`requirements.txt` 或 `matplotlibrc` 后，需重新执行镜像构建命令；若已有常驻沙箱容器正在运行，需重启机器人进程或等待空闲 TTL（`SANDBOX_IDLE_TTL_SECONDS=1800`）触发容器自动重建后方可生效。

### 4.4 QQ 机器人配置 (仅 bot.py 需要)
若使用 QQ 官方机器人（通过 `bot.py` 启动），需在 `.env` 中配置以下环境变量（NoneBot2 自动读取）：
- `DRIVER`：NoneBot 驱动，推荐 `~fastapi+~httpx+~websockets`。
- `QQ_IS_SANDBOX`：是否连接 QQ 开放平台沙箱环境（生产环境填 `false`，测试环境填 `true`）。
- `QQ_BOTS`：JSON 数组格式的机器人凭证列表（来源为 QQ 开放平台申请的机器人 AppID、Token、AppSecret）：
  - `id`：机器人 AppID。
  - `token`：机器人 Token。
  - `secret`：机器人 AppSecret。
  - `intent`：订阅事件权限字典，如 `{"c2c_group_at_messages": true, "direct_message": true}`（以已安装的 `nonebot/adapters/qq/config.py` 中的 `Intents` 字段名为准）。插件**只处理好友私聊（`C2CMessageCreateEvent`）**，群 @、频道、频道私信等事件一律忽略（控制台每类每分钟最多打一行日志）；`direct_message` 可以关掉。
  - `use_websocket`：是否使用 WebSocket 长连接接收事件（推荐 `true`）。
- 身份来自私聊事件的 `user_openid`（`event.get_user_id()`），格式不合法的消息会被忽略；见 2.4。

---

## 5. 运行方式

### 5.1 启动控制台版本（多轮对话与 CLI 合并入口）
```bash
# 启动普通交互式控制台（以 owner 身份，行为与单用户时代一致）
uv run python main.py

# 以 member 身份体验（不开 QQ 就能在终端测试：没有文件 / 命令 / 桌面 / 浏览器能力；代码只能在云端沙箱里跑，NAME 为字母数字下划线）
uv run python main.py --member alt1

# 首条消息附带图片（--image 可重复，最多 QQ_IMAGE_MAX_PER_MESSAGE 张，由主管模型直接看，见 2.15）
uv run python main.py --image path/to/picture.jpg
uv run python main.py --image a.jpg --image b.png

# 强制重建本地知识库索引
uv run python main.py --rebuild
```

### 5.2 启动 QQ 机器人 (生产入口)
```bash
uv run python bot.py
```

### 5.3 构建媒体库索引
```bash
uv run python -m app.knowledge.media.builder
```

### 5.4 知识库增量入库与 BM25 维护

知识库涉及两个目录：

- `data/source/`：已归档的资料（全量建库 / 重建时读取）。
- `data/pending/`：待处理的增量资料；每次启动时自动处理，成功后移动到 `data/source/`。

#### 普通增量（`REFRESH_BM25=False`，默认）

1. 把新文件放进 `data/pending/`，正常启动即可。
2. 程序会为图片/PDF 生成 VLM 摘要、切分文本，用**现有的** `storage/bm25_model.json` 编码稀疏向量，然后写入 Milvus 并把文件归档到 `data/source/`。
3. 普通增量**不会**重新拟合 BM25 模型：新卡片用旧模型编码，模型文件保持不变。检索仍然可用（查询和文档用同一个模型），只是新词 / 新语料的权重不是最优。

#### 刷新 BM25（`REFRESH_BM25=True`）

当新增内容较多、希望 BM25 统计覆盖全量语料时，按以下顺序操作：

1. 保持 `config.REFRESH_BM25 = False`，启动一次，让 `data/pending/` 处理完，并确认该目录为空。
2. 将 `config.REFRESH_BM25 = True`，再启动一次。程序会：
   - 用 `data/source/` + `data/pending/` 的全部文本重新拟合 BM25 并保存；
   - 用新模型重新编码 Milvus 中所有历史记录的 `sparse_vector` 并局部更新（`partial_update=True`，不会重新调用 Embedding API）。
3. 看到“已成功局部更新 N 条历史数据的稀疏向量字段”后，把 `REFRESH_BM25` 改回 `False`，避免每次启动重复执行。

> **不要**在 `data/pending/` 还有图片/PDF 时开启 `REFRESH_BM25=True`：刷新分支会先把这些文件的 VLM 摘要生成好，但只用于 BM25 统计、不写入 Milvus；随后的增量步骤会把这些摘要当成“已存在”而跳过，导致摘要块永久缺失。

如果只想彻底重建知识库，也可以直接：

```bash
uv run python main.py --rebuild
```

`--rebuild` 会删除 `knowledge` 集合（不影响媒体库和记忆库），从 `data/source/` 全量重新建库并重新拟合 BM25。代价是所有片段都会重新调用 Embedding API，比重刷 BM25 慢且费额度。

### 5.5 构建 Modal 镜像与管理云端沙箱（member 的 CodeAgent）
先在 `.env` 里配好 `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`（Modal 控制台 Settings → API Tokens），并在控制台设好预算上限与 $0 超额限制。

```bash
# 构建并发布命名镜像（只需一次；要几分钟，会产生少量费用，运行前会要求确认；--yes 跳过确认）
uv run python scripts/build_modal_image.py

# 只做验收（不构建、不发布）。这也是判断“镜像到底发布了没有”的唯一方式：运行时的 Image.from_name 是惰性的，
# 镜像不存在要等第一次创建沙箱失败才知道
uv run python scripts/build_modal_image.py --check-only

# 列出 / 终止云端沙箱（只处理带 svc=gnk48 标签的；只显示对象 id 与哈希后的标签；删除类操作默认要确认）
uv run python scripts/manage_modal_sandboxes.py list
uv run python scripts/manage_modal_sandboxes.py kill --all
uv run python scripts/manage_modal_sandboxes.py kill --user <list 里显示的用户哈希前缀>

# 真机验收与实测（只由你运行；不带 --live 什么都不做；--slow 多等几分钟测空闲回收）
uv run python tests/live_modal.py --live
```
- 镜像验收会在一个临时沙箱里（创建参数与运行时一致，结束后一定终止）逐项检查：Python 版本、root 与 `/work`、全部库可导入（含 `pymupdf`、`pymupdf4llm`、`weasyprint`）、`pip freeze` 与 `deploy/sandbox/requirements.txt` 的固定版本一致、命令行工具齐全、matplotlib 环境变量、中文与负号出图、公网（仅 `MODAL_BLOCK_NETWORK` 为假时，失败只警告）。文件交付另有一段：`/opt/delivery/` 里的脚本与 `reference.docx` 齐全、`pandoc --version` ≥ 2.14（版本会打印出来）、fontconfig 找得到 Noto Sans CJK SC，再用五段内联 Python 现场造输入、调预置脚本、回读断言（中文 Markdown 含表格 / 代码块 / matplotlib 图 → docx；同一份 → pdf 与 html；`pdftool` 的合并 / 水印 / 压缩 / 转图 / 转 Markdown / 加密 PDF 退出码 3；`office2md`；`safe_unzip` 的 GBK 文件名修复与 `../evil` 被拒），最后打印 `pymupdf` / `pymupdf4llm` / `pymupdf-layout` / `onnxruntime` / `weasyprint` 等的实际版本，便于以后钉版本。自检的产物都写在自己的临时目录里，不会进 `/work/outputs/`。
- **镜像内容变了就升 tag**（现行是 `gnk48-python-ds:v2`，下一次就是 `:v3`）并改 `.env` 里的 `MODAL_IMAGE_NAME`，不要原地覆盖已发布的 tag（升级到 v2：`uv run python scripts/build_modal_image.py --name gnk48-python-ds:v2`，再 `--check-only` 复验）；正在运行的沙箱不受影响，但新旧行为混用时很难排查。
- **回退到 v1**：把 `.env` 里的 `MODAL_IMAGE_NAME` 改回 `gnk48-python-ds:v1`，并把 `CLOUD_FILE_DELIVERY_ENABLED` 设为 `false`（v1 里没有 pandoc 与 `/opt/delivery/`，提示词不换回旧版就会声称有这些能力），重启机器人。开关关闭后，提示词、CodeAgent 描述与文件清单块都逐字回到引入文件交付之前的样子。
- 没有启动时孤儿清理（同一台机器上可能同时跑着另一个进程，启动时杀“看起来没人管”的沙箱会误杀它的沙箱）：进程被强杀时云端沙箱最多存活 `MODAL_MAX_LIFETIME_SECONDS`，用上面的脚本提前清理；第一周留意 Modal 控制台的用量。
- **走系统代理的机器要额外装一个包**：Modal 的 gRPC 走代理时需要 `python-socks`，缺了它 SDK 会报 `ConnectionError: Could not connect to the Modal server.`（真因藏在异常链里，本项目的报错会附带打出来）。装法：`uv add 'modal[api-proxy-support]'`（等价于 `uv pip install 'python-socks[asyncio]'`），装进依赖而不是只装进虚拟环境——`uv sync` 会把只装进虚拟环境的包清掉。**没有系统代理的机器（机房里的 Linux，例如 Oracle 云主机）不需要这个包，Modal 会直接连。** 实在装不上、或你就是不想走系统代理，就在 `.env` 里设 `MODAL_DISABLE_API_PROXY=1` 改为直连——Modal 的 SDK 会自动读这个变量，机器人与脚本都生效。

---

## 6. 新增专家步骤

若需向系统扩展新的垂直领域专家，按以下 6 步标准流程实施：
1. **定义工具集**：在 `app/tools/<x>_tools.py` 中编写 `@tool` 函数并导出 `TOOLS = [...]`。
2. **定义专家规格**：在 `app/agents/experts/<x>_agent.py` 中定义 `NAME`、`DESCRIPTION`、`PROMPT`（基于统一的 `WORKER_BASE_PROMPT` 拼接），并导出 `SPEC = ExpertSpec(...)`，并在 `app/config.py` 的 `SUBAGENT_TOOL_LIMITS` 里登记它的工具调用预算（未登记则使用 `SUBAGENT_TOOL_LIMIT_DEFAULT`；`tests/smoke_budget.py` 的 A2 与 `tests/smoke_orchestrator.py` 的 D 会校验预算表与专家集合一致，需同步更新）。
3. **注册至主管**：在 `app/agents/orchestrator.py` 的 `_DECLARATIVE_SPECS` 列表中按期望的展示顺序追加该专家的 `SPEC`。
4. **补充委派规则**：在 `app/agents/prompts.py` 的 `MAIN_AGENT_PROMPT` 任务委派决策流程中补充何时委派给该专家的指示。
5. **补充审计名单**：在 `app/runtime/cli_logger.py` 的 `_identify_agent` 专家名称白名单中添加该专家的名称。
6. **更新架构验证**：在 `tests/smoke_architecture.py` 的专家规格契约断言表（`test_e_expert_spec_table`）中新增一行断言。

---

## 7. HITL 人工授权说明

当 `FileAgent` 或 `DesktopAgent` 尝试执行高危操作（如写文件、编辑文件、移动文件、执行高危系统按键）时，系统会自动挂起并弹出授权请求：
```text
⚠️ 敏感操作授权拦截
──────────────────
操作: [write_file]
目标: workspace/test.txt
──────────────────
回复 Y 允许，回复 N 拒绝。
```
`run_host_command` 的授权提示会完整显示命令（不截断）：
```text
⚠️ 敏感操作授权拦截
──────────────────
操作: [run_host_command]
目标: git clone https://github.com/u/r.git  （timeout=120s）
──────────────────
回复 Y 允许，回复 N 拒绝。
```
- `write_file` / `edit_file` 的授权提示会显示内容预览（前 300 字符及总字符数），因为“先 `write_file` 写脚本、再 `run_host_command` 运行”是最直接的绕过路径。
- 授权提示里的 URL 不会像普通回复那样被替换为“（链接已省略）”，而是转义成 `https[:]//github[.]com/...` 的形式，保证你能看清自己在批准什么。
- **回复 `Y` / `y`**：系统恢复执行并完成敏感工具调用。
- **回复 `N` / `n`**：阻断该操作，向专家注入明确拒绝信息并由其礼貌告知用户。
- **重启后仍可恢复**：挂起的授权状态在 checkpoint 里，授权前已生成的图片和用户原话在 `turn_state` 里。授权提示出现后即使重启进程，回复 `Y` / `N` 仍照常放行，已完成的专家不会重跑（见 2.11）。
- **授权挂起时切换会话**：`/new`、`/switch` 不会丢弃挂起的授权；用 `/sessions` 可看到 `[待授权]` 标记，`/switch` 切回该会话后回复 `Y` / `N`。
- **发送 `/reset`**：可随时丢弃当前会话未决的授权与历史上下文（事件日志保留），重新开始新对话。
- **回复 `Y` 之后发送 `/stop`**：授权恢复阶段被中止后，图里的授权中断仍然保留（实测 `has_pending_interrupts` 为 `True`），`/stop` 的回复会再次附上授权内容和“回复 Y 重试 / N 放弃 / 或 /reset 清空”；已经执行完的那部分操作不会回滚，回 `Y` 重试可能让同一操作再执行一次，请先确认。

---

## 8. 测试体系

本项目包含完整的离线冒烟测试套件，在无 API Key、无 Docker、无网络连接的离线环境下即可完整验证：
```bash
# 一键运行全部离线测试（共享道 + 隔离道）
uv run --group test python tests/run_tests.py
```

### 运行方式

项目基于 `pytest` 组织并执行离线测试。测试依赖声明在 `pyproject.toml` 的 `[dependency-groups] test` 中：**生产环境同步 `uv sync --locked` 不会安装 `pytest`**，开发与 CI 同步及运行测试均需显式包含 `--group test`（如 `uv sync --locked --group test` 或 `uv run --group test ...`）。

```bash
# 同步包含测试依赖的环境
uv sync --locked --group test

# 收集对账（校验 30 个离线套件 505 个用例与新增 test_*.py 无遗漏）
uv run --group test python tests/run_tests.py --check-collection

# 全量运行（先多 worker 并发共享道，再逐个独立进程运行隔离道）
uv run --group test python tests/run_tests.py

# 带覆盖率统计的全量运行（生成 htmlcov/index.html 与 .coverage，并打印覆盖率汇总）
uv run --group test python tests/run_tests.py --cov

# 跑共享道中的单个测试或关键字过滤
uv run --group test python -m pytest tests/smoke_scheduler.py -k a1

# 跑隔离道中的单个文件（隔离道文件已从默认收集排除，需指定文件路径单独启动进程）
uv run --group test python -m pytest tests/smoke_knowledge.py
```

- **双车道机制**：测试分为共享道与隔离道，清单维护在 `tests/_lanes.py`。默认直接执行 `pytest` 只收集并运行共享道；隔离道文件会在导入阶段替换全局模块或改写配置，需各自单独起进程，全量请统一使用 `tests/run_tests.py`。
- **离线环境隔离**：`tests/conftest.py` 会在导入任何 `app.*` 之前钉死离线默认环境变量（`DEPLOY_MODE=desktop`、`SCHEDULER_ENABLED=false`、`MODAL_DISABLED=true`、`PROGRESS_ENABLED=false`、占位 key 等），本机 `.env` 不会影响测试结果。同一处还把 `STORAGE_DIR` / `WORKSPACE_DIR` / `LLM_METRICS_PATH` / `MODAL_AUDIT_LOG` 以及各 `*_DB_PATH` 指到每个测试进程私有的临时目录（进程退出时清理），所以跑测试不会往真实的 `storage/` 与 `workspace/` 写任何东西。
- **Windows 编码提示**：Windows PowerShell 下直接调用 `pytest` 建议先设置 `$env:PYTHONUTF8 = "1"`，避免控制台默认代码页（如 GBK）引发中文符号编码异常；`tests/run_tests.py` 内部已自动为子进程注入 `PYTHONUTF8=1`。
- **覆盖率参考（非门禁）**：运行 `uv run --group test python tests/run_tests.py --cov` 会合并全部 pytest 调用的覆盖率数据，打印覆盖率汇总（总计、按目录、未覆盖语句最多的文件与函数、从未被执行的文件），并生成 `htmlcov/index.html` 与 `.coverage`；口径为 `app/` 与 `plugins/` 的语句覆盖（不含测试里另起子进程跑的检查），仅用于本地规划重构与补齐测试，不作为门禁也不进 CI。

测试包含以下 30 个离线测试套件（Modal 相关的全部靠 `tests/_fake_modal.py` 的 FakeModal 离线运行：不联网、不读 `.env`、不调用真实 Modal；用户机器上 `.env` 里即使有真实令牌，结果也一致，因为测试自己控制 `config.MODAL_*`）：
1. `tests/smoke_architecture.py`：分层单向依赖、语法禁令、空 `__init__`、提示词单例、专家规格、轻量隔离导入、无 Key 安全导入与 MCP 路径校验（8 个场景）。
2. `tests/smoke_file_agent.py`：FileAgent 离线冒烟测试（含 MarkItDown 路径安全拦截、越界隔离、HITL 恢复映射以及 `run_host_command` 的工具白名单、免授权、批准/拒绝、绕过变体与授权提示内容等 23 个场景；`run_host_command` / `convert_to_markdown` 现在有 `require_owner()` 门控，场景运行器里统一套 `owner_context()`，断言不变）。
3. `tests/smoke_skills.py`：Skills 规范与 Backend 虚拟路由冒烟测试；阶段 2 新增 member 的 `skills_member/` 规范与禁用词检查、`ReadOnlyFilesystemBackend`（写 / 改 / 删 / 上传全部返回只读错误且磁盘上没有任何变化、读类方法仍可用）与经 `CompositeBackend` 的路径穿越检查。文件交付（PR 3）后 `skills_member/` 恰好是四个技能（`matplotlib-chart`、`data-analysis`、`file-delivery`、`pdf-toolbox`），新增两个的要点覆盖检查（`file-delivery` 的出文件边界 / 路径与命名 / mdconv / 回读校验 / 表格公式缓存值 / 批处理 / `write_file` 的覆盖行为 / 重发 / 汇报模板，`pdf-toolbox` 的子命令速查 / 水印 / 压缩 / 转图 / 加密与扫描件）；每个 `SKILL.md` 仍不超过 100 行。
4. `tests/smoke_amap_contract.py`：高德地图 12 个本地工具契约与 Schema 快照测试（5 个场景）。
5. `tests/smoke_amap_http.py`：高德工具 HTTP 异常与密钥脱敏测试（13 个场景）。
6. `tests/smoke_chat_service.py`：以生产同款 `AsyncSqliteSaver` + `SessionStore` 驱动的服务层测试，覆盖多轮 HITL、发件箱图片连续性、并发忙提示、超时恢复、`/reset`、图片轮不提取记忆，以及重启恢复、多会话 `/new` `/sessions` `/switch`、崩溃遗留、事件日志镜像、嵌套 checkpoint 清理、`/reset` 保留日志与 `wake` 幂等消费，以及 `/stop`（O1 慢模型中止、O2 子专家工具中止与悬空 tool_calls 补 cancelled、O3 空闲 `/stop`、O4 忙提示与忙时 `/reset`、O5 授权恢复阶段被中止、O6 终止原语在 cancel 之后被触发）；多用户新增 P1–P14（owner 与 member 各用各的图、不同用户互不阻塞与同用户忙提示、会话 / `/switch` 越权与“不存在”不可区分、member 的 `/reset` 不碰沙箱、管理命令仅 owner 与封禁、`/whoami`、欢迎语只出现一次、member 并发上限、缺图失败即关闭、identity 校验、多用户崩溃遗留、启动提示、`wake` 设置请求上下文、`init_service` 编译双图与 `shutdown_service` 中止所有人并清空状态）与 Q1–Q4（member 的 `/stop` 只中止自己、宿主机 / 沙箱终止原语只有 owner 的 `/stop` 才触发、owner 的 `/stop` 不中止 member、`/block` 与关闭服务时中止所有人）；阶段 2 新增 R1–R7（替换 `modal_sandbox` 模块属性来观察钩子：member 的 `/reset` 终止当前会话的云端沙箱且不碰 Docker、member 的 `/stop` 只中断自己会话的云端命令且不走进程级终止原语、失败的回合中断 member 沙箱而 owner 不调用、`/block` 回收云端沙箱、关闭服务时 `shutdown_pool` 先于 MCP 且互不连累、启动横幅与 `/whoami`、启动提示文案）；定时任务新增 R8–R11（`init_service` 只在 `built.scheduled` 非空时才接入第三张图并打印横幅、`/tasks` 的权限与 `/block` 联动 / `/unblock` 不自动恢复、定时推送背景注入的边界与截断、经由真实的 `process_message → wake` 路径时 schedule 工具的推送目标取自请求上下文的平台原始 ID，P13 同时断言 `raw_id` 与 `is_scheduled`）（共 49 个场景）。
7. `tests/smoke_session.py`：`SessionStore` 建表 / 活动指针 / 标题 / 前缀解析、事件追加与幂等 key、处理游标、`turn_state`（含 ≥1MB 发件箱）、搜索、关闭重开、并发 emit、`delete_session`，以及 `session_log.mirror_messages` 与两个回溯工具（接口都带 `user_id`，回溯工具缺 `user_id` 时拒绝）（12 个场景）。
8. `tests/smoke_knowledge.py`：知识库建库、pending 增量入库、混合检索、长期记忆与 Reranker 阈值/降级离线冒烟测试（6 个场景）。
9. `tests/smoke_memory.py`：长期记忆两阶段召回对账、版本化演进、代码护栏、输入隔离、fail-closed、多线程并发与平滑迁移离线冒烟测试（9 个场景）；多用户新增 10–12：每用户一个集合的命名 / 惰性创建 / 互相检索不到 / 跨用户 id 的 supersede、retire、restore、purge 失败，提取器与注入器按用户，`CLEAR_MEMORY_ON_STARTUP` 清空全部集合（共 12 个场景）。
10. `tests/smoke_orchestrator.py`：编排层主 Agent 装配、专家顺序、规格与 HarnessProfile 排除写工具安全测试（A–D 针对 owner 图，含主管时间 / 会话回溯工具与专家预算装配；多用户新增 E–H：owner 仍是 7 个专家、member 恰为 Knowledge / Media / Map、启动期断言对 13 个黑名单工具逐个注入主管 / 声明式子专家并拒绝、member 构建从不读取 desktop / markitdown MCP 工具、`MEMBER_MAIN_AGENT_PROMPT` 不含任何宿主机相关词）；阶段 2 新增 H2 / H3（带 CodeAgent 的 member 提示词，`MAIN_AGENT_PROMPT` 的 sha256 不变且禁用 CodeAgent 的 member 提示词与阶段 1 逐字相同）、I（启用 CodeAgent 的 member 图；任何一种不可用都回到 3 个专家）、F2（预编译子专家的严格例外：逐项破坏构建物都拒绝，13 个黑名单工具照样拒绝）、G2（启用 CodeAgent 时仍不碰 Docker 与宿主机）。文件顶部固定 `MODAL_DISABLED=true`，让 A–H 在有真实令牌的机器上也不受影响；顶部同时固定 `SCHEDULER_ENABLED=false`，开关打开时的断言放在新增场景里：J / K / K2（owner 图与 member 图（含云端 CodeAgent 变体）追加调度说明与三个 schedule 工具，被 H3 钉死的原常量不变，追加的段落不含 member 能力边界之外的词）、L（无人值守的第三张图：只有三个声明式专家、主管工具只有 `get_current_time`、不带 CodeAgent，启动期断言逐项拒绝违规的图）（共 17 个场景）。
11. `tests/smoke_units.py`：纯函数与小模块离线单元冒烟测试（路径解析、os.rename 兜底、MIME 判断、截图历史、未应答 tool_calls、SQL 加固与超时只读、rag 同源去重、浏览器幂等关闭、Milvus客户端双检锁、Neo4j图约束确保、图片编码与自检、Anthropic thinking 保留、浏览器 provider 选择与授权提示 URL 转义，以及多用户新增的 SQL 加固（系统库、`SLEEP(` / `BENCHMARK(` / `GET_LOCK(`、加锁读各自拒绝，注释写法绕不过）等 19 个场景）。
12. `tests/smoke_budget.py`：专家独立停止条件（工具调用预算）离线冒烟测试（声明式专家 / FileAgent / DesktopAgent 的软硬停止、计数器隔离、超预算写入不弹授权、超预算宿主机命令不弹授权、生产递归上限下失控保护等 21 个场景）。
13. `tests/smoke_sandbox.py`：Docker 沙箱架构契约与防护离线冒烟测试（含配置参数校验、单例跨调用复用与 TTL 超时重建、执行超时防护、输出洪泛头尾截断、多模态产物解析与安全防御、Docker 未启动友好引导、只读挂载降级与软链接防御、BaseSandbox 与 CompositeBackend 抽象基类契约、资源释放幂等性、并发串行化、code_tools 工具层与 Outbox 旁路集成、P0 命令包装与输出上限、O 超时细分保留状态、P 客户端缓存与 clamp、Q 指纹去重、R 沙箱工作台装配、S 多模态中间件与 T `interrupt` 不抢沙箱锁（`/stop`）、U owner 的 `execute_python_code` 描述（字节级 sha256）与工具集在阶段 2 之后不变等 21 个场景）。
14. `tests/smoke_models.py`：模型角色默认 provider、Gemini 回退、未知 provider、缺 key 作用域、惰性单例与 thinking 文本隔离测试（5 个场景，构造过程不访问网络）。
15. `tests/smoke_host_shell.py`：宿主机命令运行器测试（环境变量白名单、编码回退、免授权精确匹配、基础运行、子进程环境与 stdin、超时杀进程树、脱离孙进程不挂住、截断与洪泛硬上限、审计日志，仅 Windows 的专项用例，以及 H11 `kill_all_running`（`/stop` 终止在跑命令、之后新命令不受影响），共 11 个场景）。
16. `tests/smoke_multiuser.py`：多用户改造离线冒烟测试（25 个场景）：身份与请求上下文（平台 id 格式 / 末尾换行 / 冒充 `owner`、`cli-`，`require_*` 失败即关闭）、会话库 v1 迁移到当前 schema（v3；数据归 owner、指针迁移、幂等、中途失败整体回滚）与用户隔离、users 表、回溯工具只读自己的会话、请求上下文穿过 `task` 子专家 / 线程池 / `asyncio.to_thread` 且并发互不串、`run_host_command` / `convert_to_markdown` / `execute_complex_browser_action` / DesktopAgent 工具节点在 member 与无上下文时一律拒绝、LLM 指标记录带 `user` 字段、QQ 插件只放行好友私聊（群 @ / 频道 / 频道私信忽略且日志限频，openid 格式不合法忽略，owner 的 openid 归一为 owner）；定时任务新增 8.8 / 8.9：`_qq_push` 不带 `msg_id`、抹掉链接、错误码与异常分类、日志里 openid 只显示前 8 位，调度器在插件里于 `init_service` 之后启动、先于 `shutdown_service` 停止且开关关闭 / 初始化失败 / 启停抛异常时都不影响主流程。

17. `tests/smoke_modal.py`：Modal 云端沙箱离线冒烟测试（24 个场景）：S FakeModal 自检（`returncode` 在 `wait()` 之前访问抛错、兜底到点返回 -1 且静默、没有 `kill`、未知参数 `TypeError`、同名异常不继承内建……）、A 真实 SDK 表面（已安装 `modal` 时核对签名，没装就 SKIP；反方向检查 FakeModal 不接受真实 SDK 不认识的参数）、B 配置夹紧与 `member_code_status` 各分支与惰性导入、C 创建参数与环境白名单、D 池 / 租约 / 驱逐 / 上限、E 退出码与超时判定 / 不重试 / 重建、F 注入各类异常都不抛、G 路径规则、H 产物收集、I 软杀逻辑（伪造 `/proc`）与中止 / 关闭、J 熔断 / 创建超时 / 脱敏、K 路由与 `BaseSandbox` 契约（异步与线程池两条路径都拿得到上下文，没带上下文的线程 fail-closed）、L 审计日志、M 镜像定义与两个脚本（含文件交付的验收规则：pandoc 版本、字体、五项功能自检的成功与逐项失败）、N 静态扫描（AST）、O member 的 `execute_python_code` 工具、P 提示词与描述的事实核对、K2 驱动真实编译的 member CodeAgent 做越权尝试、Q 真机验收脚本不带 `--live` 时完全离线。

18. `tests/smoke_qq_files.py`：QQ 文件接收（owner + member）离线冒烟测试（25 个场景）：配置夹紧、文件名清洗与下载地址校验、`httpx.MockTransport` 下载（超限 / 超时 / 重定向 / 错误文案与日志不含下载地址）、owner 落盘（符号链接与路径穿越被拒、无临时文件残留）、member 直传 FakeModal（宿主机无痕）、在途闸门、未消费文件清单与注入边界、`chat_service` 集成（RAG / 记忆 / 事件日志不受清单块污染）、QQ 插件向后兼容（含原生识图的多图：同一事件里的多张图按 URL 去重保序，1 张仍是 `str`、2 张及以上是 `tuple`、没有图是 `None`）、提示词与技能、清理与架构。

19. `tests/smoke_scheduler.py`：定时任务与主动推送离线冒烟测试（33 个场景，全部离线：临时目录里的 `schedules.db`、假推送、假 agent，时间断言基于固定的 NOW）：A 时间（时区回落、`in_minutes` / `run_at` / cron 的校验与 cronsim 边界、夏令时、`next_fire` 严格晚于、`describe`，配置夹紧与 import 卫生，请求上下文新字段与 `require_owner` 对 scheduled 的拒绝，`get_current_time` 用业务时区）、B 存储（建库与版本、创建的数量上限与重复创建保护、编号解析、取消、暂停 / 恢复 / 管理员暂停、认领的原子性与错过窗口与 cli 分流与多连接并发、收尾、重启恢复、变更监听器、首个任务提示标记与清理）、C 调度循环（reminder 端到端、错过 / 重启恢复不补跑、被 notify 唤醒与停机、并发上限与推送节流、被封禁的 member 跳过、CLI 调度器只领 CLI 的任务、agent 成功路径）、D 失败策略（transient 重试与宽限截止、dedupe / too_long / url_rejected 各重试一次、permanent 暂停且不再通知、agent 失败的各种原因与通知、连续失败暂停与恢复）、E 事件写入（隔离、幂等、不是入站事件、日志卫生与分层）、F 工具（身份与推送目标门控、签名里没有 target / user 参数、参数校验、限额、重复创建保护、首个任务提示、列表与取消的跨用户隔离）、G `/tasks` 命令单元与 `main.py --run-scheduler`。

20. `tests/smoke_scheduled_agent.py`：无人值守 agent 定时任务（`chat_service.run_scheduled_turn`）离线冒烟测试（7 个场景，假 agent / 假 checkpointer）：成功路径（输入块、config、请求上下文 `is_scheduled` 且 `require_owner` 拒绝、临时线程用完即删）、失败分类（unavailable / empty / hitl / timeout / error / busy / stopped）、不访问 `SessionStore` 且不查记忆 / 镜像日志 / `_finalize_round` / 提取记忆 / 清理嵌套 checkpoint、`_agent_for` 永远不返回 scheduled 图、`/stop` 短路（不碰任何终止原语）与忙提示、member 信号量（先锁后信号量）与取消。

21. `tests/smoke_cloud_mode.py`：部署形态 `DEPLOY_MODE=cloud` 的离线冒烟测试（11 个场景）：C1 配置解析（`cloud` / 带空格的 `Cloud` / 空串 / 写错在 import 时报错，`is_cloud_mode()` 现读、没有任何模块在 import 时缓存它）、C2 desktop 回归（`knowledge_tools.TOOLS`、`_DECLARATIVE_SPECS`、被钉死的提示词哈希、新常量都不是旧常量的别名、desktop 下 `build_main_agents` 的构建顺序与调用方式）、C3 云端 KnowledgeAgent 与 `read_webpage_content`（短内容原样、超长截断、错误串透传）、C4 知识库元数据路径归一（反斜杠路径、绝对路径与越界路径被拒绝）、C5 云端提示词（识别短语、禁用词、只新增不改写，`web_read=False` 时与改动前逐字节相同）、C6 云端构建（不碰 MCP / owner 图 / 本机专家，`owner is member`，FakeModal 启用时多云端 CodeAgent，定时任务图）、C7 启动期断言仍然有效（13 个宿主机工具名、非法专家名、预编译子专家都拒绝，cloud 专用断言逐项拒绝）、C8 Modal 门控（cloud 下 owner 按 `('owner', session_id)` 取沙箱、可以上传文件，desktop 下仍拒绝）、C9 `browser_use` 惰性导入、C10 主管图的中间件装配（交互主图都是 `[ToolCallLimitMiddleware, VisionHydrationMiddleware]`，cloud 主图且 `STEERING_ENABLED` 时末尾再加 `SteeringMiddleware`；cloud 下开关关闭、desktop 的各张图都不含 `SteeringMiddleware`；两种形态的 scheduled 图只有 `ToolCallLimitMiddleware`，不挂识图也不挂插话）。文件交付（PR 3）新增：C5 里 `build_member_main_prompt(..., file_delivery=...)` 默认值与既有哈希基线、两个 `*_FILES` 常量去掉【文件交付】这一节后恰好等于对应的旧常量、新增文字里没有被禁词与带后缀的文件名；C6 里带 CodeAgent 的图在文件交付开启时改用 `*_FILES` 变体与 `CLOUD_CODE_DESCRIPTION`；C11 覆盖 CodeAgent 的 cloud 描述与提示词（默认参数逐字不变、其余旧句子按原顺序保留、数字随 `config` 现算）与 `orchestrator` 的选择（开关 × 定时任务 × 有无 CodeAgent 的全部组合，desktop 与开关关闭时与以前完全相同，CodeAgent 工具集仍恰为 8 个）。

22. `tests/smoke_cloud_service.py`：服务层适配 `DEPLOY_MODE=cloud` 的离线冒烟测试（6 个场景，自成一体：夹具照抄自 `smoke_qq_files.py` 与 `smoke_chat_service.py`，不 import 它们；Docker 沙箱、`host_shell`、`browser_service` 的入口换成一碰就失败的绊线，Modal 用 FakeModal / 钩子替身）：S1 `uses_host_inbox` 真值表与 `gate` 的各种组合、S2 文件落地（cloud 下 owner 的文件进 `('owner', sid)` 沙箱、宿主机无 inbox、`QQ_FILE_MAX_MB_OWNER` 仍生效，desktop 下 owner 仍落 inbox）、S3 回执与清单（cloud 下 owner 是 member 版措辞与规则，Windows 时代的路径被判失效，desktop 输出逐字不变）、S4 `chat_service` 的 cloud 行为（`/reset`、`/whoami`、`/stop`、失败回合、owner 不占 member 信号量、`init_service`、`shutdown_service`）、S5 desktop 回归、S6 静态检查（chat 家族——`chat_service.py` 与拆出的六个 `chat_*` 模块——以及 `file_staging.py`：没有模块级 `is_cloud_mode()` 调用或缓存，`chat_state.X = ...` 这类属性赋值也算写模块变量；本机沙箱 / 宿主机命令 / 浏览器的 import 与调用只能出现在非 cloud 分支或 `_kill_side_effects` 里；"检查不空转"的断言只看门面 `chat_service.py`）。文件交付（PR 3）后，S3 里 cloud 的文件清单块在开关开启且有可读文件时多一段 `_CLOUD_FILE_RULES`（接在 `_MEMBER_RULES` 之后），关闭开关与 desktop 逐字不变。

23. `tests/smoke_cloud_data.py`：云端数据工具（`scripts/rebuild_av_graph.py` 与 `scripts/verify_cloud_data.py`）的离线冒烟测试（7 个场景，自成一体：假 Neo4j driver、假 MySQL 连接、假 Milvus 客户端，不连任何真实库）：D1 `compute_graph_weights` 只执行两条原文 Cypher、`_compute_graph_weights` 只是委托，D2 `rebuild_graph_from_file` 的执行顺序、计数、driver 的开关与坏输入的报错（含脚本入口的退出码），D3 重建只写 Neo4j（Milvus、嵌入模型、BM25 文件换成绊线，执行过的语句里没有破坏性关键字），D4 校验脚本的纯函数（数量比较、只读授权判断、`work.jsonl` 计数、元数据路径解析），D5 校验脚本的流程（退出码、`--skip-*` 与 `--no-compare`、锁错误提示、Lite 目录不存在时不打开 Milvus、输出里没有密码），D6 静态检查（两个脚本与新函数里没有破坏性关键字，`--help` 正常且不 import 重依赖），D7 校验脚本的加固（非 Windows 上没修路径的 Lite 不打开、只给一条不提示锁的 FAIL 而其余项照常，知识库 0 条即使 `--no-compare` 也判 FAIL，没有可检查的行时「知识库元数据路径」一项不报 PASS）。

24. `tests/smoke_cloud_assets.py`：云主机部署资产（`deploy/cloud/` 与 `.gitattributes`）的离线冒烟测试（8 个场景，不需要 Docker，也不连任何服务器）：A1 compose（只有 neo4j 与 mysql、端口只绑 `127.0.0.1`、没有特权与 `docker.sock`、必填项用 `${VAR:?}`、数据卷都在 `GNK48_DATA_DIR` 下），A2 `.env.example` 的键集合，A3 systemd 单元的逐条指令，A4 五个 shell 脚本的静态检查（首行、`set -euo pipefail`、LF、`bash -n`、禁用命令、`sudo` 与 `rm` 的写法），A5 git 属性（三条 `eol=lf` 规则、`.env` 被忽略、脚本在 git 里是 `100755`），A6 脚本行为（假的 `sudo` / `systemctl` / `uv` / `journalctl` 加临时的 origin 与部署克隆，真的跑 `update.sh`、`rollback.sh`、`backup.sh`、`wait_for_db.sh`；仅 Linux 与 macOS，Windows 上 SKIP 并打印原因，GitHub Actions 的 Ubuntu 上会真的执行），A7 运行手册（0 到 12 节、必须提到的内容、引用的路径真实存在），A8 泄密与文件集（没有密钥形态的内容与公网 IP，`deploy/cloud/` 下的文件集合恰好是约定的）。

25. `tests/smoke_lite_paths.py`：Milvus Lite 跨系统路径修复（`app/infra/lite_manifest.py`、`scripts/fix_lite_paths.py`、`get_client` 守卫）的离线冒烟测试（5 个场景，在临时目录里造贴近真实的 Lite 目录，不连任何服务）：L1 扫描与判断（全斜杠与不存在的目录判为空，带盘符或空格的反斜杠字符串归为「其它」，坏 JSON 记为问题而不抛异常，多分区各用自己的基准目录，原文里把反斜杠写成 `\u005c` 这类认不出来的写法时拒绝而不是漏改），L2 修复（预演不改任何文件，`--write` 缺 `--backup-dir` 退出码 2，写入后备份逐字节相同、CRLF 与缩进与权限位保持、`.prev` 与数据文件不动，再跑一次是「没有需要转换的」，一个集合有问题就整批不写也不建备份目录，备份目标已存在或备份目录在 Lite 里面就拒绝，中文文件名两种写法都转换正确），L3 守卫（非 Windows 上没修的 Lite 抛 `LiteManifestError`、不构造客户端、单例保持 `None`，修好后放行，Windows、远程地址、目录不存在都不扫描），L4 静态（两个新文件里没有破坏性关键字，`lite_manifest.py` 只 import 标准库，`--help` 正常且不 import 重依赖），L5 真 Lite 端到端（真 `MilvusClient` 建库插入，改成反斜杠写法，守卫拒绝、修复、再打开条数一致；只在 Linux / macOS 上跑，Windows 上 SKIP 并打印原因）。

26. `tests/smoke_steering.py`：cloud 下运行中插话（steering）的离线冒烟测试（21 个场景，自成一体：夹具照抄自 `smoke_chat_service.py`，不 import 其他 smoke 模块；真实 `create_deep_agent` + 能控制时序的假模型 + `AsyncSqliteSaver` / `SessionStore`，用闸门让一次模型 / 工具调用停在中间，不靠 sleep 对时序）：T0 配置项的默认值与夹紧、T1 步骤边界并入（`ToolMessage` 之后依次是带 `<user_followup>` 外壳的 B、C，只回 1 条，记忆只提取一次且含三条原话）、T2 发前复查（撤掉草稿、回复是补跑的文字）、T3 补跑上限（总共 2 条回复、不丢不死循环）、T4 前一轮超时不吞补充、T5a–d `/stop` / 忙时 `/reset` / `/block` / wake 之前的 `/stop` 之后不会又开一轮（变异自检：把丢弃补充的调用挪到中止完成之后，四个场景都变红）、T6a–f 回归（desktop、开关关闭、定时任务占锁、忙时斜杠命令、没有句柄的锁、`STEERING_MAX_QUEUED` 时的忙提示逐字不变）、T7 并入的补充带 `<uploaded_files>`、T8 中间件与 `pull_pending` 的单元行为（没有 `SteerSession` 时不碰 store、游标只进不退、`enrich` 抛异常退回原消息、被取消时不吞补充）、T10 两个用户互不串、T11 时间不够不补跑、T12 补充在子专家执行期间到达（子专家自己的模型看不到它，主管在 `task` 返回后并入）、T13 带图的补充（并入后是“占位 + 真图片”，只回 1 条，checkpoint 里没有图片字节）。T5d 现在用 `image_intake.load_images` 的闸门卡住“准备图片”阶段。构建物（T9）在 `smoke_cloud_mode.py` 的 C10。

27. `tests/smoke_session_archive.py`：会话归档 `/archive` 与导出 `/export` 的离线冒烟测试（40 个场景，自成一体：夹具照抄自 `smoke_session.py` / `smoke_multiuser.py` / `smoke_cloud_service.py`，不 import 其他 smoke 模块；不连真实 QQ / Modal / 网络，真实 `AsyncSqliteSaver` + `SessionStore` + 一张能挂起授权、能数“模型调用次数”的假主图）：A 存储层（v1 / v2 → v3 迁移的幂等与原子性，`_migrate_v2` 只写字面量 2，v4 库拒绝打开；归档后 `list_sessions` / `resolve_session`（含前缀不产生假歧义）/ `get_session` / 活动指针回落 / `set_active_session` / `rename_session` / 搜索 / `sessions_with_pending` 全部不可见；`archive_session` 对他人 / 不存在 / 已归档返回 False，成功则清 `turn_state` 与指针、不改 `updated_at` 与 events；运维接口与只读的 `peek_active_session_id`）；B 渲染层（各事件类型、`file_uploaded` 不泄露 path、URL 原样保留、业务时区、奇数围栏补齐、文件名只含一个 `.`、跨 500 条分页取全）；C 服务层（`/archive` 的回落 / 新建默认会话 / 非活动会话 / member 措辞、清理钩子在 desktop owner / member / cloud owner 下的差异与失败不致命、先归档再清理、待授权的丢弃与回落提示、`/export` 的空会话 / 超上限 / 纯读 / 不调模型、多用户隔离与“不存在”逐字一致、锁被占用与在途任务的忙提示（含 cloud + steering 不走 `_queue_followup`）、四处回复包装后 `files` 仍在、`/switch` 与 `/users` 输出回归、会话回溯工具看不到已归档会话）；D 插件（先上传、再发文字、再以 `msg_type=7` 发文件，`msg_seq` 依次为 1、2、3；上传失败只发一条失败提示；发送失败降级；日志里没有完整 openid / 令牌 / base64；无文件时行为不变；适配器契约：`Bot._request`、`get_authorization_header`、`Adapter.get_api_base`、`_reply_seq` 默认 0 且 `Bot.send` 对 C2C 先 +1 再用）；E CLI 落盘不逃出 `OUTBOX_DEBUG_DIR`、`manage_sessions.py` 的 list / show / unarchive / delete。变异自检（做过，都变红）：去掉 `get_active_session_id` 的归档过滤、把四处 `dataclasses.replace` 逐一改回位置参数重建、取反 `_cleanup_session_resources` 的分支条件、去掉 `_handle_command` 里 `/archive` 的分发分支（此时 `/archive` 会变成 `/reset`）、把 `manage_sessions list` 的 `peek_active_session_id` 换回 `get_active_session_id`。

28. `tests/smoke_vision.py`：主管原生识图的离线冒烟测试（21 个场景，不需要 API Key / 网络；图片用 PIL 现生成真实的微型 PNG / JPEG，下载用 `httpx.MockTransport`）：V0 配置默认值与夹紧；V1 `image_stash`（LRU、空闲滑动 TTL、`clear_session` / `evict` / `reset`、别的用户 / 会话取不到、`stats()` 不含内容、拒图状态码判断）；V2 水合（窗口大小与总数上限、`[图1]` 标号、先图后文、`content` 已是 list、过期 / 窗口外的占位 + “当前不可见”、非 Human 消息保持同一个对象、不改原对象、同步与异步中间件、请求上下文里只还原自己的图、模型拒图踢出暂存并打标记）；V3 真实链路（真实 `chat_service` + `SessionStore` + 严格 msgpack 的 checkpointer + 真实中间件 + 记录消息的假模型：纯图一轮收到 `[image_url, text]`、不检索 / 不提取记忆、事件 payload 恰为 `{"text","has_image","image_count"}`、`checkpoints.db` 与 `sessions.db` 里没有图片字节 / URL / 引用 id、文字追问仍看得到原图、暂存清空后退回占位）；V4 入站管线（404 / 403 / 410、超时与总期限、超限的 `content-length` 与流式两种、重定向到内网被拒、坏字节、像素超限、超张数、data URI、EXIF 转正、错误文案与日志不含带签名的 URL、`_download` 与 `encode_image_bytes` 的向后兼容）；V5 `chat_service`（图文 + 2 张图的顺序与标号、任一张失败不写事件不调模型、`/reset` 与 `/archive` 清空暂存而 `/new`、`/switch` 不清、`bind_event` 与 `emit_event` 之间没有 `await`）；V6 模型拒图（回明确文案、暂存清空、下一轮纯文字追问退回占位）；V8 回溯（`_event_body` 含旧事件、Markdown 导出 1 张 / N 张 / 旧事件、`search_session_history` 不会被引用 id 污染）；V9 提示词（10 个交互变体含【用户图片】，定时变体不含，禁词与识别短语）。V7（插话带图）在 `smoke_steering.py` 的 T13，V10（插件多图）在 `smoke_qq_files.py` 的插件用例里。

29. `tests/smoke_delivery_tools.py`：文件成果交付 PR 1 的离线冒烟测试（23 个场景，不联网、不构建镜像）：A 新增配置的默认值 / 夹紧 / 扩展名列表解析 / `file_delivery_active()` 随 `DEPLOY_MODE` 现读；B 镜像操作链（新增 apt / pip 包、每个资产逐个 `add_local_file(copy=True)`、生成 `reference.docx` 的命令、不含 LibreOffice / markitdown）、资产清单与 `deploy/sandbox/delivery/` 一一对应、镜像验收里五项功能自检的源码（能编译、不往 `/work/outputs` 写）；C `safe_unzip.py`（穿越 / 绝对路径 / 盘符 / 符号链接 / 特殊文件 / 重名、数量与体积上限、高重复小文件不被压缩比误杀而超过 10 MiB 的高压缩比才被拦、UTF-8 与 GBK 文件名修复、加密退出码 3、嵌套 zip 不展开、坏 CRC 条目）；D `pdftool.py`（页范围语法与越界提示、合并 / 抽页 / 删页 / 旋转 / 拆分、水印每页一张图且文字方向正确、压缩如实报告前后字节数、转图 ≤ 4 页与 > 4 页、加密退出码 3、扫描件退出码 4）；E `mdconv.py`（图片查找顺序 / 缺失与远程图片占位 / 围栏内不改写 / 宽图缩小、pandoc 端到端的 docx 与 HTML、PDF 管线用桩 WeasyPrint、后一种格式失败时不留半截文件）；F `reference.docx` 与 `office2md.py`；G 所有脚本顶层只 import 标准库、`--help` 离线可用。依赖 pandoc / pymupdf / python-docx / python-pptx 的用例在缺依赖时打印 `[SKIP]` 而不是失败；真实的 WeasyPrint 渲染与 pandoc 在镜像里的版本由 `scripts/build_modal_image.py` 的真机验收兜底。H1（PR 3）：`file-delivery` 与 `pdf-toolbox` 两个技能里写的脚本调用与实际参数一致——引用的脚本都在镜像资产清单里、pdftool 速查表每一行的 `--参数` 都是该子命令真有的、技能里出现的所有 `--参数` 都出现在某个脚本的 `--help` 里，以及写在技能里的默认值与分档（水印的透明度 / 角度 / 字号、压缩档位、转图 4 页与拆分 3 份的分界、`to-md` 默认写 `/work/tmp`、压缩没变小时 `smaller=false`、退出码 2 / 3 / 4、`--landscape` 对 docx 与 pdf 都生效）与脚本一致；脚本改了参数这里会变红，提醒同步技能。

30. `tests/smoke_file_delivery.py`：文件成果交付 PR 2（采集 → 发件箱 → QQ 发送）的离线冒烟测试（26 个场景，自成一体：夹具照抄自 `smoke_modal.py` / `smoke_session_archive.py`，不 import 其他 smoke 模块；FakeModal + 假 bot / matcher / event，`asyncio.sleep` 换成记账的假实现，不连真实 Modal / QQ）：A 规则（`deliverable_skip_reason` 的白名单 / 静默忽略 / 说明三类结果与判定顺序、`DELIVERY_EXTRA_EXTS` / `DELIVERY_DENY_EXTS`、图片后缀永不当文件交付、`guess_mime`、`defang_file_names` 的边界与围栏、`file_delivery_active()` 的真值表）；B 采集（cloud 下顶层白名单文件按 mtime 升序交付、隐藏 / 私有 / 临时 / 空文件不产生任何输出、子目录文件合并成一条说明、不支持类型 / 超限 / 笼统文件名各有说明且超限文件不读字节、指纹增量与 touch 重发、单次扫描的数量与合计上限、读取失败与读到时已变大、审计只记数量与字节数、经路由层、desktop 与总开关关闭时逐字保持旧行为）；C 发件箱（`begin` 清空、同名覆盖移到末尾、没 `begin` 时空操作、`resume` 后可用、上下文隔离、`asyncio.to_thread` 共享）；D 工具层（`publish_files` 的每轮数量与合计上限、同名替换不重复计数、`_run_code` 的“已向用户交付 / 未能交付”文本与 desktop 文本不变）；E 中间件（`execute` 与 `/work/outputs/` 下的 `write_file` / `edit_file` 触发采集，`//work/outputs/x` 命中、`/work/outputs/../x` 不命中，异步入口，`[系统提示]` 行与省略、图片与文件同时、非 `ToolMessage` 结果原样、CodeAgent 工具集不变）；F 服务层（`_finalize_round` 带文件的回复与 `atomic_files=False`、事件载荷只多 `file_count` / `file_names`、无文件时载荷逐字不变、空文字兜底、`dataclasses.replace` 保留 `files` 与 `atomic_files`）；G 插件（发送顺序与 `msg_seq`、0.5 秒间隔、被动回复配额、部分 / 全部上传失败的降级与说明并入文字、仅 4xx（排除 401 / 408 / 429）且 zip 不超限时打成同名 zip 重试一次、发送阶段失败、`/export` 的原子路径不变、正文文件名脱敏）；H 端到端（真 `ModalSandbox` + 真中间件 + 真 `_finalize_round`）。变异自检（做过，都变红）：规则恒为可交付、`_targets_outputs` 恒真、同名不覆盖、`publish_files` 不限数量、指纹清空。

另有原生 pytest 用例（`test_*.py`，不计入上面 30 个 smoke 套件；新增测试一律按这种写法，见 AGENTS.md 第 4 节），目前是阶段性进度汇报（2.17）的 4 个文件，外加一个配置防漂移测试，都不需要 API Key / 网络：
- `tests/test_progress_runtime.py`（61 个用例，共享道）：`sanitize` 的全部分支与模板；`ProgressChannel` 在确定性假时钟下的各场景（快任务 0 条、到期发 1 条、覆盖不续期、条数 / 间隔 / 去重、委派门控、过时进度撤销、推送异常熔断且日志带 `kind` 与会话前 8 位而不带正文、`aclose` 的 cancel / drain / drain 超时 / drain 期间调用方被取消不留孤儿推送 / 在途期间再 `offer` 也被跟踪）；contextvars；中间件（假 handler，覆盖三种响应形状）；真实 `create_deep_agent` 主图集成（快 / 慢 / 模板兜底 / 过时进度 / 连续短任务）；回归：主图节点集合与加中间件前完全相同，连续委派 N 次所需的最小 `recursion_limit` 与不加中间件时相同；配置默认值与夹紧（子进程里把变量置成空串而不是 pop）。
- `tests/test_progress_prompt.py`（15 个用例，共享道）：6 个 cloud 变体都是纯插入且位于【过程不可见】之后、旧常量不含新节、禁用词、锚点唯一、定时任务提示词拒绝拼接、不允许拼两次、`build_member_main_prompt` 签名不变。
- `tests/test_progress_plugin.py`（4 个用例，共享道）：cloud 且开关打开时 `handle_chat` 绑定的推送函数以该用户的 openid 调 `_qq_push`、返回后已解绑；desktop 与开关关闭时不绑定。
- `tests/test_progress_chat.py`（11 个用例，**隔离道**，import 时替换 `sys.modules`，已登记在 `tests/_lanes.py` 的 `ISOLATED`）：真实图 + 真实 `chat_service.process_message`，覆盖慢委派的进度先于最终回复且只有 1 条、快委派 0 条、模板兜底、过时进度不发、desktop / 开关关闭 / 没有推送函数时静默、`/stop` 撤销待发进度、推送失败不影响回复且只试一次、最终回复为空时进度句不会被当成回复、两个用户并发互不串。
- `tests/test_env_example.py`（3 个用例，共享道）：防配置漂移。用 `ast` 静态扫描 `app/config.py` 读取的全部环境变量（含 `_env_int` / `_llm_provider` 这类辅助函数），逐个核对已出现在 `.env.example`（含被注释掉的写法）；确需豁免的写进该文件的 `ALLOWLIST`。
- `tests/test_logging_config.py`（126 个用例，共享道）：日志装配（2.18）：各模式的默认值矩阵与幂等；文件里没有 `\x1b`；非法 `APP_LOG_LEVEL` 回落；`prune_logs` 从最旧删起、不删当天、异常被吞；`APP_LOG_VERBOSE` / `APP_LOG_THINKING`；记录超限截断带标记、设 0 不截；脱敏正反例（锚定前缀的 openid 只留 8 位，会话号原样）；第三方 INFO 被挡、WARNING 通过，模拟 uvicorn 的 `dictConfig` 重设之后依然被挡；显式 `extra={"sid": …}` 不抛 `KeyError`；终端 formatter 渲染 `extra["ui"]`。
- `tests/test_logging_context.py`（11 个用例，**隔离道**，已登记在 `tests/_lanes.py`）：两个用户交错的回合日志按 sid / uid 完全分开；字段穿过 `asyncio.to_thread`、LangChain 同步回调与后台 `create_task`；`/stop` 之后上下文还原；`_failure_reply` 在会话 scope 里且 ERROR 带真实异常；「新请求」也带 sid（只读 peek，peek 失败不影响消息）。
- `tests/test_log_view.py`（62 个用例，共享道）：`scripts/log_view.py`：按 sid / uid / turn / 级别 / 时间 / 关键字过滤、TAB 续行归上一条、`--sid` 带上同 turn 的记录、80 / 120 列下的折叠与标注、`--list-sessions` 对齐。
- `tests/test_trace_recorder.py`（8 个用例，共享道）：`app/runtime/trace_recorder.py`：并行委派按 `checkpoint_ns` 归属、thinking 与派活正文、超时与 `unended`、下一轮文件可见第 0 步补的 `ToolMessage`、撞额度拦截可见、消息 id 与系统提示哈希去重、逐字段脱敏且每行合法 JSON、头尾截断、写盘失败只 WARNING 一次、`APP_TRACE=0` 不写、`prune_traces` 保留天数与总量上限（不删当天）、`end_turn` 幂等与 `MemoryExtractor` 归属。
- `tests/test_trace_view.py`（6 个用例，共享道）：`scripts/trace_view.py`：`list` 默认隐藏纯斜杠命令与 `--all` / `--since` / `--outcome` / `--grep`、`show` 的主管上下文（旧历史仅条数、注入块与工具结果全文）、按 agent 缩进、未结束 / 撞额度 / 未执行标记、`--full` 与 `-o`、缺失 `turn_end` 与坏 JSON 行兜底。
- `tests/test_failed_turn_context.py`（17 个用例，**隔离道**，已登记在 `tests/_lanes.py`）：失败回合承接（2.11）：单专家超时（含镜像 `expert_report` 状态修正）、并行一完成一超时保留已完成结果、`/stop` 措辞区分、超时期间插话后接管、`turn_failed` 后 `/reset` 与成功回合后不注入、无 `tool_calls` 失败回合不泄露异常原文、边界事件判定、异常降级、固定文案映射、多模态内容兼容。
- `tests/test_cli_logger_characterization.py`（22 个用例，共享道）：`cli_logger` 改道（print → logging）之前先在旧代码上钉住的信息项（agent 名、model、耗时、tokens、工具名与参数、返回、委派目标、HITL、最终回复），改道后一字未改仍全绿。
- `tests/test_cli_logger_logging.py`（29 个用例，共享道）：改道之后：4000–200000 字的工具返回在文件里完整、终端截到 600 字；「LLM 调用开始」的记录与文件里都没有输入侧内容；`APP_LOG_THINKING=0` 时文件里没有思考文本；`CLI_DEBUG=0` 时终端无 INFO 而文件照写；文件里没有 `\x1b` 与框线字符；一次“主管 → 子专家 → 工具 → HITL 挂起 → 恢复 → 回复”在文件里按序出现且 turn 相同；`CLI_DEBUG=0` 下仍算得出工具耗时；子专家战报摘要。
- `tests/test_memory_logging.py`（32 个用例，共享道）：记忆模块（假 Milvus client，不需要 milvus-lite）：ADD / UPDATE / DELETE / RESTORE 各一条 INFO、逐候选打分 DEBUG、失败 ERROR 带栈、回滚 WARNING 不带栈、两条 INFO 摘要（阶段 1 护栏、阶段 2 对账计划）。
- `tests/test_services_logging.py`（24 个用例，共享道）：服务层：`_failure_reply` 四个分支的级别与栈；新用户首次出现的 ID 只截 openid；故意脱敏的点不带栈不含正文；新补的三条 WARNING；八个文件里没有 print。
- `tests/test_scheduler_file_staging_logging.py`（10 个用例，共享道）：`scheduler_service` 一律 WARNING 不带栈（定时任务失败的 ERROR 只在 `chat_scheduled` 记一次）；`file_staging` 新补的两条 WARNING。
- `tests/test_plugin_logging.py`（11 个用例，共享道）：QQ 插件：初始化 / 调度器启停 / 关闭 / `handle_chat` 兜底是 ERROR 带栈；QQ 外部调用失败是不带栈的 WARNING；logger 名固定为 `plugins.chat`；`main.py` 的「运行出错」print 保留并另记一条带栈的 ERROR。
- `tests/test_knowledge_logging.py`（15 个用例，共享道）：知识库：Neo4j / Reranker 不可用是不带栈的 WARNING；初始化失败 / 单文件失败 / 生成摘要失败是 ERROR 带栈；逐文件明细 DEBUG。
- `tests/test_tools_logging.py`（57 个用例，共享道）：工具层：用源码 AST 钉住每一处日志调用的级别与是否带栈（不多不少），外加 rag / 沙箱 / av_graph_rag / 定时任务工具 / execute_sql / 浏览器拒绝的行为用例。
- `tests/test_agents_runtime_logging.py`（31 个用例，共享道）：agents / runtime / utils：AST 钉住级别（DesktopAgent「正在执行操作」是 DEBUG、HITL 是 INFO）、没有 ANSI 与行首换行；图片压缩失败与时区回落的行为。
- `tests/test_infra_logging.py`（43 个用例，共享道）：基础设施层：AST 钉住级别；`modal_support._console` 先脱敏、WARNING、不带栈；关闭失败与嵌套 checkpoint 清理失败带栈；监听器出错只打类型名；MCP 占位符缺失。
- `tests/test_web_auth.py`（10 个用例，共享道）：网页登录存储与认证服务（2.19）：Crockford Base32 登录码、归一化、过期、单次使用、多线程并发兑换、新码作废旧码、库文件与全表无明文、会话失效（被封 403、非法 `raw_id` 删会话 401、非 `"qq"` 401、owner 移出 `OWNER_USER_IDS` 降级）、`/web off` 撤销、限速器、日志脱敏与配置非法值回落。
- `tests/test_web_command.py`（8 个用例，共享道）：`/web` 与 `/web off` 命令：CLI 拒绝、未开启 / 非 cloud 不建库、被封拦截、回复不含 URL 与域名、不落入 `/reset`、`chat_service` 未新增 re-export。
- `tests/test_web_routes.py`（9 个用例，共享道）：网页登录路由与 `plugins/web.py` 挂载守卫：cookie 属性（`__Host-` / `Secure` / 无 `Domain`）、CSRF（缺/null `Origin`、`https` 要求、`Content-Type`）、限速与 `WEB_TRUST_PROXY` 回环/非回环、统一 401、`/api/me` 401/403 且不含 `raw_id`、`/api/logout` 幂等、CSP 与无内联脚本、无 `/docs`/`/openapi.json`/`/redoc` 端点、非 cloud 拒绝挂载且记 `ERROR`。

`tests/smoke_cloud_mode.py` 的 C10 末尾追加了步骤 ⑥（`PROGRESS_ENABLED=True` 时 cloud 主图中间件为 [ToolCallLimit, VisionHydration, Steering, Progress]、提示词等于 `with_progress_section(对应常量)`、与 steering 开关互相独立、scheduled 图与 desktop 图不挂）。其余旧套件的基线是“没有进度”：`tests/conftest.py` 与 `smoke_cloud_mode.py` 文件头都钉了 `PROGRESS_ENABLED=false`。变异自检（做过，都变红）：去掉 `_run` 里的委派门控等待、去掉 `aclose` 里 drain 的 `BaseException` 防护、中间件改回 `abefore_model` + `aafter_model`、`_final_text_of` 改回旧取法、`wake` 的 `finally` 里去掉 `aclose`。

此外还提供 `tests/live_qq_push.py`（QQ 主动消息真机探针，**不在一键运行里**，会给目标用户的 QQ 发测试消息；不带 `--live` 只打印用法；`uv run python tests/live_qq_push.py --live --openid <openid> [--tag 名字] [--only 1,2,3]`，运行前要先停掉 `bot.py`，结果见 2.12）与 `tests/live_modal.py` 真机验收脚本（**不在一键运行里**，需要真实 Modal 令牌与已发布的镜像，会产生少量 Modal 费用；不带 `--live` 只打印用法；`uv run python tests/live_modal.py --live [--slow]`，把终端里 `=== MEASUREMENTS ===` 那一整块复制出来用来决定 `MODAL_INTERRUPT_MODE` 等默认值）与 `tests/live_sandbox.py` 真机验收测试套件（包含 18 项端到端用例，需在已启动 Docker 守护进程的环境下执行 `uv run python tests/live_sandbox.py --live` 运行；慢测试需追加 `--slow` 参数）。

`tests/live_magpie.py` 是独立的 Magpie 协议探针，覆盖文本、工具轮次、普通图片、工具结果内图片和 browser_use 结构化输出。它不会启动真实浏览器/Desktop，也不会执行真实工具；只有显式设置 `RUN_MAGPIE_LIVE=1` 后运行 `uv run python tests/live_magpie.py` 才会访问网关，且不会加入离线 smoke 或 CI。

---

## 9. 已知限制

1. **DesktopAgent 不稳定**: 桌面操作依赖网格视觉识别，受分辨率和缩放比例影响较大，可能存在点击漂移。
2. **会话重启后的边界**: 会话、事件日志、挂起的授权与模型上下文已持久化（见 2.11），重启后上下文与未决 HITL 都能恢复。但**非 HITL 的中途崩溃轮不会自动续跑**：启动时只把崩溃前未处理的消息标记为放弃（`turn_abandoned`），需要用户重新发送。长期事实仍依赖 Milvus 后台抽取持久化。
3. **专家单次委派有工具调用预算**: 每个专家单次委派内的工具调用次数受 `config.SUBAGENT_TOOL_LIMITS` 限制（见 2.8；FileAgent 默认 20 次，授权恢复后重新计数），触顶后调用被拦截、专家以已有结果收尾，复杂任务可能因此汇报不完整；`write_file` 对已存在文件会整体覆盖。
4. **增量入库不是事务**: 图片/PDF 的 VLM 摘要生成、写入 Milvus、把文件从 `data/pending/` 移到 `data/source/` 是三个独立步骤，失败不会回滚。若 VLM 调用失败（或摘要已生成但入库前进程中断），而同一批还有其它成功入库的文档，该文件仍会被移动到 `data/source/`，其摘要块之后不会被自动补入，表现为“文件已归档，但检索不到”。恢复方式：修复后执行 `uv run python main.py --rebuild`；若文件仍卡在 `data/pending/`，先删除对应的 `data/pipeline/summaries/<hash>.md`，并确保 `REFRESH_BM25=False` 后重新启动。
5. **记忆提取仅信任用户原话**: 只记录用户原话，用户用“对/是的”确认 AI 转述不会被记住。
6. **历史会话记忆块不自动回溯清洗**: 会话历史里旧的 `<long_term_memory>` 块不会随记忆更新而清理。
7. **相似度检索局限**: 相似度检索可能漏掉与当前问题无关的重要事实。
8. **沙箱 /work 为临时内存文件系统**: 沙箱中的工作目录 `/work` 基于 256MB tmpfs 内存文件系统，机器人进程重启或会话空闲超过 `SANDBOX_IDLE_TTL_SECONDS` 触发清理重建后内容清空，非持久化存储。
9. **owner 在 desktop 下的 Docker 沙箱，产物导出仍只支持图片**: 自动识别并导出 `/work/outputs/` 下的有效图片（PNG/JPEG/WebP/GIF），非图片产物（CSV/JSON/HTML 等）不导出。cloud 下的云端 CodeAgent 另有文件成果交付（见 2.16 与下面第 29–34 条）。
10. **沙箱会话级单例模式**: 沙箱在单机器人进程中采用单例设计与固定容器标签（`gnk48.sandbox=1`）。若在同一宿主机上并发启动多个机器人实例，可能发生容器抢占或清理冲突（建议单实例运行）。
11. **沙箱镜像更新需手动重新构建**: 修改 `deploy/sandbox/` 下的 Dockerfile 或配置文件后需手动执行 `docker build` 重新构建；运行中的常驻沙箱容器不会自动感知镜像变更，需重启机器人或待空闲 TTL 触发重建。
12. **宿主机命令没有沙箱**: `run_host_command` 以机器人进程所属用户的权限运行，唯一防线是人工授权（注意避免“反射性回 Y”）、环境变量白名单和提示词约束。
13. **免批 git 命令在不可信仓库里可能执行代码**: `git status` / `git diff` 等免授权命令可能经仓库配置（如 `core.fsmonitor`、外部 diff 驱动）执行代码；不要让 workspace 指向不可信仓库，或把相关条目从 `HOST_SHELL_AUTO_APPROVE_COMMANDS` 中移除。
14. **进程树清理有边界**: `taskkill /T` 杀不到父进程已退出的孙进程；超时后遗留的后台进程不会被清理。
15. **授权提示可能发不出去**: QQ 若拒收含“像域名”的文本（如命令里的 `a.b`），授权提示可能发不出，此时用 `/reset` 兜底。
16. **owner 的 Docker 沙箱是进程级全局，不按会话隔离**: `/new`、`/switch` 不动 Docker 沙箱，所以 owner 的不同会话共用同一个 `/work`；只有 owner 的 `/reset` 会重置它。Docker 沙箱只属于 owner；member 的云端沙箱按 (用户, 会话) 隔离，member 的 `/reset` 只重置当前会话的那一个（见 2.4）。`/archive` 同样不动 Docker 沙箱。
17. **根命名空间 checkpoint 不清理**: 只清理子专家的嵌套命名空间（见 2.11）；`checkpoints.db` 会随对话轮数持续增长，需要时用 `scripts/manage_sessions.py delete` 删除整个会话。
18. **刚挂起即崩溃会丢授权前已生成的图片**: 挂起态（用户原话与已生成图片）在授权提示发出的同一轮收尾时才落库；若进程恰好在 checkpoint 落盘之后、挂起态写入之前崩溃，授权仍可恢复，但授权前已生成的图片会丢失。
19. **事件时间戳是写入时间**: 事件日志里的 `ts` 是事件写入日志的时间，不是原始发生时间（镜像发生在每轮收尾，启动恢复时补镜像）。
20. **`/stop` 不能杀线程**: `/stop` 只放弃异步等待，并（仅 owner 的 `/stop`）终止宿主机命令的进程树与 Docker 沙箱里的进程（member 的 `/stop` 只中断自己会话的云端命令）；跑在 executor 线程里的 rag、SQL、图谱检索等同步工具会自然跑完，结果被丢弃。
21. **桌面操作无法在 `/stop` 瞬间刹住**: 已发往桌面 MCP 服务的那一步（最多一步）仍可能执行；已执行的点击、按键等副作用不回滚。物理急停仍是 pyautogui 的 FAILSAFE（鼠标移到屏幕左上角）。
22. **授权恢复阶段被 `/stop` 后仍可能处于待授权**: 回 `Y` 之后、专家还在跑时发 `/stop`，图里的授权中断仍然保留（实测 `has_pending_interrupts` 为 `True`），`/stop` 的回复会再附上授权内容与“回复 Y 重试 / N 放弃 / 或 /reset 清空”。授权前已经执行完的那部分操作不回滚，回 `Y` 重试可能让同一操作再执行一次，请先确认现状。
23. **member 的数据与资源边界（多用户）**: 知识库（Milvus `knowledge`）、媒体库（Neo4j / MySQL）的内容对所有成员可见；会话、事件日志、挂起授权、长期记忆按用户隔离，但全部明文存放在运营者电脑的 `storage/` 下，运营者可以读到所有人的对话（欢迎语里会告知）。member 没有文件 / 命令 / 桌面 / 浏览器能力，也不能触碰 `workspace/`；**member 的代码与其中的数据会发到 Modal 云端处理（沙箱默认可联网）**，想告知朋友可以在 `.env` 的 `MEMBER_WELCOME_TEXT` 里自己加一句。
24. **openid 与机器人 AppID 绑定**: `OWNER_USER_IDS` 里的 ID 只在当前 AppID 范围内有效；换 AppID，或在沙箱 / 正式环境之间切换后，要重新用 `/whoami` 取得 ID。`OWNER_USER_IDS` 为空时 QQ 上没有 owner（本地 CLI 始终是 owner）。
25. **member 排队没有超时与提示**: 超过 `MAX_CONCURRENT_MEMBER_TURNS` 的 member 会静默排队等名额（排队期间可 `/stop` 取消），最坏情况下等待时间约为“排在前面的轮数 × 单轮时长”。
26. **管理命令与普通命令共用用户锁**: owner 自己有任务在跑时，`/users`、`/label`、`/block`、`/unblock`、`/whoami` 也会得到忙提示，先 `/stop` 再发。
27. **MediaAgent 的 SQL 仍用 `.env` 里的 MySQL 账号**: 虽然只放行单条 SELECT 并拒绝系统库 / 延迟与锁函数 / 加锁读，账号本身仍是你配置的那个（默认 `root`，启动会警告）；建议改用只读专用账号。SQL 校验按文本匹配，字符串字面量里恰好出现被拒绝的词也会被拒（宁可误拒）。
28. **schema v3 单向**: 会话库升级后旧版代码打不开；升级前备份 `storage/sessions.db*`。
29. **沙箱回收后旧文件不在了**: 云端沙箱闲置超过 `MODAL_IDLE_TIMEOUT_SECONDS`（默认 900 秒）会被回收，`/work` 里的文件随之丢失；用户事后说“改一下刚才的文件”时，系统如实说明文件已不在，需要重新生成或请用户重新发送。
30. **聊天里直接发的图片不进沙箱**: 只有以文件形式上传的图片在 `/work/uploads/`，能嵌进文档；直接发在聊天里的图片只有主管能看到（见 2.15），沙箱里没有，需要时请用户以文件形式重发。
31. **docx 的版式无法在沙箱里渲染校验**: 沙箱里没有办法把 Word 文档渲染出来看，只能做结构校验（段落、表格、图片数量），汇报里会如实说明；在 Word / 手机预览里的实际版式可能与预期有出入。
32. **PDF 里的 emoji 可能变成方框**: 字体里没有对应的字形，技能要求正文避免 emoji；中文由镜像里的 Noto Sans CJK 负责，没有问题。
33. **PDF 压缩不保证达标**: 只做结构优化与图片降采样，压缩后没有变小就不生成新文件，如实汇报前后大小；主要是矢量与文字的 PDF 基本压不动。
34. **不支持的需求**: 生成 PPT、扫描件 OCR、PDF 无损转可编辑 Word / PPT、Word / PPT 转 PDF（镜像没有 LibreOffice）、旧版 `.doc` / `.ppt`、rar / 7z / tar，提示词与技能会让它说明边界并给替代方案。
35. **文件交付的数量与体积有上限，且有两处只是保守假设**: 默认每轮 3 个文件、单个 5 MB、合计 15 MB（超出的不发，模型会被告知改打 zip 或压缩）；QQ 单聊被动回复的次数上限没有实测（默认按 4 次、1 条文字 + 3 个文件），8 MiB 上传失败的原因未定（只测了一次），见 2.16 的实测部分，可用 `QQ_PASSIVE_REPLY_LIMIT` 与 `DELIVERY_MAX_FILE_MB` 调。
29. **云端沙箱的费用上限只能在 Modal 控制台设**: 应用层没有按用户的次数或额度限制，只有资源与并发护栏（每用户 2 个、全局 8 个、CPU / 内存上限、单次 exec 超时、熔断）；控制台里的预算上限与 $0 超额限制是代码之外的最后一道兜底。
30. **进程被强杀时云端沙箱会残留**: 没走正常关闭流程（`kill -9`、断电）时，云端沙箱最多存活 `MODAL_MAX_LIFETIME_SECONDS`（默认 3600 秒），用 `scripts/manage_modal_sandboxes.py list / kill` 提前清理；没有启动时孤儿清理（会误杀同一台机器上另一个进程的沙箱）。
31. **云端沙箱的 `/work` 会丢**: 闲置超过 `MODAL_IDLE_TIMEOUT_SECONDS` 被 Modal 回收、`/reset`、以及软杀失败回退为终止沙箱时，`/work` 里的文件都会丢失；下一次命令会惰性重建并提示。第一条代码请求有冷启动延迟。
32. **中止方式的实测结论（2026-11-22，`tests/live_modal.py --live`）**: `MODAL_INTERRUPT_MODE` 保持默认 `soft`。软杀耗时约 2 秒，**沙箱与 `/work` 都保留，之后的 exec 通道连续三轮都正常**；`terminate` 更快（约 0.34 秒）但沙箱没了、`/work` 丢失、重建还要约 4.5 秒，所以默认不改成 `terminate`。另外实测确认：`terminate` 之后读流是**静默结束**，但 `wait()` 会抛 `NotFoundError`（代码已按“沙箱被回收”处理）；exec 超时到点时 `wait()` 返回 `-1` 且不抛异常；**内存超限杀掉进程之后，Modal 很快会把整个沙箱一起回收**，`/work` 随之丢失（不只是杀进程）。冷启动约 5.6 秒、热调用约 2.3 秒。
33. **云端沙箱镜像更新需手动重建并升 tag**: 镜像内容变了就升 tag（如 `:v2`）、改 `MODAL_IMAGE_NAME`，不要原地覆盖；运行时代码从不构建镜像。
34. **失败 / 中止的回合会“消费”掉文件清单**: 清单块在回合开始时注入并随后算作已消费；回合失败、超时或被 `/stop` 中止后，下一条文字消息不会重复带上它（checkpoint 里那条 HumanMessage 仍带着清单，需要时主管会在对话历史里找到文件路径，找不到再用 `search_session_history` 按文件名搜索）。
35. **`/new` 与文件几乎同时到达可能落在旧会话**: 文件落在它到达时的活动会话里；在途闸门只覆盖“下载耗时”这一已知竞态，不是严格同步保证。
36. **member 的文件随云端沙箱回收而失效**: 闲置超过 `MODAL_IDLE_TIMEOUT_SECONDS`、`/reset` 或沙箱重建后 `/work/uploads/` 里的文件就没了；清单块会标出失效的文件，让主管请用户重新发送。
37. **QQ 的文件下载地址有时效**: 签名地址过一阵就失效（回执会提示“文件链接已失效，请重新发送”），所以文件必须在发出后很快被下载；机器人离线期间收到的文件无法补收。
38. **未验证 QQ 是否拒收含扩展名的文本**: `QQ_FILE_SAFE_NAMES=true` 把文件名里的 `.` 显示成 `[.]` 只是防御性假设；真机确认回执不被拒收后可以设为 `false`。另外 QQ 对单条入站消息的被动回复次数上限、`http` 地址升级为 `https` 后对 QQ 下载域是否有效，也都没有真机验证。
39. **NoneBot 自带的事件日志会打印附件的完整下载地址**: 收到带附件的私聊时，框架在进入插件之前就会记一行 `Message ... [Attachment(type='file', data={'url': 'https://…?rkey=…'})]`（图片附件同理，这是框架行为，不是本功能的日志）。地址带签名，所以不要把控制台输出原样贴给别人；需要脱敏时可在 `bot.py` 里给 loguru 加一个过滤器。
40. **无人值守的定时任务会占着该用户的锁直到跑完或超时**: agent 模式的任务运行期间，用户的普通消息会收到“正在执行你的定时任务，请稍候再发；需要中止请发送 /stop”；最坏要等 `AGENT_TURN_TIMEOUT_SECONDS`。同一用户两个任务同时到点时，后者等锁，靠“忙”重试兜底。
41. **主动推送依赖用户没有关闭“允许主动发送消息”，实测并不完整**: 2026-11-26 的真机探针只确认了“刚聊完”这一档能发出；用户关闭该开关之后的错误码没有量到（那次发送仍然成功），permanent 组仍是平台文档的说法；“隔 1 天 / 隔 7 天是否还能主动发”（互动窗口）没有测。收不到提醒时先让用户发 `/tasks` 看任务状态。
42. **定时任务只支持单实例**: 多开 `bot.py` 时认领是原子的，不会重复执行，但不受支持；`main.py --run-scheduler` 的 CLI 调度器只领取目标为命令行的任务，不会领取 QQ 用户的任务。
43. **崩溃时 `checkpoints.db` 里可能残留 `sched-*` 临时线程**: 无人值守的任务在临时线程里跑、结束后删除；进程在运行中被强杀时不会自动清理，需要时用 SQL 或重建库处理。
44. **一次性任务错过 / 被中断只通知一次，重复任务静默跳过**: 机器人离线超过错过窗口（默认 15 分钟）后，一次性任务不补跑；重复任务只记一条 `missed` 的 run，用户不会收到通知。
45. **系统时区要与 `DEFAULT_TIMEZONE` 对齐**: 调度计算只用 epoch 加任务自己的时区名，但 `get_current_time` 之外的一些展示（会话回溯工具的事件时间、文件清单的上传时间）用系统本地时区；VPS 上用 `timedatectl set-timezone` 或 `TZ` 环境变量对齐，否则这些时间会和用户理解的“本地时间”差几个小时。
46. **定时任务的范围**: 只做 QQ 私聊的纯文本主动推送；不做群聊 / 频道、图片 / 文件推送、稍后提醒 / 贪睡、Web 管理界面、多机部署；“明天下午三点”之类的自然语言时间由主管模型换算成三选一的时间参数，代码里不解析。agent 模式在无人值守时只有资料库 / 媒体 / 地图三类能力，遇到需要授权的操作一律放弃。
47. **运行中插话只在步骤边界生效**: 补充在主管下一次调模型前并入；子专家（`task`）跑到一半、或某个工具还没返回时，补充要等它返回才会被看到，不会打断在跑的工作。要打断用 `/stop`（它同时丢弃还在等待的补充）。
48. **补充到得太晚会变成第二条回复**: 补充恰好在最终回复已经生成之后、或补跑次数 / 剩余时间用完之后才到，来不及并入，用户会先收到 A 的回复，再收到补充自己那一轮的回复。
49. **补跑本身失败则整轮失败，已并入的补充不重跑**: 补跑超时 / 出错时，这一轮按失败处理（用户收到失败文案，事件日志里是 `turn_failed`），其中已经并入的补充不会再被重跑，需要用户重新发送；没被并入的补充仍由它自己接管。
50. **补充没有单独的确认回复**: 并入的补充不会收到“已收到”之类的回复，用户只会看到最终的那一条；被 `/stop` 丢弃的补充同样没有回复（`/stop` 自己的回复是确认）。
51. **`ToolCallLimitMiddleware` 的运行计数每次补跑重新开始**: 发前复查的每次补跑都是一次新的 `ainvoke`，`task` 工具的 12 次上限按每次运行重新计数；整轮仍受 `AGENT_TURN_TIMEOUT_SECONDS` 与 `STEERING_MAX_FOLLOWUPS` 约束。
52. **归档不等于删除**: `/archive` 是软删除，会话与事件日志仍在服务器上的 `sessions.db` 里（只清了 checkpoint 线程、挂起态与沙箱 / inbox），owner 可在服务器上用 `scripts/manage_sessions.py` 查看、`unarchive` 恢复（恢复后模型上下文是空的）或 `delete` 物理删除；长期记忆（Milvus）不受归档影响，里面已经提取出的事实不会随之消失。聊天里的用户（包括 member）自己既看不到也恢复不了已归档的会话，需要彻底删除只能联系管理员。
53. **`/export` 只导出 Markdown，范围有限**: 只支持 `.md`（没有 `.txt`，也没有 `/history`），只含用户与 bot 的对话主线（用户消息、助手回复、定时推送、上传文件的名字与大小、上下文重置标记），不含工具调用、专家汇报与授权问答；并且有大小上限 `SESSION_EXPORT_MAX_BYTES`（默认 2 MiB，因为 QQ 真机只实测过 2 MB 的直传，更大的没验证过），超过只回说明、不发文件。
54. **发文件依赖适配器的内部接口**: 适配器 `nonebot-adapter-qq` 的 `Bot.post_c2c_files` 没有 `file_name` 参数，所以 `plugins/chat.py` 经 `Bot._request` 自己发上传请求，并接着 `QQMessageEvent._reply_seq` 的计数发文件消息；这两个都是内部接口，升级 `nonebot-adapter-qq` 前先跑 `tests/smoke_session_archive.py`（它的适配器契约用例会第一个变红）。
55. **`/archive` 与上传文件 / 定时推送几乎同时到达时，事件可能写进刚归档的会话**: 事件级接口只认 `session_id`，归档不是锁；上传文件的落地与定时推送的写日志发生在 `/archive` 之后时，对应事件仍会追加到那个已归档会话的日志里（只影响日志，用户看不到它，运维 `show` 能看到）。
56. **图片只在内存里**: 用户的图片只放在进程内存（见 2.15）：重启、空闲超过 `VISION_STASH_TTL_SECONDS`（默认 30 分钟）、超出 `VISION_STASH_MAX_ITEMS` 的 LRU 淘汰后，原图就看不到了，历史里只剩文字占位，主管会如实告知并请用户重新发送。`/reset`、`/archive` 也会清掉该会话的图片。
57. **只有主管能看图**: 专家（知识 / 媒体 / 地图 / 代码 / 文件 等）看不到用户的图片，只能拿到主管写进 `task` 的 description 里的文字描述；主管没写进去的信息，专家就不知道。
58. **单条消息最多 `QQ_IMAGE_MAX_PER_MESSAGE` 张（默认 4），动图只看第一帧**: 超过张数整条消息被拒绝并提示分开发送，不会截断；GIF / 动态 WebP 只取第一帧，缩放重编码成 JPEG 后透明背景变白。
59. **HITL 授权拖过 TTL 后图片已过期**: 发图的那一轮如果在等授权，而用户很久之后才回 Y，恢复后的模型调用里那张图可能已经过期，只剩文字占位与“当前不可见”的说明。
60. **模型拒图时该图被丢弃**: 请求带图而模型返回 400 / 413 / 422 时，这次发出去的图片会被踢出暂存，需要用户重新发送；中间件只看状态码，网关因为别的原因返回 400 时同样会丢掉图片。
61. **未经真实网关验证的部分**: Gemini provider 的图片路径（`ChatGoogleGenerativeAI` 收 `image_url` data URI）与 Magpie 多模态前缀缓存的命中情况都没有用真实 Key / 网关验证过，只验证了离线链路；窗口大小（`VISION_HYDRATE_RECENT_MESSAGES`）建议上线后参考 `storage/llm_metrics.jsonl` 的 `cache_read` / `cache_creation` 再调整。
62. **阶段性进度汇报的几处边界**（见 2.17）: 进度句（主管写在 `task` 调用同一条回复里的那句话）会留在 checkpoint 历史里，可能轻微影响后续轮的措辞；进度走无 `msg_id` 的主动推送，依赖用户没有关闭“允许主动发送消息”（同第 41 条，关闭后的错误码没量到；推送失败只会本轮不再发进度，不影响回复）；模型可能“只说不做”——写了进度句却没发 `task`，这条回复就是最终回复，用户只会收到那句话；相同的模板文本跨轮重复发送是否会被平台去重（40054005）没有实测（2.12 只测过间隔 1 秒的相同内容没被去重）；一期不覆盖 CodeAgent 的内部进度，它的长任务期间仍可能只有委派前那一条；延迟 8 秒、间隔 20 秒、每轮 2 条都是经验值。
63. **日志里有几种记录的 sid 是 `-`**（见 2.18）: 用户第一次发消息、还没有任何会话时，「新请求」那条记录还没有会话号；`/new`、`/switch` 自身的记录带的是切换前的会话号；Modal 与宿主机命令的读管道线程是裸 `threading.Thread`，不继承上下文；启动横幅与启动期的记录没有 turn。按 turn 仍串得起来，`log_view.py --sid` 会把同一 turn 里没有会话号的记录一并带上。
64. **VPS 的 journald 里不再有回合脉络**: systemd 下（stdout 不是 TTY）控制台只写项目 logger 的 WARNING 及以上；启动信息（部署形态、Database 就绪等）与每一轮的执行脉络只在 `logs/bot.log`。NoneBot / uvicorn 自己的输出走 loguru，仍在 journald、不进 `bot.log`（没有桥接）；NoneBot 的 `LOG_LEVEL` 与 `APP_LOG_LEVEL` 互不相关。
65. **server 默认不写 DEBUG，改级别要重启**: `[Tool Call]`、查询改写原文、代码 stdout 预览、loader 的逐文件明细与思考文本默认不进 `bot.log`（工具执行本身仍有 `app.trace.tool` 的回调记录）；要看就把 `APP_LOG_LEVEL=DEBUG` 或 `APP_LOG_THINKING=1` 写进 `.env` 并重启，不支持运行时热切换。
66. **日志在调用线程里同步写盘**: 没有 QueueHandler；写失败只在 stderr 提示一次、不影响业务；切分文件不压缩，靠保留天数与总量上限淘汰。
67. **网页入口第 0 步仅含登录占位页，无聊天功能**（见 2.19）: 仅 `DEPLOY_MODE=cloud` 且 `WEB_ENABLED=true` 时挂载；会话固定 30 天过期、不做滑动续期；登录失败限速为进程内计数（重启清零、仅面向单实例）；`WEB_COOKIE_SECURE=true` 时本地明文 HTTP 调试无法完成 `Origin` 与 cookie 校验，仅在本地受控调试时设为 `false`。
