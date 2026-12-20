# 网页聊天 API 契约（v1，冻结）

本文件是 GNK48-Agent 网页聊天 v1（第 2–7 步）的**单一事实来源**。

- 契约模型定义：[app/services/web_contract.py](../app/services/web_contract.py)（纯 Pydantic v2，无运行期状态与 I/O）
- 离线 Schema 导出：[scripts/export_web_schema.py](../scripts/export_web_schema.py)（不影响线上关闭 `/openapi.json`）
- 样例 Fixtures：[tests/fixtures/web_contract_v1.json](../tests/fixtures/web_contract_v1.json)
- 契约单测：[tests/test_web_contract.py](../tests/test_web_contract.py)

> 说明：第 0 步已落地登录认证与占位静态页（见 `README.md` 2.19）；第 1 步只冻结契约、模型、导出脚本、fixtures 与单测，不修改任何运行期代码。文中标注“现行差异”的条目将在对应后续步骤修改。

---

## 1. 范围

### v1 包含
- 登录态聊天（复用第 0 步 `/web` 一次性登录码与 Cookie 会话）；
- 阶段性进度推送（`progress` 临时事件，不入事件日志）；
- 停止当前回合（`POST /api/stop`）；
- 会话列表、历史消息分页回溯、切换活动会话、新建会话、Markdown 导出；
- 前端 Markdown 渲染（助手文本一律 `markdown` 且保留单换行，用户文本一律 `plain`）；
- 图片收发（用户 `multipart/form-data` 上传图片、助手图片产物 `inline` 展示）；
- 助手产物文件下载（`GET /api/files/{artifact_id}`）；
- 网页端非图片文件上传（`POST /api/sessions/{sid}/files`，复用 `file_staging` 字节入口供 CodeAgent 使用）；
- 手机端适配。

### v2+（不在 v1 范围，仅在模型/事件名中按需预留）
- token 级 `delta` 流与工具级 `trace` 流（`SSE_EVENT_NAMES` 与 `MessagePart` 已预留 `delta` / `trace`）；
- 定时任务管理 UI；
- 长期记忆管理 UI；
- `/link` 跨平台账号绑定与 `identities` 表。

---

## 2. 分层与模块边界

- 业务逻辑统一放在 `app/services/web_chat.py`（L5），严禁塞进 `plugins/`。
- `plugins/_web_app.py` 只做薄路由（解析 HTTP 请求、调用 L5 服务、构造 HTTP/SSE 响应）；禁止从 `plugins/` import 下划线私有名。
- 在 `app/services/chat_service.py` / `app/services/chat_commands.py` 新增公开门面供 `web_chat.py` 调用：
  - `running_turn(uid) -> RunningTurnInfo | None`（将 `_TurnHandle.started_at` 换算为非负 `elapsed_seconds`，并映射 `source` 为 `"web" | "qq" | "scheduled"`；**禁止暴露 `time.monotonic()` 的 `started_at`**）；
  - `stop_turn(uid)`；
  - `is_slash_command(text) -> bool`；
  - 带用户锁语义的 `new_session` / `switch_session`（锁占用返回忙态，不覆盖在途回合）。
- `chat_service.process_message` 的函数签名（参数名、顺序、个数）保持不变（被 `tests/smoke_cloud_service.py` 钉死）。

---

## 3. 鉴权、限速、CSRF 与缓存

### 3.1 鉴权与身份脱敏
- 复用第 0 步 Cookie：`WEB_COOKIE_SECURE=true`（默认）时为 `__Host-gnk48_web`，否则为 `gnk48_web`；属性固定 `HttpOnly; SameSite=Lax; Path=/`，不带 `Domain`。
- 已有认证端点（第 0 步）：
  - `POST /api/login`：`{"code": "..."}` → `200 {"role": "owner" | "member"}` + `Set-Cookie`；失败统一 `401`；限速 `429` + `Retry-After`；
  - `POST /api/logout`：删会话、清 Cookie，幂等 `200 {"ok": true}`；
  - `GET /api/me`：`200 {"role": "owner" | "member"}`；未登录 `401`，被封 `403`。
- v1 在 `app/services/web_auth.py` 新增内部函数：
  - `authenticate_identity(token) -> tuple[SessionAuth, Identity | None]`（供 `web_chat` 与路由层获取 `Identity`，避免二次查库）。
- **脱敏红线**：任何 HTTP 响应与 SSE 载荷都**不得**返回 `raw_id`、`user_id`、token、哈希、宿主机/沙箱路径（如 `file_uploaded.payload.path`）或异常 `detail`。
- 登录失败限速：
  - 单 IP：`5 次 / 10 分钟`（`RATE_MAX_IP_FAILURES = 5`、`RATE_WINDOW_SECONDS = 600`）；
  - 全局上限：固定 **`RATE_MAX_GLOBAL_FAILURES = 300`**（*现行差异：`app/services/web_auth.py` 第 0 步为 `30`，后续步骤改为 `300`*）。

### 3.2 CSRF 与媒体类型校验
- JSON `POST` 复用 `plugins/_web_app.py` 的 `_check_csrf()`：校验 `Content-Type: application/json`（不符 `415 unsupported_media_type`）、拒绝缺失或 `null` 的 `Origin`、校验 `Origin` 与 `Host` 同源且无 userinfo/path/query/fragment（`WEB_COOKIE_SECURE=true` 时 `scheme` 必须为 `https`，不符 `403 forbidden`）。
- `POST /api/messages` 的 `multipart/form-data` 图片上传做完全相同的 `Origin` / `Host` / `scheme` 校验，并校验媒体类型（既非 `application/json` 也非 `multipart/form-data` 时返回 `415 unsupported_media_type`）。

### 3.3 缓存与文档端点
- 常规 `/api/*` 响应一律带 `Cache-Control: no-store`。
- SSE 流端点使用专用头（见 5.9）。
- `/docs`、`/openapi.json`、`/redoc` 在生产与应用工厂中保持关闭（404）。

---

## 4. 用户锁与会话指针语义

- 同一用户同一时刻只允许一个写操作/回合持有用户锁；不同用户互不阻塞。
- `POST /api/sessions`、`POST /api/sessions/{sid}/activate` **必须**在用户锁内执行；锁被占用时立即返回 `409`（`BusyErrorResponse`：`{"error": "busy", ...}`），不排队等待、不强杀在途回合。
- `POST /api/messages` 在用户锁被占用时**不**预检返回 `409 busy`，而是受理返回 `202` 并交由 `process_message` 处理：在 `cloud` 且开启 `STEERING_ENABLED`、当前运行回合为聊天/网页回合时，由 `process_message` 走运行中插话（steering）排队并入（见 5.7）；其余情况（steering 关闭、定时任务占锁或队满）以 `notice` 通知前端。
- 只读查询（`GET /api/state`、`GET /api/sessions`、`GET /api/sessions/{sid}/messages`、`GET /api/sessions/{sid}/export`、`GET /api/files/{artifact_id}`、`GET /api/sessions/{sid}/stream`）**不受用户锁影响**。
- 当 `GET /api/state` 返回 `active_session_id: null`（无活动会话）时，前端须先调用 `POST /api/sessions` 创建会话，再调用 `POST /api/messages` 发送消息。

---

## 5. 接口清单与核心语义

### 5.1 `GET /api/state`
- 响应 `200`（`WebStateResponse`）：
  ```json
  {
    "active_session_id": "abc123def456",
    "running": {
      "session_id": "abc123def456",
      "elapsed_seconds": 4.2,
      "source": "web"
    }
  }
  ```
- `cloud` 形态无 HITL，**不返回** `awaiting_approval` 字段。
- `running` 为 `RunningTurn | None`：
  - `session_id`: 正在运行的会话 ID；
  - `elapsed_seconds`: 非负浮点秒数（由 `running_turn(uid)` 基于 `max(0.0, time.monotonic() - handle.started_at)` 现算，**禁止直接暴露 `started_at`**）；
  - `source`: `"web" | "qq" | "scheduled"`（*现行差异：`_TurnHandle.source` 目前仅 `"chat" | "scheduled"`，后续步骤区分 `"web"` 与 `"qq"`*）。

### 5.2 `GET /api/sessions?limit=50`
- `limit` 默认 `50`（服务端夹紧至合理范围，如 `[1, 100]`）。
- 响应 `200`（`SessionListResponse`）：
  ```json
  {
    "sessions": [/* SessionSummary[] */],
    "active_session_id": "abc123def456"
  }
  ```
- `SessionSummary` 字段：`id`、`short_id`、`title`、`created_at`、`updated_at`、`turns`、`events`、`is_active`（不含 `user_id`、`archived_at`）。

### 5.3 `POST /api/sessions`
- 需鉴权 + CSRF + 用户锁（锁忙返回 `409 busy`）。
- 请求体（`CreateSessionRequest`，可选空对象 `{}`）：`{"title": ""}`（服务端按 `config.SESSION_TITLE_MAX_CHARS` 截断并规整空白）。
- 响应 `201`（`CreateSessionResponse`）：
  ```json
  {
    "session": {/* SessionSummary */},
    "active_session_id": "new_session_id"
  }
  ```
- 成功切换活动指针后，Hub 向该用户**所有** SSE 连接广播 `active_session`。

### 5.4 `POST /api/sessions/{sid}/activate`
- 需鉴权 + CSRF + 用户锁（锁忙返回 `409 busy`）。
- 会话不存在、已归档或不属于当前用户时统一返回 `404 not_found`。
- 响应 `200`（`ActivateSessionResponse`）：`{"active_session_id": "<sid>"}`。
- 成功切换活动指针后，Hub 向该用户**所有** SSE 连接广播 `active_session`。

### 5.5 `GET /api/sessions/{sid}/messages?before_seq=&limit=50`
- 只读，不受用户锁影响；会话不存在/已归档/越权统一返回 `404 not_found`。
- `app/infra/session_store.py` 后续步骤新增：`get_events_before(session_id, before_seq, limit, types)`（按 `seq < before_seq` 倒序取 `limit` 条再升序返回）。
- 展示白名单固定为 `DISPLAY_EVENT_TYPES`（与 SSE 轮询共用同一常量）：
  1. `user_message`
  2. `assistant_message`
  3. `scheduled_push`
  4. `turn_failed`
  5. `session_reset`
  6. `file_uploaded`
  7. `approval_request`（防御性保留，`cloud` 正常不产生）
- 响应 `200`（`MessageListResponse`）：`{"session_id": ..., "messages": [...], "has_more": bool, "next_before_seq": int | None}`。

### 5.6 `GET /api/sessions/{sid}/export`
- 只读，不受用户锁影响；会话不存在/已归档/越权返回 `404 not_found`。
- 复用 `session_log` 渲染精简 Markdown 作为附件下载（`Content-Disposition: attachment` + `X-Content-Type-Options: nosniff` + `Cache-Control: no-store`）。
- 受 `config.SESSION_EXPORT_MAX_BYTES`（默认 2 MiB，夹紧 `[64 KiB, 10 MiB]`）限制，超限返回 `413 payload_too_large`。

### 5.7 `POST /api/messages`
- 支持两种 `Content-Type`（其他返回 `415 unsupported_media_type`）：
  1. `application/json`：`SendMessageRequest`（`session_id`、`client_msg_id` 必填、`text`）；
  2. `multipart/form-data`：表单字段 `session_id`、`client_msg_id`、`text`（可选）及图片文件字段 `images`（可多张，上限复用 `config.QQ_IMAGE_MAX_PER_MESSAGE`）。
- **上传体积控制**：先检查 `Content-Length` 超限直接 `413 payload_too_large`；再流式读取并累计字节数，累计超限立即中断并返回 `413 payload_too_large`（防止缺失或伪造 `Content-Length`）。
- 上传的图片校验后转为 `data:` URI 列表传给 `process_message(image_url=[...])`；下载/校验/图片处理失败走 SSE `notice`（含对应 `client_msg_id`）通知前端。
- **斜杠命令拦截**：
  - 前端拦截精确 `/stop`，改调 `POST /api/stop`；
  - 后端经 `chat_commands.is_slash_command(text)` 检查，除前端拦截的 `/stop` 外，其余斜杠命令一律返回 `422`：
    ```json
    {"error": "command_not_allowed", "message": "该命令请在 QQ 使用"}
    ```
- **去重与校验顺序（关键）**：
  - `client_msg_id` 必填（非空字符串，最大 128 字符）；
  - 服务端按 `(user_id, client_msg_id)` 在内存中去重 **10 分钟**；
  - **去重查表必须放在鉴权 + CSRF 校验之后、会话存在性 `404` / 活动会话冲突 `409 session_changed` 之前**；
  - 命中重复记录时直接返回相同的 `202` 响应，且 `duplicate: true`。
- **202 响应体**（`SendMessageResponse`）：
  ```json
  {
    "status": "accepted",
    "session_id": "abc123def456",
    "client_msg_id": "cmsg-001",
    "base_seq": 12,
    "duplicate": false
  }
  ```
- **后台任务执行语义**：
  - 调用 `process_message(...)` 紧邻前同步做二次 `peek_active_session_id` 校验：若活动会话已变（与请求 `session_id` 不一致），立即清理本次去重记录、向该会话推送 `notice` 并放弃执行；
  - **运行中插话（steering）**：`submit_message` 不预检 `is_user_busy`，而是受理返回 `202` 并交由 `process_message` 处理（切会话仍由用户锁拦住，因此运行中活动指针不变，仅活动会话不匹配时返 `409 session_changed`）：
    - 当 `cloud` 且 `STEERING_ENABLED=true`、当前在途为普通聊天或网页回合（含 QQ 回合运行中从网页补充）时，`process_message` 走 `_queue_followup` 将补充写入事件日志（网页来源记 `origin: "web"`）并等待并入；被在途回合合并后返回 `None`，后台任务收到 `None` **不发 `notice`**（若在途回合未吃到而由该补充接管，则以 `_finalize_round` 落盘 `persisted=True`）；
    - 当 `STEERING_ENABLED=false`、定时任务占用锁或补充队列已满（`STEERING_MAX_QUEUED`）时，`process_message` 返回的忙提示为 `persisted=False`，后台任务通过 `notice`（含 `client_msg_id`）推送给前端；
  - `ChatReply`（`app/services/chat_types.py`）末尾后续步骤新增 `persisted: bool = field(default=False, compare=False)`，在 `chat_round._finalize_round` 的**三处返回**（HITL 挂起、有文件、普通）全部置 `True`；
  - 后台任务收到非 `None` 且 `persisted is False` 的 `ChatReply`（例如参数校验、封禁、忙提示、图片加载失败、未初始化、异常兜底回复等未写入事件日志的回复）时，通过 `notice` 推送给前端；
  - 后台任务 `finally` 中必须调用 `chat_service.reset_progress_sink(token)`。

### 5.8 `POST /api/stop`
- 需鉴权 + CSRF。
- 请求体（`StopRequest`）：`{"session_id": "..."}`。
- **作用域**：仅当 `running_turn(uid)` 存在且 `running.session_id == body.session_id` 时才调用 `stop_turn(uid)`；否则不中断其他会话的回合，直接返回 `{"status": "idle"}`。
- 响应 `200`（`StopResponse`）：`{"status": "idle" | "stopped" | "timeout"}`。

### 5.9 `GET /api/sessions/{sid}/stream?after_seq=`
- SSE 长连接（`text/event-stream; charset=utf-8`）。
- 必须返回响应头：`Cache-Control: no-cache, no-transform`、`X-Accel-Buffering: no`，**不经过 gzip 压缩**。
- 连接建立时首行下发 `retry: 3000`。
- 每 **15 秒**发送 `: ping\n\n` 注释心跳；**每次心跳都复检鉴权（失效发 `auth_revoked` 后关闭）与会话归档/删除状态（失效发 `session_gone` 后关闭）**。
- 并发连接上限：每用户最多 **4 条** SSE 连接；**超限时淘汰最旧连接**。
- 有界发送队列：队列满时**丢弃最旧元素**（绝不阻塞 Hub 或回合执行）。
- 轮询与历史接口共用同一展示白名单常量 `DISPLAY_EVENT_TYPES`。
- **事件顺序铁律**：同一次轮询若同时观测到新持久事件与回合结束，必须**先推全部新持久事件（`event: message`），再发 `turn_end(latest_seq)`**。
- **`turn_start` / `turn_end` 驱动源**：由单一轮询 `running_turn(uid)` 驱动；`turn_end` **不带 `outcome` 字段**（固定 `{"session_id", "latest_seq"}`）。
- **`hello`**：首条事件，`hello.running` 与 `GET /api/state.running` 统一为 `RunningTurn | None`（禁止裸布尔值）。
- **`notice`**：固定 `{"session_id", "client_msg_id", "text"}`，**不含 `level` 字段**。
- **Hub 广播范围**：
  - `active_session`、`auth_revoked`：广播给该用户的**全部** SSE 连接；
  - `turn_start`、`turn_end`：仅发给 `running.session_id == sid` 的流；
  - `progress`、`artifact`、`notice`、`message`、`session_gone`：仅发给对应 `sid` 的流。

### 5.10 `GET /api/files/{artifact_id}`
- v1 **仅持久化网页发起回合的助手产物**（QQ 发起回合不落盘到网页产物库，历史里用「仅 QQ 可见」占位）。
- 保留策略：**TTL 7 天**、**总量上限 1 GiB LRU**。
- 会话归档后访问该会话的产物返回 `404 not_found`，底层文件靠 TTL / LRU 自然清理，**不修改** `chat_commands._cleanup_session_resources`。
- 响应安全头：
  - 一律带 `X-Content-Type-Options: nosniff`、`Content-Security-Policy: sandbox`、`Cache-Control: no-store`；
  - 按文件字节**魔数**确认属于 `png` / `jpeg` / `gif` / `webp` 时才返回 `Content-Disposition: inline` 及对应图片 MIME；
  - 其余一律强制 `Content-Disposition: attachment`（文件名经净化处理）+ `Content-Type: application/octet-stream`。

### 5.11 `POST /api/sessions/{sid}/files`
- 鉴权顺序：`authenticate_identity`（401 / 403）→ 校验 `multipart/form-data` 与同源 `Origin` / `Host` / `scheme`（415 / 403）→ 服务就绪（503 `not_ready`）→ 会话归属与未归档校验（404 `not_found`）。
- 请求：`multipart/form-data`，仅接受 `files` 字段（可多个，上限 `QQ_FILE_MAX_PER_MESSAGE`）；服务端使用流式分块限长解析（先查 `Content-Length`，读流累计超单文件上限 `QQ_FILE_MAX_MB_OWNER`/`MEMBER` 或请求体总上限立即中断返回 `413 payload_too_large`）。
- 校验策略与 `file_staging` 完全一致（不做额外扩展名拦截，由 `file_staging.gate`、文件名清洗、单文件大小与 `QQ_FILE_MAX_PER_SESSION` 会话配额及隔离沙箱兜底）；空文件、`gate` 拒绝或超配额返回 `422 validation_error`。
- 成功返回 `201 {"files": [{"name": str, "size": int, "seq": int}, ...]}`（`Cache-Control: no-store`，**严禁包含 `path` / `gen` / `user_id`**）；写入的 `file_uploaded` 事件由现有 SSE 流推送给前端，并在下一轮消息中由 `_attach_uploaded_files` 自动注入给模型与 CodeAgent。

---

## 6. 消息 `parts` 与事件映射

### 6.1 文本格式
- 助手文本（`assistant_message`、`scheduled_push`、`approval_request` 等）一律 `format: "markdown"`；前端渲染须保留单换行（类似 GFM `breaks: true`）。
- 用户文本（`user_message`）一律 `format: "plain"`。

### 6.2 各展示事件映射
| 事件 `type` | `role` | `parts` 映射规则 |
| --- | --- | --- |
| `user_message` | `user` | 若 `text` 非空追加 `TextPart(format="plain")`；若 `has_image=true` 追加 `ImagePart(artifact_id=None, count=max(1, image_count), qq_only=false)` |
| `assistant_message` | `assistant` | `TextPart(format="markdown", text=...)`；有网页产物时逐条追加带 `artifact_id` 的 `ImagePart` / `FilePart`；若为 QQ 发起回合且无产物，依据 `image_count` / `file_names` 追加 `qq_only=true` 的占位 `ImagePart` / `FilePart`（前端文案「仅 QQ 可见」） |
| `scheduled_push` | `assistant` | `origin: "scheduled"`，`title` 取事件 `title`，正文为 `TextPart(format="markdown")` |
| `turn_failed` | `system` | 按 `reason` 映射固定文案（见 6.3），写入 `TextPart(format="plain")` 与 `reason`；**绝不输出 `detail`** |
| `session_reset` | `system` | `TextPart(format="plain", text="上下文已重置")` |
| `file_uploaded` | `user` | `FilePart(name=..., size=..., artifact_id=None, direction="upload")`；**绝不输出 `path`** |
| `approval_request` | `system` | 防御性映射：`TextPart(format="markdown", text=...)` |

- `turn_abandoned` 在 v1 **不展示**（不在 `DISPLAY_EVENT_TYPES` 内）。

### 6.3 `turn_failed.reason` 全部 8 个值映射（+ 未知值兜底）

| `reason` | 展示文案 | 备注 |
| --- | --- | --- |
| `user_stop` | `已停止` | 用户发送 `/stop` 或调用 `POST /api/stop` |
| `cancelled` | `处理时出了点问题，请稍后再试` | 非用户主动取消，复用 `_failure_reply` 兜底文案 |
| `recursion_limit` | `这个任务步骤太多，我先停下了，可以拆成几步再试。` | 复用 `_failure_reply` 同款文案 |
| `timeout` | `这次处理超过 10 分钟还没完成，我先停下了，可以换个说法或拆成几步再试。` | 复用 `_failure_reply` 同款文案；运行时按 `max(1, config.AGENT_TURN_TIMEOUT_SECONDS // 60)` 计算分钟数 |
| `error` | `处理时出了点问题，请稍后再试` | 复用 `_failure_reply` 兜底文案 |
| `no_pending_approval` | `当前没有待授权的操作。` | 复用 `chat_round._run_approval` 文案 |
| `process_restart` | `服务已重启，上一轮处理中断，请重新发送。` | *现行差异：当前代码只在 `turn_abandoned` 写该 reason；契约保留以防后续归并或直写* |
| `vision_rejected` | `当前模型无法处理这张图片，请换一张图片或用文字描述后再试。` | 复用 `_failure_reply` 的 `vision_rejected` 分支；*现行差异：`chat_round._failure_reason` 当前落库记为 `error`* |
| 未知 / 未来值 | `处理时出了点问题，请稍后再试` | 兜底常量 `TURN_FAILED_FALLBACK_TEXT`，**永不输出 `detail`** |

---

## 7. 静态托管与构建约定

- 生产前端构建**禁止生成 sourcemap**。
- 后端静态托管**仅服务 `web/dist`**，不得暴露 `web/` 源码目录。
- 启动挂载网页路由时，若 `web/dist/index.html` 缺失，必须记录 `ERROR` 日志。
- `deploy/cloud/update.sh` 中前端构建失败必须使更新流程整体失败退出（不得吞错继续重启）。
- 本地 Vite 开发代理**禁止开启 `changeOrigin`**（确保后端 `_check_csrf()` 的 `Origin`/`Host` 同源校验真实生效）。

---

## 8. 7 步实施路线

1. **第 1 步（本步）**：冻结契约文档 `docs/web_api_v1.md`、纯 Pydantic 模型 `app/services/web_contract.py`、离线 Schema 导出脚本 `scripts/export_web_schema.py`、样例 `tests/fixtures/web_contract_v1.json` 与单测 `tests/test_web_contract.py`。
2. **第 2 步**：通道与基础准备（`session_store.get_events_before`、`web_auth.authenticate_identity` 与 `RATE_MAX_GLOBAL_FAILURES = 300`、`chat_service`/`chat_commands` 公开门面、`ChatReply.persisted`、以及验证反代穿透的临时 SSE 冒烟端点——**必须走登录鉴权、只发心跳不带数据、验完即删**）。
3. **第 3 步**：`app/services/web_chat.py` 核心服务（会话读写、消息发送去重与二次 `peek`、进度/通知/SSE Hub、产物存储 TTL+LRU 与魔数校验）。
4. **第 4 步**：薄路由接入 `plugins/_web_app.py`（挂载全部 v1 `/api/*` 与 SSE 端点、gzip 豁免、multipart 流式 413、安全头与 `web/dist` 托管）。
5. **第 5 步**：前端工程脚手架与假数据壳子（直接消费导出 Schema 与 `web_contract_v1.json` fixture，Vite 代理禁 `changeOrigin`，生产禁 sourcemap）。
6. **第 6 步**：前后端联调、手机端适配、Markdown（含单换行）渲染、图片收发与文件下载、异常与断线重连态打磨。
7. **第 7 步**：部署脚本（`update.sh` 构建失败阻断、静态产物检查）、文档与全链路回归验收。

---

## 9. 契约演进与 Schema 导出

导出完整 JSON Schema（供前端生成 TypeScript 类型）：

```bash
uv run python scripts/export_web_schema.py --output web/src/schema/web_contract_v1.json
```

不传 `--output` 时直接输出到 stdout。任何契约字段改动必须同步更新：
1. `docs/web_api_v1.md`
2. `app/services/web_contract.py`
3. `tests/fixtures/web_contract_v1.json`
4. `tests/test_web_contract.py`
