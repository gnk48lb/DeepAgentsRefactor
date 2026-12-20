# GNK48-Agent 云主机运行手册（大鸡）

面向第一次用 VPS 的运营者。目标机器：Oracle Cloud ARM（aarch64），Ubuntu 24.04，2 OCPU，约 11 GiB 内存加 2 GiB swap，普通用户 `ubuntu`（应有免密 sudo）。上面已经跑着一个 Magpie 容器（容器名 `magpie`，API 在 `127.0.0.1:3425`，面板在 `127.0.0.1:3430`），它不是本项目的，不要碰。

这份手册配套的文件都在 `deploy/cloud/`：

| 文件 | 作用 |
| --- | --- |
| `docker-compose.yml`、`.env.example` | Neo4j 与 MySQL 两个容器（Milvus 用 Lite，跑在 bot 进程里，不开容器） |
| `mysql-init/01-readonly-user.sh` | MySQL 数据目录第一次初始化时创建只读账号 |
| `gnk48-bot.service` | bot 的 systemd 单元 |
| `wait_for_db.sh` | bot 启动前先等两个数据库就绪（单元的 `ExecStartPre`） |
| `update.sh`、`rollback.sh`、`backup.sh` | 更新、回退、冷备份 |
| `expected_counts.json` | `scripts/verify_cloud_data.py` 比较的期望数量（2026-11-26 Windows 本机快照） |

整体布局：代码在 `/home/ubuntu/gnk48-agent`（git clone），所有数据在 `/home/ubuntu/gnk48-data` 一个目录里（Neo4j 与 MySQL 的数据卷、备份、`last_good_commit`）。想完全撤掉，只需停掉服务和容器、再删这两个目录（见第 10 节）。

文中 `<尖括号>` 是占位符，换成你自己的值；真实密码、密钥、公网 IP 不要写进任何会进 git 的文件。

## 0. 约定与禁区

- 不改防火墙（不碰 ufw、iptables、Oracle 控制台的安全列表），不开放任何公网端口：所有容器端口只绑 `127.0.0.1`。
- 不改系统级配置，不装系统包（唯一的例外：Ubuntu Minimal 镜像没有 rsync，第 1 节检查后缺了才装这一个）。`/etc` 下只放一个 `gnk48-bot.service`，而且默认不设置开机自启，切换日验证通过后才启用（第 9 节）。
- 不要 `docker compose down -v`（会连数据卷一起删），不要碰 `magpie` 容器和它的数据卷，不要用 `docker volume`、`docker system` 一类全局命令。
- 大鸡上永远不要运行 `uv run python main.py --rebuild`：它会强制重建知识库索引，要调用嵌入模型并重写向量库。
- 两台机器不要同时跑 `bot.py`：QQ 机器人不能两处同时连，Milvus Lite 目录同一时刻也只允许一个进程打开。
- 把 Windows 生成的 Milvus Lite 目录复制到大鸡之后，第 5 节的 5b（修路径）做完之前，任何会打开它的东西都不能运行：`verify_cloud_data.py`、`main.py`、`bot.py`、`gnk48-bot` 服务。没修路径的 Lite 在 Linux 上打开，读出来是 0 条，Lite 启动时的恢复流程还会把分区目录下的数据文件当成孤儿文件清走（在 Linux 上实测：打开一次，文件全没了；演练时大鸡上也是这样）。代码里加了守卫，会拒绝打开并提示，但不要靠它兜底。
- 不要用 sudo 跑 `uv` 或 `python`（会把 `.venv` 和 `storage/` 变成 root 的）。
- `.env` 不进 git，也不进备份（`backup.sh` 只打包 `storage/`，并明确排除 `.env`）；密码用 `read -rs` 读进变量，不写在命令行里。
- 所有会改动大鸡状态的步骤，旁边都写了回退办法。先读完再动手。

## 1. 前置检查（全部只读）

在大鸡上逐条运行，只看不改：

```bash
docker --version                      # 预期：Docker version 2x.x.x, build ...
docker compose version                # 预期：Docker Compose version v2.x.x 或更高（演练时是 v5.8.0）
uv --version                          # 预期：uv 0.x.x
rsync --version | head -n 1           # 预期：第一行是 rsync  version 3.x.x ...（报 command not found 就看下面的说明）
sudo -n true && echo "免密 sudo 可用"   # 预期：免密 sudo 可用（如果卡住或报 a password is required，先找我）
free -h                               # 看 available 一列
df -h /home                           # 看 Avail 一列
ss -ltn | grep -E ':(3425|3430) '     # 预期：两行都是 127.0.0.1:3425 / 127.0.0.1:3430，不是 0.0.0.0 也不是 *
docker ps --format '{{.Names}}  {{.Status}}'   # 预期：能看到 magpie，状态是 Up ...
```

最低要求：可用内存 6 GiB、可用磁盘 10 GiB。不满足就先停下来，不要继续。

Ubuntu Minimal 镜像默认没有 rsync 和 nano（演练时就是这样）。第 5 节要用 rsync：上面的 `rsync --version` 报 command not found，就只装这一个包：`sudo apt-get install -y rsync`（回退：`sudo apt-get remove -y rsync`）。其他系统包不要装；没有 nano 就用 `vi`，或者直接用手册里给的命令，不要为了编辑器去装包。

## 2. 取代码

用只读 deploy key 克隆，大鸡上不保存任何能写仓库的凭据。

```bash
ssh-keygen -t ed25519 -f ~/.ssh/gnk48_deploy -C "gnk48-deploy" -N ""
cat ~/.ssh/gnk48_deploy.pub      # 复制整行公钥
```

在 GitHub 仓库页面：Settings → Deploy keys → Add deploy key，粘贴公钥，**不要勾 Allow write access**。然后在大鸡上给这把钥匙起一个 Host 别名：

```bash
cat >> ~/.ssh/config <<'EOF'
Host gnk48-github
    HostName github.com
    User git
    IdentityFile ~/.ssh/gnk48_deploy
    IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
ssh -T git@gnk48-github          # 预期：Hi <仓库>! You've successfully authenticated, but GitHub does not provide shell access.
git clone git@gnk48-github:<GitHub 用户名>/<仓库名>.git /home/ubuntu/gnk48-agent
cd /home/ubuntu/gnk48-agent
uv sync --locked                 # 预期：Resolved ... / Installed ... packages，用的是 Python 3.13
```

回退：删掉 `~/.ssh/gnk48_deploy` 与 `~/.ssh/gnk48_deploy.pub`，从 `~/.ssh/config` 里删掉 `gnk48-github` 那一段，在 GitHub 的 Deploy keys 页面删掉这把钥匙；代码目录不要了就由你手动删 `/home/ubuntu/gnk48-agent`。

## 3. 起数据库

先用 ubuntu 用户把目录建好。不要让 Docker 替你建，否则属主是 root：

```bash
mkdir -p /home/ubuntu/gnk48-data/{neo4j/data,neo4j/logs,neo4j/plugins,mysql,backups}
cd /home/ubuntu/gnk48-agent
cp deploy/cloud/.env.example deploy/cloud/.env
chmod 600 deploy/cloud/.env
for k in NEO4J_PASSWORD MYSQL_ROOT_PASSWORD MYSQL_RO_PASSWORD; do
  sed -i "s/^${k}=.*/${k}=$(openssl rand -hex 24)/" deploy/cloud/.env
done
grep -cE '^(NEO4J_PASSWORD|MYSQL_ROOT_PASSWORD|MYSQL_RO_PASSWORD)=.+' deploy/cloud/.env   # 预期：3（只数行数，不打印密码）
```

`deploy/cloud/.env` 已被 `.gitignore` 忽略。三个密码是 `openssl rand -hex 24` 生成的，**自己另存一份**（比如密码管理器）；`MYSQL_RO_*` 只在 MySQL 数据目录第一次初始化时生效，之后改只读账号的密码要进容器手工 `ALTER USER`。

只验证，不启动（预期没有任何输出，退出码 0；它也不会打印密码）：

```bash
docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml config --quiet; echo "退出码 $?"
```

启动并观察（首次启动要拉镜像并下载 APOC，Neo4j 约需 1 到 2 分钟才 healthy）：

```bash
docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml up -d
docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml ps   # 预期：gnk48-neo4j、gnk48-mysql 的 STATUS 最终都是 healthy
ss -ltn | grep -E ':(7474|7687|8964) '    # 预期：三行都是 127.0.0.1:...，没有 0.0.0.0
```

查 APOC 过程数（密码从容器自己的环境变量里取，不出现在命令行）：

```bash
docker exec -i gnk48-neo4j sh -c 'cypher-shell -u neo4j -p "${NEO4J_AUTH#neo4j/}"' <<'CYPHER'
SHOW PROCEDURES YIELD name WHERE name STARTS WITH 'apoc' RETURN count(*);
CYPHER
# 预期：count(*) 下面是一个大于 0 的数字（实测 190 左右）
```

用只读账号登录 MySQL，确认能读、写被拒绝（密码用 `read -rs` 读进变量，不写在命令行里）。**分两段粘贴**：`read -rs` 会停下来等你输入密码，和后面的命令一起粘进去的话，它会把紧跟着的下一行当成密码读走。先只粘这一段，输完密码回车：

```bash
read -rs -p "只读账号密码: " MYSQL_PWD; echo; export MYSQL_PWD
```

密码读好之后，再粘下面这一段：

```bash
docker exec -i -e MYSQL_PWD gnk48-mysql mysql -u gnk48_ro av_db <<'SQL'
SELECT 1 AS can_read;
SHOW GRANTS;
CREATE TABLE _probe (id INT);
SQL
unset MYSQL_PWD
# 预期：can_read = 1；GRANTS 里只有 USAGE 和 SELECT；最后一句报 ERROR 1142 (42000): CREATE command denied ...
```

看内存占用（预期 Neo4j 约 0.6 到 1 GiB，MySQL 约 0.3 到 0.5 GiB，各自不超过上限）：

```bash
docker stats --no-stream gnk48-neo4j gnk48-mysql
```

**初始化失败怎么办**：先看 `docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml logs mysql` 找原因（常见：`MYSQL_RO_PASSWORD` 里有不允许的字符，`mysql-init/01-readonly-user.sh` 会打印原因并退出）。确认库里还没有导入过任何数据后重来：

```bash
docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml down     # 不带 -v
# ⚠️ 危险：只在确认 MySQL 里没有任何需要保留的数据时执行。容器里的 mysql 用户会把目录属主改成别的 uid，所以要 sudo。
sudo rm -rf /home/ubuntu/gnk48-data/mysql && mkdir -p /home/ubuntu/gnk48-data/mysql
```

然后再 `up -d`。整个第 3 节的回退：`docker compose ... stop`（只停不删），或见第 10 节。

## 4. bot 的 .env

在项目根目录（`/home/ubuntu/gnk48-agent/.env`）新建 bot 自己的配置，参考根目录的 `.env.example` 与 `app/config.py`。这个文件由程序和 NoneBot 自己读取，systemd 单元里不放任何密钥。

**必须改的：**

| 键 | 值 | 说明 |
| --- | --- | --- |
| `DEPLOY_MODE` | `cloud` | 写错会启动即报错，不会回退成 desktop |
| `NEO4J_URI` | `bolt://127.0.0.1:7687` | 写 `127.0.0.1`，不要写 `localhost`（可能解析成 IPv6 而连不上） |
| `NEO4J_USER`、`NEO4J_PASSWORD` | `neo4j`、`deploy/cloud/.env` 里的 `NEO4J_PASSWORD` | 同一个密码 |
| `MYSQL_HOST`、`MYSQL_PORT` | `127.0.0.1`、`8964` | compose 把容器的 3306 映射到宿主机的 8964 |
| `MYSQL_USER`、`MYSQL_PASSWORD` | 只读账号（默认 `gnk48_ro`）、`deploy/cloud/.env` 里的 `MYSQL_RO_PASSWORD` | bot 只该用只读账号，不要写 root |
| `MYSQL_DATABASE` | `av_db` | 与 compose 一致 |
| `MAGPIE_BASE_URL` | `http://127.0.0.1:3425` | 同一台机器上的 Magpie；`MAGPIE_API_KEY` 等其他 Magpie 项照 Windows 抄 |
| `WORKSPACE_DIR` 等 Windows 风格的路径项 | 删掉 | 例如 `C:\...` 在 Linux 上没有意义；cloud 下 `WORKSPACE_DIR` 不生效 |
| `MILVUS_DB_PATH` | 用默认值（不写） | 默认是项目里的 `storage/` 下的 Lite 目录 |

**从 Windows 原样复制的：** 各 API key（`GEMINI_API_KEY`、`SILICON_FLOW_API_KEY`、`HUGGINGFACEHUB_API_TOKEN`、`AMAP_API_KEY`、`TAVILY_API_KEY` 等）、QQ 机器人相关配置（`DRIVER`、`QQ_IS_SANDBOX`、`QQ_BOTS`；这几项在 Windows 上可能写在 `.env.dev`（NoneBot 的开发环境文件）里而不是 `.env`，两个文件都查一遍，在哪个里面就按原值抄进大鸡的 `.env`）、`OWNER_USER_IDS`、`MODAL_TOKEN_ID`、`MODAL_TOKEN_SECRET`、`DEFAULT_TIMEZONE`、`SCHEDULER_ENABLED` 等。cloud 下 owner 的代码与所有人的文件接收都靠 Modal，读网页靠 `TAVILY_API_KEY`，这几项不要漏。

**cloud 下不生效、可以删的：** `DOCKER_*`、`SANDBOX_*`、`HOST_SHELL_*`、`BROWSER_*`、`DESKTOP_VLM_*`、`MARKITDOWN_*`、`QQ_INBOX_TTL_DAYS`。

**建议设置 `MEMBER_WELCOME_TEXT`：** `app/config.py` 里的默认欢迎语写着内容“保存在运营者的电脑上”，cloud 下不准确。把地点改成云服务器，其余意思不变，例如：

```
MEMBER_WELCOME_TEXT=你好，这是个人机器人。你的对话内容与长期记忆保存在运营者的云服务器上；可用 /new 新建会话，/reset 清空当前会话的上下文。
```

时区：`DEFAULT_TIMEZONE` 决定业务时区；根目录 `.env.example` 建议系统时区与它一致，那需要改系统时区，不在本手册的范围内，你需要时自己决定。

最后：

```bash
chmod 600 /home/ubuntu/gnk48-agent/.env
```

`.env` 要自己另外备份（比如放进密码管理器），它不进 git，也不进 `backup.sh` 的备份。

## 5. 同步状态文件（我手动，在 WSL 里执行）

这一步由你手动做，脚本不做。下面命令在你 Windows 机器的 WSL 里执行；`<ssh别名>` 是你为大鸡配的 ssh Host 别名，`<Windows 项目目录>` 是项目在 WSL 里的路径（例如 `/mnt/d/...`）。**每条命令都先带 `--dry-run` 看一遍，确认无误再去掉它真传。** 两端都要有 `rsync`（WSL 里的 Ubuntu 一般自带；大鸡的 Ubuntu Minimal 默认没有，装法见第 1 节）。

要同步的：

- `data/` 整个目录（知识库的文章与图片、`data/graphrag/work.jsonl`、`data/graphrag/actresses.jsonl`）；
- `storage/` 下的 Milvus Lite 目录（默认是 `storage/gnk48_agent_collection.db/`，以你 Windows 上 `.env` 的 `MILVUS_DB_PATH` 为准，整个目录）；
- `storage/bm25_model.json`、`storage/av_bm25_model.json`；
- `storage/sessions.db`、`storage/schedules.db`。

**不要复制 `checkpoints.db`**：对话上下文在大鸡上从空开始。

```bash
SRC=<Windows 项目目录>
ssh <ssh别名> 'mkdir -p /home/ubuntu/gnk48-agent/data /home/ubuntu/gnk48-agent/storage'

# 1) data/ 整个目录（Windows 侧：先关掉 bot.py、所有 main.py 和正在写 data/ 的脚本）
rsync -avh --dry-run "$SRC/data/" <ssh别名>:/home/ubuntu/gnk48-agent/data/

# 2) Milvus Lite 目录（Windows 侧：必须先关掉所有会打开 Milvus Lite 的进程：bot.py、main.py、跑过知识库的脚本）。只有这一条带 --delete，见下面的说明
rsync -avh --delete --dry-run "$SRC/storage/gnk48_agent_collection.db/" <ssh别名>:/home/ubuntu/gnk48-agent/storage/gnk48_agent_collection.db/

# 3) BM25 模型（Windows 侧：先关掉 bot.py 与 main.py，它们启动时会读写这两个文件）
rsync -avh --dry-run "$SRC/storage/bm25_model.json" "$SRC/storage/av_bm25_model.json" <ssh别名>:/home/ubuntu/gnk48-agent/storage/

# 4) 会话库与定时任务库（Windows 侧：先关掉 bot.py 与 main.py，让 SQLite 把 -wal 合并回主文件；ls storage/*.db-wal storage/*.db-shm 应当没有输出，有的话一并复制）
rsync -avh --dry-run "$SRC/storage/sessions.db" "$SRC/storage/schedules.db" <ssh别名>:/home/ubuntu/gnk48-agent/storage/
```

预期：每条命令的 dry-run 末尾打印 `sent ... bytes  received ... bytes` 和 `(DRY RUN)`，列出将要传的文件。确认后去掉 `--dry-run` 再跑一遍。

**第 2 条（Milvus Lite 目录）为什么带 `--delete`：**

- 演练期间你会在大鸡上跑 `main.py`，它会改动大鸡上的 Lite 目录（新增、改写文件）。切换日再从 Windows 重传时，如果不删掉 Windows 侧已经没有的文件，新旧文件会混在一起，Lite 可能读到过期数据，甚至打不开。所以这一条传完必须和 Windows 侧完全一致，不能新旧文件混在一起。
- `--delete` 会删掉目标目录里源端没有的文件，所以源和目标都必须是 Lite 目录本身、路径以 `/` 结尾（上面的写法就是），源和目标也不要写反。**dry-run 输出里以 `deleting` 开头的行要逐行看过**，确认都在 `gnk48_agent_collection.db` 目录里，再去掉 `--dry-run`。要删的文件数量明显不对（比如几乎整个目录都要删），先停下来，不要真传。
- 第一次同步时目标目录还不存在，没有 `deleting` 行是正常的。
- 第 1、3、4 条（`data/`、两个 BM25 文件、两个 SQLite 文件）**不要**加 `--delete`。

传完在大鸡上看一眼：

```bash
du -sh /home/ubuntu/gnk48-agent/data /home/ubuntu/gnk48-agent/storage/gnk48_agent_collection.db
ls -l /home/ubuntu/gnk48-agent/storage/
```

回退：这些都是复制，Windows 侧的原件没动；大鸡上传错了就删掉 `/home/ubuntu/gnk48-agent/data` 与 `storage/` 下对应的文件重来（`storage/` 与 `data/` 都被 git 忽略，不影响代码）。

### 5b. 修 Lite 的路径（必须在任何进程打开 Lite 之前）

**为什么：** Windows 生成的 Lite，每个集合的 `manifest.json` 里数据文件清单（`partitions.<分区>.data_files` 等）写的是反斜杠路径，例如 `data\data_000001_000165.parquet`。复制到 Linux 之后这些路径解析不到文件：Lite 报 `manifest references missing data file`，所有集合读出 0 条，而且它启动时的恢复流程会把分区目录（`collections/<集合>/partitions/<分区>/` 下的 data、delta、indexes）里的文件当成孤儿文件清走。在 Linux 上用 pymilvus 3.0.0 / milvus-lite 3.0 实测过：打开一次，分区目录下的文件全没了，`manifest.json` 里还是反斜杠。演练时大鸡上的真实数据文件也是这样没的。所以第 5 节传完之后、第 6 节之前先修路径；修完之前，`verify_cloud_data.py`、`main.py`、`bot.py`、`gnk48-bot` 服务一个都不要运行。

先做检查、还原点和预演（只读，不改 Lite 里的任何文件）。**同一个终端里接着做**，`DB`、`STAMP` 两个变量要还在：

```bash
cd /home/ubuntu/gnk48-agent
DB=/home/ubuntu/gnk48-agent/storage/gnk48_agent_collection.db
STAMP=$(date +%Y%m%d-%H%M%S)
pgrep -af 'bot.py|main.py' || echo "没有在跑"          # 预期：没有在跑
systemctl is-active gnk48-bot || true                    # 预期：inactive（还没安装单元时提示 not found 或 inactive 都对）
find "$DB"/collections/*/partitions -type f | wc -l      # 分区目录下的文件数，演练时是 13
cp -a "$DB" "/home/ubuntu/gnk48-data/backups/lite-as-copied-$STAMP"      # 还原点：整个 Lite 目录原样拷一份（先 df -h /home 看空间够不够）
uv run python scripts/fix_lite_paths.py --db "$DB"       # 预演：每个集合一行，不改任何文件
```

Windows 侧的对照数法：在 WSL 里对 Windows 的 Lite 目录（第 5 节第 2 条的源目录）用同样的 `find`，文件数应当与大鸡上的相等，不相等就是第 5 节没传全。

预期输出：

- 每个集合一行，形如 `collections/<集合>/manifest.json: 需转换 N 条, 转换后找不到文件 0 条, 原文里找不到写法 0 条, 其它含反斜杠 0 条, 例: [...]`。知识库与作品两个集合（名字以输出为准）的「需转换」大于 0；每一行里后三项都必须是 0。
- 最后一行是「未修改任何文件（预演，确认无误后加 --write）」。
- 如果最后一行是「未修改任何文件（有问题，已拒绝写入）」，说明某个集合有问题（转换后找不到文件、原文的写法认不出来、含盘符或空格的反斜杠字符串、JSON 损坏）：**停下来，把整段输出发给我**，不要手改 `manifest.json`。有问题时整批都不会写。

确认无误后写入（先把要改的 `manifest.json` 按相对路径备份到 `--backup-dir`，再逐个原子替换；脚本不删任何文件）：

```bash
uv run python scripts/fix_lite_paths.py --db "$DB" --backup-dir "/home/ubuntu/gnk48-data/backups/lite-manifests-win-$STAMP" --write
uv run python scripts/fix_lite_paths.py --db "$DB"       # 再预演一次
```

预期：写入时每个转换的集合打印一行「已转换 collections/<集合>/manifest.json」，并打印备份目录；再预演的最后一行是「未修改任何文件（没有需要转换的）」。这一步做完才能进第 6 节。

**回退：** 先确认没有任何进程在用 Lite。只想撤销这次改写：把 `--backup-dir` 里的 `manifest.json` 按原来的相对路径放回 Lite 目录（放回去之后它又是没修的状态，代码里的守卫会再次拦住它）；想整个回到刚传完的样子：用 `rsync -a --delete --dry-run <还原点>/ "$DB"/` 先看（两边路径都以 `/` 结尾，`deleting` 行逐行看），确认后去掉 `--dry-run`；或者按第 5 节第 2 条重新传一遍。

**如果修路径之前 Lite 已经被打开过**（跑了 `verify_cloud_data.py`、`main.py`、`bot.py` 或启动了服务）：分区目录下的文件可能已经被清走了，上面 `find` 数出来的文件数会明显变少甚至是 0，校验里的 Milvus knowledge 也会是 0。不要在这个目录上继续修，按第 5 节第 2 条重传（带 `--delete`，先 `--dry-run`，逐行看 `deleting` 行），再从头做 5b。

切换稳定之后，还原点和 manifest 备份占的空间不大（先用 `du -sh` 看一眼），由你手动删除，脚本不会删。

## 6. 建库

先确认第 5b 已经做完（Lite 的路径已修），再确认没有 bot 和 `main.py` 在运行（Lite 只允许一个进程打开）：

```bash
pgrep -af 'bot.py|main.py' || echo "没有在跑"        # 预期：没有在跑
systemctl is-active gnk48-bot || true                # 预期：inactive（还没安装单元时会提示 not found 或 inactive，都对）
```

### 6a. MySQL：导入作品与演员数据

`scripts/migrate_to_mysql.py` 要建表，需要 root（bot 的只读账号没有写权限）。用环境变量临时覆盖账号，`.env` 里的值不用改：

```bash
cd /home/ubuntu/gnk48-agent
read -rs -p "MySQL root 密码: " MYSQL_PASSWORD; echo; export MYSQL_PASSWORD
```

这里同样**分两段粘贴**（原因同第 3 节：`read -rs` 会把紧跟着粘进来的下一行当成密码）。密码读好之后，再粘下面这一段：

```bash
MYSQL_USER=root uv run python scripts/migrate_to_mysql.py
unset MYSQL_PASSWORD
```

预期输出里有“三张核心基础表结构初始化/检查成功”和几行“成功导入”。**注意：这个脚本出错时只打印、退出码仍是 0**，所以一定要接着跑 6c 的校验。它用 `INSERT IGNORE`，重复运行不会重复插入。

### 6b. Neo4j：重建图谱

复制 Lite 目录后 `av_works` 已有数据，启动时不会再建图，Neo4j 是空的，MediaAgent 的图谱查询会全空却不报错。用重建脚本（只写 Neo4j：约束、MERGE、权重，可重复运行）：

```bash
uv run python scripts/rebuild_av_graph.py
# 预期：... 有效行数（有非空 code）: 99 / ✅ 重建完成: rows=99 skipped=0 batches=1 / 当前库内: 节点 381 个，关系 1682 条
```

### 6c. 校验

```bash
uv run python scripts/verify_cloud_data.py
# 预期：每项 [PASS]，最后 汇总: ... FAIL 0 和 结论: 没有 FAIL。
#       Milvus 的 knowledge 不是 0，「知识库元数据路径」一项里的路径数大于 0（这一项是 PASS，不是 INFO）。
```

它对三个库都只读，也不写 `storage/`。有任何 FAIL 退出码为 1。常见 FAIL 的含义与处理：

| 输出 | 含义 | 处理 |
| --- | --- | --- |
| `文件 ...: 不存在` / `是空文件` | 第 5 节漏传了这个文件 | 重新 rsync 对应文件 |
| `MySQL: 连接失败` | 端口、账号或密码不对，或容器没起来 | 看 `.env` 里的 `MYSQL_*`，`docker compose ... ps` |
| `MySQL 账号不是只读` | `.env` 里的 `MYSQL_USER` 是 root 或授权多了 | 改用只读账号 `gnk48_ro` |
| `MySQL works 与 work.jsonl 有效行数不一致` | 6a 没跑完或出错了 | 重新跑 6a，看它打印的错误 |
| `Neo4j 节点: 实际 0 ...` | 图是空的 | 跑 6b |
| `Neo4j APOC 过程: 0 个` | APOC 没装上（首次启动要下载） | 看 `docker compose ... logs neo4j`，确认能联网下载插件 |
| `Milvus Lite 目录不存在` | 第 5 步第 2 条没传，或 `MILVUS_DB_PATH` 指错了 | 重新 rsync；脚本不会去打开它（避免凭空建出一个空库） |
| `Milvus: 打不开 ...` | Lite 目录被另一个进程占着（脚本里写明了原因） | `sudo systemctl stop gnk48-bot`，`pgrep -af main.py` 确认没有 main.py，再重跑 |
| `Milvus: 没有打开 Lite。... manifest.json 还带着 Windows 的反斜杠路径 ...` | 第 5b 没做：校验脚本看到 manifest 还没修，所以没有打开它（打开了会读出 0 条并清走文件） | 做第 5 节的 5b；修完之前不要用别的办法先打开 Lite |
| `Milvus knowledge: 0 条`，或日志里有 `manifest references missing data file` | Lite 在修路径之前被打开过，分区目录下的文件可能已经被清走了 | 照 5b 末尾处理：先 `--dry-run` 再带 `--delete` 重传（第 5 节第 2 条），再修路径、再校验；不要在大鸡上跑 `main.py --rebuild` |
| `Milvus ...: 取不到条数` | `count(*)` 与 `get_collection_stats` 都失败 | 把完整的 FAIL 行发给我 |
| `Milvus knowledge: 实际 ...，期望 165` | Lite 目录没传全，或 Windows 侧在快照之后新增了知识 | 先重传；确认是有意的新增就用 `--no-compare` 跳过快照比较 |
| `知识库元数据路径: ... 找不到文件` | `data/` 没传全 | 重新 rsync `data/`（列出的例子是元数据里的相对路径） |

`user_memory`、`user_memory_v2` 的数量会随使用变化，不一致只记 `[INFO]`。

回退：6a 与 6b 只是写进容器里的两个库，不满意可以第 3 节“初始化失败怎么办”那样重来；Windows 上的数据没动过。

## 7. 影子验证（还没有启用服务）

`main.py` 会打开 Lite，确认第 5b 已经做完再开。用命令行入口验证行为，**整个演练期间不要启动 `bot.py`**（QQ 不能两处同时连）。注意同一时刻只开一个：它们都会打开同一个 Milvus Lite 目录。

```bash
cd /home/ubuntu/gnk48-agent
uv run python main.py                    # 以 owner 身份进入
# 退出后再开：
uv run python main.py --member shadow    # 以 member 身份（名字只能是字母、数字、下划线）
```

检查清单（owner 与 member 各问几个）：

- [ ] 知识库问答：问一个资料库里确实有的问题，能答，需要图片时有图。
- [ ] 图谱问题：问一个要靠 Neo4j 关系才能答的问题（谁和谁合作过）；答不出来就回第 6b 节。
- [ ] MediaAgent 的 SQL 查询：问一个统计类问题（例如按年份统计作品数）。
- [ ] 读网页：给一个公开网址请它读，能返回内容（依赖 `TAVILY_API_KEY`）。
- [ ] `/whoami`：应显示“部署形态：cloud”，代码后端是“云端沙箱（Modal）”。
- [ ] 代码任务：让它写一小段 Python 算点东西，确认走 Modal 云端沙箱。
- [ ] 文件交付（v2 镜像已发布、`CLOUD_FILE_DELIVERY_ENABLED` 没关）：让它“把下面这段话做成 Word 文档发给我”，应收到一条说明文字再加一个 docx 文件；再问一句日常问题（例如“Python 怎么反转列表”），**不应**发文件。

结束后看一眼内存：`free -h`、`docker stats --no-stream`。

演练会在 `storage/` 里留下 `checkpoints.db` 之类的会话痕迹，切换日会清掉其中的 `checkpoints.db`（第 9 节第 ④ 步）。

## 8. 安装 systemd 单元（先不启动，也不设为开机自启）

```bash
cd /home/ubuntu/gnk48-agent
sudo install -m 644 deploy/cloud/gnk48-bot.service /etc/systemd/system/gnk48-bot.service
sudo systemctl daemon-reload
systemd-analyze verify /etc/systemd/system/gnk48-bot.service     # 预期：输出里没有 gnk48-bot.service 的任何内容（OCI 的镜像会多打印几行 unified-monitoring-agent_* 的提示，与本项目无关，不用管）
systemctl status gnk48-bot --no-pager                            # 预期：Loaded: loaded (...; disabled; ...)，Active: inactive (dead)
```

这一步 `/etc` 下只多了一个文件。回退：

```bash
sudo rm /etc/systemd/system/gnk48-bot.service && sudo systemctl daemon-reload
```

之后单元文件在仓库里有变化时，`update.sh` 只会提醒你重装，不会自己改 `/etc`。

## 9. 切换日（按顺序）

1. **Windows 上**停掉 `bot.py` 与所有 `main.py`（任务管理器里确认没有 python 进程在占着项目目录）。
2. **大鸡上**确认没有 bot 在跑：`pgrep -af 'bot.py|main.py' || echo "没有在跑"`，以及 `systemctl is-active gnk48-bot || true`（应是 inactive）。
3. 重新 `rsync` 最新的状态文件，其中 Lite 目录要带 `--delete`（先 `--dry-run`，逐行看 `deleting` 行，确认都在 `gnk48_agent_collection.db` 目录里再真传）；下面每一项都先 `--dry-run` 再真传，Windows 侧要先关掉的进程同第 5 节：
   - `data/`：第 5 节第 1 条；
   - Milvus Lite 目录：第 5 节第 2 条（带 `--delete`）；
   - 两个 BM25 文件：第 5 节第 3 条；
   - `sessions.db` 与 `schedules.db`：第 5 节第 4 条。

   原因：演练期间大鸡上的 Lite 目录被 `main.py` 改过，必须还原成 Windows 侧的样子；`data/` 和两个 BM25 文件在演练之后可能又有变化，比演练时传的新。

   **Lite 目录一传完，马上做第 5 节的 5b（还原点、修路径）。做完之前，任何会打开 Lite 的东西都不要运行：校验、`main.py`、`bot.py`、启动服务。**
4. 删掉大鸡上演练留下的 `storage/checkpoints.db` 及其 `-wal`、`-shm`。演练产生的对话上下文与你真实会话用的是同一批会话 ID，不删会混进真实会话。**只删这三个文件**：
   ```bash
   rm -f /home/ubuntu/gnk48-agent/storage/checkpoints.db /home/ubuntu/gnk48-agent/storage/checkpoints.db-wal /home/ubuntu/gnk48-agent/storage/checkpoints.db-shm
   ```
5. 再跑一遍校验（要在第 3 步里的 5b 做完之后）。Neo4j 与 MySQL 的数据没变，不用重建；Lite 目录是新复制的，所以重新校验，并且不和快照比数量（切换日的数据已经比快照新）：
   ```bash
   cd /home/ubuntu/gnk48-agent && uv run python scripts/verify_cloud_data.py --no-compare
   # 预期：没有 FAIL；Milvus 的 knowledge 不是 0，知识库元数据路径一项的路径数大于 0
   ```
6. 启动并看日志。启动信息与每一轮的执行脉络写在应用自己的日志文件 `logs/bot.log` 里；journald 里只有 `wait_for_db.sh`、NoneBot / uvicorn 自己的输出和我们的 WARNING 及以上（见根目录 README 2.18）：
   ```bash
   sudo systemctl start gnk48-bot
   journalctl -u gnk48-bot -f
   # 预期：先看到 wait_for_db.sh 的“Neo4j(127.0.0.1:7687) 与 MySQL(127.0.0.1:8964) 都已就绪”，
   #       然后是 NoneBot 自己的启动行（Ctrl+C 退出日志跟随，不会停服务）
   tail -n 50 -f /home/ubuntu/gnk48-agent/logs/bot.log
   # 预期：一行启动横幅（server 模式、pid、git 短 sha），之后是“🌐 [chat_service] 部署形态: cloud”
   #       和“✅ [Database] 全局数据环境初始化就绪。”（Ctrl+C 退出）
   ```
7. 在 QQ 里给机器人发消息，并发 `/whoami`（应显示“部署形态：cloud”）。
8. **一切正常后才**设置开机自启（这是整份手册里唯一一处）：
   ```bash
   sudo systemctl enable gnk48-bot
   systemctl is-enabled gnk48-bot       # 预期：enabled
   ```
9. 把 Windows 上 bot 的启动方式停掉（开机自启项、任务计划、快捷方式），不要同时跑。

**回退**见第 10 节：第 7 步之前任何一步不对，就停掉大鸡上的服务，在 Windows 上重新启动 `bot.py`。

## 10. 回退

**(a) 切换日不满意：**

```bash
sudo systemctl stop gnk48-bot
sudo systemctl disable gnk48-bot          # 已设置过开机自启的才需要
docker compose --env-file /home/ubuntu/gnk48-agent/deploy/cloud/.env -f /home/ubuntu/gnk48-agent/deploy/cloud/docker-compose.yml stop    # 只停不删
```

然后在 Windows 上重新启动 `bot.py`。Windows 的数据没动过，最多丢大鸡上这段时间新增的对话。大鸡上修过路径的 Lite 不要拷回 Windows：Windows 用它自己原来的那份（里面是 Windows 写法的路径）。

**(b) 彻底撤掉：** 先停服务、停容器（不带 `-v`）：

```bash
sudo systemctl stop gnk48-bot
sudo systemctl disable gnk48-bot
sudo rm /etc/systemd/system/gnk48-bot.service && sudo systemctl daemon-reload
docker compose --env-file /home/ubuntu/gnk48-agent/deploy/cloud/.env -f /home/ubuntu/gnk48-agent/deploy/cloud/docker-compose.yml down     # 不带 -v
```

确认不再需要里面的任何数据（备份在 `/home/ubuntu/gnk48-data/backups`，一并会被删，要留的先拷走）之后，**由你手动**删除两个目录。⚠️ 下面是不可恢复的危险命令，脚本不会做：

```bash
sudo rm -rf /home/ubuntu/gnk48-data     # 容器写过的目录属主不是 ubuntu，所以要 sudo
rm -rf /home/ubuntu/gnk48-agent
```

`magpie` 容器与它的数据卷全程没碰过。

## 11. 日常运维

看状态与日志：

```bash
systemctl status gnk48-bot --no-pager
journalctl -u gnk48-bot -f                                    # journald：wait_for_db.sh、NoneBot 自己的输出与 WARNING 及以上；Ctrl+C 退出
journalctl -u gnk48-bot --since "1 hour ago" --no-pager | tail -n 50
systemctl show gnk48-bot -p NRestarts -p MemoryCurrent        # 重启次数与当前内存
```

**应用日志：** bot 自己的日志在 `/home/ubuntu/gnk48-agent/logs/`，由服务用户 ubuntu 在第一次启动时创建（不在 `storage/` 里，不进 `backup.sh` 的备份；已在 `.gitignore` 里，不会让 `update.sh` 觉得工作区不干净）。当天写 `bot.log`，每天零点切分成 `bot.log.YYYY-MM-DD`，保留 30 天，整个目录总量不超过 200 MB，超出时从最旧的切分文件删起，当天的文件不删（`APP_LOG_RETENTION_DAYS` / `APP_LOG_MAX_TOTAL_MB`，`.env` 里不写就是这两个默认值）。一条记录一行，带 `sid=`（会话号前 8 位）、`uid=`、`turn=`（一条消息一个）。NoneBot / uvicorn 自己的输出仍只在 journald，不进 `bot.log`。

```bash
cd /home/ubuntu/gnk48-agent
tail -f logs/bot.log                                          # 实时看，Ctrl+C 退出
uv run python scripts/log_view.py --list-sessions --since 1d  # 最近一天有哪些会话：首末时间、turn 数、WARNING / ERROR 数
uv run python scripts/log_view.py --sid <会话号前 8 位> --full # 一次对话的完整脉络（含栈）
uv run python scripts/log_view.py --level WARNING --since 2h  # 最近两小时的告警
du -sh logs                                                   # 日志占用
```

排障需要更细的记录（`[Tool Call]`、查询改写原文、代码 stdout 预览、模型的思考文本）时，在 `.env` 里临时加 `APP_LOG_LEVEL=DEBUG` 或 `APP_LOG_THINKING=1`，`sudo systemctl restart gnk48-bot`；用完删掉再重启（DEBUG 量很大）。其余 `APP_LOG_*` 见根目录 README 2.18 与 `.env.example`。

**更新：** `deploy/cloud/update.sh [--ref REF] [--yes]`。流程：检查工作区干净、有 `.env` → 拉取并对比 → 打印新增的提交与改动文件并询问 → 记录当前提交到 `/home/ubuntu/gnk48-data/last_good_commit` → 停服务 → 冷备份 → 合并（分支）或 `checkout --detach`（tag / 提交号）→ `uv sync --locked` → 若存在 `web/package-lock.json`，使用 Docker `node:24-alpine` 镜像执行 `npm ci --ignore-scripts && npm run build` 构建前端 `web/dist/`（不在宿主机装 Node；`ubuntu` 需有 `docker` 权限，构建失败或缺少 `web/dist/index.html` 会使更新整体失败退出）→ 启动 → 最多等 30 秒确认 active 并打印最近 20 行日志。启动失败不会自动回退，按提示运行 `rollback.sh`。工作区有未提交改动时它会拒绝，不会去动你的改动；仓库里的 `gnk48-bot.service` 与 `/etc` 里的不一致时只打印提醒和重装命令，不改 `/etc`。服务原本没在运行、也没设置开机自启时，更新代码后不会把它启动起来（避免切换日之前误把 bot 拉起来）。

**回退：** `deploy/cloud/rollback.sh [COMMIT] [--yes]`，不给 COMMIT 就回到 `last_good_commit`。只回退代码，不动 `storage/`；结尾会打印“数据也要回退”的手动步骤（先停服务，把 `storage` 改名成 `storage.bad-<时间>`，再从选定的备份解包），脚本不执行。回退后 HEAD 是 detached 的，下次 `update.sh` 会先切回 `main`。启动规则与上面的更新一致：回退前服务在运行、或者已经设置开机自启，回退后才会启动它；否则只回退代码，并打印手动启动的命令（`sudo -n systemctl start gnk48-bot`），不替你启动（避免切换日之前误把 bot 拉起来，和 Windows 上还在跑的 bot 同时连 QQ）。

**备份：** `deploy/cloud/backup.sh [--keep N] [--dir DIR]`。冷备份 `storage/`（排除 `browser_profile` 与 `outbox_debug`，不含 `.env`），默认放 `/home/ubuntu/gnk48-data/backups`，权限 600，只保留最新 8 个。服务在跑就先停、打包完自动启动（原本没在跑就不碰它）。每周一次的 crontab 示例（`crontab -e` 里加这一行；备份会短暂停服务，选低峰时间）：

```
0 4 * * 1 /home/ubuntu/gnk48-agent/deploy/cloud/backup.sh >> /home/ubuntu/gnk48-data/backup.log 2>&1
```

**升级云端沙箱镜像到 v2（文件成果交付，由你手动做）：** 代码里 `MODAL_IMAGE_NAME` 的默认值现在就是 `gnk48-python-ds:v2`，所以要**先发布镜像、再 `update.sh`**，否则更新之后第一次要沙箱时会因为镜像不存在而失败（用户只会看到“云端代码沙箱暂时不可用”）。在有 Modal 令牌的机器上（`.env` 里有 `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`）：

```bash
uv run python scripts/build_modal_image.py --name gnk48-python-ds:v2                  # 要几分钟，会产生少量费用，运行前会要求确认
uv run python scripts/build_modal_image.py --name gnk48-python-ds:v2 --check-only     # 复验：逐项验收，并打印 pandoc 与 pymupdf / weasyprint 的实际版本
```

验收全部通过后，再在云主机上 `deploy/cloud/update.sh` 并重启服务。云主机 `.env` 里 `MODAL_IMAGE_NAME` 不写（取默认的 v2）或写成 `gnk48-python-ds:v2` 都行。

**回退文件交付：** 在 `.env` 里写 `MODAL_IMAGE_NAME=gnk48-python-ds:v1` 与 `CLOUD_FILE_DELIVERY_ENABLED=false`，再 `sudo systemctl restart gnk48-bot`。两项要一起改：v1 镜像里没有 pandoc 与 `/opt/delivery/`，不关开关的话提示词会声称有这些能力。只想停掉文件交付、镜像不动，就只加 `CLOUD_FILE_DELIVERY_ENABLED=false`。开关关闭后，主管与 CodeAgent 的提示词、文件清单块都逐字回到引入文件交付之前的样子。

**文件交付的调参**都在 `.env` 里，不用改代码：真机发现某个后缀被 QQ 拒收就加进 `DELIVERY_DENY_EXTS`；被动回复次数不够就调小 `QQ_PASSIVE_REPLY_LIMIT`（文件数最多是它减 1）；单个文件太大发不出去就调小 `DELIVERY_MAX_FILE_MB`。各项默认值与含义见根目录 README 的 2.16。

磁盘与内存巡检：

```bash
df -h /home
du -sh /home/ubuntu/gnk48-data/* /home/ubuntu/gnk48-agent/storage
free -h
docker stats --no-stream gnk48-neo4j gnk48-mysql
```

`.env`（项目根目录与 `deploy/cloud/` 各一个）要自己另外备份，比如用 `rsync` 拉回你自己的机器再放进密码管理器；它们不会出现在 `backup.sh` 的备份里。

### 网页入口与 Cloudflare Tunnel

线上网页聊天通过 Cloudflare Tunnel 出站接入，**不装 Caddy、不开放公网 80/443 端口、也不挂 Cloudflare Access**（鉴权由应用自身的 `/web` 一次性登录码与 `__Host-gnk48_web` Cookie 承担，见根目录 `README.md` 2.19 与 `docs/web_api_v1.md`）。

- **容器与网络**：独立容器 `gnk48-cloudflared`，使用 `--network host` 直接回环转发到本机 `http://127.0.0.1:8080`（bot 默认监听 `127.0.0.1:8080`）。
- **Token 文件**：`/home/ubuntu/gnk48-data/cloudflared.env`，仅含一行 `TUNNEL_TOKEN=<真实 token>`，权限 `600`。**严禁把真实 token 写进仓库、命令历史或截图**；它也不进 `backup.sh` 的备份，请另存密码管理器。
- **域名路由与 DNS**：在 Cloudflare Zero Trust 的该 Tunnel Public Hostname 中配置：
  - `azumaseren.dpdns.org` → `http://127.0.0.1:8080`（HTTP）；
  - DNS 记录由 Tunnel 自动维护为指向 `<tunnel-id>.cfargotunnel.com` 的代理（Proxied / 橙云）CNAME。
- **bot 侧 `.env` 配合项**：
  - `WEB_ENABLED=true`
  - `WEB_TRUST_PROXY=true`（仅在回环对端信任 `CF-Connecting-IP` 做单 IP 登录限速）
  - `WEB_COOKIE_SECURE=true`（强制 `__Host-` / `Secure` Cookie 与 `https` `Origin` 校验）
- **前端构建依赖**：`update.sh` 通过 `docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e npm_config_cache=/tmp/.npm -v "$REPO_ROOT/web:/app" -w /app node:24-alpine sh -c 'npm ci --ignore-scripts && npm run build'` 产出 `web/dist/`；`ubuntu` 用户需在 `docker` 组内，宿主机无需安装 Node。

重装 VPS 时的 Tunnel 重建步骤：

```bash
# 1) 写入 token（用 read -rs 避免进入 shell 历史）
mkdir -p /home/ubuntu/gnk48-data
read -rs -p "Cloudflare Tunnel token: " CF_TOKEN; echo
printf 'TUNNEL_TOKEN=%s\n' "$CF_TOKEN" > /home/ubuntu/gnk48-data/cloudflared.env
unset CF_TOKEN
chmod 600 /home/ubuntu/gnk48-data/cloudflared.env

# 2) 启动 gnk48-cloudflared（--network host 直连 127.0.0.1:8080）
docker run -d --name gnk48-cloudflared --restart unless-stopped --network host \
  --env-file /home/ubuntu/gnk48-data/cloudflared.env \
  cloudflare/cloudflared:latest tunnel --no-autoupdate run

# 3) 验证隧道与本机入口
docker logs --tail 20 gnk48-cloudflared
curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/api/me   # 预期：401
```

如果更换了 Tunnel 实例，需同步在 Cloudflare 控制台确认 `azumaseren.dpdns.org` 的 Public Hostname 仍指向 `http://127.0.0.1:8080` 且对应 CNAME 已更新。

## 12. 排错表

| 现象 | 先查什么 | 怎么办 |
| --- | --- | --- |
| bot 起不来，或 `ExecStartPre` 超时 | `journalctl -u gnk48-bot -n 50 --no-pager`；`docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml ps` | `wait_for_db.sh` 等了 180 秒还没通：容器没起来或没 healthy，先把容器弄好；单元里 5 次启动失败（10 分钟内）会被 systemd 限流，修好后 `sudo systemctl reset-failed gnk48-bot` 再 start |
| Neo4j 连接被拒绝 | `.env` 里的 `NEO4J_URI` | 必须写 `bolt://127.0.0.1:7687`，不要写 `localhost`；密码要与 `deploy/cloud/.env` 的 `NEO4J_PASSWORD` 一致 |
| Lite 打不开 | 有没有别的进程占着 | `sudo systemctl stop gnk48-bot`，再 `pgrep -af main.py` 看有没有 `main.py`，有就退出它 |
| Milvus 读出 0 条，或日志里有 `manifest references missing data file` | 先用 `uv run python scripts/fix_lite_paths.py`（预演，只读）看 `manifest.json` 里是不是还有反斜杠路径；再想想是不是在修路径之前就打开过 Lite | 见第 5 节的 5b 和 6c 的表；分区目录下的文件被清走了就要重传再修 |
| MediaAgent 的图谱查询为空 | `verify_cloud_data.py` 里 Neo4j 节点是不是 0 | 跑 `uv run python scripts/rebuild_av_graph.py` |
| 知识库问答缺图片或文章 | `verify_cloud_data.py` 的“知识库元数据路径”一项 | 重新 rsync `data/`（Windows 反斜杠路径在 Linux 上由程序归一，文件本身要在） |
| MySQL 认证报 cryptography 相关错误 | PyMySQL 连 MySQL 8.4 的 `caching_sha2_password` 需要 `cryptography` 包 | `uv.lock` 里已有；先确认 `uv sync --locked` 成功，并且是用项目的 `.venv` 在跑 |
| 内存吃紧 | `docker stats --no-stream`、`free -h`、`systemctl show gnk48-bot -p MemoryCurrent` | Neo4j 上限 1.5 GiB、MySQL 上限 1 GiB、bot 的 `MemoryMax=5G`；超了就先看是谁；不要为此改系统配置 |
| 磁盘变满 | `du -sh /home/ubuntu/gnk48-data/*` | 备份轮转用 `backup.sh --keep N` 收紧；Neo4j 日志在 `gnk48-data/neo4j/logs` |
| QQ 不回复 | `journalctl -u gnk48-bot -f` 里有没有连接成功的日志；`OWNER_USER_IDS` 与 `QQ_BOTS` 对不对 | 确认 Windows 上没有同时在跑 bot（两处不能同时连）；`QQ_IS_SANDBOX` 要与机器人环境一致 |
| `update.sh` 说工作区有未提交的改动 | `git status --short` | 先把改动提交、还原或另存，再更新；脚本不会去动它们 |
| `sudo -n systemctl ...` 失败 | `sudo -n true` | 需要 ubuntu 用户免密 sudo；没有就先找我，不要改成会卡在密码提示上的写法 |
| 启动信息（部署形态、Database 就绪）在 journald 里看不到 | 这是预期的 | INFO 级的启动信息与回合脉络只写 `logs/bot.log`：`tail -n 50 /home/ubuntu/gnk48-agent/logs/bot.log` |
| `logs/` 里没有 `bot.log`，或 journald 里有“无法写日志文件”“写日志失败” | `ls -la /home/ubuntu/gnk48-agent/logs`；`.env` 里有没有写 `APP_LOG_DIR` / `APP_LOG_FILE=0` | 目录要归 ubuntu 且可写；不要用 sudo 手动建它（属主会变成 root），删掉让服务自己建；写日志失败不影响 bot 本身 |
| 要找某一次对话的全部记录 | `uv run python scripts/log_view.py --list-sessions --since 1d` 找到会话号 | `uv run python scripts/log_view.py --sid <前 8 位> --full`；只知道时间就用 `--since` / `--until` 加 `--grep` |
| `logs/` 占用变大 | `du -sh /home/ubuntu/gnk48-agent/logs` | 超过 `APP_LOG_MAX_TOTAL_MB`（默认 200）后，启动与每次切分时会自动从最旧的删起；排障开过 `APP_LOG_LEVEL=DEBUG` / `APP_LOG_THINKING=1` 记得关掉 |
