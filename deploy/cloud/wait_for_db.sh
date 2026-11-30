#!/usr/bin/env bash
set -euo pipefail
# 等 Neo4j(127.0.0.1:7687) 与 MySQL(127.0.0.1:8964) 都能连上再退出，给 gnk48-bot.service 的 ExecStartPre 用：
# bot 启动时 Neo4j 连不上只告警不报错，所以要在 bot 起来之前先等两个数据库就绪。
# 用 bash 的 /dev/tcp 探测，不依赖 docker 命令，不需要密码。成功退出 0；超时打印哪个端口没通并退出 1。
# 端口、总时长、间隔都可以用环境变量覆盖（只给离线测试用，单元里不设置，默认就是 7687 / 8964 / 180 秒 / 3 秒）：
#   GNK48_WAIT_NEO4J_PORT  GNK48_WAIT_MYSQL_PORT  GNK48_WAIT_TIMEOUT_SECONDS  GNK48_WAIT_INTERVAL_SECONDS

HOST="127.0.0.1"
NEO4J_PORT="${GNK48_WAIT_NEO4J_PORT:-7687}"
MYSQL_PORT="${GNK48_WAIT_MYSQL_PORT:-8964}"
TIMEOUT="${GNK48_WAIT_TIMEOUT_SECONDS:-180}"
INTERVAL="${GNK48_WAIT_INTERVAL_SECONDS:-3}"

# 端口发布了不等于服务起来了：Docker 的端口转发在容器还没就绪时也可能先接受连接再关掉。
# 所以连上之后再等 2 秒：对端先说话（MySQL 握手）或连接一直保持着（Bolt 等客户端先开口）都算就绪，连接被立刻关掉不算。
probe() (
  exec 2>/dev/null 3<>"/dev/tcp/${HOST}/${1}" || exit 1     # 2>/dev/null 要写在前面，连接被拒的报错才不会打印
  rc=0
  read -r -t 2 -n 1 -u 3 _ || rc=$?
  (( rc == 0 || rc > 128 ))
)

started=$SECONDS
while true; do
  waited=$(( SECONDS - started ))     # 用真实流逝的时间，探测本身耗的 2 秒也算进去，总时长不会超过 TimeoutStartSec
  neo4j_ok=0
  mysql_ok=0
  if probe "$NEO4J_PORT"; then neo4j_ok=1; fi
  if probe "$MYSQL_PORT"; then mysql_ok=1; fi
  if (( neo4j_ok == 1 && mysql_ok == 1 )); then
    echo "✅ Neo4j(${HOST}:${NEO4J_PORT}) 与 MySQL(${HOST}:${MYSQL_PORT}) 都已就绪（等了约 ${waited} 秒）。"
    exit 0
  fi
  if (( waited >= TIMEOUT )); then
    (( neo4j_ok == 1 )) || echo "❌ 等了 ${TIMEOUT} 秒，Neo4j 的端口 ${HOST}:${NEO4J_PORT} 还没通。"
    (( mysql_ok == 1 )) || echo "❌ 等了 ${TIMEOUT} 秒，MySQL 的端口 ${HOST}:${MYSQL_PORT} 还没通。"
    echo "先看容器：docker compose --env-file deploy/cloud/.env -f deploy/cloud/docker-compose.yml ps"
    exit 1
  fi
  echo "等待数据库就绪…（Neo4j ${NEO4J_PORT}: $( ((neo4j_ok)) && echo 通 || echo 未通 )，MySQL ${MYSQL_PORT}: $( ((mysql_ok)) && echo 通 || echo 未通 )，已等 ${waited} 秒）"
  sleep "$INTERVAL"
done
