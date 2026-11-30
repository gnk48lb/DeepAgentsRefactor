#!/usr/bin/env bash
set -euo pipefail
# 冷备份项目的 storage/（Milvus Lite 目录、sessions.db、schedules.db、BM25 模型等）。
# Lite 与 SQLite 在写入时直接拷不安全，所以服务正在跑就先停掉，打包完（无论成败）再把它重新启动；原本没在跑就不碰它。
# 不打包 storage/browser_profile、storage/outbox_debug，也不打包 .env。
#
# 用法：deploy/cloud/backup.sh [--keep N] [--dir DIR]
#   --keep N   只保留最新的 N 个备份（默认 8）
#   --dir DIR  备份放哪（默认 $GNK48_DATA_DIR/backups，GNK48_DATA_DIR 默认 /home/ubuntu/gnk48-data）

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
SERVICE="gnk48-bot"
DATA_DIR="${GNK48_DATA_DIR:-/home/ubuntu/gnk48-data}"
KEEP=8
DEST_DIR="$DATA_DIR/backups"

usage() {
  echo "用法: $0 [--keep N] [--dir DIR]"
  echo "  --keep N   只保留最新的 N 个备份（默认 8）"
  echo "  --dir DIR  备份目录（默认 $DATA_DIR/backups）"
}

while (( $# > 0 )); do
  case "$1" in
    --keep)
      (( $# >= 2 )) || { echo "❌ --keep 需要一个数字"; exit 2; }
      KEEP="$2"; shift 2 ;;
    --dir)
      (( $# >= 2 )) || { echo "❌ --dir 需要一个目录"; exit 2; }
      DEST_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "❌ 不认识的参数: $1"; usage; exit 2 ;;
  esac
done

if [[ "$EUID" -eq 0 ]]; then
  echo "❌ 不要用 root 运行（也不要加 sudo）：备份文件属主应该是 ubuntu；需要 systemctl 时脚本会自己用 sudo -n。"
  exit 1
fi
if [[ ! "$KEEP" =~ ^[0-9]+$ ]] || (( KEEP < 1 )); then
  echo "❌ --keep 要是不小于 1 的整数，收到: $KEEP"
  exit 2
fi
if [[ ! -d "$REPO_ROOT/storage" ]]; then
  echo "❌ 找不到 $REPO_ROOT/storage：还没有可备份的状态文件（脚本不会创建它）。"
  exit 1
fi

run_systemctl() {
  if ! sudo -n systemctl "$@"; then
    echo "❌ sudo -n systemctl $* 失败：这台机器需要 ubuntu 用户有免密 sudo（sudo -n 不会卡在密码提示上）。"
    return 1
  fi
}

was_active=0
stopped=0
restart_if_needed() {
  if (( stopped == 1 )); then
    stopped=0
    echo "重新启动 ${SERVICE}…"
    run_systemctl start "$SERVICE" || echo "⚠️ ${SERVICE} 没能自动启动，请手动: sudo -n systemctl start ${SERVICE}"
  fi
}
trap restart_if_needed EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if systemctl is-active --quiet "$SERVICE"; then
  was_active=1
  echo "${SERVICE} 正在运行，先停掉做冷备份（备份完会自动重新启动）…"
  stopped=1                      # 先置位：即使 stop 半路失败，也尝试把它启动回来
  run_systemctl stop "$SERVICE"
else
  echo "${SERVICE} 没在运行，直接备份。"
fi

mkdir -p -- "$DEST_DIR"
umask 077
stamp="$(date +%Y%m%d-%H%M%S)"
out="$DEST_DIR/gnk48-storage-${stamp}.tar.gz"
part="${out}.part"

echo "打包 $REPO_ROOT/storage …"
if ! tar -czf "$part" -C "$REPO_ROOT" \
    --exclude='storage/browser_profile' --exclude='storage/outbox_debug' --exclude='.env' \
    storage; then
  echo "❌ 打包失败（残留的临时文件 $part 下次备份时会被清掉）。"
  exit 1
fi
chmod 600 -- "$part"
mv -- "$part" "$out"

restart_if_needed                # 打包完先把服务启动回来，再做轮转

# 轮转：只保留最新的 KEEP 个（文件名里的时间戳按字典序就是时间顺序）；顺便清掉以前失败留下的 .part
shopt -s nullglob
backups=("$DEST_DIR"/gnk48-storage-*.tar.gz)
stale=("$DEST_DIR"/gnk48-storage-*.tar.gz.part)
shopt -u nullglob
excess=$(( ${#backups[@]} - KEEP ))
for (( i = 0; i < excess; i++ )); do
  base="$(basename -- "${backups[i]}")"
  rm -f -- "$DEST_DIR/gnk48-storage-${base#gnk48-storage-}"
  echo "轮转：已删除旧备份 $base"
done
for f in "${stale[@]}"; do
  base="$(basename -- "$f")"
  rm -f -- "$DEST_DIR/gnk48-storage-${base#gnk48-storage-}"
done

size="$(du -h -- "$out" | cut -f1)"
echo "✅ 备份完成: $out（$size）"
