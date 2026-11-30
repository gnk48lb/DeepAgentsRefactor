#!/usr/bin/env bash
set -euo pipefail
# 把代码回退到某个提交：停服务 → git checkout --detach → uv sync --locked → 启动 → 确认起来了。
# 只动代码，不动 storage/；回退后 HEAD 是 detached 的，下次运行 update.sh 会先切回 main。
# 服务原本没在运行、也没有 enable 时，不停也不启动它，只回退代码（规则与 update.sh 一致）。
#
# 用法：deploy/cloud/rollback.sh [COMMIT] [--yes]
#   COMMIT  要回到的提交；不写就读 $GNK48_DATA_DIR/last_good_commit（update.sh 在每次更新前记下的）
#   --yes   不再问 [y/N]

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
SERVICE="gnk48-bot"
DATA_DIR="${GNK48_DATA_DIR:-/home/ubuntu/gnk48-data}"
COMMIT=""
ASSUME_YES=0

usage() {
  echo "用法: $0 [COMMIT] [--yes]"
  echo "  COMMIT  要回到的提交（默认读 $DATA_DIR/last_good_commit）"
  echo "  --yes   不再询问确认"
}

while (( $# > 0 )); do
  case "$1" in
    --yes) ASSUME_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "❌ 不认识的参数: $1"; usage; exit 2 ;;
    *)
      if [[ -n "$COMMIT" ]]; then echo "❌ 只能给一个 COMMIT"; usage; exit 2; fi
      COMMIT="$1"; shift ;;
  esac
done

if [[ "$EUID" -eq 0 ]]; then
  echo "❌ 不要用 root 运行（也不要加 sudo）：仓库与 .venv 的属主应该是 ubuntu；需要 systemctl 时脚本会自己用 sudo -n。"
  exit 1
fi

run_systemctl() {
  if ! sudo -n systemctl "$@"; then
    echo "❌ sudo -n systemctl $* 失败：这台机器需要 ubuntu 用户有免密 sudo（sudo -n 不会卡在密码提示上）。"
    return 1
  fi
}

cd -- "$REPO_ROOT"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "❌ $REPO_ROOT 不是 git 仓库。"
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "❌ 找不到 uv。"
  exit 1
fi

if [[ -z "$COMMIT" ]]; then
  record="$DATA_DIR/last_good_commit"
  if [[ ! -f "$record" ]]; then
    echo "❌ 没给 COMMIT，$record 也不存在（还没有用 update.sh 更新过）。"
    usage
    exit 1
  fi
  COMMIT="$(head -n 1 -- "$record")"
  echo "没给 COMMIT，使用 $record 里记的提交: $COMMIT"
fi
if ! target="$(git rev-parse --verify --quiet "${COMMIT}^{commit}")"; then
  echo "❌ 找不到提交 $COMMIT。"
  exit 1
fi

echo "将回退到："
git log --oneline -1 "$target"
if (( ASSUME_YES == 0 )); then
  read -r -p "继续回退？[y/N] " answer || answer=""
  if [[ ! "$answer" =~ ^[Yy]$ ]]; then
    echo "已取消，什么都没改。"
    exit 0
  fi
fi

# 启动规则与 update.sh 一致：回退前服务在运行、或已经 enable，回退后才启动它；
# 否则只回退代码（切换日之前别把 bot 拉起来，Windows 上的 bot 可能还在跑）。服务没装或命令返回非 0 都当作“否”。
was_active=0
should_start=0
if systemctl is-active --quiet "$SERVICE"; then
  was_active=1
  should_start=1
elif systemctl is-enabled --quiet "$SERVICE" 2>/dev/null; then
  should_start=1
fi

if (( was_active == 1 )); then
  echo "停止 ${SERVICE}…"
  run_systemctl stop "$SERVICE" || exit 1
fi
git checkout --detach "$target"
uv sync --locked
if (( should_start == 1 )); then
  echo "启动 ${SERVICE}…"
  run_systemctl start "$SERVICE" || exit 1
else
  echo "${SERVICE} 原本没在运行，也没有设置开机自启，回退后不启动它；需要时手动: sudo -n systemctl start ${SERVICE}"
fi

status=0
if (( should_start == 1 )); then
  active=0
  for (( i = 0; i < 30; i++ )); do
    if systemctl is-active --quiet "$SERVICE"; then
      active=1
      break
    fi
    sleep 1
  done
  echo "── ${SERVICE} 最近 20 行日志 ──"
  journalctl -u "$SERVICE" -n 20 --no-pager || echo "（读不到日志：把 ubuntu 加进 systemd-journal 组，或自己用 journalctl 看）"
  if (( active == 1 )); then
    echo "✅ 已回退到 ${target:0:12}，${SERVICE} 是 active。"
  else
    echo "❌ 30 秒内 ${SERVICE} 没有变成 active（现在是: $(systemctl is-active "$SERVICE" || true)）。先看上面的日志。"
    status=1
  fi
else
  echo "✅ 已回退到 ${target:0:12}（只回退了代码）。"
fi

echo
echo "只回退了代码，storage/ 没动。如果数据也要回退（手动，下面只是打印出来，脚本不会执行）："
echo "  1. 先停服务:        sudo -n systemctl stop ${SERVICE}"
echo "  2. 保留现场:        mv $REPO_ROOT/storage $REPO_ROOT/storage.bad-<时间>"
echo "  3. 解开选定的备份:  tar -xzf $DATA_DIR/backups/<选定的备份>.tar.gz -C $REPO_ROOT"
echo "  4. 再启动:          sudo -n systemctl start ${SERVICE}"

exit "$status"
