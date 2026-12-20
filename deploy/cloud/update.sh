#!/usr/bin/env bash
set -euo pipefail
# 更新到新版本：检查 → 记下当前提交 → 停服务 → 冷备份 → 合并或切换 → uv sync --locked → 启动 → 确认起来了。
# 失败时不会自动回退：服务可能停着，按提示运行 deploy/cloud/rollback.sh 回到更新前的提交。
#
# 用法：deploy/cloud/update.sh [--ref REF] [--yes]
#   --ref REF  目标：分支（默认 origin/main，用 git merge --ff-only）或 tag / 提交号（用 git checkout --detach）
#   --yes      不再问 [y/N]
#
# 说明：
#   - 工作区有未提交的改动就拒绝，脚本不会去动它们；脚本不改 /etc（单元文件变了只打印提醒）。
#   - 更新后只在“服务原本在运行，或已经 enable”时才启动它：切换日之前（还没 enable、也没在跑）运行本脚本不会把 bot 拉起来，
#     以免和 Windows 上的 bot 同时连 QQ。

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
SERVICE="gnk48-bot"
DATA_DIR="${GNK48_DATA_DIR:-/home/ubuntu/gnk48-data}"
UNIT_SRC="$SCRIPT_DIR/${SERVICE}.service"
UNIT_DST="/etc/systemd/system/${SERVICE}.service"
REF="origin/main"
ASSUME_YES=0

usage() {
  echo "用法: $0 [--ref REF] [--yes]"
  echo "  --ref REF  目标分支（默认 origin/main）、tag 或提交号"
  echo "  --yes      不再询问确认"
}

while (( $# > 0 )); do
  case "$1" in
    --ref)
      (( $# >= 2 )) || { echo "❌ --ref 需要一个值"; exit 2; }
      REF="$2"; shift 2 ;;
    --yes) ASSUME_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "❌ 不认识的参数: $1"; usage; exit 2 ;;
  esac
done

if [[ "$EUID" -eq 0 ]]; then
  echo "❌ 不要用 root 运行（也不要加 sudo）：仓库与 .venv 的属主应该是 ubuntu；需要 systemctl 时脚本会自己用 sudo -n。"
  exit 1
fi
if [[ "$REF" == -* ]]; then
  echo "❌ REF 不能以 - 开头: $REF"
  exit 2
fi

run_systemctl() {
  if ! sudo -n systemctl "$@"; then
    echo "❌ sudo -n systemctl $* 失败：这台机器需要 ubuntu 用户有免密 sudo（sudo -n 不会卡在密码提示上）。"
    return 1
  fi
}

cd -- "$REPO_ROOT"

# ── 1. 前置检查 ──
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "❌ $REPO_ROOT 不是 git 仓库。"
  exit 1
fi
if [[ -n "$(git status --porcelain)" ]]; then
  echo "❌ 工作区有未提交的改动，先处理掉再更新（脚本不会去动它们）："
  git status --short
  exit 1
fi
if [[ ! -f "$REPO_ROOT/.env" ]]; then
  echo "❌ 项目根目录没有 .env（bot 的配置，见 deploy/cloud/README.md 第 4 节）。"
  exit 1
fi
if [[ ! -d "$DATA_DIR" ]]; then
  echo "❌ 数据目录 $DATA_DIR 不存在（见 deploy/cloud/README.md 第 3 节先建好）。"
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "❌ 找不到 uv。"
  exit 1
fi

# ── 2. 取最新代码，确定目标 ──
if ! git symbolic-ref -q HEAD >/dev/null; then
  echo "当前是 detached HEAD（之前回退过），先切回 main…"
  git checkout main
fi
git fetch origin --tags
if ! target="$(git rev-parse --verify --quiet "${REF}^{commit}")"; then
  echo "❌ 找不到目标 $REF（分支、tag 或提交号）。"
  exit 1
fi
current="$(git rev-parse HEAD)"
if [[ "$target" == "$current" ]]; then
  echo "✅ 已是最新：$REF 与当前 HEAD 都是 ${current:0:12}，什么都没做。"
  exit 0
fi

is_branch=0
if git show-ref --verify --quiet "refs/remotes/${REF}" || git show-ref --verify --quiet "refs/heads/${REF}"; then
  is_branch=1
fi
if (( is_branch == 1 )) && ! git merge-base --is-ancestor HEAD "$target"; then
  echo "❌ 当前提交 ${current:0:12} 不是 $REF 的祖先，无法快进合并（要回到旧版本请用 deploy/cloud/rollback.sh）。"
  exit 1
fi

# ── 3. 预览并确认 ──
echo "即将更新: ${current:0:12} -> ${target:0:12}（$REF）"
echo "── 新增的提交 ──"
git log --oneline "HEAD..$target"
echo "── 改动的文件 ──"
git diff --stat HEAD "$target"
if (( ASSUME_YES == 0 )); then
  read -r -p "继续更新？[y/N] " answer || answer=""
  if [[ ! "$answer" =~ ^[Yy]$ ]]; then
    echo "已取消，什么都没改。"
    exit 0
  fi
fi

# ── 4. 记下更新前的提交（rollback.sh 默认回到它） ──
printf '%s\n' "$current" > "$DATA_DIR/last_good_commit"
echo "已记录更新前的提交 ${current:0:12} -> $DATA_DIR/last_good_commit"

was_active=0
should_start=0
if systemctl is-active --quiet "$SERVICE"; then
  was_active=1
  should_start=1
elif systemctl is-enabled --quiet "$SERVICE" 2>/dev/null; then
  should_start=1
fi

fail_update() {
  echo "❌ $1"
  echo "代码可能停在更新的中途，${SERVICE} 现在是停着的（没有自动回退）。"
  echo "要回到更新前的提交：deploy/cloud/rollback.sh（默认回到 $DATA_DIR/last_good_commit）"
  exit 1
}

# ── 5. 停服务、备份、更新代码与依赖、启动 ──
if (( was_active == 1 )); then
  echo "停止 ${SERVICE}…"
  run_systemctl stop "$SERVICE" || exit 1
fi
if ! "$SCRIPT_DIR/backup.sh"; then
  echo "❌ 备份失败，更新取消，代码没有动。"
  if (( was_active == 1 )); then
    run_systemctl start "$SERVICE" || true
  fi
  exit 1
fi
if (( is_branch == 1 )); then
  git merge --ff-only "$REF" || fail_update "git merge --ff-only $REF 失败。"
else
  git checkout --detach "$target" || fail_update "git checkout --detach ${target:0:12} 失败。"
fi
uv sync --locked || fail_update "uv sync --locked 失败。"
if [[ -f "$REPO_ROOT/web/package-lock.json" ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    fail_update "找不到 docker，无法构建前端 web/dist/。"
  fi
  echo "使用 Docker node:24-alpine 构建前端…"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e npm_config_cache=/tmp/.npm \
    -v "$REPO_ROOT/web:/app" -w /app node:24-alpine sh -c 'npm ci --ignore-scripts && npm run build' \
    || fail_update "前端构建失败（node:24-alpine）。"
  if [[ ! -f "$REPO_ROOT/web/dist/index.html" ]]; then
    fail_update "前端构建完成但缺少 web/dist/index.html。"
  fi
fi

if (( should_start == 1 )); then
  echo "启动 ${SERVICE}…"
  run_systemctl start "$SERVICE" || fail_update "启动 ${SERVICE} 失败。"
else
  echo "${SERVICE} 原本没在运行也没有 enable，更新后不启动它（需要时手动: sudo -n systemctl start ${SERVICE}）。"
fi

# ── 6. 确认起来了 ──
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
    echo "✅ ${SERVICE} 已是 active。"
  else
    echo "❌ 30 秒内 ${SERVICE} 没有变成 active（现在是: $(systemctl is-active "$SERVICE" || true)）。"
    echo "   如果是 activating，可能还在等数据库；先看上面的日志。确认是新版本的问题再运行 deploy/cloud/rollback.sh（不会自动回退）。"
    status=1
  fi
fi

# ── 7. 单元文件有变化只提醒，不改 /etc ──
if ! cmp -s "$UNIT_SRC" "$UNIT_DST"; then
  echo "⚠️ 仓库里的 ${SERVICE}.service 与 $UNIT_DST 不一致（或还没安装）。脚本不会改 /etc，需要的话手动执行："
  echo "  sudo install -m 644 $UNIT_SRC $UNIT_DST"
  echo "  sudo systemctl daemon-reload"
fi

exit "$status"
