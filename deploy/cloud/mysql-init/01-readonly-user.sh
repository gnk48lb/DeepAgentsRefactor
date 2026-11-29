#!/usr/bin/env bash
set -euo pipefail
# 由 MySQL 官方镜像在数据目录“第一次初始化”时执行（挂载在 /docker-entrypoint-initdb.d，数据目录非空时不会再跑）。
# 用 root 连本机 socket，创建只读用户：只对 MYSQL_DATABASE 授予 SELECT。不打印任何密码。

ro_user="${MYSQL_RO_USER:-}"
db_name="${MYSQL_DATABASE:-}"
ro_pass="${MYSQL_RO_PASSWORD:-}"

if [[ ! "$ro_user" =~ ^[A-Za-z0-9_]+$ ]]; then
  echo "❌ MYSQL_RO_USER 不合法：只能含字母、数字、下划线，且不能为空。"
  exit 1
fi
if [[ ! "$db_name" =~ ^[A-Za-z0-9_]+$ ]]; then
  echo "❌ MYSQL_DATABASE 不合法：只能含字母、数字、下划线，且不能为空。"
  exit 1
fi
if [[ ! "$ro_pass" =~ ^[A-Za-z0-9._+=-]+$ ]]; then
  echo "❌ MYSQL_RO_PASSWORD 不合法：不能为空，且只能含字母、数字和 . _ + = - 这几个符号（openssl rand -hex 24 的结果符合）。"
  exit 1
fi

echo "创建只读账号 ${ro_user}（仅 ${db_name} 库的 SELECT）…"
# root 密码通过 --defaults-extra-file 从进程替换里读，不出现在命令行参数里
mysql --defaults-extra-file=<(printf '[client]\npassword=%s\n' "${MYSQL_ROOT_PASSWORD:-}") -uroot --protocol=socket <<SQL
CREATE USER IF NOT EXISTS '${ro_user}'@'%' IDENTIFIED BY '${ro_pass}';
GRANT SELECT ON \`${db_name}\`.* TO '${ro_user}'@'%';
FLUSH PRIVILEGES;
SQL
echo "✅ 只读账号已创建。"
