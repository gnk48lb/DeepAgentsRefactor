"""
tests/smoke_cloud_assets.py

云主机部署资产（deploy/cloud/ 下的 compose、环境模板、systemd 单元、运维脚本、运行手册，以及 .gitattributes）的离线冒烟测试：
不需要 API Key / Docker / 网络，也不连接任何服务器；不 import app（所以不需要固定 DEPLOY_MODE 一类的环境变量）。
  A1 compose：只有 neo4j 与 mysql、端口只绑 127.0.0.1、没有特权、镜像与限额与健康检查、数据卷都在 GNK48_DATA_DIR 下、必填项、没有明文密码
  A2 .env.example：键集合恰好是约定的六个、三个密码为空
  A3 systemd 单元：逐条断言约定的指令与取值
  A4 脚本静态检查：首行、set -euo pipefail、LF、bash -n、禁用命令、sudo 与 rm 的写法
  A5 git 属性：.gitattributes 的三条规则、.env 被忽略而 .env.example 不被忽略、脚本的可执行位、行尾（不在 git 工作树里就 SKIP）
  A6 脚本行为：假 sudo / systemctl / uv / journalctl / git / tar 加临时的 origin 与部署克隆，真的跑 update / rollback / backup / wait_for_db（仅 Linux 或 macOS；Windows 上 SKIP）
  A7 运行手册：0 到 12 节齐全、必须提到的内容、systemctl enable 只出现在第 9 节、引用的路径都真实存在
  A8 泄密与文件集：新增文件里没有密钥形态的内容与公网 IP；deploy/cloud/ 下的文件集合恰好是约定的那些
"""

import importlib.util
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
CLOUD = ROOT / "deploy" / "cloud"
SHELL_SCRIPTS = ["backup.sh", "update.sh", "rollback.sh", "wait_for_db.sh", "mysql-init/01-readonly-user.sh"]
# deploy/cloud/ 下应当恰好有这些文件（.env 是运维自己放的、被 git 忽略，不算）
EXPECTED_FILES = {
    "docker-compose.yml",
    ".env.example",
    "mysql-init/01-readonly-user.sh",
    "gnk48-bot.service",
    "wait_for_db.sh",
    "update.sh",
    "rollback.sh",
    "backup.sh",
    "README.md",
    "expected_counts.json",
}
# 想强制走“没有 PyYAML”的文本断言分支时：SMOKE_CLOUD_ASSETS_NO_YAML=1
USE_YAML = importlib.util.find_spec("yaml") is not None and not os.environ.get("SMOKE_CLOUD_ASSETS_NO_YAML")


class Skip(Exception):
    """场景无法在当前环境运行：不算失败，但要在输出里写明原因。"""


def _text(rel):
    return (CLOUD / rel).read_text(encoding="utf-8")


def _code_lines(text):
    """去掉空行与整行注释后的 (行号, 行) 列表。"""
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s and not s.startswith("#"):
            out.append((no, line))
    return out


# ───────────────────────── A1 compose ─────────────────────────


def test_a1_compose():
    text = _text("docker-compose.yml")
    low = "\n".join(line for _, line in _code_lines(text)).lower()  # 只看非注释行：注释里可以解释“为什么没有 Milvus”
    for word in ("milvus", "etcd", "minio", "magpie"):
        assert word not in low, f"compose 里不该出现 {word}"
    for bad in ("privileged", "network_mode", "docker.sock"):
        assert bad not in low, f"compose 里不该出现 {bad}"
    for var in ("NEO4J_PASSWORD", "MYSQL_ROOT_PASSWORD", "MYSQL_RO_USER", "MYSQL_RO_PASSWORD"):
        assert "${" + var + ":?" in text, f"{var} 必须是 ${{{var}:?提示}} 的必填写法"
    assert "advertised" not in low, "不要带 bolt advertised address 那一项"
    assert "$$MYSQL_ROOT_PASSWORD" in text and "${MYSQL_ROOT_PASSWORD}" not in text, (
        "mysql 健康检查要用 $$ 让容器内展开密码"
    )

    if USE_YAML:
        _a1_with_yaml(text)
    else:
        _a1_with_text(text)


def _a1_with_yaml(text):
    import yaml

    doc = yaml.safe_load(text)
    assert doc["name"] == "gnk48"
    services = doc["services"]
    assert set(services) == {"neo4j", "mysql"}, f"服务应恰好是 neo4j 与 mysql，实际 {sorted(services)}"
    for name, svc in services.items():
        for key in ("image", "container_name", "restart", "mem_limit", "healthcheck"):
            assert key in svc, f"{name} 缺 {key}"
        assert svc["restart"] == "unless-stopped"
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} 的端口 {port} 必须只绑 127.0.0.1"
        for key in ("test", "interval", "timeout", "retries"):
            assert key in svc["healthcheck"], f"{name} 的 healthcheck 缺 {key}"
        for vol in svc.get("volumes", []):
            if not str(vol).endswith(":ro"):
                assert str(vol).startswith("${GNK48_DATA_DIR"), f"{name} 的数据卷 {vol} 要放在 GNK48_DATA_DIR 下"
        # 没有明文密码：名字像密码的环境变量，值必须是 ${...} 插值
        for key, value in (svc.get("environment") or {}).items():
            if re.search(r"PASS|SECRET|TOKEN|AUTH", key):
                assert "${" in str(value), f"{name}.{key} 看起来像明文密码"

    neo = services["neo4j"]
    assert neo["image"] == "neo4j:5.26" and neo["container_name"] == "gnk48-neo4j"
    assert sorted(neo["ports"]) == ["127.0.0.1:7474:7474", "127.0.0.1:7687:7687"], neo["ports"]
    env = neo["environment"]
    assert env["NEO4J_AUTH"].startswith("neo4j/${NEO4J_PASSWORD:?")
    assert env["NEO4J_server_memory_heap_initial__size"] == "256M"
    assert env["NEO4J_server_memory_heap_max__size"] == "512M"
    assert env["NEO4J_server_memory_pagecache_size"] == "256M"
    assert env["NEO4J_PLUGINS"] == '["apoc"]'
    assert env["NEO4J_dbms_security_procedures_unrestricted"] == "apoc.*"
    assert env["NEO4J_dbms_security_procedures_allowlist"] == "apoc.*"
    assert neo["mem_limit"] == "1536m"
    assert neo["healthcheck"]["start_period"] == "90s"
    assert neo["healthcheck"]["test"][:3] == ["CMD", "cypher-shell", "-u"], neo["healthcheck"]["test"]
    mounts = sorted(v.rsplit(":", 1)[1] for v in neo["volumes"])
    assert mounts == ["/data", "/logs", "/plugins"], mounts
    assert all("/neo4j/" in v for v in neo["volumes"]), neo["volumes"]

    my = services["mysql"]
    assert my["image"] == "mysql:8.4" and my["container_name"] == "gnk48-mysql"
    assert my["ports"] == ["127.0.0.1:8964:3306"], my["ports"]
    command = " ".join(my["command"]) if isinstance(my["command"], list) else str(my["command"])
    for opt in (
        "--character-set-server=utf8mb4",
        "--innodb-buffer-pool-size=256M",
        "--max-connections=50",
        "--performance-schema=OFF",
    ):
        assert opt in command, f"mysql 的 command 缺 {opt}"
    assert my["mem_limit"] == "1g"
    assert "./mysql-init:/docker-entrypoint-initdb.d:ro" in my["volumes"], my["volumes"]
    assert any(v.endswith("/mysql:/var/lib/mysql") and v.startswith("${GNK48_DATA_DIR") for v in my["volumes"]), my[
        "volumes"
    ]
    test = my["healthcheck"]["test"]
    assert test[0] == "CMD-SHELL" and "mysqladmin ping" in test[1] and "$$MYSQL_ROOT_PASSWORD" in test[1], test
    assert my["environment"]["MYSQL_DATABASE"].startswith("${MYSQL_DATABASE:-av_db}")


def _a1_with_text(text):
    """没有 PyYAML 时的文本断言（覆盖同样的要点，粒度粗一些）。"""
    assert re.search(r"(?m)^name:\s*gnk48\s*$", text)
    body = text.split("\nservices:\n", 1)[1]
    names = re.findall(r"(?m)^  ([A-Za-z0-9_-]+):\s*$", body)
    assert names == ["neo4j", "mysql"], names
    ports = re.findall(r'(?m)^\s*-\s*"([^"]*\d+:\d+)"\s*$', text)
    assert sorted(ports) == ["127.0.0.1:7474:7474", "127.0.0.1:7687:7687", "127.0.0.1:8964:3306"], ports
    for needle in (
        "image: neo4j:5.26",
        "container_name: gnk48-neo4j",
        "image: mysql:8.4",
        "container_name: gnk48-mysql",
        "mem_limit: 1536m",
        "mem_limit: 1g",
        "start_period: 90s",
        "restart: unless-stopped",
        "NEO4J_server_memory_heap_initial__size: 256M",
        "NEO4J_server_memory_heap_max__size: 512M",
        "NEO4J_server_memory_pagecache_size: 256M",
        "NEO4J_PLUGINS: '[\"apoc\"]'",
        "NEO4J_dbms_security_procedures_unrestricted: apoc.*",
        "NEO4J_dbms_security_procedures_allowlist: apoc.*",
        "--performance-schema=OFF",
        "--max-connections=50",
        "--character-set-server=utf8mb4",
        "./mysql-init:/docker-entrypoint-initdb.d:ro",
        "mysqladmin ping",
    ):
        assert needle in text, f"compose 里缺 {needle}"
    assert text.count("healthcheck:") == 2 and text.count("container_name:") == 2
    vols = re.findall(r"(?m)^\s*-\s*(\S+:\S+)\s*$", text)
    for v in vols:
        v = v.strip('"')
        if v.startswith("127.0.0.1") or v.startswith("--"):  # 端口与 mysql 的 command 选项
            continue
        assert v.endswith(":ro") or v.startswith("${GNK48_DATA_DIR"), f"数据卷 {v} 要放在 GNK48_DATA_DIR 下"
    for line in text.splitlines():
        m = re.match(r"^\s+(\w*(?:PASS|SECRET|TOKEN|AUTH)\w*):\s*(.+)$", line)
        if m and not line.lstrip().startswith("#"):
            assert "${" in m.group(2), f"{m.group(1)} 看起来像明文密码"


# ───────────────────────── A2 .env.example ─────────────────────────


def test_a2_env_example():
    text = _text(".env.example")
    values = {}
    for _, line in _code_lines(text):
        key, sep, value = line.partition("=")
        assert sep, f"不是 KEY=VALUE: {line!r}"
        values[key.strip()] = value.strip()
    assert set(values) == {
        "GNK48_DATA_DIR",
        "NEO4J_PASSWORD",
        "MYSQL_ROOT_PASSWORD",
        "MYSQL_DATABASE",
        "MYSQL_RO_USER",
        "MYSQL_RO_PASSWORD",
    }, sorted(values)
    assert values["GNK48_DATA_DIR"] == "/home/ubuntu/gnk48-data"
    assert values["MYSQL_DATABASE"] == "av_db" and values["MYSQL_RO_USER"] == "gnk48_ro"
    for key in ("NEO4J_PASSWORD", "MYSQL_ROOT_PASSWORD", "MYSQL_RO_PASSWORD"):
        assert values[key] == "", f"{key} 必须留空"
    assert "openssl rand -hex 24" in text
    assert "deploy/cloud/.env" in text and ".gitignore" in text
    assert "ALTER USER" in text, "要提醒 MYSQL_RO_* 只在首次初始化时生效"


# ───────────────────────── A3 systemd 单元 ─────────────────────────


def _parse_unit(text):
    sections, current = {}, None
    for _, line in _code_lines(text):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            current = s[1:-1]
            sections[current] = []
        else:
            key, sep, value = s.partition("=")
            assert sep and current, f"单元里不是 Key=Value: {line!r}"
            sections[current].append((key.strip(), value.strip()))
    return sections


def test_a3_unit():
    raw = _text("gnk48-bot.service")
    unit = _parse_unit(raw)
    assert list(unit) == ["Unit", "Service", "Install"], list(unit)

    def one(section, key):
        vals = [v for k, v in unit[section] if k == key]
        assert len(vals) == 1, f"[{section}] {key} 应恰好出现一次，实际 {vals}"
        return vals[0]

    assert one("Unit", "Description")
    assert one("Unit", "After") == "network-online.target docker.service"
    assert one("Unit", "Wants") == "network-online.target"
    assert one("Unit", "Requires") == "docker.service"
    assert one("Unit", "StartLimitIntervalSec") == "600"
    assert one("Unit", "StartLimitBurst") == "5"
    expected = {
        "Type": "simple",
        "User": "ubuntu",
        "WorkingDirectory": "/home/ubuntu/gnk48-agent",
        "ExecStartPre": "/bin/bash /home/ubuntu/gnk48-agent/deploy/cloud/wait_for_db.sh",
        "ExecStart": "/home/ubuntu/gnk48-agent/.venv/bin/python bot.py",
        "Restart": "on-failure",
        "RestartSec": "10",
        "TimeoutStartSec": "300",
        "TimeoutStopSec": "60",
        "MemoryMax": "5G",
        "NoNewPrivileges": "true",
        "PrivateTmp": "true",
    }
    for key, value in expected.items():
        assert one("Service", key) == value, f"[Service] {key} 应为 {value!r}，实际 {one('Service', key)!r}"
    assert [v for k, v in unit["Service"] if k == "Environment"] == ["PYTHONUNBUFFERED=1"], (
        "只允许一条 Environment，密钥不放在单元里"
    )
    assert one("Install", "WantedBy") == "multi-user.target"
    code = "\n".join(line for _, line in _code_lines(raw))  # 只看指令行：注释里可以解释“为什么不写 ProtectHome”
    for key in ("ProtectHome", "ProtectSystem"):
        assert key not in code, f"单元里不该写 {key}（代码与数据都在 /home/ubuntu 下）"
    assert "User=root" not in code
    assert not re.search(r"(?i)(password|secret|token|key)=", code), "单元里不放任何密钥"


# ───────────────────────── A4 脚本静态检查 ─────────────────────────

_FORBIDDEN = [
    (r"(?<![-\w])rm\s+-\S*[rR]", "rm -r / rm -rf"),
    (r"docker[ -]compose\s+down", "docker compose down"),
    (r"docker\s+volume", "docker volume"),
    (r"docker\s+system", "docker system"),
    (r"docker\s+rm\b", "docker rm"),
    (r"docker\s+rmi\b", "docker rmi"),
    (r"docker\s+kill\b", "docker kill"),
    (r"git\s+reset", "git reset"),
    (r"git\s+clean", "git clean"),
    (r"git\s+stash", "git stash"),
    (r"git\s+restore", "git restore"),
    (r"git\s+checkout\s+--\s", "git checkout -- <路径>（带路径的还原）"),
    (r"\bufw\b", "ufw"),
    (r"\biptables\b", "iptables"),
    (r"\bapt\b", "apt"),
    (r"\bapt-get\b", "apt-get"),
    (r"chmod\s+-R", "chmod -R"),
    (r"chown\s+-R", "chown -R"),
    (r"\bmkfs", "mkfs"),
    (r"\bdd\b", "dd"),
    (r"\b(curl|wget)\b[^|\n]*\|\s*(ba)?sh\b", "把 curl / wget 管道给 sh"),
]


def _find_bash():
    """真 bash：Windows 上 PATH 里的 bash 可能是 WSL 的启动器（System32），不能用它读本地路径。"""
    candidates = [shutil.which("bash")]
    for base in (
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramW6432"),
        r"C:\Program Files",
        r"D:\Program Files",
    ):
        if base:
            candidates.append(os.path.join(base, "Git", "bin", "bash.exe"))
    for cand in candidates:
        if not cand or not os.path.exists(cand) or "system32" in cand.lower().replace("/", "\\"):
            continue
        try:
            res = subprocess.run([cand, "--version"], capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            continue
        if res.returncode == 0:
            return cand
    return None


def _scan_sudo(rel, code_lines):
    for no, line in code_lines:
        unquoted = re.sub(r'"[^"]*"|\'[^\']*\'', '""', line)
        for m in re.finditer(r"\bsudo\b", unquoted):
            assert re.match(r"sudo\s+-n\s+systemctl\b", unquoted[m.start() :]), (
                f"{rel}:{no} sudo 只允许写成 sudo -n systemctl ...: {line.strip()}"
            )
        if re.search(r"\bsudo\b", line) and not re.search(r"\bsudo\b", unquoted):
            # 只出现在引号里：只有 echo / printf 打印给人看的提示可以这样写（不会被执行）
            assert re.search(r"(^|[;&|]\s*|\|\|\s*|&&\s*)\s*(echo|printf)\s", line), (
                f"{rel}:{no} 引号里的 sudo 只允许出现在 echo / printf 的提示文字里: {line.strip()}"
            )


def test_a4_script_static():
    bash = _find_bash()
    for rel in SHELL_SCRIPTS:
        data = (CLOUD / rel).read_bytes()
        assert b"\r" not in data, f"{rel} 含有 CR 字节（必须是 LF 行尾）"
        text = data.decode("utf-8")
        lines = text.splitlines()
        assert lines[0] == "#!/usr/bin/env bash", f"{rel} 首行必须是 #!/usr/bin/env bash，实际 {lines[0]!r}"
        code = _code_lines("\n".join(lines[1:]))
        assert code and code[0][1].strip() == "set -euo pipefail", f"{rel} 的第一条有效语句必须是 set -euo pipefail"
        code = _code_lines(text)
        for no, line in code:
            for pattern, label in _FORBIDDEN:
                assert not re.search(pattern, line), f"{rel}:{no} 含禁用写法 {label}: {line.strip()}"
        _scan_sudo(rel, code)
        rm_lines = [(no, line) for no, line in code if re.search(r"(?<![-\w])rm(?![-\w])", line)]
        if rel == "backup.sh":
            assert rm_lines, "backup.sh 的轮转要用 rm -f --"
            for no, line in rm_lines:
                assert re.match(r'\s*rm -f -- "[^"]*gnk48-storage-', line), (
                    f"backup.sh:{no} rm 只允许写成 rm -f -- 加 gnk48-storage- 开头的备份文件: {line.strip()}"
                )
        else:
            assert not rm_lines, f"{rel} 里不该有 rm: {rm_lines}"
        if bash:
            res = subprocess.run([bash, "-n"], input=data, capture_output=True, timeout=30)  # 从 stdin 读，避开路径转换
            assert res.returncode == 0, f"{rel} bash -n 失败: {res.stderr.decode('utf-8', 'replace')}"
    if not bash:
        print("    （没有可用的 bash，已跳过 bash -n；其余静态检查照常做）")


# ───────────────────────── A5 git 属性 ─────────────────────────


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60)


def test_a5_git_attributes():
    try:
        inside = _git("rev-parse", "--is-inside-work-tree")
    except (OSError, subprocess.SubprocessError) as e:
        raise Skip(f"没有可用的 git: {e}")
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        raise Skip("不在 git 工作树里")

    attrs = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    rules = {tuple(line.split()) for _, line in _code_lines(attrs)}
    for pattern in ("*.sh", "*.service", "deploy/cloud/**"):
        assert (pattern, "text", "eol=lf") in rules, f".gitattributes 缺 {pattern} text eol=lf"

    ignored = _git("check-ignore", "-q", "deploy/cloud/.env")
    assert ignored.returncode == 0, "deploy/cloud/.env 必须被 .gitignore 忽略"
    tracked_ok = _git("check-ignore", "-q", "deploy/cloud/.env.example")
    assert tracked_ok.returncode == 1, "deploy/cloud/.env.example 不能被忽略"

    listing = _git("ls-files", "-s", "--", *[f"deploy/cloud/{r}" for r in SHELL_SCRIPTS]).stdout.splitlines()
    modes = {line.split("\t", 1)[1]: line.split()[0] for line in listing}
    for rel in SHELL_SCRIPTS:
        path = f"deploy/cloud/{rel}"
        assert path in modes, f"{path} 还没有 git add"
        assert modes[path] == "100755", (
            f"{path} 在 git 里的模式是 {modes[path]}，应为 100755（git update-index --chmod=+x）"
        )

    eol = _git("ls-files", "--eol", "--", "deploy/cloud", ".gitattributes").stdout.splitlines()
    assert eol, "没有 git ls-files --eol 的输出"
    for line in eol:
        info = line.split("\t", 1)
        assert " i/lf " in info[0] + " " or info[0].split()[0] == "i/lf", f"索引里不是 LF: {line}"
        assert "w/lf" in info[0].split() or "w/none" in info[0].split(), f"工作区不是 LF: {line}"


# ───────────────────────── A6 脚本行为 ─────────────────────────


def _write_exec(path, body):
    Path(path).write_text(body, encoding="utf-8", newline="\n")
    os.chmod(path, 0o755)


class Sandbox:
    """临时的 origin 裸仓库 + 部署克隆 + 假命令。真实的 git / tar / bash 照常用，sudo / systemctl / uv / journalctl 是假的。"""

    def __init__(self, tmp, *, tar_fails=False):
        self.tmp = Path(tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.bin = self.tmp / "bin"
        self.log = self.tmp / "calls.log"
        self.state = self.tmp / "service.state"
        self.enabled = self.tmp / "service.enabled"
        self.data = self.tmp / "data"
        self.origin = self.tmp / "origin.git"
        self.work = self.tmp / "work"
        self.deploy = self.tmp / "gnk48-agent"
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.data.mkdir()
        self.bin.mkdir()
        self.real_git = shutil.which("git")
        self.real_tar = shutil.which("tar")
        self._make_fakes(tar_fails)
        self.env = dict(
            os.environ,
            PATH=str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
            GNK48_DATA_DIR=str(self.data),
            GNK48_FAKE_LOG=str(self.log),
            GNK48_FAKE_STATE=str(self.state),
            GNK48_FAKE_ENABLED=str(self.enabled),
            HOME=str(self.home),
            GIT_CONFIG_NOSYSTEM="1",
            GIT_TERMINAL_PROMPT="0",
            GIT_AUTHOR_NAME="t",
            GIT_AUTHOR_EMAIL="t@example.com",
            GIT_COMMITTER_NAME="t",
            GIT_COMMITTER_EMAIL="t@example.com",
        )
        self._make_repos()

    def _make_fakes(self, tar_fails):
        _write_exec(self.bin / "sudo", '#!/bin/sh\nif [ "$1" = "-n" ]; then shift; fi\nexec "$@"\n')
        _write_exec(
            self.bin / "systemctl",
            (
                "#!/bin/sh\n"
                'echo "systemctl $*" >> "$GNK48_FAKE_LOG"\n'
                'state=$(cat "$GNK48_FAKE_STATE" 2>/dev/null || echo inactive)\n'
                'case "$1" in\n'
                "  is-active)\n"
                '    if [ "$state" = "active" ]; then [ "$2" = "--quiet" ] || echo active; exit 0; fi\n'
                '    [ "$2" = "--quiet" ] || echo "$state"; exit 3 ;;\n'
                '  is-enabled) [ -f "$GNK48_FAKE_ENABLED" ] && exit 0; exit 1 ;;\n'
                '  start) echo active > "$GNK48_FAKE_STATE" ;;\n'
                '  stop) echo inactive > "$GNK48_FAKE_STATE" ;;\n'
                "esac\n"
                "exit 0\n"
            ),
        )
        _write_exec(self.bin / "uv", '#!/bin/sh\necho "uv $*" >> "$GNK48_FAKE_LOG"\nexit 0\n')
        _write_exec(
            self.bin / "journalctl",
            '#!/bin/sh\necho "journalctl $*" >> "$GNK48_FAKE_LOG"\necho "（假的日志行）"\nexit 0\n',
        )
        _write_exec(
            self.bin / "git",
            (
                "#!/bin/sh\n"
                'case "$1" in merge|checkout|fetch|reset) echo "git $*" >> "$GNK48_FAKE_LOG" ;; esac\n'
                f'exec "{self.real_git}" "$@"\n'
            ),
        )
        if tar_fails:
            _write_exec(
                self.bin / "tar",
                '#!/bin/sh\necho "tar $*" >> "$GNK48_FAKE_LOG"\necho "tar: simulated failure" >&2\nexit 1\n',
            )
        else:
            _write_exec(
                self.bin / "tar", f'#!/bin/sh\necho "tar $*" >> "$GNK48_FAKE_LOG"\nexec "{self.real_tar}" "$@"\n'
            )

    def git(self, cwd, *args):
        res = subprocess.run([self.real_git, *args], cwd=cwd, env=self.env, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, f"git {' '.join(args)} 失败: {res.stderr}"
        return res.stdout.strip()

    def _make_repos(self):
        self.git(self.tmp, "init", "-q", "--bare", "-b", "main", str(self.origin))
        self.git(self.tmp, "init", "-q", "-b", "main", str(self.work))
        (self.work / ".gitignore").write_text(".env\nstorage/\n.venv/\n", encoding="utf-8")
        (self.work / "version.txt").write_text("v1\n", encoding="utf-8")
        dest = self.work / "deploy" / "cloud"
        dest.mkdir(parents=True)
        for rel in ("update.sh", "rollback.sh", "backup.sh", "wait_for_db.sh", "gnk48-bot.service"):
            shutil.copy2(CLOUD / rel, dest / rel)
            if rel.endswith(".sh"):
                os.chmod(dest / rel, 0o755)
        self.git(self.work, "add", "-A")
        self.git(self.work, "commit", "-q", "-m", "v1")
        self.git(self.work, "remote", "add", "origin", str(self.origin))
        self.git(self.work, "push", "-q", "-u", "origin", "main")
        self.git(self.tmp, "clone", "-q", str(self.origin), str(self.deploy))
        (self.deploy / ".env").write_text("PLACEHOLDER=1\n", encoding="utf-8")
        storage = self.deploy / "storage"
        (storage / "browser_profile").mkdir(parents=True)
        (storage / "outbox_debug").mkdir()
        (storage / "gnk48_agent_collection.db" / "collections").mkdir(parents=True)
        (storage / "sessions.db").write_bytes(b"sessions" * 100)
        (storage / "schedules.db").write_bytes(b"schedules" * 100)
        (storage / "gnk48_agent_collection.db" / "collections" / "c1").write_bytes(b"lite" * 100)
        (storage / "browser_profile" / "cookie").write_bytes(b"secret-cookie")
        (storage / "outbox_debug" / "dump").write_bytes(b"debug")
        (storage / ".env").write_text("SHOULD_NOT_BE_BACKED_UP=1\n", encoding="utf-8")

    def commit_upstream(self, text, tag=None):
        (self.work / "version.txt").write_text(text + "\n", encoding="utf-8")
        self.git(self.work, "commit", "-q", "-a", "-m", text)
        if tag:
            self.git(self.work, "tag", tag)
        self.git(self.work, "push", "-q", "origin", "main", "--tags")
        return self.git(self.work, "rev-parse", "HEAD")

    def head(self):
        return self.git(self.deploy, "rev-parse", "HEAD")

    def on_branch(self):
        res = subprocess.run(
            [self.real_git, "symbolic-ref", "-q", "HEAD"], cwd=self.deploy, env=self.env, capture_output=True, text=True
        )
        return res.returncode == 0

    def run(self, script, *args, state="active", enabled=False, timeout=120):
        """在一个无关的工作目录里跑部署克隆里的脚本；返回 (退出码, 输出, 关心的调用记录)。"""
        self.state.write_text(state + "\n", encoding="utf-8")
        if enabled:
            self.enabled.write_text("", encoding="utf-8")
        elif self.enabled.exists():
            self.enabled.unlink()
        self.log.write_text("", encoding="utf-8")
        res = subprocess.run(
            ["bash", str(self.deploy / "deploy" / "cloud" / script), *args],
            cwd=self.tmp,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return res.returncode, res.stdout + res.stderr, self.calls()

    def calls(self):
        wanted = ("systemctl stop", "systemctl start", "tar ", "git merge", "git checkout", "uv sync")
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln.startswith(wanted)]

    def all_calls(self):
        return self.log.read_text(encoding="utf-8").splitlines()


def _assert_sequence(calls, prefixes, what):
    assert len(calls) == len(prefixes) and all(c.startswith(p) for c, p in zip(calls, prefixes)), (
        f"{what}: 调用顺序应为 {prefixes}，实际 {calls}"
    )


def _tree_digest(path):
    import hashlib

    digest = hashlib.sha256()
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            digest.update(str(p.relative_to(path)).encode("utf-8"))
            digest.update(p.read_bytes())
    return digest.hexdigest()


def test_a6_script_behavior():
    if sys.platform.startswith("win"):
        raise Skip("Windows 上没有 sudo / systemctl 的运行环境，A6 只在 Linux 或 macOS 上执行（真机验收也在 Linux 上）")
    if not shutil.which("bash") or not shutil.which("git") or not shutil.which("tar"):
        raise Skip("缺 bash / git / tar")

    if os.geteuid() == 0:
        # 以 root 跑测试时只能验证“脚本拒绝 root”
        with tempfile.TemporaryDirectory() as tmp:
            sb = Sandbox(tmp)
            for script in ("update.sh", "rollback.sh", "backup.sh"):
                rc, out, calls = sb.run(
                    script, "--yes" if script != "backup.sh" else "--keep", *([] if script != "backup.sh" else ["3"])
                )
                assert rc != 0 and "root" in out and sb.all_calls() == [], f"{script} 以 root 运行应被拒绝: {out}"
        raise Skip("当前以 root 运行：脚本按设计拒绝 root，只验证了拒绝；其余行为场景需要非 root 用户")

    with tempfile.TemporaryDirectory() as tmp:
        _a6_update_and_rollback(Sandbox(Path(tmp) / "s1"))
    with tempfile.TemporaryDirectory() as tmp:
        _a6_backup(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        _a6_wait_for_db(Path(tmp))


def _a6_update_and_rollback(sb):
    v1 = sb.head()
    storage_before = _tree_digest(sb.deploy / "storage")

    # 1. 工作区有未提交的改动：拒绝，一个 systemctl 都不调用
    (sb.deploy / "version.txt").write_text("dirty\n", encoding="utf-8")
    rc, out, calls = sb.run("update.sh", "--yes")
    assert rc != 0 and "未提交" in out, out
    assert not any(c.startswith("systemctl") for c in sb.all_calls()), f"拒绝时不该调用 systemctl: {sb.all_calls()}"
    assert (sb.deploy / "version.txt").read_text(encoding="utf-8") == "dirty\n", "脚本不该去动用户的改动"
    sb.git(sb.deploy, "checkout", "--", "version.txt")

    # 2. 已是最新：什么都不调用，退出 0
    rc, out, calls = sb.run("update.sh", "--yes")
    assert rc == 0 and "已是最新" in out, out
    assert sb.all_calls() == [c for c in sb.all_calls() if c.startswith("git fetch")], (
        f"已是最新时只该有 git fetch: {sb.all_calls()}"
    )

    # 3. 有新提交：按 stop、backup(tar)、merge、uv sync --locked、start 的顺序，last_good_commit 是旧 HEAD
    v2 = sb.commit_upstream("v2")
    rc, out, calls = sb.run("update.sh", "--yes")
    assert rc == 0, out
    _assert_sequence(
        calls,
        [
            "systemctl stop gnk48-bot",
            "tar ",
            "git merge --ff-only origin/main",
            "uv sync --locked",
            "systemctl start gnk48-bot",
        ],
        "update",
    )
    assert (sb.data / "last_good_commit").read_text(encoding="utf-8").strip() == v1
    assert sb.head() == v2 and sb.on_branch()
    assert len(list((sb.data / "backups").glob("gnk48-storage-*.tar.gz"))) == 1, "更新前应做一次备份"
    assert "journalctl -u gnk48-bot -n 20" in "\n".join(sb.all_calls()), "要打印最近 20 行日志"

    # 4. 服务原本没在跑也没 enable：更新代码，但不启动它
    v3 = sb.commit_upstream("v3")
    rc, out, calls = sb.run("update.sh", "--yes", state="inactive")
    assert rc == 0, out
    _assert_sequence(calls, ["tar ", "git merge --ff-only origin/main", "uv sync --locked"], "update（服务没在跑）")
    assert sb.head() == v3 and sb.state.read_text(encoding="utf-8").strip() == "inactive"
    assert "没在运行也没有 enable" in out, "不启动时要说明原因"
    # 没在跑但已经 enable：照常启动（enable 表示这台机器要它一直跑）
    sb.commit_upstream("v3b")
    rc, out, calls = sb.run("update.sh", "--yes", state="inactive", enabled=True)
    assert rc == 0, out
    assert calls[-1] == "systemctl start gnk48-bot" and not any(c.startswith("systemctl stop") for c in calls), calls
    v3 = sb.head()

    # 5. 目标是 tag：用 checkout --detach；之后再 update（默认目标）会先切回 main
    v4 = sb.commit_upstream("v4", tag="release-4")
    rc, out, calls = sb.run("update.sh", "--ref", "release-4", "--yes")
    assert rc == 0, out
    _assert_sequence(
        calls,
        ["systemctl stop gnk48-bot", "tar ", "git checkout --detach", "uv sync --locked", "systemctl start gnk48-bot"],
        "update --ref tag",
    )
    assert sb.head() == v4 and not sb.on_branch(), "tag 目标应是 detached HEAD"
    assert (sb.data / "last_good_commit").read_text(encoding="utf-8").strip() == v3
    v5 = sb.commit_upstream("v5")
    rc, out, calls = sb.run("update.sh", "--yes")
    assert rc == 0, out
    _assert_sequence(
        calls,
        [
            "git checkout main",
            "systemctl stop gnk48-bot",
            "tar ",
            "git merge --ff-only origin/main",
            "uv sync --locked",
            "systemctl start gnk48-bot",
        ],
        "update（detached 时先切回 main）",
    )
    assert sb.head() == v5 and sb.on_branch()
    assert (sb.data / "last_good_commit").read_text(encoding="utf-8").strip() == v3

    # 6. 回退：默认回到 last_good_commit，顺序 stop、checkout --detach、uv sync --locked、start；不动 storage
    rc, out, calls = sb.run("rollback.sh", "--yes")
    assert rc == 0, out
    _assert_sequence(
        calls,
        ["systemctl stop gnk48-bot", "git checkout --detach", "uv sync --locked", "systemctl start gnk48-bot"],
        "rollback",
    )
    assert sb.head() == v3 and not sb.on_branch()
    assert _tree_digest(sb.deploy / "storage") == storage_before, "rollback 不该动 storage/"
    assert "storage.bad-" in out and "tar -xzf" in out, "结尾要打印数据回退的手动步骤"
    # 指定提交
    rc, out, calls = sb.run("rollback.sh", v1, "--yes")
    assert rc == 0 and sb.head() == v1, out
    assert "回退后不启动它" not in out, "服务在运行时不该出现“不启动”的说明"
    # 服务没在跑、也没 enable：只回退代码，不 stop 也不 start（切换日之前别把 bot 拉起来），说明手动启动的办法，退出 0
    rc, out, calls = sb.run("rollback.sh", v3, "--yes", state="inactive")
    assert rc == 0, out
    _assert_sequence(calls, ["git checkout --detach", "uv sync --locked"], "rollback（服务没在跑也没 enable）")
    assert not any(c.startswith(("systemctl stop", "systemctl start")) for c in sb.all_calls()), (
        f"不该 stop 也不该 start: {sb.all_calls()}"
    )
    assert sb.head() == v3 and not sb.on_branch()
    assert sb.state.read_text(encoding="utf-8").strip() == "inactive", "服务应仍是 inactive"
    assert "回退后不启动它" in out and "sudo -n systemctl start gnk48-bot" in out, (
        f"要说明没启动以及手动启动的办法: {out}"
    )
    assert _tree_digest(sb.deploy / "storage") == storage_before, "rollback 不该动 storage/"
    # 服务没在跑、但已 enable：不 stop，但要 start，最终是 active（enable 表示这台机器要它一直跑）
    rc, out, calls = sb.run("rollback.sh", v2, "--yes", state="inactive", enabled=True)
    assert rc == 0, out
    _assert_sequence(
        calls,
        ["git checkout --detach", "uv sync --locked", "systemctl start gnk48-bot"],
        "rollback（没在跑但已 enable）",
    )
    assert not any(c.startswith("systemctl stop") for c in sb.all_calls()), f"没在跑就不该 stop: {sb.all_calls()}"
    assert sb.head() == v2 and sb.state.read_text(encoding="utf-8").strip() == "active", "应已启动并是 active"
    assert "回退后不启动它" not in out
    # 没记录又没给参数：报错，不调用 systemctl
    (sb.data / "last_good_commit").unlink()
    rc, out, calls = sb.run("rollback.sh", "--yes")
    assert rc != 0 and not any(c.startswith("systemctl") for c in sb.all_calls()), out
    # 不认识的提交：报错
    rc, out, calls = sb.run("rollback.sh", "deadbeefdeadbeef", "--yes")
    assert rc != 0 and not any(c.startswith("systemctl") for c in sb.all_calls()), out


def _a6_backup(base):
    sb = Sandbox(base / "b1")
    backups = sb.data / "backups"
    backups.mkdir()
    for name in (
        "gnk48-storage-20200101-000000.tar.gz",
        "gnk48-storage-20200102-000000.tar.gz",
        "gnk48-storage-20200103-000000.tar.gz",
    ):
        (backups / name).write_bytes(b"old")
    (backups / "gnk48-storage-20190101-000000.tar.gz.part").write_bytes(b"stale")
    (backups / "notes.txt").write_text("别的文件不能被轮转删掉\n", encoding="utf-8")

    # 服务在跑：先停后启；产出 tar.gz（权限 600、不含 browser_profile / outbox_debug / .env）；只留最新 2 个
    rc, out, calls = sb.run("backup.sh", "--keep", "2")
    assert rc == 0, out
    _assert_sequence(calls, ["systemctl stop gnk48-bot", "tar ", "systemctl start gnk48-bot"], "backup（服务在跑）")
    new = sorted(p for p in backups.glob("gnk48-storage-*.tar.gz") if not p.name.startswith("gnk48-storage-2020"))
    assert len(new) == 1, list(backups.iterdir())
    assert stat.S_IMODE(new[0].stat().st_mode) == 0o600, oct(new[0].stat().st_mode)
    with tarfile.open(new[0]) as tf:
        names = tf.getnames()
    assert any(n == "storage/sessions.db" for n in names) and any(n.endswith("collections/c1") for n in names), names
    for n in names:
        assert n.startswith("storage"), n
        assert "browser_profile" not in n and "outbox_debug" not in n and not n.endswith(".env"), f"备份里不该有 {n}"
    remaining = sorted(p.name for p in backups.iterdir())
    assert remaining == sorted([new[0].name, "gnk48-storage-20200103-000000.tar.gz", "notes.txt"]), (
        f"轮转后的目录内容不对: {remaining}"
    )
    assert str(new[0]) in out and "✅" in out, "最后要打印备份文件路径与大小"
    assert sb.state.read_text(encoding="utf-8").strip() == "active"

    # 服务没在跑：不碰它
    rc, out, calls = sb.run("backup.sh", "--keep", "5", state="inactive")
    assert rc == 0, out
    _assert_sequence(calls, ["tar "], "backup（服务没在跑）")

    # --dir
    other = base / "elsewhere"
    rc, out, calls = sb.run("backup.sh", "--dir", str(other), state="inactive")
    assert rc == 0 and len(list(other.glob("gnk48-storage-*.tar.gz"))) == 1, out

    # storage/ 不存在：报错，什么都不创建
    shutil.move(str(sb.deploy / "storage"), str(base / "storage.moved"))
    fresh = base / "fresh-data"
    sb.env["GNK48_DATA_DIR"] = str(fresh)
    rc, out, calls = sb.run("backup.sh")
    assert rc != 0 and not fresh.exists() and sb.calls() == [], out
    shutil.move(str(base / "storage.moved"), str(sb.deploy / "storage"))

    # 参数错误
    rc, out, calls = sb.run("backup.sh", "--keep", "0")
    assert rc != 0, out

    # 打包失败：退出码非 0，服务仍被重新启动，没有留下新的 .tar.gz
    bad = Sandbox(base / "b2", tar_fails=True)
    before = sorted(p.name for p in (bad.data / "backups").glob("*")) if (bad.data / "backups").exists() else []
    rc, out, calls = bad.run("backup.sh")
    assert rc != 0, out
    _assert_sequence(calls, ["systemctl stop gnk48-bot", "tar ", "systemctl start gnk48-bot"], "backup（打包失败）")
    assert bad.state.read_text(encoding="utf-8").strip() == "active", "打包失败后服务必须被重新启动"
    assert sorted(p.name for p in (bad.data / "backups").glob("*.tar.gz")) == [
        n for n in before if n.endswith(".tar.gz")
    ]


def _a6_wait_for_db(base):
    """wait_for_db.sh：真的开两个本地监听端口，试通 / 一端接受后立刻关闭 / 一端没监听 三种情形。"""
    script = CLOUD / "wait_for_db.sh"
    stop = threading.Event()
    sockets = []

    def serve(close_immediately, speak_first):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(5)
        s.settimeout(0.3)
        sockets.append(s)

        def loop():
            keep = []
            while not stop.is_set():
                try:
                    c, _ = s.accept()
                except OSError:
                    continue
                if close_immediately:
                    c.close()
                else:
                    if speak_first:
                        c.sendall(b"\n")
                    keep.append(c)

        threading.Thread(target=loop, daemon=True).start()
        return s.getsockname()[1]

    def run(neo, mysql, timeout):
        env = dict(
            os.environ,
            GNK48_WAIT_NEO4J_PORT=str(neo),
            GNK48_WAIT_MYSQL_PORT=str(mysql),
            GNK48_WAIT_TIMEOUT_SECONDS=str(timeout),
            GNK48_WAIT_INTERVAL_SECONDS="1",
        )
        return subprocess.run(["bash", str(script)], cwd=base, env=env, capture_output=True, text=True, timeout=60)

    try:
        bolt_like = serve(False, False)  # 连上后沉默（Bolt 等客户端先开口）
        mysql_like = serve(False, True)  # 连上后对端先说话（MySQL 握手）
        res = run(bolt_like, mysql_like, 10)
        assert res.returncode == 0 and "都已就绪" in res.stdout, res.stdout + res.stderr
        assert res.stderr == "", f"连接成功时 stderr 应为空: {res.stderr!r}"

        closer = serve(True, False)  # 端口被转发但后端没起：接受后立刻关闭
        res = run(bolt_like, closer, 2)
        assert (
            res.returncode == 1 and f"127.0.0.1:{closer}" in res.stdout and f"127.0.0.1:{bolt_like}" not in res.stdout
        ), res.stdout

        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        dead = probe.getsockname()[1]
        probe.close()
        res = run(dead, mysql_like, 2)
        assert res.returncode == 1 and f"127.0.0.1:{dead}" in res.stdout and "Neo4j" in res.stdout, res.stdout
        assert res.stderr == "", f"连接被拒时也不该有 stderr 噪音: {res.stderr!r}"
    finally:
        stop.set()
        time.sleep(0.4)
        for s in sockets:
            s.close()


# ───────────────────────── A7 运行手册 ─────────────────────────


def _sections(text):
    parts = re.split(r"(?m)^## (\d+)\. ", text)
    sections = {}
    for i in range(1, len(parts), 2):
        sections[int(parts[i])] = parts[i + 1]
    return sections


def test_a7_runbook():
    text = _text("README.md")
    sections = _sections(text)
    assert sorted(sections) == list(range(13)), f"运行手册应有 0 到 12 节，实际 {sorted(sections)}"
    for needle in (
        "backup.sh",
        "update.sh",
        "rollback.sh",
        "wait_for_db.sh",
        "01-readonly-user.sh",
        "rebuild_av_graph.py",
        "verify_cloud_data.py",
        "config --quiet",
        "rsync",
        "read -rs",
        "--no-compare",
        "checkpoints.db",
        "last_good_commit",
        "127.0.0.1",
        "main.py --rebuild",
        "MEMBER_WELCOME_TEXT",
    ):
        assert needle in text, f"运行手册里缺 {needle}"
    assert re.search(
        r"(?s)main\.py --rebuild.{0,60}(不要|禁止|永远不)|(不要|禁止|永远不).{0,60}main\.py --rebuild", text
    ), "要写明大鸡上永远不要运行 main.py --rebuild"
    for no, body in sections.items():
        if no != 9:
            assert "systemctl enable" not in body, f"systemctl enable 只能出现在第 9 节，第 {no} 节里也有"
    assert "systemctl enable" in sections[9], "第 9 节要有 systemctl enable"
    assert text.count("systemctl enable") == sections[9].count("systemctl enable")

    # 第 5 节：只有 Milvus Lite 目录那条 rsync 带 --delete（演练时大鸡上的 Lite 目录被 main.py 改过，传完必须和 Windows 侧完全一致），
    # data/、BM25 模型、SQLite 库那三条不能带（它们不能让目标端少文件）；Lite 那条仍要先 --dry-run
    rsync_cmds = [ln.strip() for ln in sections[5].splitlines() if ln.strip().startswith("rsync ")]
    assert len(rsync_cmds) == 4, f"第 5 节应有 4 条 rsync 命令，实际 {len(rsync_cmds)} 条: {rsync_cmds}"
    lite_cmds = [c for c in rsync_cmds if "gnk48_agent_collection.db/" in c]
    assert len(lite_cmds) == 1, f"第 5 节里 Milvus Lite 目录的 rsync 应恰好一条: {lite_cmds}"
    assert "--delete" in lite_cmds[0] and "--dry-run" in lite_cmds[0], (
        f"Lite 目录那条 rsync 要带 --delete 且保留 --dry-run: {lite_cmds[0]}"
    )
    for cmd in rsync_cmds:
        if cmd not in lite_cmds:
            assert "--delete" not in cmd, f"只有 Lite 目录那条 rsync 能带 --delete: {cmd}"
    assert "deleting" in sections[5], "第 5 节要提醒逐行看 dry-run 输出里以 deleting 开头的行"
    # 第 9 节第 3 步（切换日重传）也要用带 --delete 的写法，而不是“同第 5 步”的含糊指代
    step3 = re.search(r"(?m)^3\. (.*)$", sections[9])
    assert step3 and "--delete" in step3.group(1), "第 9 节第 3 步要写明 Lite 目录用 --delete"
    step3_block = re.search(r"(?ms)^3\. .*?(?=^4\. )", sections[9])
    assert step3_block, "第 9 节第 3 步后面应紧接着第 4 步"
    for needle in ("data/", "BM25", "5b"):
        assert needle in step3_block.group(0), (
            f"第 9 节第 3 步要覆盖 data/、两个 BM25 文件，并要求传完 Lite 马上做 5b，缺 {needle}"
        )

    # Windows 生成的 Lite 复制过来后，要先修 manifest.json 里的反斜杠路径（5b）：没修就打开会读出 0 条，还会清走数据文件。
    # 只断言稳定的关键词，不断言整句
    assert "### 5b." in sections[5], "第 5 节要有 5b 小节（修 Lite 的路径）"
    assert "scripts/fix_lite_paths.py" in sections[5] and "cp -a" in sections[5], (
        "5b 要用 fix_lite_paths.py，并先用 cp -a 做还原点"
    )
    assert "--backup-dir" in sections[5] and "--write" in sections[5], "5b 要先预演，再带 --backup-dir 与 --write 写入"
    assert "rsync --version" in sections[1], "第 1 节要检查 rsync（Ubuntu Minimal 默认没有）"
    assert "unified-monitoring-agent" in sections[8], (
        "第 8 节要说明 OCI 镜像上 systemd-analyze verify 多出来的提示与本项目无关"
    )
    assert "任何会打开它" in sections[0] and "5b" in sections[0], (
        "第 0 节要有“5b 之前任何会打开 Lite 的东西都不能运行”的规则"
    )
    assert "5b" in sections[6] and "5b" in sections[7], "第 6、7 节开头要先确认 5b 做完"
    for no in (6, 12):
        assert "manifest references missing data file" in sections[no], (
            f"第 {no} 节的表里要有 manifest references missing data file 这一行"
        )
    assert "拷回 Windows" in sections[10], "第 10 节要说明大鸡上修过路径的 Lite 不能拷回 Windows"

    allowed_missing = {"deploy/cloud/.env"}  # 运维自己从 .env.example 复制出来的（被 git 忽略）
    for ref in set(re.findall(r"(?:deploy/cloud|scripts)/[A-Za-z0-9_./-]*[A-Za-z0-9_/]", text)):
        if ref in allowed_missing:
            continue
        assert (ROOT / ref).exists(), f"运行手册里引用的路径不存在: {ref}"


# ───────────────────────── A8 泄密与文件集 ─────────────────────────

_LEAK_PATTERNS = [
    (r"AIza", "Google API key 前缀"),
    (r"\bsk-[A-Za-z0-9_-]{16,}", "sk- 开头的长串"),
    (r"-----BEGIN", "私钥 / 证书块"),
    (r"\b[0-9a-fA-F]{32,}\b", "连续 32 位以上的十六进制串"),
]


def test_a8_leaks_and_fileset():
    actual = set()
    for p in CLOUD.rglob("*"):
        if p.is_file():
            rel = p.relative_to(CLOUD).as_posix()
            if rel == ".env":  # 运维自己放的，被 git 忽略
                continue
            actual.add(rel)
    assert actual == EXPECTED_FILES, (
        f"deploy/cloud/ 下的文件集合不对: 多了 {sorted(actual - EXPECTED_FILES)}，少了 {sorted(EXPECTED_FILES - actual)}"
    )

    # 本测试文件自己不扫：它里面写着这些检测用的模式
    scanned = [CLOUD / rel for rel in sorted(actual)] + [ROOT / ".gitattributes"]
    for path in scanned:
        text = path.read_text(encoding="utf-8")
        name = path.relative_to(ROOT).as_posix()
        for pattern, label in _LEAK_PATTERNS:
            m = re.search(pattern, text)
            assert not m, f"{name} 里有{label}: {m.group(0)[:20]!r}"
        for m in re.finditer(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
            assert m.group(0) in ("127.0.0.1", "0.0.0.0"), (
                f"{name} 里有 127.0.0.1 / 0.0.0.0 以外的 IPv4 地址: {m.group(0)}"
            )


SCENARIOS = [
    ("A1 compose", test_a1_compose),
    ("A2 .env.example", test_a2_env_example),
    ("A3 systemd 单元", test_a3_unit),
    ("A4 脚本静态检查", test_a4_script_static),
    ("A5 git 属性", test_a5_git_attributes),
    ("A6 脚本行为", test_a6_script_behavior),
    ("A7 运行手册", test_a7_runbook),
    ("A8 泄密与文件集", test_a8_leaks_and_fileset),
]


def main():
    print("=" * 70)
    print("开始运行云主机部署资产离线冒烟测试...")
    if not USE_YAML:
        print("（没有可用的 PyYAML 或设置了 SMOKE_CLOUD_ASSETS_NO_YAML：A1 走文本断言分支）")
    print("=" * 70)
    passed = failed = skipped = 0
    for name, fn in SCENARIOS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Skip as e:
            print(f"  [SKIP] {name}: {e}")
            skipped += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()
            failed += 1
    print("=" * 70)
    print(f"测试结果汇总: PASS: {passed}/{len(SCENARIOS)}, SKIP: {skipped}, FAIL: {failed}/{len(SCENARIOS)}")
    print("=" * 70)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
