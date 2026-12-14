"""Milvus Lite 目录里 manifest.json 的路径扫描与修复 (所在层: L1，只用标准库)

Windows 上生成的 Milvus Lite 目录，每个集合的 manifest.json 里，数据文件清单（partitions.<分区>.data_files 等）写的是
反斜杠路径，例如 data\\data_000001_000165.parquet。整个目录复制到 Linux 之后，这些路径解析不到文件：
Lite 报 manifest references missing data file，所有集合读出 0 行；而且它启动时的恢复流程会把 partitions 下的
data、delta、indexes 文件当成孤儿文件清走（Linux 上用 pymilvus 3.0.0 / milvus-lite 3.0 实测：打开一次，12 个文件全没了）。
所以没修复的目录在 Linux 上不能被任何进程打开。

三个入口：
  scan_lite_dir  只读扫描：逐个 manifest.json 列出要转换的路径，以及各种问题
  find_unfixed   很轻的判断：哪些 manifest.json 还带着反斜杠路径（get_client 的守卫与校验脚本用）
  apply_fixes    先备份，再把路径字符串里的反斜杠换成斜杠，用 os.replace 原子替换；不会删除任何文件

只处理名叫 manifest.json 的文件；只替换整个 JSON 字符串（不对全文做子串替换），换行风格与其余字节原样保留。
任何一个 manifest 有问题就整批都不写。
"""

import json
import os
import re
import shutil
import stat
from dataclasses import dataclass, field

MANIFEST_NAME = "manifest.json"
_PATH_PATTERN = re.compile(r"[\w.\-/\\]+")                 # 整体只含字母数字下划线点减号斜杠反斜杠的字符串才算“路径”
_STRING_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)  # JSON 文本里的一个字符串字面量（含两侧引号）
_TEMP_SUFFIX = ".fixing"

# 守卫与校验脚本共用的说明；措辞与手册第 5b 节一致
_WHY = "在 Linux 上打开会读出 0 条，而且 Lite 的恢复流程会把分区目录下的数据文件当成孤儿文件清走"


class LiteManifestError(RuntimeError):
    """Milvus Lite 目录的 manifest 有问题，或者不该在这个状态下打开。converted 是已经转换完的相对路径（拒绝写入时为空）。"""

    def __init__(self, message, converted=()):
        super().__init__(message)
        self.converted = list(converted)


def host_is_windows() -> bool:
    """当前是不是 Windows 主机。单独成函数，测试里可以替换。"""
    return os.name == "nt"


@dataclass
class ManifestReport:
    path: str                                              # 绝对路径
    rel: str                                               # 相对 Lite 目录，统一用斜杠
    collection: str                                        # manifest 所在目录名，也就是集合名
    error: str = ""                                        # 读不了或不是合法 JSON 时的说明；此时其余字段都是空的
    to_convert: list = field(default_factory=list)         # [(原字符串, 分区名或 None)]，每个 JSON 值一项
    missing: list = field(default_factory=list)            # 转换后找不到文件的原字符串
    unwritable: list = field(default_factory=list)         # 原文里没法原样转换的原字符串
    others: list = field(default_factory=list)             # 其它含反斜杠的字符串（带盘符、带空格等；字典的键含反斜杠也算）
    text: str = ""                                         # 扫描时读到的原文
    new_text: str = ""                                     # 转换后的全文（没有问题且有要转换的才有）

    @property
    def problem_count(self) -> int:
        return (1 if self.error else 0) + len(self.missing) + len(self.unwritable) + len(self.others)

    @property
    def has_problem(self) -> bool:
        return self.problem_count > 0

    @property
    def needs_fix(self) -> bool:
        return bool(self.to_convert)


def _to_slashes(value: str) -> str:
    return value.replace("\\", "/")


def _is_path(value: str) -> bool:
    return _PATH_PATTERN.fullmatch(value) is not None


def _collect(node, partition, paths, others):
    """递归收集含反斜杠的字符串值：整体像路径的进 paths（连同所在分区），其它进 others；字典的键含反斜杠也算其它。"""
    if isinstance(node, str):
        if "\\" in node:
            if _is_path(node):
                paths.append((node, partition))
            else:
                others.append(node)
    elif isinstance(node, list):
        for item in node:
            _collect(item, partition, paths, others)
    elif isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and "\\" in key:
                others.append(key)
            _collect(value, partition, paths, others)


def _collect_top(data):
    """顶层 partitions.<分区名> 之下的字符串带上分区名，其余的分区是 None。返回 (paths, others)。"""
    paths, others = [], []
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(key, str) and "\\" in key:
                others.append(key)
            if key == "partitions" and isinstance(value, dict):
                for name, body in value.items():
                    if isinstance(name, str) and "\\" in name:
                        others.append(name)
                    _collect(body, name, paths, others)
            else:
                _collect(value, None, paths, others)
    else:
        _collect(data, None, paths, others)
    return paths, others


def _exists_under(base: str, converted: str) -> bool:
    """converted 是斜杠写法的相对路径，必须落在 base 之下并且真实存在；绝对路径、带 .. 的一律当作找不到。"""
    if converted.startswith("/"):
        return False
    parts = [p for p in converted.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        return False
    return os.path.exists(os.path.join(base, *parts))


def _convert_values(node, targets):
    """按 targets 把解析后的结构里的字符串值换掉（键不动），用来核对改写后的全文。"""
    if isinstance(node, str):
        return targets.get(node, node)
    if isinstance(node, list):
        return [_convert_values(item, targets) for item in node]
    if isinstance(node, dict):
        return {key: _convert_values(value, targets) for key, value in node.items()}
    return node


def _rewrite_text(text, targets):
    """把原文里“解析后等于 targets 的某个键”的 JSON 字符串整体换成斜杠写法，其余字节一个不动。

    只在字符串字面量的粒度上替换：字面量里每个转义的反斜杠（两个字符）换成一个斜杠，换完再解析一遍核对；
    原文用了别的写法（比如 \\u005c）导致换不对的，不替换，记入 failed。
    返回 (新全文, 成功换过的字符串集合, 没法原样转换的字符串集合)。"""
    done, failed = set(), set()

    def swap(match):
        token = match.group(0)
        try:
            value = json.loads(token)
        except ValueError:
            return token
        expected = targets.get(value)
        if expected is None:
            return token
        new_token = token.replace("\\\\", "/")
        try:
            same = json.loads(new_token) == expected
        except ValueError:
            same = False
        if same:
            done.add(value)
            return new_token
        failed.add(value)
        return token

    return _STRING_TOKEN.sub(swap, text), done, failed


def _read_text(path):
    with open(path, encoding="utf-8", newline="") as f:         # 逐字读入，不做换行转换
        return f.read()


def _relative(lite_dir, path):
    return os.path.relpath(path, lite_dir).replace(os.sep, "/")


def _manifest_paths(lite_dir):
    found = []
    for root, _dirs, files in os.walk(lite_dir):
        if MANIFEST_NAME in files:
            found.append(os.path.join(root, MANIFEST_NAME))
    return sorted(found)


def _scan_manifest(lite_dir, path):
    manifest_dir = os.path.dirname(path)
    report = ManifestReport(path=path, rel=_relative(lite_dir, path), collection=os.path.basename(manifest_dir))
    try:
        report.text = _read_text(path)
    except (OSError, UnicodeDecodeError) as e:
        report.error = f"读不了（{type(e).__name__}）"
        return report
    try:
        data = json.loads(report.text)
    except (ValueError, RecursionError):
        report.error = "不是合法的 JSON"
        return report

    paths, report.others = _collect_top(data)
    report.to_convert = paths
    for value, partition in paths:
        base = manifest_dir if partition is None else os.path.join(manifest_dir, "partitions", partition)
        if not _exists_under(base, _to_slashes(value)):
            report.missing.append(value)
    if paths:
        targets = {value: _to_slashes(value) for value, _ in paths}
        new_text, done, failed = _rewrite_text(report.text, targets)
        bad = failed | (set(targets) - done)
        report.unwritable = [value for value, _ in paths if value in bad]
        if not report.unwritable:
            try:
                same = json.loads(new_text) == _convert_values(data, targets)
            except (ValueError, RecursionError):
                same = False
            if same:
                report.new_text = new_text
            else:
                report.error = "转换后的内容与预期不一致"
    return report


def scan_lite_dir(lite_dir):
    """只读扫描：<lite_dir> 下每个名叫 manifest.json 的文件一份 ManifestReport（按路径排序）；目录不存在返回空。不抛异常。"""
    if not os.path.isdir(lite_dir):
        return []
    return [_scan_manifest(lite_dir, path) for path in _manifest_paths(lite_dir)]


def find_unfixed(lite_dir):
    """还带着反斜杠“路径”的 manifest.json：返回 [(相对路径, 集合名)]。不检查文件存不存在；目录不存在返回空；不抛异常。

    很轻：文本里没有反斜杠的文件不用解析（JSON 里要解析出反斜杠，原文里一定有）。读不了、不是合法 JSON 的不算，
    那种文件 Lite 自己会报错。"""
    unfixed = []
    if not os.path.isdir(lite_dir):
        return unfixed
    for path in _manifest_paths(lite_dir):
        try:
            text = _read_text(path)
            if "\\" not in text:
                continue
            paths, _others = _collect_top(json.loads(text))
        except (OSError, ValueError, RecursionError):
            continue
        if paths:
            unfixed.append((_relative(lite_dir, path), os.path.basename(os.path.dirname(path))))
    return unfixed


def unfixed_message(unfixed) -> str:
    """守卫与校验脚本共用的一句话（单行）：有几个集合、原因、怎么办。"""
    names = []
    for _rel, collection in unfixed:
        if collection not in names:
            names.append(collection)
    return (f"Milvus Lite 目录里有 {len(names)} 个集合的 manifest.json 还带着 Windows 的反斜杠路径（{'、'.join(names)}）：{_WHY}。"
            "先运行 uv run python scripts/fix_lite_paths.py 预演，确认无误后加 --backup-dir 与 --write，见 deploy/cloud/README.md 第 5 节（5b）。")


def _replace_atomically(path, new_text):
    """写同目录的临时文件（保留原文件的权限位，换行风格不变），再用 os.replace 原子替换。"""
    mode = stat.S_IMODE(os.stat(path).st_mode)
    temp = path + _TEMP_SUFFIX
    with open(temp, "w", encoding="utf-8", newline="") as f:
        f.write(new_text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(temp, mode)
    os.replace(temp, path)


def _read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def apply_fixes(lite_dir, backup_dir, reports=None):
    """修复：返回已转换的 manifest 相对路径列表。重复运行是幂等的（没有要转换的就什么都不做）。

    拒绝（抛 LiteManifestError）时什么都没写、没建备份目录：
      - 任何一个 manifest 有问题（读不了、不是合法 JSON、转换后找不到文件、原文里没法原样转换、其它含反斜杠的字符串）
      - 备份目录在 Lite 目录里面，或者备份目标已存在（不覆盖旧备份）
      - 扫描之后原文件又变了
    通过之后：先把所有要改的原文件按相对路径复制到备份目录（保留内容与时间戳，复制完逐字节核对），再逐个原子替换，
    最后重新扫描核对。reports 是刚扫描过的结果，不给就现扫。"""
    if reports is None:
        reports = scan_lite_dir(lite_dir)
    bad = [r for r in reports if r.has_problem]
    if bad:
        shown = "、".join(r.rel for r in bad[:5])
        raise LiteManifestError(f"{len(bad)} 个 manifest.json 有问题，整批都没有写（{shown}）")
    todo = [r for r in reports if r.needs_fix]
    if not todo:
        return []

    lite_real = os.path.normcase(os.path.realpath(lite_dir))
    backup_real = os.path.normcase(os.path.realpath(backup_dir))
    if backup_real == lite_real or backup_real.startswith(lite_real + os.sep):
        raise LiteManifestError("备份目录不能放在 Lite 目录里面（里面的备份会被当成没修的 manifest）")
    backups = []
    for report in todo:
        target = os.path.join(backup_dir, *report.rel.split("/"))
        if os.path.lexists(target):
            raise LiteManifestError(f"备份目标已存在，不覆盖旧备份: {report.rel}")
        try:
            unchanged = _read_text(report.path) == report.text
        except (OSError, UnicodeDecodeError):
            unchanged = False
        if not unchanged:
            raise LiteManifestError(f"扫描之后 {report.rel} 又变了，先确认没有进程在用 Lite，再重新预演")
        backups.append(target)

    for report, target in zip(todo, backups, strict=True):
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(report.path, target)
            same = _read_bytes(report.path) == _read_bytes(target)
        except OSError as e:
            raise LiteManifestError(f"备份 {report.rel} 失败（{type(e).__name__}），原文件都没有改") from None
        if not same:
            raise LiteManifestError(f"备份与原文件不一致: {report.rel}，原文件都没有改")

    converted = []
    for report in todo:
        try:
            _replace_atomically(report.path, report.new_text)
        except OSError as e:
            raise LiteManifestError(f"写入 {report.rel} 失败（{type(e).__name__}）；备份在 {backup_dir}", converted) from None
        converted.append(report.rel)

    for report in todo:
        after = _scan_manifest(lite_dir, report.path)
        if after.has_problem or after.needs_fix:
            raise LiteManifestError(f"转换后复核没通过: {report.rel}；备份在 {backup_dir}", converted)
    return converted
