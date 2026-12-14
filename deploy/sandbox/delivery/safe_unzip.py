#!/usr/bin/env python3
"""安全解压 .zip（用户上传的压缩包先用它解开，再逐个文件处理）。

用法：python /opt/delivery/safe_unzip.py ARCHIVE.zip [-d DIR] [--max-files 200] [--max-mb 200]
      -d 默认是 /work/tmp/<压缩包名>（已存在且非空时自动加 _2、_3 后缀）；解出来的文件不会自动交付，是中间产物。

防护：
- 拒绝路径穿越（绝对路径、..、盘符、反斜杠分隔）与符号链接 / 特殊文件条目，列入 skipped 并写明原因；
- 加密条目整体优雅失败（退出码 3）；不递归解压嵌套的 zip；
- 过滤 __MACOSX/、.DS_Store、Thumbs.db、~$* 这些系统垃圾；
- 限制：文件数 ≤ --max-files，解压总字节 ≤ --max-mb，单文件 ≤ 100 MiB；按实际写出的字节流式计数，不信任压缩包头里的 file_size；
  压缩比只对“解压后超过 10 MiB 的单个文件”检查（> 200:1 按炸弹拒绝），免得高度重复的小 CSV / JSON / SQL 被误杀；
- 文件名乱码修复：条目没有 UTF-8 标志位时 Python 按 cp437 解码，这里先试按 UTF-8、再试按 GBK 还原（要能无损往返，GBK 还要含汉字）。
成功时 stdout 只有一行 JSON：{"ok": true, "dir", "outputs": [{"path", "bytes"}], "file_count", "total_bytes", "skipped", "filtered", "fixed_names", "warnings"}；
失败时 {"ok": false, "error": "中文说明"} 加非零退出码（3 = 加密）。
"""

import argparse
import json
import os
import re
import shutil
import stat
import sys
import zipfile
import zlib

# ── 各脚本共用的一小段：脚本要单独随镜像分发，所以刻意在每个文件里各放一份（改动时 4 个脚本同步）──
TMP_DIR = os.environ.get("DELIVERY_TMP_DIR", "/work/tmp")
MAX_LIST = 50


class ToolError(Exception):
    """可预期的失败：message 是给模型看的中文说明，code 是退出码。"""

    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def cap_list(items, limit=MAX_LIST):
    """stdout 会被截断到约 8000 字符：列表超过 limit 项只留前 limit 项，并返回一句说明（没超则为 None）。"""
    if len(items) <= limit:
        return list(items), None
    return list(items[:limit]), f"共 {len(items)} 项，只列出前 {limit} 项"


# ── 限制 ──
MIB = 1024 * 1024
DEFAULT_MAX_FILES = 200
DEFAULT_MAX_MB = 200
MAX_SINGLE_BYTES = 100 * MIB  # 单个文件解压后的上限
RATIO_CHECK_MIN_BYTES = 10 * MIB  # 单个文件解压后超过它才检查压缩比
MAX_RATIO = 200
CHUNK = 64 * 1024
EXIT_ENCRYPTED = 3

_JUNK_NAMES = {".ds_store", "thumbs.db"}
_CJK_RE = re.compile(r"[一-鿿]")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class _Abort(Exception):
    """解压中途触到上限：整次解压作废。"""


def fix_name(info):
    """返回 (条目名, 是否做了乱码修复)。没有 UTF-8 标志位的名字 Python 按 cp437 解码过，这里还原：
    先试 UTF-8（结构性强，GBK 字节偶然凑成合法 UTF-8 的概率极低）；UTF-8 字节也常常能被 GBK 严格解码成别的汉字，
    所以 GBK 必须排在后面，并且要求解出来含汉字。"""
    name = info.filename
    if info.flag_bits & 0x800:
        return name, False
    try:
        raw = name.encode("cp437")
    except UnicodeEncodeError:
        return name, False
    try:
        as_utf8 = raw.decode("utf-8")
    except UnicodeDecodeError:
        as_utf8 = None
    if as_utf8 is not None and as_utf8 != name:
        return as_utf8, True
    try:
        as_gbk = raw.decode("gbk")
    except UnicodeDecodeError:
        as_gbk = None
    if as_gbk is not None and as_gbk != name and _CJK_RE.search(as_gbk) and as_gbk.encode("gbk") == raw:
        return as_gbk, True
    return name, False


def is_junk(name):
    parts = [p for p in name.split("/") if p]
    if not parts:
        return False
    last = parts[-1]
    return "__MACOSX" in parts or last.lower() in _JUNK_NAMES or last.startswith("~$")


def unsafe_reason(name):
    """条目名不能安全地落盘时返回原因，否则 None。"""
    if any(ord(c) < 32 for c in name):
        return "文件名含控制字符"
    if "\\" in name:
        return "路径含反斜杠"
    if name.startswith("/"):
        return "绝对路径"
    if _DRIVE_RE.match(name):
        return "路径含盘符"
    if ".." in name.split("/"):
        return "路径含 .."
    return None


def special_reason(info):
    """符号链接与设备等特殊条目（unix 权限位在 external_attr 的高 16 位）。"""
    mode = info.external_attr >> 16
    if mode and stat.S_IFMT(mode):
        if stat.S_ISLNK(mode):
            return "符号链接"
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            return "特殊文件"
    return None


def _pick_dir(requested, stem):
    if requested:
        if os.path.exists(requested) and not os.path.isdir(requested):
            raise ToolError(f"目标 {requested} 已存在并且不是目录。")
        return requested
    base = os.path.join(TMP_DIR, stem)
    candidate, number = base, 1
    while os.path.exists(candidate) and (not os.path.isdir(candidate) or os.listdir(candidate)):
        number += 1
        candidate = f"{base}_{number}"
        if number > 99:
            raise ToolError(f"{base} 一族的目录太多了，请用 -d 指定一个新目录。")
    return candidate


def extract(zf, plan, root, max_total, skipped):
    """按计划逐个写出；返回 [(相对路径, 字节数)]。触到上限抛 _Abort（调用方负责清理）。"""
    root_real = os.path.realpath(root)
    total, written_files = 0, []
    for info, rel in plan:
        dest = os.path.join(root, *rel.split("/"))
        real = os.path.realpath(dest)
        if real != root_real and not real.startswith(root_real + os.sep):
            skipped.append({"name": rel[:120], "reason": "目标路径越出解压目录"})
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        written = 0
        try:
            with zf.open(info) as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    total += len(chunk)
                    if written > MAX_SINGLE_BYTES:
                        raise _Abort(f"{rel[:80]} 解压后超过单文件上限 {MAX_SINGLE_BYTES // MIB} MiB")
                    if total > max_total:
                        raise _Abort(f"解压总量超过上限 {max_total // MIB} MiB")
                    if written > RATIO_CHECK_MIN_BYTES and written > MAX_RATIO * max(1, info.compress_size):
                        raise _Abort(f"{rel[:80]} 的压缩比超过 {MAX_RATIO}:1，疑似压缩炸弹")
                    dst.write(chunk)
        except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as e:
            try:
                os.unlink(dest)
            except OSError:
                pass
            total -= written
            skipped.append({"name": rel[:120], "reason": f"数据损坏（{type(e).__name__}）"})
            continue
        written_files.append((rel, written))
    return written_files, total


def run(argv=None):
    parser = argparse.ArgumentParser(description="安全解压 zip：防路径穿越 / 符号链接 / 压缩炸弹，修复中文文件名乱码。")
    parser.add_argument("archive")
    parser.add_argument("-d", "--dir", default=None, help="解压到这个目录（默认 /work/tmp/<压缩包名>）")
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--max-mb", type=int, default=DEFAULT_MAX_MB, help="解压总字节上限（MiB）")
    args = parser.parse_args(argv)

    if args.max_files < 1 or args.max_mb < 1:
        raise ToolError("--max-files 与 --max-mb 都要大于 0")
    if not os.path.isfile(args.archive):
        raise ToolError(f"找不到文件：{args.archive}")
    try:
        zf = zipfile.ZipFile(args.archive)
    except zipfile.BadZipFile:
        raise ToolError("不是有效的 zip 文件（本工具只支持 .zip，不支持 rar / 7z / tar）。")

    with zf:
        infos = zf.infolist()
        if any(i.flag_bits & 0x1 for i in infos if not i.is_dir()):
            raise ToolError("压缩包已加密，需要密码；本工具不支持输入密码。", EXIT_ENCRYPTED)

        plan, skipped, filtered, fixed, seen = [], [], 0, 0, set()
        for info in infos:
            name, was_fixed = fix_name(info)
            if name.endswith("/"):
                continue  # 目录条目：文件落盘时会自己建目录
            if is_junk(name):
                filtered += 1
                continue
            reason = unsafe_reason(name) or special_reason(info)
            if reason:
                skipped.append({"name": name[:120], "reason": reason})
                continue
            rel = "/".join(p for p in name.split("/") if p not in ("", "."))
            if not rel:
                continue
            if rel in seen:
                skipped.append({"name": rel[:120], "reason": "重名（保留先出现的）"})
                continue
            seen.add(rel)
            plan.append((info, rel))
            fixed += 1 if was_fixed else 0
        if len(plan) > args.max_files:
            raise ToolError(
                f"压缩包里有 {len(plan)} 个文件，超过上限 {args.max_files}；请让用户拆分后再发，或把 --max-files 调大。"
            )

        stem = (
            re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", os.path.splitext(os.path.basename(args.archive))[0]).strip(" .")
            or "archive"
        )
        root = _pick_dir(args.dir, stem)
        created = not os.path.exists(root)
        os.makedirs(root, exist_ok=True)
        try:
            written_files, total = extract(zf, plan, root, args.max_mb * MIB, skipped)
        except _Abort as e:
            if created:
                shutil.rmtree(root, ignore_errors=True)
            raise ToolError(f"已中止解压：{e}。")

    warnings = []
    if not written_files:
        warnings.append("没有解出任何文件")
    outputs = [{"path": os.path.join(root, *rel.split("/")), "bytes": size} for rel, size in written_files]
    listed, note = cap_list(outputs)
    shown_skipped, skipped_note = cap_list(skipped)
    result = {
        "ok": True,
        "dir": root,
        "outputs": listed,
        "file_count": len(outputs),
        "total_bytes": total,
        "skipped": shown_skipped,
        "filtered": filtered,
        "fixed_names": fixed,
        "warnings": warnings,
    }
    if note:
        result["outputs_note"] = note
    if skipped_note:
        result["skipped_note"] = skipped_note
    emit(result)
    return 0


def main(argv=None):
    try:
        return run(argv)
    except ToolError as e:
        emit({"ok": False, "error": str(e)})
        return e.code
    except Exception as e:  # 兜底：别把堆栈甩给模型
        emit({"ok": False, "error": f"处理失败：{type(e).__name__}: {e}"})
        return 1


if __name__ == "__main__":
    sys.exit(main())
