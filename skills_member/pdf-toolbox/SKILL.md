---
name: pdf-toolbox
description: 在云端沙箱里处理 PDF 时使用：合并、拆分、抽页、删页、旋转、加文字水印（支持中文）、压缩、转逐页图片、转 Markdown，以及查看页数、是否加密、是否像扫描件。涉及用户上传的 PDF 或要产出 PDF 加工结果时先读本技能；从 Markdown 生成 PDF 文档用 file-delivery 的 mdconv。
---

# PDF 工具箱

用法：`python /opt/delivery/pdftool.py <子命令> ...`，各子命令的参数用 `<子命令> --help` 查看。用户上传的 PDF 在 `/work/uploads/` 下，不要改原文件。

## 页码范围
页码从 1 起：`1-3,5,8-`（8 到最后一页）、`-4`（前 4 页）、`7`（单页）。中文逗号、顿号、“到”“至”也认。越界会报合法范围，按提示改。

## 子命令速查
所有会产生 PDF 的子命令都带 `--out-dir`（默认 `/work/outputs`）与 `--name`（成品名，不含后缀，起有意义的名字），结束前会回读校验页数。

| 子命令 | 参数 | 说明 |
|---|---|---|
| `info FILE` | 无 | 页数、是否加密、哪些页没有文本层（`pages_without_text`）、页面尺寸、`scanned_like` |
| `merge A.pdf B.pdf ...` | `--name` | 按给出的顺序合并，至少两个 |
| `split FILE` | `--every N` 或 `--ranges "1-3,4-6"` | 每 N 页一份或按范围拆；不超过 3 份直接交付，超过 3 份自动打成 `<名>_split.zip`，单份留在 `/work/tmp/<名>_parts/` |
| `extract FILE` | `--pages "1-3,7"` | 按给出的顺序抽取这些页 |
| `delete FILE` | `--pages "2,5-6"` | 删页，不能删光 |
| `rotate FILE` | `--angle 90\|180\|270` `[--pages]` | 顺时针旋转，默认全部页 |
| `watermark FILE` | `--text` `[--opacity 0.15] [--angle 45] [--size 48] [--tile]` | 文字水印，Pillow 渲染成透明图叠加，中文可用；文字 ≤ 40 字符；默认只在页面正中放一个，`--tile` 平铺；opacity 取 0.02 到 1 |
| `compress FILE` | `[--level 1\|2\|3]`（默认 2） | 1 只优化结构，2 / 3 另外降低图片分辨率与质量 |
| `to-images FILE` | `[--pages] [--dpi 144] [--fmt jpg\|png]` | 转逐页图片 |
| `to-md FILE` | `[--pages]` | pymupdf4llm 转 Markdown，不导出图片 |

成功时 stdout 只有一行 JSON：`{"ok": true, "outputs": [{"path", "bytes", "pages"?}], "warnings": [...], ...}`，各命令另带 `pages`、`kept`、`removed`、`before` / `after` 等；失败是 `{"ok": false, "error": "中文说明"}`。不给 `--name` 时成品名是“原名 + 后缀”：`_合并`（以第一个文件的名字为准）、`_摘录`、`_删页后`、`_旋转后`、`_水印`、`_压缩`，建议自己起有意义的名字。

## 压缩：尽力而为
不保证达到某个目标体积，汇报里如实写 JSON 里的 `before` 与 `after`。压缩后没有变小时 `smaller` 为 `false`，不会生成新文件（`outputs` 为空）：这份 PDF 可能已经压缩过，或主要是矢量与文字。可以再试 `--level 3`，仍不行就告诉用户做不到，并建议拆分成几份（`split`）或改发逐页图片的 zip。

## 转图片
- 不超过 4 页：图片直接放进 `/work/outputs/`，走图片通道发送（会被缩到长边 1600 像素以内）。
- 超过 4 页：自动打成 `<名>_pages.zip` 交付，单张图留在 `/work/tmp/<名>_pages/`；超大页面会自动降 dpi 并写进 `warnings`。
- 用户要原始分辨率：先 `--out-dir /work/tmp/某目录` 把图片放到中间目录，再 `cd` 过去 `zip -j /work/outputs/某名字.zip *`。

## 转 Markdown
默认写到 `/work/tmp/<名>.md`（中间产物，不会交付），JSON 带 `preview`（前 40 行）。用户要 md 文件时加 `--out-dir /work/outputs`。版式复杂的表格只能近似还原，如实说明；图片不导出。

## 加密与扫描件
- 加密：退出码 3，“PDF 已加密，需要密码”。不支持输入密码，也不会去除密码；请用户发未加密的版本。带权限加密（限制编辑）的 PDF 不能做合并 / 拆分 / 水印等改写，但可以转逐页图片或转 Markdown。
- 疑似扫描件（`info` 里 `scanned_like` 为 `true`，或 `to-md` 退出码 4）：没有文本层，不做 OCR；可以改交逐页图片，并如实告诉用户。
- 文件损坏或不是 PDF：报“无法打开 PDF”，让用户重新发送。

## 汇报
写清做了什么、页数变化（如 12 页删到 10 页）、压缩前后大小、有无警告；格式照 file-delivery：`交付文件：名称（格式，大小）…；未交付：原因`。
