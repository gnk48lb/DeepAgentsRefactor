---
name: file-delivery
description: 在云端沙箱里把成果做成文件交给用户时使用：生成 Word / HTML / PDF 文档与报告、Excel / csv 表格（含公式与配图）、格式转换（Word / PPT / PDF 转 Markdown）、压缩包批处理、较长的代码与结构化文本，以及决定何时该出文件、文件放哪、怎么命名、怎么校验与重发。用户要文件、要转换或加工文件、成果篇幅很长时先读本技能；日常问答、几行代码、简短结论不需要。PDF 的合并 / 拆分 / 水印 / 压缩另见 pdf-toolbox。
---

# 文件交付规范

## 1. 何时出文件
- 出：用户明确要文件；任务本身是转换或加工；成果篇幅长、需要保存或转发（正式报告、结构化表格、较长代码）。
- 不出：日常问答、几行代码、简短结论，直接在汇报里写。拿不准就不出。
- 不支持（如实说明并给替代，汇报写“该需求不在支持范围”）：生成 PPT（给分页 Markdown 大纲）、扫描件 OCR（可转逐页图片）、PDF 无损转可编辑 Word / PPT（可转纯文本 Markdown）、Word / PPT 转 PDF、旧版 doc / ppt（请用户另存为 docx / pptx）、日程文件、rar / 7z / tar。

## 2. 路径与命名
- `/work/outputs/` 顶层 = 成品，写进去就会自动交付（随本轮回复发给用户）：草稿先放 `/work/tmp/`，定稿再一次性放进去。同名覆盖 = 新版本，本轮只发最后一版，之后的轮次改了同名文件会重新发送。具体的数量与体积上限见运行环境说明里的交付箱说明。
- 中间产物（图表草稿、解压目录、转换中间稿）一律放 `/work/tmp/`；子目录、以 `.` 或 `_` 开头、空文件不会交付。
- 命名：有意义的中文或英文，≤ 40 字，如“项目方案对比”“2024Q3销售汇总”；禁止 output、result_1、tmp、untitled、final、export 这类泛名（会被拦下）。
- 可交付后缀：md txt log html docx pdf xlsx csv tsv zip json jsonl yaml xml toml ini sql py js ts sh bat ps1 css java go rs c cpp h svg ipynb tex；图片走图片通道，不算文件。
- 文档配图：`os.makedirs("/work/tmp", exist_ok=True)` 后 `fig.savefig("/work/tmp/xxx.png", dpi=150)`，不要存进 outputs，除非用户也想单独收到这张图。matplotlib-chart 里“保存到 /work/outputs/”针对“用户要图”的场景，文档配图以本条为准；图表样式仍照它。

## 3. 文档与报告（Markdown → docx / html / pdf）
先把源稿写到 `/work/tmp/名字.md`（`write_file` 会整体覆盖已有文件，局部修改用 `edit_file`），再转换：
```
python /opt/delivery/mdconv.py /work/tmp/名字.md --to docx --to pdf --name 项目方案对比 [--title 标题] [--toc] [--landscape]
```
- `--to` 可重复（docx / html / pdf），成品默认写到 `/work/outputs/`；`--landscape` 对 docx 与 pdf 生效（html 不受影响），列多的宽表格用；`--image-max-width` 默认 1600 像素。
- Markdown 写法：标题层级从 `#` 起逐级；列表和表格前必须留空行；表格用管道表；正文避免 emoji（PDF 里会变方框）；不夹杂 HTML。
- 图片用绝对路径引用（`![对比图](/work/tmp/chart.png)`），也可用相对路径；查找顺序：源稿所在目录 → /work/tmp → /work/outputs → /work/uploads → /work。远程图片不会抓取，缺失的写进 `images_missing`，文档里留占位。
- 成功时 stdout 只有一行 JSON：`outputs`（`path` / `bytes` / pdf 的 `pages`）、`images_embedded`、`images_missing`、`warnings`；失败是 `{"ok": false, "error": ...}`。
- 交付前回读校验：pdf 看 `pages` 与 `bytes`；docx 用 python-docx 数段落、表格、`inline_shapes`；html 检查没有外链（`grep -c 'src="http' 文件` 应为 0）。沙箱里无法渲染 docx 看版式，只能做结构校验，汇报里如实说明，不要声称“版式已确认”。

## 4. 格式转换
- Word / PPT → Markdown：`python /opt/delivery/office2md.py /work/uploads/某.docx [-o 路径]`，默认写 `/work/tmp/<原名>.md`，JSON 带 `preview`（前 40 行）与 `warnings`（图片、图表不转换）；用户要 md 文件时再放进 outputs。退出码 2 = 旧版 doc / ppt 或不支持的类型。
- PDF → Markdown / 逐页图片：见 pdf-toolbox（`to-md` 不做 OCR，扫描件退出码 4，加密退出码 3）。
- 加密、损坏、无文本层的文件如实告诉用户原因与办法（发未加密版本、改交逐页图片），不要反复重试。

## 5. 表格
- 读 CSV：依次试 `encoding="utf-8-sig"`、`"gbk"`、`"gb18030"`；写给 Excel 打开的 csv 用 `to_csv(path, index=False, encoding="utf-8-sig")`。
- xlsx 用 xlsxwriter（`pd.ExcelWriter(path, engine="xlsxwriter")` 或直接 `Workbook`）：表头加粗带底色、`freeze_panes(1, 0)`、数字格式（千分位、百分比）、列宽按显示宽度估算（汉字算 2）：`w = max(sum(2 if ord(c) > 255 else 1 for c in str(v)) for v in col) + 2`。
- 公式必须同时写缓存值：`ws.write_formula("C2", "=B2/SUM($B$2:$B$5)", fmt, 0.25)`，最后一个参数是预先算好的结果，否则手机预览显示 0 或空。用 openpyxl 改已有文件会丢失缓存值，需要公式时重新用 xlsxwriter 生成。
- 合并 / 去重 / 透视 / 拆分：`pd.concat([...]).drop_duplicates(subset=[...])`；`pd.pivot_table(df, index=..., columns=..., values=..., aggfunc="sum")`；按列拆分用 `groupby` 一组一个 sheet。配图用 `ws.insert_image("F2", "/work/tmp/chart.png")`，或另存图片让用户单独收到。
- 写完用 `pd.read_excel(path, sheet_name=None)` 回读，核对 sheet 名、行数、表头。

## 6. 批处理
- 用户上传的 zip（在 `/work/uploads/`）：`python /opt/delivery/safe_unzip.py /work/uploads/某.zip [-d /work/tmp/某]`，默认解到 `/work/tmp/<压缩包名>`；JSON 给 `dir`、`outputs`、`file_count`、`skipped`（路径穿越、符号链接等已拒绝）、`filtered`、`fixed_names`（中文名乱码已修复）。只支持 zip；加密退出码 3；不递归解嵌套 zip。
- 逐个文件处理，汇总成一张表（xlsx 或 md）；解出的文件是中间产物，不要放进 outputs。
- 成品超过 3 个就打包：`cd /work/tmp/成品目录 && zip -j /work/outputs/批处理结果.zip *`，zip 起有意义的名字。

## 7. 长代码与结构化文本
直接写到 `/work/outputs/<名字>.<后缀>`（py、sh、sql、json、yaml、md 等），写完就会交付。`write_file` 对已存在的文件是整体覆盖（不会拒绝），改动前先想清楚是否要保留旧内容；局部修改用 `edit_file`。写进 outputs 的就是要交付的版本，调试中的脚本放 `/work/tmp/`，定稿再写进来。

## 8. 体积防线与重发
- 超限、超数量会被拦下并在工具结果的 `[系统提示]` 里写明原因：图片降采样；PDF 用 `pdftool.py compress`；多个文件打成一个 zip；表格拆分；仍不行就如实告诉用户。
- 没改动的文件想再发一次：`touch /work/outputs/某文件`；改过内容的同名文件会自动当作新版本重发。
- 沙箱闲置回收后旧文件不在了，要用户重新发送或重新生成，不要假装还在。

## 9. 汇报模板
`交付文件：名称（格式，大小）…；未交付：原因（没有就写“无”）。` 之后用 2 到 3 句说明：产出了什么、核心结论或处理统计、有无异常或限制（如图片未嵌入、公式缓存值、版式只做了结构校验）。不暴露沙箱内部路径，文字里提到文件写成“名称（格式）”。
