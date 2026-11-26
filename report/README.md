# 实验报告（Overleaf）

本目录就是可直接导入 Overleaf 的工程：

- `main.tex`：已填好封面（郑贺元 / 2025681028 / 2026年12月上旬）、正文五节、红色关键标注、GitHub 链接；
- `figs/architecture.png`：系统架构插图；
- `make_figure.py`：重新生成插图的脚本（可选）；
- `make_pdf.py`：本机没有 XeLaTeX 时，用 reportlab 生成等效 PDF 的脚本；
- `main.pdf`：已经生成的提交版 PDF（共 4 页，含封面与批阅页，正文 2 页）。

## 使用方法

1. 打开 Overleaf → New Project → Import from GitHub，选择
   `https://github.com/2058226971/szu-python-p5-multimodal-retrieval-2025681028`；
2. 进入 `report/` 目录，把 `main.tex` 复制为 Overleaf 项目根目录的 `main.tex`，
   并把 `figs/` 一起上传（保持相对路径 `figs/architecture.png`）；
3. Compiler 选择 **XeLaTeX**，点击 Recompile；
4. 正文应控制在 5 页以内（封面与批阅页不计入正文）。

本地没有安装 XeLaTeX，因此已对 `main.tex` 做了括号配对与环境配对检查；在 Overleaf 上即可直接编译。
