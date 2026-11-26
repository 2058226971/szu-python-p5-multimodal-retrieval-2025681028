"""Generate a submission-ready PDF of the report when no local XeLaTeX is available.

The Overleaf source remains main.tex; this script produces an equivalent PDF
locally with reportlab so the report can be submitted immediately.
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "main.pdf"
FONT = "C:/Windows/Fonts/simhei.ttf"
pdfmetrics.registerFont(TTFont("SimHei", FONT))

BODY = ParagraphStyle("body", fontName="SimHei", fontSize=10.5, leading=16,
                      spaceAfter=6, firstLineIndent=21)
H1 = ParagraphStyle("h1", fontName="SimHei", fontSize=15, leading=22, spaceBefore=10, spaceAfter=6)
TITLE = ParagraphStyle("title", fontName="SimHei", fontSize=20, leading=30,
                       alignment=TA_CENTER, spaceAfter=18)
CENTER = ParagraphStyle("center", fontName="SimHei", fontSize=10.5, leading=17,
                        alignment=TA_CENTER)
SMALL = ParagraphStyle("small", fontName="SimHei", fontSize=9, leading=14,
                       textColor=colors.HexColor("#555555"))


def red(text):
    return f'<font color="#d62728">{text}</font>'


story = []

# ---------------- Cover ----------------
story += [Spacer(1, 2.2 * cm), Paragraph("深 圳 大 学 实 验 报 告", TITLE)]
cover_rows = [
    ("课程名称", "Python 程序设计"),
    ("项目名称", "图文多模态检索系统（Project 5）"),
    ("学    院", "人工智能学院"),
    ("专    业", "人工智能"),
    ("指导教师", "舒婷"),
    ("报 告 人", "郑贺元    学号 2025681028"),
    ("实验时间", "2026 年 12 月上旬"),
    ("提交时间", "2026 年 12 月上旬"),
]
cover = [[Paragraph(k, CENTER), Paragraph(v, CENTER)] for k, v in cover_rows]
t = Table(cover, colWidths=[4 * cm, 9 * cm], rowHeights=[0.9 * cm] * len(cover))
t.setStyle(TableStyle([
    ("FONTNAME", (0, 0), (-1, -1), "SimHei"),
    ("FONTSIZE", (0, 0), (-1, -1), 11),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("BOX", (0, 0), (-1, -1), 1, colors.black),
    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.black),
]))
story += [Spacer(1, 0.6 * cm), t, Spacer(1, 2.2 * cm),
          Paragraph("教务处制", CENTER), PageBreak()]

# ---------------- Objectives ----------------
story += [Paragraph("1. Objectives", H1)]
story += [Paragraph(
    "本实验的目标是把前四次 Python 作业的模块组合成一个可运行的图文互搜应用：输入英文短语"
    "（如 <font face='Courier'>a panda</font>）返回最相关的图片；上传一张图片返回最相关的说明文字。"
    "与此同时，完成 Project 4 中图像编码器、文本编码器与 CLIP 目标函数的 "
    + red("45 处 TODO 空位") +
    "，理解图像与文字如何被映射到同一个 512 维向量空间。", BODY)]
story += [Paragraph(
    "最终交付包括可复现的代码仓库、包含运行方法与检查结果的 README，以及本实验报告。"
    "代码地址：www.github.com/2058226971/szu-python-p5-multimodal-retrieval-2025681028", BODY)]

# ---------------- Overview ----------------
story += [Paragraph("2. Overview", H1)]
for item in [
    "<b>Spot 1 复用编码器：</b>图像塔来自 Project 1，文本塔与对比损失来自 Project 4。"
    + red("两者均输出 L2 归一化的 512 维特征") + "，可直接做点积比较。",
    "<b>Spot 2 本地图库：</b>10 张演示图片、原始文字及两组特征存为 records.json + "
    "features.npz + 图片文件，检索时无需重新编码全库。",
    "<b>Spot 3 网页与分数图：</b>FastAPI + Uvicorn 提供文字搜索框与图片上传；"
    "Matplotlib 画出 10 行候选的相似度柱状图，" + red("Top-3 用红色高亮") + "。",
]:
    story += [Paragraph("• " + item, BODY)]
img_path = ROOT / "figs" / "architecture.png"
story += [Spacer(1, 4), Image(str(img_path), width=16 * cm, height=16 * cm * 0.552),
          Paragraph("Figure 1: Project 5 系统架构。", CENTER)]

# ---------------- Implementations ----------------
story += [Paragraph("3. Implementations", H1)]
for item in [
    "<b>Part 1 图像编码器：</b>将 [B,3,224,224] 切成 49 个 32×32 patch，投影到 768 维后拼接 "
    "CLS 与位置编码，经过 12 层 Transformer（12 头注意力），取 CLS 投影并 "
    + red("L2 归一化") + " 为 [B,512]。",
    "<b>Part 2 文本编码器：</b>BPE 分词得到 [B,77]，查词嵌入加位置编码，经过 12 层 "
    + red("因果注意力") + "（8 头），取第一个 EOT（49407）位置特征，投影归一化到 [B,512]。",
    "<b>Part 3 检索与损失：</b>余弦相似度为 images·textsᵀ，得到 [N,M] 分数矩阵；"
    "rank 按降序返回从 0 开始的下标，故 Row 08 对应 db[7]。训练目标为 "
    + red("对称 CLIP 对比损失") + "，两个方向交叉熵取平均。网页提供 /search/text、/search/image 与 /api/search。",
]:
    story += [Paragraph("• " + item, BODY)]

# ---------------- Results ----------------
story += [Paragraph("4. Results", H1)]
log = Table([[Paragraph(
    "PASS: image/text embeddings agree with teacher FP32 reference<br/>"
    "PASS: symmetric CLIP loss = 1.2921942248535493e-05<br/>"
    "Passed 10/10 curated examples; 10 candidates", SMALL)]],
    colWidths=[16 * cm])
log.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                         ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f5f5f5"))]))
story += [log, Spacer(1, 6), Paragraph(
    red("图像与文本向量均与教师 FP32 参考对齐，10 个精选检索案例全部通过。"), BODY)]
res = [
    ["查询", "第一名", "相似度"],
    ["a panda", "第 08 行熊猫图片", "0.7133"],
    ["熊猫图片上传", "A panda relaxing at the Chengdu …", "0.8119"],
]
t = Table(res, colWidths=[4 * cm, 9 * cm, 3 * cm])
t.setStyle(TableStyle([
    ("FONTNAME", (0, 0), (-1, -1), "SimHei"), ("FONTSIZE", (0, 0), (-1, -1), 9.5),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
]))
story += [t, Spacer(1, 6), Paragraph(
    "数值与课程 PPT 示例一致；每次检索输出 10 行候选柱状图，红色为 Top-3。"
    "所有测试在本地 CPU、无需联网的条件下完成。", BODY)]

# ---------------- Discussion ----------------
story += [Paragraph("5. Discussion", H1)]
story += [Paragraph(
    "优点是直接复用课程提供的 OpenCLIP 微调权重，数值与教师参考严格对齐；特征预计算后网页响应快，"
    "不需要 GPU。局限在于演示图库只有 10 张图片，" + red("10/10 案例通过不代表全量数据集准确率") +
    "；模型词表以英文为主，中文查询尚未支持；首次启动需加载约 585 MB 权重。改进方向包括异步缓存、"
    "扩大图库、替换中文文本编码器。复现方法、依赖版本与 GitHub 链接见仓库 README："
    "www.github.com/2058226971/szu-python-p5-multimodal-retrieval-2025681028", BODY)]

# ---------------- Grading page ----------------
story += [PageBreak(), Spacer(1, 1 * cm)]
for line in ["指导教师批阅意见：", "成绩评定：", "指导教师签字：", "年      月      日"]:
    story += [Paragraph(line, BODY), Spacer(1, 1.6 * cm)]
story += [Paragraph("备注：", BODY), Spacer(1, 0.3 * cm),
          Paragraph("注：1、报告内的项目或内容设置，可根据实际情况加以调整和补充。<br/>"
                    "2、教师批改学生实验报告时间应在学生提交实验报告时间后 10 日内。", SMALL)]

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="图文多模态检索系统 Project 5", author="郑贺元 2025681028").build(story)
print("wrote", OUT)
