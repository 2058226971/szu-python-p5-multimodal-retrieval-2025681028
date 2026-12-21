# SZU Python Programming · Project 4 + Project 5

**作者**：郑贺元（学号 2025681028）  
**课程**：Python 程序设计  
**实验 / 提交时间**：2026 年 12 月上旬  
**仓库**：https://github.com/2058226971/szu-python-p5-multimodal-retrieval-2025681028

> **面试演示视频**：[`final-project/demo.mp4`](final-project/demo.mp4) — 26 秒，展示文字搜图与图片搜文两条通路。直接在本仓库页面点开即可播放，无需部署环境。

本仓库包含两部分：

1. `p4/`：Project 4「NumPy 图文编码与检索」的完整实现（45 处 TODO 全部补齐）。
2. `final-project/`：Project 5「图文互搜 Web 应用」，把 P1 的图像编码器、P4 的文本编码器、P3 的网页、P2 的分数图整合成一个可运行的 FastAPI 应用。

## 目录结构

```
.
├── p4/                        # Project 4 学生版（已补全）
│   ├── image_encoder.py       # TODO-01 ~ TODO-06
│   ├── text_encoder.py        # TODO-07
│   ├── clip.py                # TODO-08 ~ TODO-09
│   ├── test.py                # 课程自带检查入口
│   ├── preprocess_image.py / preprocess_text.py / helpers.py
│   └── demo_data/             # 10 个精选案例（图片 / JSON / 参考向量）
├── final-project/             # Project 5 应用
│   ├── app.py                 # FastAPI 网页 + JSON API
│   ├── demo.mp4               # 面试演示录播（文字搜图 + 图片搜文）
│   ├── build_gallery.py       # 从案例元数据重建本地图库特征
│   ├── model/                 # 与 P4 相同的编码器（不含大权重文件）
│   ├── gallery/               # 图片文件 + records.json + features.npz
│   └── requirements.txt
└── report/                    # Overleaf 实验报告（main.tex + figs/）
```

## 大文件说明（重要）

课程发放的 `openclip.npz`（约 585 MB）和 `data.csv`（约 23 MB）**没有上传 GitHub**，因为体积过大。请从课程压缩包 `project4-学生版.zip` 解压后：

- 把 `openclip.npz` 放到 `p4/openclip.npz`，用于运行 P4 检查；
- 把同一个 `openclip.npz` 复制到 `final-project/model/openclip.npz`，用于运行 Web 应用；
- `data.csv` 只是原始 20,000 条记录的留档，运行与检查都不需要。

其余文件（包括 10 张演示图片、预计算特征、报告源码）都已随仓库提供。

## 环境安装

需要 Python 3.9 或更新版本（开发环境为 Python 3.13）。

```bash
python -m pip install -r requirements.txt
```

依赖：NumPy、Pillow、FastAPI、Uvicorn、python-multipart、Matplotlib。

## Project 4：运行检查

在 `p4/` 目录下执行：

```bash
python -B test.py --check
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

预期结果：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
Passed 10/10 curated examples; 10 candidates
```

文字 "a panda" 返回 `n24_017ea726-...jpg`；该图片返回熊猫说明文字，与 PPT 示例一致。

## Project 5：运行 Web 应用

在 `final-project/` 目录下执行：

```bash
# 图库已经构建好；如需从源数据重建，运行下面一行
python -B build_gallery.py

python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000/ ：

- **文字搜图**：输入 `a panda`，返回 Top-3 图片，第一名是第 8 行熊猫图，相似度 `0.7133`；
- **图片搜文**：上传 `gallery/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg`，返回 Top-3 说明，第一名是熊猫 caption，相似度 `0.8119`；
- 每次检索都会画出 10 行候选的相似度柱状图，红色高亮 Top-3。

也可以调用 JSON 接口：

```
GET /api/search?q=a%20panda&direction=text
```

## 报告

`report/main.tex` 基于 [Experiment-Report-Template-SZU](https://github.com/ChaoFan996/Experiment-Report-Template-SZU) 修改，使用 Overleaf 打开并用 **XeLaTeX** 编译。正文控制在 5 页以内，封面含作者、学号与时间，关键实现以红色标注，并附架构图与 GitHub 链接。
