"""Project 5：用 FastAPI 搭的一个图文互搜小网站。

两个功能：输入英文短语找图片，上传一张图片找说明文字。
图库是本地的，图片文件 + JSON 记录 + NumPy 特征，不连数据库。

跑起来：python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
然后浏览器打开 http://127.0.0.1:8000/
"""
import base64
import html
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")       # 服务器没有显示器，用 Agg 后端画图，别弹窗口
import matplotlib.pyplot as plt

# 让柱状图里的中文正常显示（默认字体缺中文会变成方块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))   # 编码器模块放在 model/ 目录里
from clip import CLIP  # noqa: E402

# 模型权重有 500 多 MB，启动时别加载，等第一次有人搜索再读进来
MODEL = None
RECORDS = None
IMAGE_FEATURES = None
TEXT_FEATURES = None

app = FastAPI(title="Photo & Caption Search", docs_url="/docs")
app.mount("/gallery", StaticFiles(directory=ROOT / "gallery"), name="gallery")


def load_assets():
    """第一次查询时才加载模型、图库记录和特征，后面就一直复用。"""
    global MODEL, RECORDS, IMAGE_FEATURES, TEXT_FEATURES
    if MODEL is None:
        MODEL = CLIP(ROOT / "model" / "openclip.npz")
        RECORDS = json.loads((ROOT / "gallery" / "records.json").read_text(encoding="utf-8"))
        with np.load(ROOT / "gallery" / "features.npz") as data:
            IMAGE_FEATURES = np.asarray(data["img_features"])
            TEXT_FEATURES = np.asarray(data["text_features"])


def search_by_text(query, top_k=3):
    """文字搜图：把 query 编码成向量，跟库里所有图片向量做点积。"""
    load_assets()
    query_feature = MODEL.encode_text(query)
    scores = MODEL.similarity(IMAGE_FEATURES, query_feature)[:, 0]
    order = MODEL.rank(scores)[:top_k]     # rank 返回的是 0 开始的下标
    return scores, order


def search_by_image(path, top_k=3):
    """图片搜文：把上传的图编码成向量，跟库里所有文字向量做点积。"""
    load_assets()
    query_feature = MODEL.encode_image(path)
    scores = MODEL.similarity(query_feature, TEXT_FEATURES)[0]
    order = MODEL.rank(scores)[:top_k]
    return scores, order


def score_chart(scores, top_order, title="Similarity of every gallery row"):
    """给 10 个候选各画一根柱子，前三名标红，一眼就能看出差距。"""
    highlighted = {int(index) for index in top_order[:3]}
    colors = ["#d62728" if i in highlighted else "#9ecae1" for i in range(len(scores))]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar([str(i + 1) for i in range(len(scores))], [float(s) for s in scores], color=colors)
    ax.set_ylim(0, max(0.9, float(scores.max()) + 0.08))
    ax.set_xlabel("Gallery row (1-10)")
    ax.set_ylabel("Cosine similarity")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    # 网页里不能引用临时图片文件，直接转成 base64 塞进 <img src>
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)          # 画完记得关，不然多次查询会占内存
    return base64.b64encode(buffer.getvalue()).decode("ascii")


STYLE = """
<style>
  body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;margin:0;background:#f7f9fc;color:#1f2937}
  .wrap{max-width:960px;margin:0 auto;padding:32px 24px}
  h1{font-size:26px;margin-bottom:4px}
  h2{font-size:20px;margin-top:28px}
  .sub{color:#6b7280;margin-bottom:24px}
  .card{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:20px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
  label{display:block;font-weight:600;margin-bottom:8px}
  input[type=text]{width:100%;padding:10px 12px;border:1px solid #d1d5db;border-radius:8px;box-sizing:border-box}
  button{background:#2563eb;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-weight:600;cursor:pointer;margin-top:12px}
  button:hover{background:#1d4ed8}
  .result{display:flex;gap:16px;align-items:flex-start;margin-bottom:12px}
  .result img{width:150px;height:auto;border-radius:8px;border:1px solid #e5e7eb}
  .rank{color:#d62728;font-weight:700;font-size:18px}
  .score{color:#b91c1c;font-weight:600}
  .chart{width:100%;border:1px solid #e5e7eb;border-radius:8px;background:#fff}
  a{color:#2563eb}
  .hint{font-size:13px;color:#6b7280}
</style>
"""


def render(body):
    """把一段 HTML 包进完整的页面骨架里。"""
    return HTMLResponse(
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>图文互搜 · Project 5</title>{STYLE}</head><body><div class='wrap'>{body}</div></body></html>"
    )


def results_html(title, query, scores, order, mode):
    """拼出结果页：Top-3 卡片 + 全库分数柱状图。"""
    cards = []
    for rank, index in enumerate(order, start=1):
        row = RECORDS[int(index)]
        score = float(scores[int(index)])
        if mode == "image":
            cards.append(
                f"<div class='result'><img src='/gallery/{html.escape(row['img'])}' alt='query'>"
                f"<div><div class='rank'>#{rank}</div><div>{html.escape(row['caption'])}</div>"
                f"<div class='hint'>{html.escape(row['headline'])}</div>"
                f"<div class='score'>score = {score:.4f}</div></div></div>"
            )
        else:
            cards.append(
                f"<div class='result'><img src='/gallery/{html.escape(row['img'])}' alt='match'>"
                f"<div><div class='rank'>#{rank}</div><div>{html.escape(row['caption'])}</div>"
                f"<div class='hint'>{html.escape(row['headline'])}</div>"
                f"<div class='score'>score = {score:.4f}</div></div></div>"
            )
    chart = score_chart(scores, order, title)
    return render(
        f"<a href='/'>← 返回</a><h1>{html.escape(title)}</h1>"
        f"<p class='sub'>查询：{html.escape(query)}</p>"
        f"<div class='card'><h2>Top {len(order)} 结果</h2>{''.join(cards)}</div>"
        f"<div class='card'><h2>全部 10 行相似度</h2>"
        f"<img class='chart' src='data:image/png;base64,{chart}' alt='score chart'>"
        f"<p class='hint'>红色为 Top-3 匹配，其余为浅蓝色。</p></div>"
    )


@app.get("/", response_class=HTMLResponse)
def index():
    """首页：两个表单，一个输文字，一个传图片。"""
    return render(
        "<h1>图文互搜系统</h1>"
        "<p class='sub'>Project 5 · 输入文字找图片，或上传图片找说明文字（10 张演示图）</p>"
        "<div class='card'><h2>① 文字搜图</h2>"
        "<form action='/search/text' method='post'>"
        "<label for='q'>试试：a panda / birds / a basketball player</label>"
        "<input id='q' name='query' type='text' required>"
        "<button type='submit'>搜索图片</button></form></div>"
        "<div class='card'><h2>② 图片搜文</h2>"
        "<form action='/search/image' method='post' enctype='multipart/form-data'>"
        "<label for='f'>上传一张本地图片</label>"
        "<input id='f' name='file' type='file' accept='image/*' required>"
        "<button type='submit'>搜索说明文字</button></form></div>"
    )


@app.post("/search/text", response_class=HTMLResponse)
async def search_text(query: str = Form(...)):
    """文字搜索的页面入口。"""
    scores, order = search_by_text(query)
    return results_html("文字 → 图片", query, scores, order, mode="text")


@app.post("/search/image", response_class=HTMLResponse)
async def search_image(file: UploadFile = File(...)):
    """图片搜索的页面入口：先存成临时文件，编码完再删掉。"""
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(await file.read())
        temp_path = Path(handle.name)
    try:
        scores, order = search_by_image(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)   # 不管成功失败都清理临时文件
    return results_html("图片 → 文字", file.filename or "uploaded image", scores, order, mode="image")


# 一个轻量 JSON 接口，方便自动检查，也方便报告里贴结果
@app.get("/api/search")
def api_search(q: str, direction: str = "text"):
    if direction == "text":
        scores, order = search_by_text(q)
    elif direction == "image":
        scores, order = search_by_image(Path(q))
    else:
        return JSONResponse({"error": "direction must be text or image"}, status_code=400)
    return {
        "query": q,
        "direction": direction,
        "top": [
            {
                "rank": rank,
                "row": int(index) + 1,     # 页面展示从 1 开始数，内部下标从 0 开始
                "score": float(scores[int(index)]),
                "caption": RECORDS[int(index)]["caption"],
                "image": RECORDS[int(index)]["img"],
            }
            for rank, index in enumerate(order, start=1)
        ],
        "scores": [float(s) for s in scores],
    }
