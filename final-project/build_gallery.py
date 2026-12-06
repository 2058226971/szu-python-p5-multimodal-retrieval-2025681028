"""给 Project 5 建本地图库：图片文件 + JSON 记录 + NumPy 特征。

运行：python -B build_gallery.py
会把课程给的权重放到 model/openclip.npz，然后用它把 10 张演示图
和对应的文字重新编码成 512 维向量。

这个脚本只在初次建库（或者换数据）的时候跑一次，日常检索不用重复算特征。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))
from clip import CLIP  # noqa: E402


def main():
    model = CLIP(ROOT / "model" / "openclip.npz")
    source = ROOT / "gallery" / "source_cases.json"
    cases = json.loads(source.read_text(encoding="utf-8"))

    records = []
    image_features = []
    text_features = []
    for row in cases["gallery"]:
        image_path = ROOT / "gallery" / row["image"]

        # 一张图、一句话各编码成一个 512 维向量，取 [0] 是因为编码器返回的是 batch
        image_vector = model.encode_image(image_path)[0]
        text_vector = model.encode_text(row["text"])[0]

        # records.json 只存文字信息，方便网页上显示 caption 和标题
        records.append({
            "article_id": row["article_id"],
            "img": row["image"],
            "text": row["text"],
            "caption": row["caption"],
            "headline": row["headline"],
            "url": row["url"],
            "topic": row.get("topic", ""),
        })
        image_features.append(image_vector)
        text_features.append(text_vector)

    # 两组特征打包成一个 npz，读起来比一堆小文件方便
    np.savez_compressed(
        ROOT / "gallery" / "features.npz",
        img_features=np.stack(image_features),
        text_features=np.stack(text_features),
    )
    (ROOT / "gallery" / "records.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Built gallery with {len(records)} rows -> gallery/records.json + gallery/features.npz")


if __name__ == "__main__":
    main()
