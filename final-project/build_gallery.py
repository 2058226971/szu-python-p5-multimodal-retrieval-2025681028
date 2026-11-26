"""Build the local gallery database (JSON records + NumPy features) for Project 5.

Run from any directory: python -B build_gallery.py
The script recomputes the 512-dimensional image and text features with the
course-provided OpenCLIP weights placed in model/openclip.npz.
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
        image_vector = model.encode_image(image_path)[0]
        text_vector = model.encode_text(row["text"])[0]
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
