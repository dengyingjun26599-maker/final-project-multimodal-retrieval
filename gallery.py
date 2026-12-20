"""Build a portable gallery snapshot. Run from the project directory."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from clip import CLIP

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "gallery.npz"


def records(manifest):
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    rows = []
    for i, item in enumerate(data["gallery"], 1):
        path = (manifest.parent / item["image"]).resolve()
        name = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not item["text"].strip():
            raise ValueError(f"Invalid image or text at row {i}")
        rows.append(dict(id=i, img=name, text=item["text"], source=item.get("url", "local"),
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if not rows:
        raise ValueError("Empty gallery")
    return rows


def build(model, rows, target=INDEX):
    # Both matrices follow the same immutable order. Publish together after encoding.
    images = np.concatenate([model.encode_image(ROOT / r["img"]) for r in rows])
    texts = np.concatenate([model.encode_text([r["text"] for r in rows[i:i+16]])
                            for i in range(0, len(rows), 16)])
    temp = target.with_suffix(".tmp.npz")
    np.savez(temp, records=json.dumps(rows, ensure_ascii=False),
             img_feature=images, text_feature=texts)
    temp.replace(target)


def load(target=INDEX):
    with np.load(target, allow_pickle=False) as data:
        rows = json.loads(str(data["records"]))
        images, texts = data["img_feature"], data["text_feature"]
    for matrix in (images, texts):
        if matrix.shape != (len(rows), 512) or not np.allclose(np.linalg.norm(matrix, axis=1), 1):
            raise ValueError("Invalid index. Rebuild with python gallery.py")
    for i, row in enumerate(rows, 1):
        path = (ROOT / row["img"]).resolve()
        if (not path.is_relative_to(ROOT) or row["id"] != i or
                hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError(f"Gallery changed at row {i}. Rebuild index.")
    return rows, images, texts


COLLECTIONS = {
    "demo": (ROOT / "demo_data/cases.json", INDEX),
    "custom": (ROOT / "custom/gallery.json", ROOT / "gallery-custom.npz"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", nargs="?", type=Path, help="Omit to build both galleries")
    args = parser.parse_args()
    model = CLIP()
    for name, (manifest, target) in COLLECTIONS.items():
        if args.manifest and args.manifest.resolve() != manifest:
            continue
        build(model, records(manifest), target)
        print(name, "indexed", len(load(target)[0]), "pairs")
    if args.manifest and args.manifest.resolve() not in [m for m, _ in COLLECTIONS.values()]:
        build(model, records(args.manifest), COLLECTIONS["custom"][1])
        print("Updated custom gallery")
