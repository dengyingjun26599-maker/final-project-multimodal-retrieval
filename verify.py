"""Integration checks in a temporary index, without replacing the active gallery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from app import app, chart
from gallery import ROOT, build, load, records
from fastapi.testclient import TestClient
import numpy as np


def verify():
    demo = records(ROOT / "demo_data/cases.json")
    with TestClient(app) as client, TemporaryDirectory() as folder:
        model = app.state.model
        target = Path(folder) / "index.npz"
        build(model, demo, target)
        app.state.galleries["demo"] = load(target)
        assert model.rank([1, 2, 2]).tolist() == [1, 2, 0]
        assert chart(np.array([-.2, -.1, -.1]), 1)
        assert client.post("/search", data={"q": "  "}).status_code == 400
        assert client.post("/search", data={"q": "abc", "k": 0}).status_code == 422
        assert client.post("/search", files={"image": ("bad.jpg", b"bad")}).status_code == 400
        assert client.get("/photo/0").status_code == 404
        photo = client.get("/photo/8").content
        for args, expected in [
            (dict(data={"q": "a panda", "k": 100}), [8, 5, 7]),
            (dict(files={"image": ("panda.jpg", photo)}), [8, 2, 10]),
        ]:
            data = client.post("/search", **args).json()
            hits = data["results"]
            assert len(hits) == (10 if "data" in args else 5)
            assert len(data["scores"]) == 10 and data["chart"]
            assert [h["id"] for h in hits[:3]] == expected
            assert [h["score"] for h in hits] == sorted(data["scores"], reverse=True)[:len(hits)]
            assert hits[0]["text"] == demo[7]["text"]
            print(expected, hits[0]["score"])
        custom = records(ROOT / "custom/gallery.json")
        build(model, custom, target)
        rows, images, texts = app.state.galleries["custom"] = load(target)
        assert rows == custom
        for i, row in enumerate(rows):
            assert np.allclose(images[i], model.encode_image(ROOT / row["img"])[0], atol=5e-5)
            assert np.allclose(texts[i], model.encode_text(row["text"])[0], atol=5e-5)
        assert len(custom) == 30 and len(demo) == 10
        assert len({r["sha256"] for r in demo + custom}) == 40
        assert client.get("/gallery?collection=bad").status_code == 422
        for key, expected in [("custom", custom), ("demo", demo)]:
            received = client.get("/gallery", params={"collection": key}).json()
            assert len(received) == len(expected)
            for item,row in zip(received, expected):
                assert item["text"] == row["text"]
                assert client.get(item["img"]).content == (ROOT / row["img"]).read_bytes()
        fox = client.get("/photo/3?collection=custom").content
        for query in (dict(data={"collection":"custom", "q":"a red fox"}),
                      dict(data={"collection":"custom"}, files={"image":("fox.jpg",fox)})):
            result = client.post("/search", **query).json()
            assert len(result["scores"]) == 30 and result["collection"] == "custom"
            print("Fox top row", result["results"][0]["id"])
        assert len(client.get("/gallery").json()) == 10
        print("PASS: 40 distinct images, captions, both directions, validation, ties, negative chart, gallery switching and alignment")


if __name__ == "__main__":
    verify()
