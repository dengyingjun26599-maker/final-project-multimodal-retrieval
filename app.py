"""Local FastAPI application for bidirectional retrieval."""
import base64
from contextlib import asynccontextmanager
from io import BytesIO
from threading import Lock
from time import perf_counter

from gallery import ROOT, CLIP, load, COLLECTIONS
from typing import Literal

Collection = Literal["demo", "custom"]
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


@asynccontextmanager
async def lifespan(app):
    app.state.galleries = {key: load(target) for key, (_, target) in COLLECTIONS.items()}
    app.state.model = CLIP()
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
lock = Lock()


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")


def public(row, collection):
    return dict(id=row["id"], img=f"/photo/{row['id']}?collection={collection}", text=row["text"])


@app.get("/gallery")
def gallery(collection: Collection = "demo"):
    return [public(r, collection) for r in app.state.galleries[collection][0]]


@app.get("/photo/{number}")
def photo(number: int, collection: Collection = "demo"):
    rows = app.state.galleries[collection][0]
    if not 1 <= number <= len(rows):
        raise HTTPException(404)
    return FileResponse(ROOT / rows[number-1]["img"])


def chart(scores, best):
    # Keep the original row order, even when the result list is truncated.
    n = len(scores)
    fig = Figure(figsize=(min(32, max(10, n*.52)), 2.25), dpi=128, layout="constrained")
    ax = fig.subplots()
    bars = ax.bar(range(n), scores, width=.58, color="#bed1ed")
    bars[best].set_color("#235bec")
    ax.axhline(0, color="#8896ad", lw=.8)
    step = max(1, (n+59)//60)
    ticks = sorted(set(range(0, n, step)) | {best})
    ax.set_xticks(ticks, [f"{i+1:02}" for i in ticks])
    ax.tick_params(length=0, colors="#47566a")
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#edf0f5")
    ax.set_axisbelow(True)
    ax.margins(x=.015, y=.22)
    if n <= 30:
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    buf = BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    return base64.b64encode(buf.getvalue()).decode()


def checked_image(upload):
    buf = BytesIO(upload.file.read(10*1024*1024+1))
    if buf.getbuffer().nbytes > 10*1024*1024:
        raise HTTPException(413, "图片须小于等于 10 MB")
    try:
        with Image.open(buf, formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width*im.height > 24000000 or max(im.size) > 40*min(im.size):
                raise ValueError()
            im.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "请使用完整的 JPG、PNG 或 WebP 图片，最多 2400 万像素，长宽比不超过 40 倍")
    buf.seek(0)
    return buf


@app.post("/search")
def search(collection: Collection = Form("demo"), q: str = Form(""), k: int = Form(5, ge=1), image: UploadFile | None = None):
    start = perf_counter()
    q = q.strip()
    if bool(q) == (image is not None) or len(q) > 500:
        raise HTTPException(400, "请输入 1 至 500 个字符的英文，或单独上传一张图片")
    rows, images, texts = app.state.galleries[collection]
    model = app.state.model
    # Bound CPU use and serialize Matplotlib rendering in this local service.
    with lock:
        if image is None:
            scores = model.similarity(images, model.encode_text(q))[:, 0]
        else:
            scores = model.similarity(model.encode_image(checked_image(image)), texts)[0]
        order = model.rank(scores)
        png = chart(scores, int(order[0]))
    results = [dict(**public(rows[i], collection), score=float(scores[i])) for i in order[:k]]
    return dict(collection=collection, results=results, scores=scores.tolist(), chart=png,
                ms=round((perf_counter()-start)*1000))
