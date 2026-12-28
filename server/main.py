"""FaceFind web server: a small JSON API plus the hand-built web interface in /web.

Run locally:  uvicorn server.main:app --port 7860
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
import sys
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facesearch import FaceSearchEngine, load_image  # noqa: E402

GALLERY = Path(os.environ.get("FACEFIND_GALLERY", ROOT / "gallery"))
WEB = ROOT / "web"
MAX_UPLOAD = 10 * 1024 * 1024
BACKBONE_LABELS = {"vggface2": "FaceNet · VGGFace2", "casia-webface": "FaceNet · CASIA-WebFace"}

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
app = FastAPI(title="FaceFind", docs_url="/api/docs", redoc_url=None)
# One request at a time through the models: the free CPU box has two cores.
_model_lock = asyncio.Lock()


@lru_cache(maxsize=1)
def engine() -> FaceSearchEngine:
    e = FaceSearchEngine(GALLERY)
    for b in e.available_backbones():
        e.embedder(b)
        e.index(b)
    return e


@app.on_event("startup")
def _warm() -> None:
    if (GALLERY / "meta.json").exists():
        e = engine()
        e.detector.detect(Image.new("RGB", (320, 320), "gray"))  # first MTCNN call is slow; pay it at startup


def crop_uri(img: Image.Image, box, size: int = 224) -> str:
    x1, y1, x2, y2 = box
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.75
    crop = img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((size, size))
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/api/meta")
def meta():
    if not (GALLERY / "meta.json").exists():
        raise HTTPException(503, "The face gallery hasn't been built yet.")
    e = engine()
    bench = ROOT / "results" / "metrics.json"
    return {
        "n_images": e.meta.get("n_images", 0),
        "n_identities": e.meta.get("n_identities", 0),
        "source": e.meta.get("source", "LFW"),
        "source_url": e.meta.get("source_url", "https://vis-www.cs.umass.edu/lfw/"),
        "backbones": [
            {"id": b, "label": BACKBONE_LABELS.get(b, b), "threshold": round(e.default_threshold(b), 3)}
            for b in e.available_backbones()
        ],
        "benchmarks": json.loads(bench.read_text()) if bench.exists() else None,
    }


@app.get("/api/samples")
def samples(n: int = 6, backbone: str = "vggface2"):
    e = engine()
    if backbone not in e.available_backbones():
        backbone = e.available_backbones()[0]
    idx = e.index(backbone)
    rows = random.sample(range(len(idx)), min(n, len(idx)))
    return [{"file_id": str(idx.file_ids[i]), "name": str(idx.labels[i]),
             "url": f"/thumbs/{idx.file_ids[i]}.jpg"} for i in rows]


@app.post("/api/search")
async def search(
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None),
    backbone: str = Form("vggface2"),
    top_k: int = Form(5),
    exact: bool = Form(False),
    nprobe: int = Form(16),
):
    e = engine()
    if backbone not in e.available_backbones():
        raise HTTPException(400, f"Unknown model '{backbone}'.")
    exclude = None
    if file is not None:
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "That photo is over 10 MB. Try a smaller one.")
        try:
            img = load_image(data)  # decoded in memory; nothing is written to disk
        except (UnidentifiedImageError, OSError):
            raise HTTPException(415, "That file isn't an image FaceFind can read. Try a JPG or PNG.")
    elif sample_id:
        path = e.thumbnail_path(Path(sample_id).name)
        if not path.exists():
            raise HTTPException(404, "That gallery photo doesn't exist.")
        img, exclude = load_image(path), sample_id
    else:
        raise HTTPException(400, "Send a photo or pick a gallery face.")

    top_k = max(1, min(top_k, 10))
    nprobe = max(1, min(nprobe, 128))
    async with _model_lock:
        report = await asyncio.to_thread(
            e.search, img, backbone=backbone, top_identities=top_k, threshold=-1.0,
            mode="flat" if exact else "ivf", nprobe=nprobe, exclude_file_id=exclude,
        )
    faces = [
        {
            "box": [round(v, 1) for v in fr.face.box],
            "confidence": round(fr.face.prob, 4),
            "crop": crop_uri(img, fr.face.box),
            "matches": [{"identity": m.identity, "score": round(m.score, 4), "file_id": m.file_id,
                         "url": f"/thumbs/{m.file_id}.jpg"} for m in fr.matches],
        }
        for fr in report.faces
    ]
    return {
        "width": img.width,
        "height": img.height,
        "faces": faces,
        "timings_ms": {k: round(v, 2) for k, v in report.timings_ms.items()},
        "gallery_size": len(e.index(backbone)),
        "mode": "exact" if exact else f"clustered, {nprobe} clusters",
        "threshold": round(e.default_threshold(backbone), 3),
    }


@app.exception_handler(HTTPException)
async def _errors(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


if (GALLERY / "thumbs").exists():
    app.mount("/thumbs", StaticFiles(directory=GALLERY / "thumbs"), name="thumbs")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/", StaticFiles(directory=WEB), name="web")
