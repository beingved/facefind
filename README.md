# FaceFind: face retrieval on CPU

Upload a photo, solo or group. FaceFind detects every face and finds the closest people in a gallery of
public photos (LFW: 11,442 photos of 5,749 people).

**Live demo: [beingved.github.io/facefind](https://beingved.github.io/facefind/)**. It runs entirely in your browser: face detection,
the FaceNet model and the search all happen on your device, so photos never leave it.

[![FaceFind results for a sample photo](assets/demo.png)](https://beingved.github.io/facefind/)

| Recall@1 | Recall@5 | ROC AUC | True-accept rate at 0.1% false accepts |
|---|---|---|---|
| **96.1%** | 98.6% | 0.9986 | 94.7% |

Leave-one-out over 7,373 queries on LFW. Full tables in [`results/BENCHMARKS.md`](results/BENCHMARKS.md).


## What it does

| Stage | How |
|---|---|
| Detection | **MTCNN** finds all faces, filters low-confidence detections, and aligns each crop to 160×160. Large photos are downscaled for detection, and boxes are mapped back to full resolution. |
| Embedding | **FaceNet** (InceptionResNetV1) gives a 512-d L2-normalised vector. Two sets of pretrained weights to compare: VGGFace2 and CASIA-WebFace. |
| Indexing | Gallery vectors are clustered with **spherical k-means** (≈ 4·√N clusters) and **stored contiguously by cluster**. Each probe is then a single matrix slice, not a gather. |
| Search | **IVF search:** the query is compared with the centroids, then only with the vectors in the `nprobe` nearest clusters. An exact (flat) mode is available for comparison. |
| Matching | Hits are grouped by identity. The match threshold is **calibrated on LFW** at a 0.1% false-accept rate instead of being hand-picked. |

All of it runs on CPU with no GPU and no external API. The interface is hand-built HTML, CSS and JavaScript on top of a small FastAPI backend (`/api/docs` lists the endpoints). Uploaded photos are handled in memory and never written to disk.

## Two versions

**Browser demo (`docs/`, live on GitHub Pages).** No server at all:

| Stage | How |
|---|---|
| Detection | MediaPipe **BlazeFace** (WebAssembly) on the whole photo plus overlapping zoomed-in tiles, so small faces in group photos are found too; boxes merged, faces kept above 0.7 confidence |
| Embedding | FaceNet VGGFace2 exported to **ONNX**, run with **ONNX Runtime Web**. Weights are stored as float16 and cast to float32 at load: half the download (47 MB), same results (cosine 0.9999994 vs PyTorch) |
| Search | IVF over 106 spherical k-means clusters, float16 embeddings, in plain JavaScript |
| Gallery | Built by `scripts/build_web_gallery.py` with the *same* detector, crop and model, so the browser and the gallery agree (cosine 0.997 to 0.9999 on the held-out samples) |

The sample photos are held out of the gallery, so a match is always a different photo of the same person.
They come with precomputed embeddings and work instantly; the models (about 75 MB) load only when you upload a photo.

**Python version (`src/`, `server/`, `web/`).** MTCNN + FaceNet with a FastAPI backend, two backbones
(VGGFace2 and CASIA-WebFace) and `scripts/evaluate.py` for accuracy, calibration and speed benchmarks.

## Results

Measured by `scripts/build_web_gallery.py` on the browser pipeline:

* **Retrieval:** leave-one-out over every photo whose person has 2+ photos (7,373 queries): Recall@1 96.1%, Recall@5 98.6%, mAP 0.727.
* **Verification:** 27,574 same-person pairs vs 999,489 different-person pairs: ROC AUC 0.9986. The match threshold (0.554) is set at a 0.1% false-accept rate, where 94.7% of same-person pairs pass.
* **Clustered search:** searching 16 of 106 clusters returns the same top match as exact search 97.2% of the time.
* **Detection:** BlazeFace found a face in all 11,442 gallery photos.

## Run locally

Browser version:

```bash
pip install torch torchvision facenet-pytorch mediapipe scikit-learn tqdm onnx
python scripts/build_web_gallery.py --download --out docs/gallery   # ~30 min on a laptop CPU
python scripts/export_onnx.py                                       # writes facenet.onnx; move it to docs/models/
python -m http.server -d docs 8000                                  # open http://localhost:8000
```

Python version:

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps facenet-pytorch==2.6.0
pip install -r requirements.txt                              # pip skips facenet-pytorch, already installed

python scripts/build_gallery.py --download --min-images 1    # downloads LFW (~180 MB), ~25-40 min on CPU
python scripts/evaluate.py --images data/lfw                 # benchmarks + calibrated thresholds
uvicorn server.main:app --port 7860             # open http://localhost:7860
pytest -q                                                    # index unit tests
```

Or with Docker: `docker build -t facefind . && docker run -p 7860:7860 facefind`. The image builds the gallery itself.

## Project layout

```
docs/                      browser demo served by GitHub Pages (engine.js: detection, embedding, IVF search)
server/main.py             FastAPI app: JSON API + serves the web interface
web/                       hand-built interface (HTML, CSS, vanilla JS, no build step)
src/facesearch/
  detector.py              MTCNN detection + alignment, in-memory only
  embedder.py              FaceNet embeddings, batched, L2-normalised
  index.py                 flat + clustered (IVF) cosine index, spherical k-means
  engine.py                detect -> embed -> search -> group by identity
scripts/
  build_gallery.py         LFW -> thumbnails + one index per backbone
  evaluate.py              accuracy, calibration and speed benchmarks
  build_web_gallery.py     gallery + benchmarks for the browser demo
  export_onnx.py           FaceNet -> ONNX with float16 weights
tests/test_index.py        IVF correctness (matches exact search when probing all clusters)
```

## Responsible use

This is a portfolio demo. The gallery has only LFW, a public research dataset of news photos of public figures.
In the browser demo, uploaded images never leave your device. Face recognition can be misused, so don't upload photos of people without their consent.
FaceNet models have known accuracy gaps across demographic groups, and LFW is not demographically balanced.

## Credits

* [facenet-pytorch](https://github.com/timesler/facenet-pytorch) (MTCNN and pretrained InceptionResnetV1 weights)
* [Labeled Faces in the Wild](https://vis-www.cs.umass.edu/lfw/), G. B. Huang et al., University of Massachusetts Amherst
