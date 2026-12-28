---
title: FaceFind
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: CPU face retrieval with MTCNN, FaceNet and a clustered index
---

# FaceFind: face retrieval on CPU

Upload a photo, solo or group. FaceFind detects every face and finds the closest people in a gallery of
public photos (LFW: ~11,000 photos of 5,749 people), in well under a second on a plain CPU.

**Live demo:** [huggingface.co/spaces/BeingVed/FaceFind](https://huggingface.co/spaces/BeingVed/FaceFind) (free CPU, so the first visit after a quiet spell can take a minute to wake up)

<!-- Add a screenshot of the live app: assets/screenshot.png -->

## What it does

| Stage | How |
|---|---|
| Detection | **MTCNN** finds all faces, filters low-confidence detections, and aligns each crop to 160×160. Large photos are downscaled for detection, and boxes are mapped back to full resolution. |
| Embedding | **FaceNet** (InceptionResNetV1) gives a 512-d L2-normalised vector. Two sets of pretrained weights to compare: VGGFace2 and CASIA-WebFace. |
| Indexing | Gallery vectors are clustered with **spherical k-means** (≈ 4·√N clusters) and **stored contiguously by cluster**. Each probe is then a single matrix slice, not a gather. |
| Search | **IVF search:** the query is compared with the centroids, then only with the vectors in the `nprobe` nearest clusters. An exact (flat) mode is available for comparison. |
| Matching | Hits are grouped by identity. The match threshold is **calibrated on LFW** at a 0.1% false-accept rate instead of being hand-picked. |

All of it runs on CPU with no GPU and no external API. The interface is hand-built HTML, CSS and JavaScript on top of a small FastAPI backend (`/api/docs` lists the endpoints). Uploaded photos are handled in memory and never written to disk.

## Results

`scripts/evaluate.py` measures:

* **Retrieval accuracy:** leave-one-out Recall@1, Recall@5 and mAP over every gallery photo whose person has 2+ photos.
* **Verification:** ROC AUC and true-accept rate at 1% and 0.1% false-accept rate (genuine pairs vs 300k impostor pairs). This sets the app's default threshold.
* **Speed:** exact vs clustered search time and Recall@10 at the real gallery size, and at 100k vectors.
  It also times the original prototype, which re-read every embedding file from disk on each query.

The full tables are in [`results/BENCHMARKS.md`](results/BENCHMARKS.md) and in the app's **Benchmarks** tab.

## Run locally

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
tests/test_index.py        IVF correctness (matches exact search when probing all clusters)
```

## Responsible use

This is a portfolio demo. The gallery has only LFW, a public research dataset of news photos of public figures.
Uploaded images are never stored. Face recognition can be misused, so don't upload photos of people without their consent.
FaceNet models have known accuracy gaps across demographic groups, and LFW is not demographically balanced.

## Credits

* [facenet-pytorch](https://github.com/timesler/facenet-pytorch) (MTCNN and pretrained InceptionResnetV1 weights)
* [Labeled Faces in the Wild](https://vis-www.cs.umass.edu/lfw/), G. B. Huang et al., University of Massachusetts Amherst
