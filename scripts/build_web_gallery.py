"""Build the gallery and benchmarks for the in-browser FaceFind demo.

Uses exactly the pipeline the browser runs, so the gallery and the live demo match:
MediaPipe BlazeFace (short range) finds the face, the box is squared and padded, the crop is resized
to 160x160 and FaceNet (InceptionResnetV1, VGGFace2 weights) turns it into a 512-d unit vector.

Writes to --out (default ./web-gallery):
  embeddings.f16      float16 [N, 512], stored contiguously by IVF cluster
  centroids.f32       float32 [K, 512] spherical k-means centroids
  meta.json           names, per-face person/photo number, cluster offsets, calibrated threshold
  thumbs/sheet_*.jpg  10x10 sprite sheets of 96 px face thumbnails (same order as embeddings)
  samples/*.jpg       held-out query photos (not in the gallery) for the demo's sample buttons
  parity.json         a few reference embeddings, to check the browser gives the same numbers
  BENCHMARKS.md, benchmarks.json   accuracy and speed

    pip install "numpy<2" mediapipe scikit-learn tqdm
    python build_web_gallery.py --download          # fetches LFW (~180 MB) on the first run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

LFW_URLS = ["https://vis-www.cs.umass.edu/lfw/lfw.tgz",
            "https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/lfw.tgz",  # mirror
            "https://ndownloader.figshare.com/files/5976018"]
LFW_SHA256 = "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"  # same as scikit-learn checks
DETECTOR_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
CROP_SCALE = 1.2      # square box side = CROP_SCALE * max(w, h); keep in sync with web/face.js
THUMB_SCALE = 1.6     # thumbnails show a little more context than the crop
THUMB, SHEET = 96, 10
SAMPLE_PEOPLE = 8


def fetch(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def get_lfw(data: Path) -> Path:
    target = data / "lfw"
    if target.exists():
        return target
    data.mkdir(parents=True, exist_ok=True)
    archive = data / "lfw.tgz"
    for url in LFW_URLS:
        try:
            fetch(url, archive)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest != LFW_SHA256:
                raise ValueError("checksum doesn't match the official lfw.tgz")
            break
        except Exception as e:  # try the next mirror
            print(f"  failed ({e})")
    else:
        raise SystemExit("Couldn't download LFW. Download lfw.tgz yourself and pass --lfw-dir.")
    print("Extracting…")
    with tarfile.open(archive) as t:
        t.extractall(data, filter="data")
    return target


def square_box(b, scale, w, h):
    cx, cy = b.origin_x + b.width / 2, b.origin_y + b.height / 2
    s = max(b.width, b.height) * scale
    return (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)


def crop(img: Image.Image, box, size: int) -> Image.Image:
    # PIL pads out-of-image areas with black, the same as the browser's canvas.
    return img.crop(tuple(round(v) for v in box)).resize((size, size), Image.BILINEAR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw-dir", type=Path)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("web-gallery"))
    ap.add_argument("--max-per-person", type=int, default=20)
    ap.add_argument("--clusters", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit-people", type=int, default=0, help="quick test: only the first N people")
    args = ap.parse_args()

    import mediapipe as mp
    import torch
    from facenet_pytorch import InceptionResnetV1
    from sklearn.cluster import KMeans
    from sklearn.metrics import roc_auc_score
    from tqdm import tqdm

    torch.set_num_threads(os.cpu_count() or 4)
    out = args.out
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    lfw = args.lfw_dir or (get_lfw(Path("data")) if args.download else None)
    if lfw is None or not lfw.exists():
        ap.error("pass --lfw-dir <extracted lfw folder> or --download")

    det_path = out / "blaze_face_short_range.tflite"
    if not det_path.exists():
        fetch(DETECTOR_URL, det_path)
    detector = mp.tasks.vision.FaceDetector.create_from_options(mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(det_path)), min_detection_confidence=0.5))
    # facenet-pytorch's weights (from its official GitHub release) use the old torch.save format, which
    # PyTorch 2.6+ refuses to load by default. Allow it for this one trusted download.
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{"weights_only": False, **k})
    model = InceptionResnetV1(pretrained="vggface2").eval()
    torch.load = _load

    # People and photos; hold out one photo each from a few well-known people as demo samples.
    people = sorted(p for p in lfw.iterdir() if p.is_dir())
    if args.limit_people:
        people = people[: args.limit_people]
    photos = {p.name: sorted(p.glob("*.jpg"))[: args.max_per_person] for p in people}
    big = sorted((n for n in photos if len(photos[n]) >= (15 if not args.limit_people else 3)), key=lambda n: -len(photos[n]))[:SAMPLE_PEOPLE]
    held_out = {n: photos[n].pop() for n in big}

    names = sorted(photos)
    jobs = [(i, f) for i, n in enumerate(names) for f in photos[n]]
    sample_jobs = [(names.index(n), f) for n, f in held_out.items()]

    def detect(img: Image.Image):
        arr = np.asarray(img)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        if not res.detections:
            return None
        cx, cy = img.width / 2, img.height / 2  # LFW: the labelled face is the centred one
        return min((d.bounding_box for d in res.detections),
                   key=lambda b: (b.origin_x + b.width / 2 - cx) ** 2 + (b.origin_y + b.height / 2 - cy) ** 2)

    def embed(crops):
        x = np.stack([np.asarray(c, dtype=np.float32) for c in crops])
        x = torch.from_numpy((x - 127.5) / 128.0).permute(0, 3, 1, 2)
        with torch.no_grad():
            e = model(x).numpy()
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    t0 = time.time()
    emb, person, photo_no, thumbs, misses = [], [], [], [], 0
    det_ms, emb_ms = [], []
    batch = []

    def flush():
        if not batch:
            return
        t = time.perf_counter()
        e = embed([b[2] for b in batch])
        emb_ms.append((time.perf_counter() - t) * 1000 / len(batch))
        for (pi, no, _, th), v in zip(batch, e):
            emb.append(v); person.append(pi); photo_no.append(no); thumbs.append(th)
        batch.clear()

    for pi, f in tqdm(jobs, desc="Faces"):
        img = Image.open(f).convert("RGB")
        t = time.perf_counter()
        b = detect(img)
        det_ms.append((time.perf_counter() - t) * 1000)
        if b is None:
            misses += 1
            continue
        batch.append((pi, int(f.stem.rsplit("_", 1)[1]), crop(img, square_box(b, CROP_SCALE, *img.size), 160),
                      crop(img, square_box(b, THUMB_SCALE, *img.size), THUMB)))
        if len(batch) >= args.batch:
            flush()
    flush()
    build_s = time.time() - t0

    E = np.asarray(emb, dtype=np.float32)
    P = np.asarray(person)
    N = len(E)
    print(f"Embedded {N} faces ({misses} photos had no detected face) in {build_s / 60:.1f} min")

    # ---------------------------------------------------------------- evaluation
    print("Evaluating…")
    multi = np.where(np.bincount(P, minlength=len(names))[P] >= 2)[0]
    r1 = r5 = ap_sum = 0.0
    for s in range(0, len(multi), 512):
        q = multi[s:s + 512]
        S = E[q] @ E.T
        S[np.arange(len(q)), q] = -np.inf  # leave the query itself out
        order = np.argsort(-S, axis=1)
        rel = P[order] == P[q][:, None]
        r1 += rel[:, 0].sum()
        r5 += rel[:, :5].any(axis=1).sum()
        hits = np.cumsum(rel, axis=1)
        ranks = np.arange(1, N + 1)
        ap_sum += (((hits / ranks) * rel).sum(axis=1) / rel.sum(axis=1)).sum()
    nq = len(multi)

    gen = []
    for pi in np.unique(P[multi]):
        idx = np.where(P == pi)[0]
        G = E[idx] @ E[idx].T
        gen.extend(G[np.triu_indices(len(idx), 1)])
    rng = np.random.default_rng(0)
    imp = []
    for _ in range(10):  # 1M random pairs, in chunks to keep memory low
        a, b = rng.integers(0, N, 100_000), rng.integers(0, N, 100_000)
        keep = P[a] != P[b]
        imp.append(np.einsum("ij,ij->i", E[a[keep]], E[b[keep]]))
    imp = np.concatenate(imp)
    gen = np.asarray(gen)
    thr = float(np.quantile(imp, 0.999))  # FAR 0.1%
    auc = float(roc_auc_score(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp]))
    tar = float((gen >= thr).mean())

    # ---------------------------------------------------------------- IVF index
    k = min(args.clusters, max(2, int(np.sqrt(N))))
    km = KMeans(k, n_init=3, random_state=0).fit(E)
    C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    assign = np.argmax(E @ C.T, axis=1)
    order = np.argsort(assign, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(assign, minlength=k))].tolist()
    E2, P2 = E[order], P[order]

    def ivf_top1(i, nprobe):  # best match for item i, excluding itself, searching nprobe clusters
        qv = E2[i]
        best, bi = -2.0, -1
        for c in np.argsort(-(C @ qv))[:nprobe]:
            s = E2[offsets[c]:offsets[c + 1]] @ qv
            if offsets[c] <= i < offsets[c + 1]:
                s[i - offsets[c]] = -2.0
            if len(s) and s.max() > best:
                best, bi = float(s.max()), offsets[c] + int(s.argmax())
        return bi

    probe = rng.choice(N, min(N, 1000), replace=False)
    S = E2[probe] @ E2.T
    S[np.arange(len(probe)), probe] = -2.0
    exact = np.argmax(S, axis=1)
    ivf_recall = {}
    for nprobe in (4, 8, 16):
        ivf_recall[nprobe] = float(np.mean([ivf_top1(i, nprobe) == exact[j] for j, i in enumerate(probe)]))

    # ---------------------------------------------------------------- write outputs
    E2.astype(np.float16).tofile(out / "embeddings.f16")
    C.astype(np.float32).tofile(out / "centroids.f32")
    for s in range(0, N, SHEET * SHEET):
        sheet = Image.new("RGB", (SHEET * THUMB, SHEET * THUMB))
        for j, i in enumerate(order[s:s + SHEET * SHEET]):
            sheet.paste(thumbs[i], ((j % SHEET) * THUMB, (j // SHEET) * THUMB))
        sheet.save(out / "thumbs" / f"sheet_{s // (SHEET * SHEET):03d}.jpg", quality=82)

    samples, parity = [], []
    for pi, f in sample_jobs:
        img = Image.open(f).convert("RGB")
        img.save(out / "samples" / f.name, quality=90)
        t = time.perf_counter()
        b = detect(img)
        t_det = (time.perf_counter() - t) * 1000
        if b is None:
            continue
        t = time.perf_counter()
        e = embed([crop(img, square_box(b, CROP_SCALE, *img.size), 160)])[0]
        t_emb = (time.perf_counter() - t) * 1000
        vec = [round(float(v), 5) for v in e]
        box = [round(v, 2) for v in (b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height)]
        samples.append({"file": f"samples/{f.name}", "name": names[pi].replace("_", " "), "box": box,
                        "embedding": vec, "timings": {"detect": t_det, "embed": t_emb}})
        parity.append({"file": f"samples/{f.name}", "box": box, "embedding": vec})

    res = {
        "faces": N, "people": int(len(np.unique(P))), "photos_without_face": misses,
        "queries": int(nq), "recall_at_1": float(r1 / nq), "recall_at_5": float(r5 / nq), "mAP": float(ap_sum / nq),
        "roc_auc": auc, "threshold_far_0_1pct": thr, "tar_at_far_0_1pct": tar,
        "genuine_pairs": int(len(gen)), "impostor_pairs": int(len(imp)),
        "ivf_clusters": k, "ivf_top1_recall": {str(k): v for k, v in ivf_recall.items()},
        "python_detect_ms": float(np.median(det_ms)), "python_embed_ms": float(np.median(emb_ms)),
        "build_minutes": build_s / 60, "crop_scale": CROP_SCALE,
    }
    meta = {"names": [n.replace("_", " ") for n in names], "person": P2.tolist(),
            "photo": np.asarray(photo_no)[order].tolist(), "offsets": offsets, "dim": 512,
            "thumb": THUMB, "sheet": SHEET, "threshold": thr, "samples": samples, "benchmarks": res}
    (out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    (out / "parity.json").write_text(json.dumps(parity))
    (out / "benchmarks.json").write_text(json.dumps(res, indent=2))
    md = f"""# FaceFind benchmarks

Gallery: LFW, {N:,} faces of {res['people']:,} people (up to {args.max_per_person} photos each).
Pipeline: MediaPipe BlazeFace detection, FaceNet (InceptionResnetV1, VGGFace2) 512-d embeddings, cosine similarity.
{misses} photos had no detected face and were skipped.

## Retrieval (leave-one-out over {nq:,} queries from people with 2+ photos)
| Metric | Value |
|---|---|
| Recall@1 | {res['recall_at_1']:.1%} |
| Recall@5 | {res['recall_at_5']:.1%} |
| mAP | {res['mAP']:.3f} |

## Verification ({len(gen):,} genuine and {len(imp):,} impostor pairs)
| Metric | Value |
|---|---|
| ROC AUC | {auc:.4f} |
| Threshold at 0.1% false-accept rate | {thr:.3f} |
| True-accept rate at that threshold | {tar:.1%} |

## IVF index ({k} clusters)
| Clusters searched | Top-1 same as exact search |
|---|---|
""" + "".join(f"| {k} | {v:.1%} |\n" for k, v in ivf_recall.items())
    (out / "BENCHMARKS.md").write_text(md)
    print(md)
    print(f"Done. Output in {out.resolve()}")


if __name__ == "__main__":
    main()
