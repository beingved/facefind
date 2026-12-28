"""Measure accuracy and speed; write results/BENCHMARKS.md and calibrated thresholds.

    python scripts/evaluate.py                       # accuracy + search speed
    python scripts/evaluate.py --images data/lfw     # also time detection + embedding
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facesearch import BACKBONES, FaceDetector, FaceEmbedder, FaceIndex, load_image  # noqa: E402

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- accuracy
def retrieval_metrics(v: np.ndarray, labels: np.ndarray) -> dict:
    """Leave-one-out: every image whose person has 2+ photos queries the rest of the gallery."""
    uniq, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    queries = np.where(counts[inv] >= 2)[0]
    r1 = r5 = ap_sum = 0.0
    for start in range(0, len(queries), 512):
        q = queries[start : start + 512]
        s = v[q] @ v.T
        s[np.arange(len(q)), q] = -np.inf  # drop the query itself
        order = np.argsort(-s, axis=1)
        rel = (inv[order] == inv[q][:, None]) & (order != q[:, None])  # the query itself is not a hit
        r1 += rel[:, 0].sum()
        r5 += rel[:, :5].any(1).sum()
        hits = np.cumsum(rel, axis=1)
        prec = hits / np.arange(1, rel.shape[1] + 1)
        ap_sum += ((prec * rel).sum(1) / rel.sum(1)).sum()
    n = len(queries)
    return {"queries": int(n), "recall@1": r1 / n, "recall@5": r5 / n, "mAP": ap_sum / n}


def verification_metrics(v: np.ndarray, labels: np.ndarray, n_impostor: int = 300_000) -> dict:
    _, inv = np.unique(labels, return_inverse=True)
    genuine = []
    for c in np.unique(inv):
        idx = np.where(inv == c)[0]
        if len(idx) > 1:
            s = v[idx] @ v[idx].T
            genuine.append(s[np.triu_indices(len(idx), 1)])
    genuine = np.concatenate(genuine)
    a, b = rng.integers(len(v), size=(2, n_impostor * 2))
    keep = inv[a] != inv[b]
    a, b = a[keep][:n_impostor], b[keep][:n_impostor]
    impostor = np.einsum("ij,ij->i", v[a], v[b])
    out = {
        "genuine_pairs": int(len(genuine)),
        "impostor_pairs": int(len(impostor)),
        "roc_auc": float(roc_auc_score(np.r_[np.ones_like(genuine), np.zeros_like(impostor)], np.r_[genuine, impostor])),
    }
    for far in (1e-2, 1e-3):
        thr = float(np.quantile(impostor, 1 - far))
        out[f"threshold@FAR={far:g}"] = thr
        out[f"TAR@FAR={far:g}"] = float((genuine >= thr).mean())
    return out


# ------------------------------------------------------------------- speed
def time_queries(fn, queries: np.ndarray, repeat: int = 1) -> float:
    fn(queries[0])  # warm-up
    t = time.perf_counter()
    for _ in range(repeat):
        for q in queries:
            fn(q)
    return (time.perf_counter() - t) * 1000 / (len(queries) * repeat)


def original_disk_scan(v: np.ndarray, queries: np.ndarray) -> float:
    """The first version re-read every .npy file from disk on each search. Time that."""
    with tempfile.TemporaryDirectory() as d:
        for i, vec in enumerate(v):
            np.save(f"{d}/{i}.npy", vec)
        files = sorted(Path(d).iterdir())

        def search(q):
            best = []
            for f in files:
                g = np.load(f)
                best.append(float(np.dot(q, g) / (np.linalg.norm(q) * np.linalg.norm(g))))
            return best

        return time_queries(search, queries[:20])


def synthetic_gallery(v: np.ndarray, n: int) -> np.ndarray:
    """Scale the real gallery up with jittered copies so it keeps realistic cluster structure."""
    base = v[rng.integers(len(v), size=n - len(v))]
    noise = rng.standard_normal(base.shape).astype(np.float32) * 0.04
    extra = base + noise
    extra /= np.linalg.norm(extra, axis=1, keepdims=True)
    return np.concatenate([v, extra]).astype(np.float32)


def speed_table(v: np.ndarray, sizes: list[int], n_queries: int = 200) -> list[dict]:
    rows = []
    for n in sizes:
        g = v if n <= len(v) else synthetic_gallery(v, n)
        q = g[rng.integers(len(g), size=n_queries)] + rng.standard_normal((n_queries, g.shape[1])).astype(np.float32) * 0.03
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        idx = FaceIndex(g, np.zeros(len(g)), np.zeros(len(g)))
        flat_ms = time_queries(lambda x: idx.search(x, 10, "flat"), q)
        t = time.perf_counter()
        idx.build_ivf()
        build_s = time.perf_counter() - t
        # build_ivf reorders rows, so take the exact neighbours after building
        exact = idx.search(q, 10, "flat")[1]
        exact_ids = [set(r) for r in exact.tolist()]
        row = {"gallery": len(g), "flat_ms": flat_ms, "clusters": len(idx.centroids), "ivf_build_s": build_s}
        for nprobe in (8, 16, 32):
            ms = time_queries(lambda x: idx.search(x, 10, "ivf", nprobe), q)
            got = idx.search(q, 10, "ivf", nprobe)[1]
            recall = np.mean([len(set(r) & e) / 10 for r, e in zip(got.tolist(), exact_ids)])
            row[f"ivf{nprobe}_ms"] = ms
            row[f"ivf{nprobe}_recall@10"] = float(recall)
        rows.append(row)
        print(f"  N={len(g):>9,}  flat {flat_ms:7.3f} ms | ivf16 {row['ivf16_ms']:6.3f} ms, recall {row['ivf16_recall@10']:.3f}")
    return rows


def pipeline_latency(image_dir: Path, n: int = 60) -> dict:
    paths = sorted(image_dir.rglob("*.jpg"))
    paths = [paths[i] for i in rng.choice(len(paths), min(n, len(paths)), replace=False)]
    det = FaceDetector()
    out = {}
    imgs = [load_image(p) for p in paths]
    det.detect(imgs[0])
    t = time.perf_counter()
    faces = [det.detect_primary(im) for im in imgs]
    out["detect_ms"] = (time.perf_counter() - t) * 1000 / len(imgs)
    faces = [f.tensor for f in faces if f is not None]
    for b in BACKBONES:
        e = FaceEmbedder(b)
        e.embed(faces[:1])
        t = time.perf_counter()
        for f in faces:
            e.embed([f])
        out[f"embed_{b}_ms"] = (time.perf_counter() - t) * 1000 / len(faces)
    out["image_size"] = f"{imgs[0].width}x{imgs[0].height}"
    return out


# ----------------------------------------------------------------- report
def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_report(res: dict, path: Path) -> None:
    L = ["# Benchmarks", "", f"Gallery: {res['gallery']['n_images']:,} face images of "
         f"{res['gallery']['n_identities']:,} people from LFW. CPU: {res['cpu']}.", ""]
    L += ["## Retrieval accuracy", "",
          "Leave-one-out: each photo of a person with 2+ photos is used as a query against everything else.", "",
          "| Backbone | Recall@1 | Recall@5 | mAP | ROC AUC | TAR @ FAR 0.1% | Threshold @ FAR 0.1% |",
          "|---|---|---|---|---|---|---|"]
    for b, m in res["accuracy"].items():
        r, vf = m["retrieval"], m["verification"]
        L.append(f"| {b} | {fmt_pct(r['recall@1'])} | {fmt_pct(r['recall@5'])} | {fmt_pct(r['mAP'])} | "
                 f"{vf['roc_auc']:.4f} | {fmt_pct(vf['TAR@FAR=0.001'])} | {vf['threshold@FAR=0.001']:.3f} |")
    L += ["", f"Queries: {next(iter(res['accuracy'].values()))['retrieval']['queries']:,}. "
          "The app's default match threshold is the FAR 0.1% value: about 1 in 1,000 different-person pairs scores above it.", ""]

    if "pipeline" in res:
        p = res["pipeline"]
        L += ["## End-to-end latency per image", "",
              f"Detection on {p['image_size']} images; embedding is one face, batch size 1.", "",
              "| Stage | ms |", "|---|---|", f"| MTCNN detection + alignment | {p['detect_ms']:.1f} |"]
        L += [f"| Embedding ({b}) | {p[f'embed_{b}_ms']:.1f} |" for b in BACKBONES]
        L.append("")

    L += ["## Search speed", "",
          "Time per query, top-10, after the index is loaded in memory.",
          "Galleries above the real size are padded with jittered copies of real vectors.", "",
          f"Original version (re-reads every `.npy` from disk per query), {res['gallery']['n_images']:,} vectors: "
          f"**{res['original_disk_scan_ms']:.0f} ms/query**.", "",
          "Recall@10 is the share of the exact top-10 that the clustered search also returns.", "",
          "| Gallery size | Clusters | Exact (ms) | nprobe 8 (ms / recall) | nprobe 16 (ms / recall) | nprobe 32 (ms / recall) |",
          "|---|---|---|---|---|---|"]
    for r in res["speed"]:
        cells = " | ".join(f"{r[f'ivf{p}_ms']:.2f} / {fmt_pct(r[f'ivf{p}_recall@10'])}" for p in (8, 16, 32))
        L.append(f"| {r['gallery']:,} | {r['clusters']} | {r['flat_ms']:.2f} | {cells} |")
    L += ["", "Exact search is already fast for a gallery of a few thousand faces; clustering pays off as the gallery grows.", ""]
    path.write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", type=Path, default=ROOT / "gallery")
    ap.add_argument("--images", type=Path, help="folder of raw images to time detection + embedding")
    ap.add_argument("--sizes", default="0,100000,500000", help="search-speed gallery sizes (0 = real size)")
    args = ap.parse_args()

    import platform
    import os
    meta_path = args.gallery / "meta.json"
    meta = json.loads(meta_path.read_text())
    res = {"gallery": {k: meta[k] for k in ("n_images", "n_identities")},
           "cpu": f"{os.cpu_count()} cores, {platform.machine()}", "accuracy": {}}

    thresholds = {}
    for b in BACKBONES:
        idx = FaceIndex.load(args.gallery / f"index_{b}.npz")
        print(f"[{b}] accuracy ...")
        ret = retrieval_metrics(idx.vectors, idx.labels)
        ver = verification_metrics(idx.vectors, idx.labels)
        res["accuracy"][b] = {"retrieval": ret, "verification": ver}
        thresholds[b] = round(ver["threshold@FAR=0.001"], 3)
        print(f"  R@1 {ret['recall@1']:.3f}  mAP {ret['mAP']:.3f}  AUC {ver['roc_auc']:.4f}")

    v = FaceIndex.load(args.gallery / "index_vggface2.npz").vectors
    print("original disk-scan baseline ...")
    res["original_disk_scan_ms"] = original_disk_scan(v, v[:20])
    print("search speed ...")
    sizes = [int(s) or len(v) for s in args.sizes.split(",")]
    res["speed"] = speed_table(v, sizes)
    if args.images:
        print("pipeline latency ...")
        res["pipeline"] = pipeline_latency(args.images)

    meta["thresholds"] = thresholds
    meta_path.write_text(json.dumps(meta, indent=2))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    write_report(res, out / "BENCHMARKS.md")
    print((out / "BENCHMARKS.md").read_text())


if __name__ == "__main__":
    main()
