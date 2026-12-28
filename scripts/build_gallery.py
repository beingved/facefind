"""Build the searchable gallery from LFW (Labeled Faces in the Wild).

    python scripts/build_gallery.py --download           # fetch LFW (~180 MB) and build
    python scripts/build_gallery.py --lfw-dir data/lfw   # use an extracted copy

Writes gallery/index_<backbone>.npz, gallery/thumbs/*.jpg and gallery/meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facesearch import BACKBONES, FaceDetector, FaceEmbedder, FaceIndex, load_image  # noqa: E402

LFW_URL = "https://vis-www.cs.umass.edu/lfw/lfw.tgz"


def download_lfw(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "lfw"
    if target.exists():
        return target
    archive = data_dir / "lfw.tgz"
    if not archive.exists():
        print(f"Downloading {LFW_URL} ...")
        urllib.request.urlretrieve(LFW_URL, archive)
    print("Extracting ...")
    with tarfile.open(archive) as tf:
        tf.extractall(data_dir, filter="data")
    return target


def save_thumbnail(img, box, path: Path, size: int = 128) -> None:
    """Square crop around the face with some context, small JPEG for the UI."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * 0.8
    crop = img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    crop.resize((size, size)).save(path, "JPEG", quality=82)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw-dir", type=Path)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "gallery")
    ap.add_argument("--min-images", type=int, default=1, help="skip people with fewer images")
    ap.add_argument("--max-per-person", type=int, default=20, help="cap very frequent people (e.g. G. W. Bush)")
    ap.add_argument("--limit-people", type=int, default=0, help="debug: only the first N people")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    lfw_dir = args.lfw_dir or (download_lfw(ROOT / "data") if args.download else None)
    if lfw_dir is None or not lfw_dir.exists():
        ap.error("pass --lfw-dir <extracted lfw folder> or --download")

    people = sorted(p for p in lfw_dir.iterdir() if p.is_dir())
    jobs = []
    for person in people:
        imgs = sorted(person.glob("*.jpg"))
        if len(imgs) >= args.min_images:
            jobs.extend(imgs[: args.max_per_person])
    if args.limit_people:
        keep = {p.name for p in people[: args.limit_people]}
        jobs = [j for j in jobs if j.parent.name in keep]
    print(f"{len(jobs)} images from {len({j.parent.name for j in jobs})} people")

    thumbs = args.out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    detector = FaceDetector()
    embedders = {b: FaceEmbedder(b) for b in BACKBONES}
    vectors: dict[str, list] = defaultdict(list)

    # Embed in small batches so memory stays flat even for the full 13k-image LFW.
    buffer, labels, file_ids, missed = [], [], [], []

    def flush() -> None:
        if buffer:
            batch = torch.stack(buffer)
            for b, emb in embedders.items():
                vectors[b].append(emb.embed(batch))
            buffer.clear()

    t0 = time.time()
    for n, path in enumerate(jobs, 1):
        img = load_image(path)
        face = detector.detect_primary(img)
        if face is None:
            missed.append(path.name)
            continue
        save_thumbnail(img, face.box, thumbs / f"{path.stem}.jpg")
        buffer.append(face.tensor)
        labels.append(path.parent.name.replace("_", " "))
        file_ids.append(path.stem)
        if len(buffer) == 128:
            flush()
        if n % 500 == 0:
            print(f"  processed {n}/{len(jobs)}  ({time.time() - t0:.0f}s)")
    flush()
    print(f"Faces found in {len(file_ids)}/{len(jobs)} images ({len(missed)} missed)")

    for backbone, parts in vectors.items():
        index = FaceIndex(np.concatenate(parts), labels, file_ids).build_ivf()
        index.save(args.out / f"index_{backbone}.npz")
        print(f"  {backbone}: {len(index)} vectors in {len(index.centroids)} clusters")

    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(
        {
            "source": "LFW - Labeled Faces in the Wild (University of Massachusetts Amherst)",
            "source_url": "https://vis-www.cs.umass.edu/lfw/",
            "n_images": len(file_ids),
            "n_identities": len(set(labels)),
            "max_per_person": args.max_per_person,
            "built": time.strftime("%Y-%m-%d"),
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
