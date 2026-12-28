"""End-to-end search: image -> faces -> embeddings -> ranked gallery matches."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .detector import DetectedFace, FaceDetector
from .embedder import BACKBONES, FaceEmbedder
from .index import FaceIndex

DEFAULT_THRESHOLDS = {"vggface2": 0.55, "casia-webface": 0.55}


@dataclass
class Match:
    identity: str
    score: float          # cosine similarity in [-1, 1]
    file_id: str


@dataclass
class FaceResult:
    face: DetectedFace
    matches: list[Match]  # best match per identity, sorted, above threshold


@dataclass
class SearchReport:
    faces: list[FaceResult]
    timings_ms: dict[str, float] = field(default_factory=dict)


class FaceSearchEngine:
    def __init__(self, gallery_dir: str | Path = "gallery", device: str = "cpu"):
        self.gallery_dir = Path(gallery_dir)
        self.device = device
        self.detector = FaceDetector(device=device)
        self._embedders: dict[str, FaceEmbedder] = {}
        self._indexes: dict[str, FaceIndex] = {}
        meta_path = self.gallery_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # Models and indexes load lazily, so switching backbone in the UI costs one load.
    def embedder(self, backbone: str) -> FaceEmbedder:
        if backbone not in self._embedders:
            self._embedders[backbone] = FaceEmbedder(backbone, device=self.device)
        return self._embedders[backbone]

    def index(self, backbone: str) -> FaceIndex:
        if backbone not in self._indexes:
            self._indexes[backbone] = FaceIndex.load(self.gallery_dir / f"index_{backbone}.npz")
        return self._indexes[backbone]

    def available_backbones(self) -> list[str]:
        return [b for b in BACKBONES if (self.gallery_dir / f"index_{b}.npz").exists()]

    def default_threshold(self, backbone: str) -> float:
        return float(self.meta.get("thresholds", {}).get(backbone, DEFAULT_THRESHOLDS[backbone]))

    def thumbnail_path(self, file_id: str) -> Path:
        return self.gallery_dir / "thumbs" / f"{file_id}.jpg"

    def search(
        self,
        image: Image.Image,
        backbone: str = "vggface2",
        top_identities: int = 5,
        threshold: float | None = None,
        mode: str = "ivf",
        nprobe: int = 8,
        max_faces: int = 10,
        exclude_file_id: str | None = None,
    ) -> SearchReport:
        threshold = self.default_threshold(backbone) if threshold is None else threshold
        timings: dict[str, float] = {}

        t = time.perf_counter()
        faces = self.detector.detect(image, max_faces=max_faces)
        timings["detect"] = (time.perf_counter() - t) * 1000
        if not faces:
            return SearchReport([], timings)

        t = time.perf_counter()
        emb = self.embedder(backbone).embed([f.tensor for f in faces])
        timings["embed"] = (time.perf_counter() - t) * 1000

        index = self.index(backbone)
        # Ask for extra neighbours so that after grouping by identity we still have enough people.
        k = min(len(index), top_identities * 8 + 1)
        t = time.perf_counter()
        scores, ids = index.search(emb, k=k, mode=mode, nprobe=nprobe)
        timings["search"] = (time.perf_counter() - t) * 1000

        results = []
        for face, s_row, i_row in zip(faces, scores, ids):
            best: dict[str, Match] = {}
            for s, i in zip(s_row, i_row):
                if i < 0 or s < threshold:
                    continue
                fid = str(index.file_ids[i])
                if fid == exclude_file_id:
                    continue
                name = str(index.labels[i])
                if name not in best:  # rows are sorted, so the first hit per identity is its best
                    best[name] = Match(name, float(s), fid)
            matches = sorted(best.values(), key=lambda m: -m.score)[:top_identities]
            results.append(FaceResult(face, matches))
        return SearchReport(results, timings)
