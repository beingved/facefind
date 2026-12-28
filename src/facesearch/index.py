"""Vector index for cosine-similarity face search on CPU.

Two search modes:

* ``flat``  exact search: one matrix multiply against every gallery vector.
* ``ivf``   clustered search (inverted file): the gallery is split into k-means
            clusters ahead of time and stored contiguously by cluster. A query is
            compared with the cluster centroids first, then only against the
            vectors in its ``nprobe`` nearest clusters.

All vectors are L2-normalised, so the dot product equals cosine similarity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k along the last axis of a 1-D score vector, sorted descending."""
    k = min(k, scores.shape[-1])
    if k <= 0:
        return np.empty(0, np.float32), np.empty(0, np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return scores[idx], idx


def spherical_kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k-means on the unit sphere (cosine distance). Returns (centroids, assignment)."""
    rng = np.random.default_rng(seed)
    # k-means++ style seeding keeps clusters balanced on small galleries
    centroids = np.empty((k, x.shape[1]), np.float32)
    centroids[0] = x[rng.integers(len(x))]
    closest = 1.0 - x @ centroids[0]
    for c in range(1, k):
        p = np.clip(closest, 0, None) ** 2
        p = p / p.sum() if p.sum() > 0 else None
        centroids[c] = x[rng.choice(len(x), p=p)]
        closest = np.minimum(closest, 1.0 - x @ centroids[c])
    assign = np.full(len(x), -1, np.int64)
    for _ in range(iters):
        new_assign = np.argmax(x @ centroids.T, axis=1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            members = x[assign == c]
            if len(members):
                centroids[c] = members.sum(0)
            else:  # re-seed an empty cluster with a random point
                centroids[c] = x[rng.integers(len(x))]
        centroids = _normalise(centroids)
    return centroids, assign


@dataclass
class FaceIndex:
    vectors: np.ndarray                     # (N, D) float32, unit norm
    labels: np.ndarray                      # (N,) identity name per vector
    file_ids: np.ndarray                    # (N,) thumbnail id per vector
    centroids: np.ndarray | None = None     # (K, D) IVF centroids
    offsets: np.ndarray | None = None       # (K+1,) cluster c lives in rows offsets[c]:offsets[c+1]
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vectors = _normalise(self.vectors)
        self.labels = np.asarray(self.labels)
        self.file_ids = np.asarray(self.file_ids)

    def __len__(self) -> int:
        return len(self.vectors)

    # ------------------------------------------------------------------ build
    def build_ivf(self, n_clusters: int | None = None, seed: int = 0) -> "FaceIndex":
        """Cluster the gallery and reorder rows so each cluster is one contiguous block.

        Contiguous blocks mean a probe is a plain slice (no gather), which is what
        makes the clustered search fast on CPU.
        """
        n = len(self)
        k = n_clusters or max(1, int(round(4 * np.sqrt(n))))
        k = min(k, n)
        # Train on a sample (like FAISS: ~64 points per cluster is plenty), then assign everything.
        rng = np.random.default_rng(seed)
        train = self.vectors if n <= 64 * k else self.vectors[rng.choice(n, 64 * k, replace=False)]
        centroids, _ = spherical_kmeans(train, k, seed=seed)
        assign = np.concatenate(
            [np.argmax(self.vectors[i : i + 65536] @ centroids.T, axis=1) for i in range(0, n, 65536)]
        )
        order = np.argsort(assign, kind="stable")
        self.vectors = np.ascontiguousarray(self.vectors[order])
        self.labels = self.labels[order]
        self.file_ids = self.file_ids[order]
        counts = np.bincount(assign, minlength=k)
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.centroids = centroids
        return self

    # ----------------------------------------------------------------- search
    def search(self, query: np.ndarray, k: int = 5, mode: str = "flat", nprobe: int = 8):
        """query: (D,) or (M, D). Returns (scores, row_ids), each (M, k)."""
        q = _normalise(np.atleast_2d(query))
        if mode == "ivf" and self.centroids is None:
            raise ValueError("IVF index not built: call build_ivf() first")
        all_s, all_i = [], []
        for row in q:
            if mode == "flat":
                s, i = _topk(self.vectors @ row, k)
            elif mode == "ivf":
                s, i = self._search_ivf(row, k, nprobe)
            else:
                raise ValueError(f"Unknown mode '{mode}'")
            pad = k - len(s)
            all_s.append(np.pad(s, (0, pad), constant_values=-np.inf))
            all_i.append(np.pad(i, (0, pad), constant_values=-1))
        return np.stack(all_s), np.stack(all_i)

    def _search_ivf(self, q: np.ndarray, k: int, nprobe: int):
        nprobe = min(nprobe, len(self.centroids))
        _, probe = _topk(self.centroids @ q, nprobe)
        best_s, best_i = [], []
        for c in probe:
            lo, hi = self.offsets[c], self.offsets[c + 1]
            if hi == lo:
                continue
            s, i = _topk(self.vectors[lo:hi] @ q, k)
            best_s.append(s)
            best_i.append(i + lo)
        if not best_s:
            return np.empty(0, np.float32), np.empty(0, np.int64)
        s, i = np.concatenate(best_s), np.concatenate(best_i)
        top_s, pos = _topk(s, k)
        return top_s, i[pos]

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            vectors=self.vectors.astype(np.float16),  # half precision halves the file size
            labels=self.labels,
            file_ids=self.file_ids,
            centroids=self.centroids if self.centroids is not None else np.zeros((0, self.vectors.shape[1])),
            offsets=self.offsets if self.offsets is not None else np.zeros(0, np.int64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "FaceIndex":
        d = np.load(path, allow_pickle=False)
        centroids = d["centroids"] if len(d["centroids"]) else None
        offsets = d["offsets"] if len(d["offsets"]) else None
        return cls(
            vectors=d["vectors"].astype(np.float32),
            labels=d["labels"],
            file_ids=d["file_ids"],
            centroids=centroids.astype(np.float32) if centroids is not None else None,
            offsets=offsets,
        )
