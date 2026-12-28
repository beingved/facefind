import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facesearch.index import FaceIndex  # noqa: E402


def make(n=2000, d=64, people=100, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((people, d))
    labels = rng.integers(people, size=n)
    x = centres[labels] + 0.3 * rng.standard_normal((n, d))
    return FaceIndex(x, labels.astype(str), np.arange(n).astype(str))


def test_flat_finds_itself():
    idx = make()
    s, i = idx.search(idx.vectors[:10], k=1)
    assert (i[:, 0] == np.arange(10)).all()
    assert np.allclose(s[:, 0], 1.0, atol=1e-5)


def test_ivf_matches_flat_when_probing_everything():
    idx = make().build_ivf()
    q = idx.vectors[::97]
    sf, i_f = idx.search(q, k=10, mode="flat")
    si, i_i = idx.search(q, k=10, mode="ivf", nprobe=len(idx.centroids))
    assert (i_f == i_i).all()


def test_ivf_keeps_rows_aligned_with_labels():
    idx = make()
    before = dict(zip(idx.file_ids.tolist(), idx.labels.tolist()))
    idx.build_ivf()
    assert dict(zip(idx.file_ids.tolist(), idx.labels.tolist())) == before
    assert idx.offsets[-1] == len(idx)


def test_save_load_roundtrip(tmp_path):
    idx = make().build_ivf()
    idx.save(tmp_path / "i.npz")
    back = FaceIndex.load(tmp_path / "i.npz")
    q = idx.vectors[:5]
    assert (idx.search(q, 5, "ivf")[1] == back.search(q, 5, "ivf")[1]).all()
