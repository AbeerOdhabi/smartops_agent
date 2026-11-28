"""Unit tests for the NumPy vector backend."""

import json
import os
import sys

import numpy as np
import pytest

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)

from backend.numpy_backend import (
    NumpyIndex,
    load_metadata,
    load_numpy_backend,
    load_numpy_vectors,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmp_path, n: int = 4, dim: int = 8) -> tuple:
    """Create a temporary vector store and return (vector_dir, vectors, docs)."""
    rng = np.random.default_rng(seed=42)
    vectors = rng.random((n, dim), dtype=np.float64).astype(np.float32)
    docs = [{"text": f"document {i}", "source": f"src{i}.pdf"} for i in range(n)]

    np.save(tmp_path / "vectors.npy", vectors, allow_pickle=False)
    with open(tmp_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(docs, f)

    return tmp_path, vectors, docs


# ---------------------------------------------------------------------------
# NumpyIndex.search
# ---------------------------------------------------------------------------


class TestNumpyIndex:
    def test_search_returns_correct_shape(self):
        rng = np.random.default_rng(0)
        vecs = rng.random((10, 4), dtype=np.float32)
        idx = NumpyIndex(vecs)
        dists, inds = idx.search(rng.random(4).astype(np.float32), k=3)
        assert dists.shape == (1, 3)
        assert inds.shape == (1, 3)

    def test_search_distances_are_non_negative(self):
        rng = np.random.default_rng(1)
        vecs = rng.random((5, 6), dtype=np.float32)
        idx = NumpyIndex(vecs)
        dists, _ = idx.search(rng.random(6).astype(np.float32), k=2)
        assert (dists >= 0).all()

    def test_search_sorted_ascending(self):
        rng = np.random.default_rng(2)
        vecs = rng.random((8, 4), dtype=np.float32)
        idx = NumpyIndex(vecs)
        dists, _ = idx.search(rng.random(4).astype(np.float32), k=4)
        assert list(dists[0]) == sorted(dists[0])

    def test_search_exact_neighbour(self):
        """A vector searched against itself should give distance 0."""
        vecs = np.eye(4, dtype=np.float32)
        idx = NumpyIndex(vecs)
        query = vecs[2:3]
        dists, inds = idx.search(query, k=1)
        assert int(inds[0, 0]) == 2
        assert float(dists[0, 0]) == pytest.approx(0.0, abs=1e-5)

    def test_search_1d_query(self):
        """Should accept a 1-D query array."""
        vecs = np.ones((3, 4), dtype=np.float32)
        idx = NumpyIndex(vecs)
        dists, _ = idx.search(np.ones(4, dtype=np.float32), k=2)
        assert dists.shape == (1, 2)

    def test_ntotal_attribute(self):
        vecs = np.zeros((7, 3), dtype=np.float32)
        idx = NumpyIndex(vecs)
        assert idx.ntotal == 7

    def test_squared_l2_correctness(self):
        """Verify the squared L2 value against a manual calculation."""
        a = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        b = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        idx = NumpyIndex(b)
        dists, _ = idx.search(a, k=1)
        # Squared L2 between (1,0,0) and (0,0,0) == 1
        assert float(dists[0, 0]) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------


class TestFileLoading:
    def test_load_numpy_vectors_allow_pickle_false(self, tmp_path):
        """Vectors must load successfully without pickle."""
        _, vectors, _ = _make_store(tmp_path)
        loaded = load_numpy_vectors(tmp_path)
        np.testing.assert_array_almost_equal(loaded, vectors)

    def test_load_metadata_returns_list(self, tmp_path):
        _, _, docs = _make_store(tmp_path)
        loaded = load_metadata(tmp_path)
        assert loaded == docs

    def test_load_numpy_vectors_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="vectors.npy"):
            load_numpy_vectors(tmp_path)

    def test_load_metadata_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="metadata.json"):
            load_metadata(tmp_path)

    def test_metadata_not_list_raises(self, tmp_path):
        with open(tmp_path / "metadata.json", "w") as f:
            json.dump({"key": "value"}, f)
        with pytest.raises(ValueError, match="list"):
            load_metadata(tmp_path)


# ---------------------------------------------------------------------------
# load_numpy_backend
# ---------------------------------------------------------------------------


class TestLoadNumpyBackend:
    def test_loads_successfully(self, tmp_path):
        _, _vectors, docs = _make_store(tmp_path)
        index, loaded_docs = load_numpy_backend(tmp_path)
        assert index.ntotal == len(docs)
        assert loaded_docs == docs

    def test_mismatched_counts_raise(self, tmp_path):
        """Extra metadata entry should trigger a ValueError."""
        rng = np.random.default_rng(99)
        vecs = rng.random((3, 4), dtype=np.float32)
        docs = [{"text": "a", "source": "s"} for _ in range(5)]  # 5 != 3
        np.save(tmp_path / "vectors.npy", vecs, allow_pickle=False)
        with open(tmp_path / "metadata.json", "w") as f:
            json.dump(docs, f)
        with pytest.raises(ValueError, match="does not match"):
            load_numpy_backend(tmp_path)
