"""NumPy vector backend for SmartOps Agent.

Provides a lightweight in-memory index compatible with the existing FAISS
interface used in ``rag_core``. The index stores vectors in a ``.npy`` file
and document metadata (text and source) in a ``metadata.json`` file.

All NumPy loading uses ``allow_pickle=False`` for safety.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np


class NumpyIndex:
    """Simple wrapper exposing the minimal ``faiss``-like API used by ``rag_core``.

    Attributes
    ----------
    vectors : np.ndarray
        2-D array of shape (n_vectors, dim).
    ntotal : int
        Number of vectors – mirrors ``faiss.Index.ntotal``.
    """

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors.astype(np.float32, copy=False)
        self.ntotal = self.vectors.shape[0]

    def search(self, query: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Return the *k* nearest neighbours using squared L2 distance.

        Parameters
        ----------
        query : np.ndarray
            Query embeddings of shape ``(1, D)`` or ``(D,)``.
        k : int
            Number of neighbours to return.

        Returns
        -------
        distances : np.ndarray
            Shape ``(1, k)`` – squared Euclidean distances.
        indices : np.ndarray
            Shape ``(1, k)`` – integer indexes into the stored vectors.
        """
        if query.ndim == 1:
            query = query.reshape(1, -1)

        # (a - b)^2 = a^2 + b^2 - 2ab
        a2 = np.sum(query**2, axis=1, keepdims=True)  # (1, 1)
        b2 = np.sum(self.vectors**2, axis=1)  # (N,)
        ab = query @ self.vectors.T  # (1, N)
        dists = a2 + b2 - 2 * ab  # (1, N)
        dists = np.maximum(dists, 0.0)  # guard against floating-point negatives

        effective_k = min(k, self.ntotal)
        if effective_k == 0:
            empty = np.empty((1, 0), dtype=np.float32)
            return empty, np.empty((1, 0), dtype=np.int64)

        # argpartition picks the k smallest unsorted, then we sort them
        part_idx = np.argpartition(dists, kth=effective_k - 1, axis=1)[:, :effective_k]
        sorted_order = np.argsort(np.take_along_axis(dists, part_idx, axis=1), axis=1)
        sorted_idx = np.take_along_axis(part_idx, sorted_order, axis=1)
        distances = np.take_along_axis(dists, sorted_idx, axis=1)
        return distances, sorted_idx


def load_numpy_vectors(vector_dir: Path) -> np.ndarray:
    """Load vectors from ``vectors.npy`` with ``allow_pickle=False``."""
    vec_path = vector_dir / "vectors.npy"
    if not vec_path.is_file():
        raise FileNotFoundError(f"NumPy vectors file not found at {vec_path}")
    return np.load(vec_path, allow_pickle=False)


def load_metadata(vector_dir: Path) -> list[dict[str, Any]]:
    """Load document metadata from ``metadata.json``.

    The file must be a JSON list where each element has ``text`` and
    ``source`` keys – no pickle is used.
    """
    meta_path = vector_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata JSON not found at {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(  # noqa: TRY004 - malformed file content is a value error
            "Metadata JSON must contain a list of documents"
        )
    return data


def load_numpy_backend(
    vector_dir: Path,
) -> tuple[NumpyIndex, list[dict[str, Any]]]:
    """Load the NumPy index and associated metadata.

    Returns
    -------
    index : NumpyIndex
    docs : list[dict]
    """
    vectors = load_numpy_vectors(vector_dir)
    docs = load_metadata(vector_dir)
    if vectors.shape[0] != len(docs):
        raise ValueError(
            "Number of vectors does not match number of metadata entries"
        )
    return NumpyIndex(vectors), docs
