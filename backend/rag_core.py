"""RAG core utilities for SmartOps Agent.

- Lazy-loads the vector index, documents, embedding model, and LLM on first use.
- Caches all resources after the first call.
- Supports two vector backends, selected via SMARTOPS_VECTOR_BACKEND env var:
    ``faiss``  (default, requires faiss-cpu package)
    ``numpy``  (pure NumPy, no native libs needed)
- Uses squared L2 distance (compatible with faiss.IndexFlatL2).
- Provides ``ask_smartops`` which embeds the query, searches, checks the
  guard-rail threshold, generates an answer with FLAN-T5, and writes a
  sanitised CSV audit log.

WARNING: The document pickle file (used by the FAISS path) is loaded from a
trusted local source only.  Do NOT place untrusted data there, as ``pickle``
can execute arbitrary code.
"""

import csv
import os
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import settings
from .logger import LOGGER

# ---------------------------------------------------------------------------
# Audit log (CSV) – deliberately omits raw question and answer text.
# ---------------------------------------------------------------------------
LOG_FOLDER = "logs"
LOG_FILE = os.path.join(LOG_FOLDER, "requests_log.csv")
os.makedirs(LOG_FOLDER, exist_ok=True)


def log_request(sources: list[str], latency_seconds: float) -> None:
    """Append a sanitised request record to the CSV log."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "sources", "latency_seconds"])
        writer.writerow(
            [
                datetime.now().isoformat(),
                "|".join(sources),
                latency_seconds,
            ]
        )
    LOGGER.info(
        "RAG request processed",
        extra={"sources": sources, "latency_seconds": latency_seconds},
    )


# ---------------------------------------------------------------------------
# Filesystem paths for the vector store
# ---------------------------------------------------------------------------
_DATA_DIR = Path(__file__).resolve().parent.parent / "vector_store"

# FAISS paths
_INDEX_PATH = _DATA_DIR / "index.faiss"
_DOCS_PATH = _DATA_DIR / "documents.pkl"

# ---------------------------------------------------------------------------
# Module-level cache for lazy-loaded resources
# ---------------------------------------------------------------------------
_index: Any = None          # NumpyIndex or faiss.Index
_documents: list[dict[str, Any]] = []
_embedding_model: Any = None
_tokenizer: Any = None
_llm_model: Any = None


# ---------------------------------------------------------------------------
# Individual lazy loaders (kept separate so tests can monkeypatch each one)
# ---------------------------------------------------------------------------

def _load_faiss_index() -> Any:
    global _index
    if _index is not None:
        return _index
    if not _INDEX_PATH.is_file():
        raise FileNotFoundError(f"FAISS index file not found at {_INDEX_PATH}")
    try:
        import faiss
    except ImportError as exc:
        raise ImportError(
            "faiss-cpu is required for the FAISS backend. "
            "Set SMARTOPS_VECTOR_BACKEND=numpy to use the NumPy backend instead."
        ) from exc
    _index = faiss.read_index(str(_INDEX_PATH))
    return _index


def _load_documents() -> list[dict[str, Any]]:
    global _documents
    if _documents:
        return _documents
    if not _DOCS_PATH.is_file():
        raise FileNotFoundError(f"Document pickle file not found at {_DOCS_PATH}")
    with open(_DOCS_PATH, "rb") as f:
        _documents = pickle.load(f)
    return _documents


def _load_embedding_model() -> Any:
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence_transformers is required for embedding generation."
        ) from exc
    _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _load_llm() -> tuple[Any, Any]:
    global _tokenizer, _llm_model
    if _tokenizer is not None and _llm_model is not None:
        return _tokenizer, _llm_model
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required for LLM text generation."
        ) from exc
    model_name = "google/flan-t5-small"
    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return _tokenizer, _llm_model


def _load_numpy_index_and_docs() -> tuple[Any, list[dict[str, Any]]]:
    """Load index and documents via the NumPy backend (cached into module globals)."""
    global _index, _documents
    if _index is not None and _documents:
        return _index, _documents
    from .numpy_backend import load_numpy_backend  # local import to allow mocking
    _index, _documents = load_numpy_backend(_DATA_DIR)
    return _index, _documents


# ---------------------------------------------------------------------------
# Core public function
# ---------------------------------------------------------------------------

def ask_smartops(question: str) -> dict[str, Any]:
    """Answer *question* using Retrieval-Augmented Generation.

    Resources are loaded lazily and cached after the first call.
    The active vector backend is controlled by the ``SMARTOPS_VECTOR_BACKEND``
    environment variable (``faiss`` or ``numpy``).
    """
    start_time = time.time()

    # --- Load index & documents (backend-agnostic) ---
    backend = settings.vector_backend
    if backend == "numpy":
        index, documents = _load_numpy_index_and_docs()
    else:
        index = _load_faiss_index()
        documents = _load_documents()

    if index.ntotal == 0:
        raise ValueError("Vector index is empty – cannot perform similarity search")

    # --- Embed query ---
    embedding_model = _load_embedding_model()
    query_vec = embedding_model.encode([question])

    # --- Search ---
    distances, indices = index.search(query_vec, k=2)

    # Filter out invalid (-1) or out-of-range indices
    valid_pairs: list[tuple[float, int]] = []
    for d, i in zip(distances[0], indices[0]):
        if int(i) < 0 or int(i) >= len(documents):
            continue
        valid_pairs.append((float(d), int(i)))

    if not valid_pairs:
        raise ValueError("Vector search returned no valid neighbours")

    best_distance, _ = min(valid_pairs, key=lambda p: p[0])

    # --- Build context ---
    context = ""
    sources: list[str] = []
    for _, idx in valid_pairs:
        doc = documents[idx]
        context += doc["text"] + "\n"
        sources.append(doc["source"])
    unique_sources = list(dict.fromkeys(sources))  # preserves order, deduplicates

    # --- Guard-rail ---
    if best_distance > settings.similarity_threshold:
        answer = "I don't have enough information."
        latency_seconds = round(time.time() - start_time, 3)
        log_request(unique_sources, latency_seconds)
        return {
            "question": question,
            "answer": answer,
            "sources": unique_sources,
            "latency_seconds": latency_seconds,
            "similarity_distance": best_distance,
        }

    # --- LLM generation ---
    tokenizer, llm_model = _load_llm()

    prompt = (
        "You are SmartOps Agent.\n\n"
        "Rules:\n"
        "1. Answer only using the provided context.\n"
        "2. If the answer is not clearly found in the context, say exactly: "
        "I don't have enough information.\n"
        "3. Do not make assumptions.\n"
        "4. Do not give advice outside company documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = llm_model.generate(**inputs, max_new_tokens=80)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    latency_seconds = round(time.time() - start_time, 3)
    log_request(unique_sources, latency_seconds)
    return {
        "question": question,
        "answer": answer,
        "sources": unique_sources,
        "latency_seconds": latency_seconds,
        "similarity_distance": best_distance,
    }
