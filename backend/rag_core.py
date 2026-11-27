"""RAG core utilities for SmartOps Agent.

- Lazy‑loads FAISS index, documents, embedding model, and LLM only on first use.
- Caches loaded resources for subsequent calls to avoid re‑loading.
- Provides `ask_smartops` which performs embedding, similarity search, guard‑rail check,
  LLM generation, and structured logging without exposing raw content.
- Heavy dependencies are imported inside helper functions so unit tests can mock them
  without needing the actual packages installed.
- WARNING: The document pickle file is loaded from a trusted local source only. Do not
  place untrusted data here, as `pickle` can execute arbitrary code.
"""

import csv
import os
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Local imports
from .config import settings
from .logger import LOGGER

# ---------------------------------------------------------------------------
# Logging helper – writes a CSV audit trail and emits a JSON log entry.
# ---------------------------------------------------------------------------
LOG_FOLDER = "logs"
LOG_FILE = os.path.join(LOG_FOLDER, "requests_log.csv")
os.makedirs(LOG_FOLDER, exist_ok=True)


def log_request(sources: list[str], latency_seconds: float) -> None:
    """Append a request record to the CSV log and emit a structured log.

    Both the CSV and JSON logs deliberately omit the raw question, answer, and any
    document content to avoid leaking potentially sensitive information.
    """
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
# Lazy resource loading with module‑level caching.
# ---------------------------------------------------------------------------
_DATA_DIR = Path(__file__).resolve().parent.parent / "vector_store"
_INDEX_PATH = _DATA_DIR / "index.faiss"
_DOCS_PATH = _DATA_DIR / "documents.pkl"

_faiss_index: Any = None
_documents: list[dict[str, Any]] = []
_embedding_model: Any = None
_tokenizer: Any = None
_llm_model: Any = None


def _load_faiss_index() -> Any:
    global _faiss_index
    if _faiss_index is not None:
        return _faiss_index
    if not _INDEX_PATH.is_file():
        raise FileNotFoundError(f"FAISS index file not found at {_INDEX_PATH}")
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu library is required for SmartOps Agent") from exc
    _faiss_index = faiss.read_index(str(_INDEX_PATH))
    return _faiss_index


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
    global embedding_model
    if embedding_model is not None:
        return embedding_model
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence_transformers library is required for embeddings"
        ) from exc
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return embedding_model


def _load_llm() -> tuple[Any, Any]:
    global _tokenizer, _llm_model
    if _tokenizer is not None and _llm_model is not None:
        return _tokenizer, _llm_model
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers library is required for LLM generation"
        ) from exc
    model_name = "google/flan-t5-small"
    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _llm_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return _tokenizer, _llm_model


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------
def ask_smartops(question: str) -> dict[str, Any]:
    """Answer a user question using Retrieval‑Augmented Generation.

    Resources are loaded lazily and cached after the first call. Errors are raised
    with clear messages if required files or packages are missing.
    """
    start_time = time.time()

    # Load resources (cached on subsequent calls)
    index = _load_faiss_index()
    documents = _load_documents()
    embedding = _load_embedding_model()
    tokenizer, llm_model = _load_llm()

    # Embed query and search
    question_embedding = embedding.encode([question])
    if index.ntotal == 0:
        raise ValueError("FAISS index is empty – cannot perform similarity search")
    distances, indices = index.search(question_embedding, k=2)
    # Filter out invalid neighbours and protect against out‑of‑range indices
    valid_pairs: list[tuple[float, int]] = []
    for d, i in zip(distances[0], indices[0]):
        if i == -1:
            continue
        if i >= len(documents):
            continue
        valid_pairs.append((d, i))
    if not valid_pairs:
        raise ValueError("FAISS search returned no valid neighbours")
    best_distance, _ = min(valid_pairs, key=lambda p: p[0])

    # Build context from retrieved documents
    context = ""
    sources: list[str] = []
    for _, idx in valid_pairs:
        doc = documents[idx]
        context += doc["text"] + "\n"
        sources.append(doc["source"])
    unique_sources = list(set(sources))

    # Guardrail – similarity threshold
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

    # Prompt and LLM generation
    prompt = f"""You are SmartOps Agent.

    Rules:
    1. Answer only using the provided context.
    2. If the answer is not clearly found in the context, say exactly:
       I don't have enough information.
    3. Do not make assumptions.
    4. Do not give advice outside company documents.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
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
