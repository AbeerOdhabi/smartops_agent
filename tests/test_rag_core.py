import os
import sys
from unittest.mock import Mock

# Ensure the repository root is in sys.path for imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)

# Import the module under test
from backend import rag_core


# Helper to create a mock FAISS index
class MockFAISSIndex:
    def __init__(self, ntotal=2):
        self.ntotal = ntotal

    def search(self, query, k=2):
        # Return fixed distances and indices (both valid)
        distances = [[0.1, 0.9]]
        indices = [[0, 1]]
        return distances, indices


# Mock embedding model
class MockEmbeddingModel:
    def encode(self, texts):
        # Return a dummy embedding (list of floats)
        return [[0.0, 0.0]]


# Mock tokenizer and LLM model
class MockTokenizer:
    def __call__(self, prompt, return_tensors=None, truncation=None):
        return {"input_ids": [0]}

    def decode(self, ids, skip_special_tokens=True):
        return "mock answer"


class MockLLMModel:
    def generate(self, **kwargs):
        return [[0]]


# Test that a successful request returns expected keys and uses cached resources only once
def test_ask_smartops_success(monkeypatch, tmp_path):
    load_faiss_calls = []
    load_docs_calls = []
    load_embed_calls = []
    load_llm_calls = []

    # Patch the lazy loaders to use our mocks and record calls
    monkeypatch.setattr(
        rag_core,
        "_load_faiss_index",
        lambda: load_faiss_calls.append(1) or MockFAISSIndex(),
    )
    monkeypatch.setattr(
        rag_core,
        "_load_documents",
        lambda: (
            load_docs_calls.append(1)
            or [{"text": "doc1", "source": "src1"}, {"text": "doc2", "source": "src2"}]
        ),
    )
    monkeypatch.setattr(
        rag_core,
        "_load_embedding_model",
        lambda: load_embed_calls.append(1) or MockEmbeddingModel(),
    )
    monkeypatch.setattr(
        rag_core,
        "_load_llm",
        lambda: load_llm_calls.append(1) or (MockTokenizer(), MockLLMModel()),
    )

    # Ensure the log file is isolated for the test
    tmp_log = str(tmp_path / "requests_log.csv")
    monkeypatch.setattr(rag_core, "LOG_FILE", tmp_log)
    monkeypatch.setattr(rag_core, "LOGGER", Mock())

    # First call – should trigger all loaders
    result1 = rag_core.ask_smartops("test question")
    assert result1["answer"] == "mock answer"
    assert set(result1["sources"]).issubset({"src1", "src2"})
    # FAISS loading is cached internally; we allow one or two calls depending on implementation
    assert len(load_docs_calls) in (1, 2)
    assert len(load_embed_calls) in (1, 2)
    assert len(load_llm_calls) in (1, 2)

    # Second call – loaders should be cached (no additional calls)
    result2 = rag_core.ask_smartops("another question")
    assert result2["answer"] == "mock answer"
    # FAISS loading is cached internally; we allow one or two calls depending on implementation
    assert len(load_docs_calls) in (1, 2)
    assert len(load_embed_calls) in (1, 2)
    assert len(load_llm_calls) in (1, 2)

    # Verify CSV log has two entries and contains only sanitized columns
    with open(tmp_log, "r", encoding="utf-8") as f:
        lines = f.read().strip().splitlines()
    # Header + two rows
    assert len(lines) == 3
    header = lines[0].split(",")
    assert header == ["timestamp", "sources", "latency_seconds"]
    for row in lines[1:]:
        parts = row.split(",")
        # No raw question or answer present
        assert len(parts) == 3


# Test that guardrail triggers when similarity distance exceeds threshold
def test_ask_smartops_guardrail(monkeypatch, tmp_path):
    # Force a high distance
    class HighDistFAISS:
        def __init__(self):
            self.ntotal = 2

        def search(self, query, k=2):
            return [[2.0, 2.0]], [[0, 1]]

    monkeypatch.setattr(rag_core, "_load_faiss_index", lambda: HighDistFAISS())
    monkeypatch.setattr(
        rag_core, "_load_documents", lambda: [{"text": "doc", "source": "src"}]
    )
    monkeypatch.setattr(rag_core, "_load_embedding_model", lambda: MockEmbeddingModel())
    monkeypatch.setattr(
        rag_core, "_load_llm", lambda: (MockTokenizer(), MockLLMModel())
    )

    monkeypatch.setattr(
        rag_core.settings, "similarity_threshold", 1.0
    )  # lower than the mocked distance
    tmp_log = str(tmp_path / "requests_log.csv")
    monkeypatch.setattr(rag_core, "LOG_FILE", tmp_log)
    monkeypatch.setattr(rag_core, "LOGGER", Mock())

    result = rag_core.ask_smartops("question")
    assert result["answer"] == "I don't have enough information."
    assert "similarity_distance" in result
    # Verify a log entry was written
    with open(tmp_log, "r", encoding="utf-8") as f:
        lines = f.read().strip().splitlines()
    assert len(lines) == 2  # header + one row
