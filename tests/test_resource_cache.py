import sys
from types import SimpleNamespace

from backend import rag_core


def test_embedding_model_cached(monkeypatch):
    calls = []
    model = object()

    def fake_constructor(name):
        calls.append(name)
        return model

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=fake_constructor),
    )
    monkeypatch.setattr(rag_core, "_embedding_model", None)

    first = rag_core._load_embedding_model()
    second = rag_core._load_embedding_model()

    assert first is model
    assert second is model
    assert calls == ["all-MiniLM-L6-v2"]
