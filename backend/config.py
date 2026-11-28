"""Application configuration for SmartOps Agent.

Reads settings from environment variables (or defaults) without requiring
pydantic, so the module works in minimal test environments.
"""

import math
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))


class _SimpleSettings:
    def __init__(self) -> None:
        # Guard-rail similarity threshold (squared L2 distance)
        self.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "1.2"))
        if (
            not math.isfinite(self.similarity_threshold)
            or self.similarity_threshold < 0
        ):
            raise ValueError(
                f"Invalid SIMILARITY_THRESHOLD: {self.similarity_threshold!r}"
            )

        # Vector backend: "faiss" (default) or "numpy"
        raw_backend = os.getenv("SMARTOPS_VECTOR_BACKEND", "faiss").strip().lower()
        if raw_backend not in ("faiss", "numpy"):
            raise ValueError(
                f"Unknown SMARTOPS_VECTOR_BACKEND: {raw_backend!r}. "
                "Allowed values: 'faiss', 'numpy'."
            )
        self.vector_backend = raw_backend


# Singleton exported for the rest of the package
settings = _SimpleSettings()
