"""Application configuration for SmartOps Agent.

Reads settings from environment variables (or defaults) without requiring
pydantic, so the module works in minimal test environments.
"""

import math
import os


class _SimpleSettings:
    def __init__(self) -> None:
        # Guard-rail similarity threshold (squared L2 distance)
        self.similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "1.2"))
        if not math.isfinite(self.similarity_threshold) or self.similarity_threshold < 0:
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

        # Optional feature flags (not used in Phase 1 NumPy path)
        self.use_bedrock = os.getenv("USE_BEDROCK", "false").lower() == "true"
        self.huggingfacehub_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        self.aws_bearer_token_bedrock = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        self.aws_region = os.getenv("AWS_REGION", "us-east-1")
        self.ngrok_url = os.getenv("NGROCK_URL")


# Singleton exported for the rest of the package
settings = _SimpleSettings()
