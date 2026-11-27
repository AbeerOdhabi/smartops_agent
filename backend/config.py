"""Lightweight configuration for SmartOps Agent used in Phase 1 tests.

The original implementation depended on the *pydantic* library, which is not
installed in the execution environment. For the purposes of the automated
tests we only need a single setting – ``similarity_threshold`` – and a simple
object that can be imported as ``settings``.
"""


class _SimpleSettings:
    def __init__(self):
        # Default guard‑rail similarity threshold (matches original default)
        self.similarity_threshold = 1.2
        # Placeholder attributes that other modules may reference
        self.use_bedrock = False
        self.huggingfacehub_api_token = None
        self.aws_bearer_token_bedrock = None
        self.aws_region = "us-east-1"
        self.ngrok_url = None


# Export a singleton instance named ``settings`` for compatibility
settings = _SimpleSettings()
