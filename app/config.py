"""Application configuration using Pydantic BaseSettings."""

from typing import List

try:
    from pydantic import BaseSettings as _PydanticBaseSettings  # type: ignore
except Exception:  # pragma: no cover - fallback for analysis/linter environments

    class _PydanticBaseSettings:  # type: ignore
        """Minimal fallback when pydantic is unavailable in the analysis env."""

        pass


class AppConfig(_PydanticBaseSettings):
    """Configuration for the inference server.

    Use attribute names that map to environment variables by default. For
    pydantic v2 the `model_config` dictionary is used to configure the
    settings behavior (e.g. env file).
    """

    env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    max_image_size_mb: int = 10
    allowed_image_types: List[str] = [
        "image/jpeg",
        "image/png",
        "image/webp",
    ]
    # CORS configuration - tighten by default to common local origins; override via env
    allowed_origins: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    cors_allow_credentials: bool = False
    cors_allow_methods: List[str] = ["GET", "POST", "OPTIONS"]
    cors_allow_headers: List[str] = [
        "Authorization",
        "Content-Type",
        "X-Requested-With",
        "X-Correlation-ID",
        "X-Request-ID",
    ]
    model_path: str = ""

    # Memory / model optimization flags
    # When `use_torchscript` is true the service will attempt to load a
    # TorchScript model from `torchscript_model_path` or convert the
    # loaded model to TorchScript (safe fallbacks applied).
    use_torchscript: bool = False
    # Optional path to a pre-saved TorchScript file (.pt/.pth). If empty the
    # service may attempt to script/trace the in-memory model when
    # `use_torchscript` is enabled.
    torchscript_model_path: str = ""

    # Try to apply dynamic quantization to reduce memory usage on CPU. This
    # will only target safe layer types (e.g. Linear) and will fall back on
    # failure.
    use_dynamic_quantization: bool = False

    # Batching configuration
    batch_size: int = 8
    batch_timeout: float = 0.05
    default_topk: int = 5

    # rate limiting (requests per minute) - set to 0 to disable
    rate_limit_per_minute: int = 60

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
