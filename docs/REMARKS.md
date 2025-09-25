# Implementation Remarks

- Implemented a minimal FastAPI inference server scaffold with the following modules:
  - `app/main.py` - application entrypoint and middleware/router registration
  - `app/config.py` - Pydantic-compatible settings
  - `app/dependencies.py` - DI providers and application setup
  - `app/services/*` - `model_service`, `image_service`, `stats_service`, `cache_service`
  - `app/routers/*` - `inference` and `statistics` routers
  - `app/middleware/*` - metrics, correlation id, security headers, rate limiter
  - `app/utils/logging.py` - structured JSON logger

- The `ModelService` currently contains placeholder model-loading and inference logic. Replace `_load_model` and `_predict_sync` with real model integration (PyTorch/TensorFlow/ONNX) as required.

- Cache: a simple in-memory TTL cache is provided (`CacheService`). For production, replace with Redis or other distributed cache to support multi-replica deployments.

- Rate limiting: in-memory token-bucket implementation is provided for development. For production use a distributed rate limiter.

- Logging: structured JSON logs are written to `application.log` and stdout. Do not log sensitive content (image bytes, tokens).

- Testing: basic scaffolding is in place. Unit and integration tests must be added (see `TODO.md`). Use `pytest` and `pytest-asyncio`.

## Known Limitations

- Model inference is stubbed and must be integrated.
- Metrics are in-memory and may not persist across restarts.
- No Prometheus exporter included yet.
- No CI/CD scripts or pre-commit hooks configured.

## Next Steps

[X] 1. Integrate a real model in `ModelService` and add model health checks. 
[X] 2. Add unit/integration tests, and configure CI.
3. Replace in-memory cache and rate limiter with Redis-backed implementations.
4. Add Prometheus metrics and readiness/liveness probes for k8s. 