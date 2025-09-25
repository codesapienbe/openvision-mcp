# Robovision FastAPI Inference Server

Minimal FastAPI-based inference server scaffold for computer vision workloads.

## Quickstart

This project is Docker-first. You only need Docker and docker-compose to build and run the service.

1. Copy the example env file if you need to customize configuration:

```bash
cp .env.example .env
# edit .env to set MODEL_PATH or other overrides
```

2. Build the Docker image for the `app` service:

```bash
make build
```

3. Run the app (and optional dependencies) via docker-compose:

```bash
make run
```

4. Stop and clean up containers, images and volumes created by the app service:

```bash
make clean
```

Endpoints:

- `GET /health` - health check
- `POST /v1/predict` - inference (multipart/form-data with `file`)
- `GET /v1/statistics` - statistics snapshot

## Development notes

- Logs are written in structured JSON to `application.log` and stdout.
- Configuration via `.env` and environment variables. See `app/config.py`.
- Model integration placeholder: implement model loading in `app/services/model_service.py`.

## Docker (docker-compose)

You can use `docker-compose` to start the service along with Prometheus and Grafana for local development.

1. Copy the example env file and customise if needed:

```bash
cp .env.example .env
# edit .env to set MODEL_PATH or other overrides
```

2. Start services:

```bash
docker-compose up --build
```

This will expose:

- FastAPI: `http://localhost:8000`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (default credentials: admin/admin - change after first login)

If you prefer to run the app only, use the `app` service:

```bash
docker-compose up --build app
```

## Docker

Build and run the provided Dockerfile (multi-stage):

```bash
docker build -t robovision-inference .
docker run -p 8000:8000 robovision-inference
```

## Model integration

The server will automatically attempt to load a pre-trained EfficientNet-B0 using `torch` and `torchvision` if those packages are installed. To enable the real model instead of the stubbed predictor, install the packages listed in `requirements.txt` (or run `pip install torch torchvision`). If `torch` is not available the service will run in degraded mode and `/v1/predict` will return a 503 with an explanatory message.

## Project goal & usage

This project provides a lightweight, production-minded FastAPI service that accepts image files and returns image-classification predictions from a pre-trained model. It is intended to be easy to run locally (or in Docker), observable (structured logs and optional Prometheus metrics), and configurable for memory-sensitive environments (TorchScript / quantization options).

### For end users (non-technical)

Simple steps to run and use the service:

1. Start the service (recommended via Docker Compose):

```bash
cp .env.example .env
# edit .env if needed
docker-compose up --build
```

2. Upload an image and get a prediction (simple curl):

```bash
curl -X POST "http://localhost:8000/v1/predict" -F "file=@myphoto.jpg"
```

3. Inspect the JSON response for `labels` and `confidences`.
4. Check `application.log` for structured logs and diagnostics.

Notes for end users:

- Supported image formats: JPEG, PNG, WebP (configurable).
- Default max upload size: 10 MB (change `max_image_size_mb` in `app/config.py`).
- If you see a 503 on `/v1/predict` the model failed to load (check logs).

### For developers & operators

Quick technical reference:

- Endpoints:
  - `POST /v1/predict` — inference (multipart form with `file`)
  - `GET /health` — health check
  - `GET /v1/statistics` — runtime statistics snapshot

- Key files & responsibilities:
  - `app/services/model_service.py` — model lifecycle, TorchScript/quantization logic
  - `app/services/batch_service.py` — request batching and throughput
  - `app/services/image_service.py` — image validation & preprocessing
  - `app/config.py` — environment-configurable settings
  - `app/utils/logging.py` — structured JSON logging to `application.log`

Memory & performance options (developer guidance):

- Enable TorchScript and/or dynamic quantization in `.env` to reduce memory usage on CPU. These options are intended for production-like deployments where RAM is constrained.
- Environment variables (set in `.env`):
  - `USE_TORCHSCRIPT=true` — attempt to convert the loaded model to TorchScript (or load from `TORCHSCRIPT_MODEL_PATH`).
  - `TORCHSCRIPT_MODEL_PATH=/path/to/model.pt` — optional path to a pre-saved TorchScript file to load directly.
  - `USE_DYNAMIC_QUANTIZATION=true` — apply CPU dynamic quantization (targets `Linear` layers) to reduce memory.

Operational notes:

- Converting to TorchScript and/or applying quantization may change numerical outputs slightly — validate for your workload before relying on results in production.
- The service applies safe fallbacks: if TorchScript loading/conversion or quantization fails it will continue using the original pretrained model and log the error.
- Converting and saving a TorchScript file may increase startup time; when `TORCHSCRIPT_MODEL_PATH` is provided the saved artifact will be reused on subsequent restarts.

Troubleshooting (quick):

- **Model failed to load / 503 on /v1/predict**: check `application.log` for `failed_to_load_torch_model`, `failed_to_load_torchscript_model` or `failed_to_convert_model_to_torchscript`. Ensure `torch`/`torchvision` are installed and that `TORCHSCRIPT_MODEL_PATH` (if set) points to a readable file.
- **Permission error when saving TorchScript**: verify the process has write access to the directory in `TORCHSCRIPT_MODEL_PATH`; check logs for `failed_to_save_torchscript_model`.
- **Large image upload errors**: if you see `Image exceeds maximum allowed size` increase `MAX_IMAGE_SIZE_MB` in `.env` or `app/config.py`.
- **Prometheus instrumentation missing**: the app logs `prometheus_instrumentation_failed` if the optional package is not installed; install `prometheus-fastapi-instrumentator` to enable metrics.
- **Unexpected crashes or slow startup**: check `application.log` for stack traces and review `USE_TORCHSCRIPT` / `USE_DYNAMIC_QUANTIZATION` settings — disabling these can help diagnose whether conversion/quantization is the cause.

### Environment configuration (batching)

You can override batching behavior with environment variables or a `.env` file. The following settings are available:

- `BATCH_SIZE` (default: 8) — Maximum number of requests to aggregate per model batch.
- `BATCH_TIMEOUT` (default: 0.05) — Maximum time (seconds) to wait for a batch to fill before executing.
- `DEFAULT_TOPK` (default: 5) — Number of top predictions to return per request.

Set these in your environment or `.env` file, e.g.:

```bash
export BATCH_SIZE=16
export BATCH_TIMEOUT=0.1
export DEFAULT_TOPK=3
```

### Prometheus metrics

The application exposes Prometheus metrics at `/metrics` when the `prometheus-fastapi-instrumentator` package is installed. The server will attempt to enable instrumentation at startup; if the package is not present the server will continue to run without Prometheus metrics.

To enable metrics, ensure `prometheus-fastapi-instrumentator` and `prometheus-client` are installed (they are included in `requirements.txt`).

You can scrape the metrics endpoint from Prometheus by adding a job to your Prometheus configuration, e.g.:

```yaml
scrape_configs:
  - job_name: 'robovision'
    static_configs:
      - targets: ['host.docker.internal:8000']
```

### Prometheus grouping and relabeling

Custom metrics exported by this service include a `model` label (e.g. `robovision_inference_seconds{model="efficientnet_b0"}` and `robovision_batch_queue_length{model="efficientnet_b0"}`). You can use Prometheus `relabel_configs` and `metric_relabel_configs` to group or rename metrics for your environment.

Example `scrape_configs` and relabeling to expose a single `instance` label and keep the `model` label:

```yaml
scrape_configs:
  - job_name: 'robovision'
    static_configs:
      - targets: ['host.docker.internal:8000']
    relabel_configs:
      - source_labels: ["__address__"]
        target_label: "instance"
        replacement: "robovision-local"
    metric_relabel_configs:
      - source_labels: ["model"]
        target_label: "model"
```

Example recording rule to compute per-model p95 inference latency:

```yaml
groups:
  - name: robovision.rules
    rules:
      - record: job:robovision_inference_seconds:p95
        expr: histogram_quantile(0.95, sum(rate(robovision_inference_seconds_bucket[5m])) by (le, model))
```

Use these labels in Grafana or alerting rules to group metrics by `model`.

## Production Docker recommendations

The provided `Dockerfile` includes a healthcheck that verifies the `/health` endpoint. For production deployments, consider:

- Running containers with resource limits (CPU/memory) and appropriate `stop_grace_period`.
- Using orchestration (Kubernetes or Docker Swarm) to set pod/container resource requests and limits.
- Enabling liveness and readiness probes in Kubernetes to use `/v1/live` and `/v1/ready` endpoints.

Example Kubernetes probe snippet:

```yaml
livenessProbe:
  httpGet:
    path: /v1/live
    port: 8000
  initialDelaySeconds: 10
  periodSeconds: 10
readinessProbe:
  httpGet:
    path: /v1/ready
    port: 8000
  initialDelaySeconds: 10
  periodSeconds: 10
```

## TODO

See `TODO.md` for remaining tasks and batch plan.
