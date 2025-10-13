# OpenVision FastAPI Inference Server

Welcome to the tiny, Docker-first FastAPI inference server — now with extra ✨fun✨ and clarity. This README focuses on the `Makefile` helpers so you can build, run, test, lint and clean the project using simple `make` commands.

> Pro tip: you only really need Docker + docker-compose for the runtime, and Python for linting/tests.

## 🧭 Quick reference — Makefile targets

Use these targets from the repository root. Each is a tiny helper around `docker-compose` or local tools.

- **help** — show available targets

  ```bash
  make help
  ```

- **build** — build the `app` Docker image

  ```bash
  make build
  ```

- **run** — start the `app` service (detached)

  ```bash
  make run
  # then visit http://localhost:8000
  ```

- **stop** — stop the running services

  ```bash
  make stop
  ```

- **logs** — follow the `app` service logs

  ```bash
  make logs
  ```

- **clean** — remove containers, images and volumes created for `app`

  ```bash
  make clean
  ```

- **lint** — run `isort`, `black`, `ruff`, `flake8`

  ```bash
  make lint
  ```

- **test** — install CI deps (if present) and run `pytest`

  ```bash
  make test
  ```

## 🎯 Quick diagram (what happens when you run `make run`)

```mermaid
flowchart LR
  A[Developer 🧑‍💻] -->|make build| B[Docker image 🧩]
  B -->|make run| C[docker-compose ⛴️]
  C --> D[app service ▶️]
  D --> E{Endpoints}
  E --> E1[/health]
  E --> E2[/v1/predict]
  E --> E3[/v1/statistics]
```

## 🛠️ Typical workflows

- Fast dev loop (build → run → tail logs):

  ```bash
  make build && make run && make logs
  ```

- Cleanup everything created by the `app` service:

  ```bash
  make clean
  ```

- Pre-PR checks (format & lint):

  ```bash
  make lint
  ```

- Run tests locally:

  ```bash
  make test
  ```

 - Fine-tune a model (example):

 ```bash
 # prepare data in ImageFolder layout: data/train/<class>/* and data/val/<class>/*
 make train
 # or run directly:
 python scripts/train_finetune.py --data-dir ./data --model efficientnet_b4 --epochs 10 --batch-size 32 --output ./checkpoints --export-torchscript
 ```

 After training, point the `AppConfig.trained_model_path` (or `APP_TORCHSCRIPT_MODEL_PATH` env) to the exported TorchScript `.pt` file and restart the server to serve the fine-tuned model.

## ⚙️ Environment & config

Copy the example env file before running (optional):

```bash
cp .env.example .env
# edit .env to set MODEL_PATH or other overrides
```

Configuration is driven from `app/config.py` and environment variables.

## 🔌 Endpoints (super quick)

- `GET /health` — health check
- `POST /v1/predict` — inference (multipart `file`)
- `GET /v1/statistics` — runtime stats
- `GET /metrics` — Prometheus metrics (if enabled)
- **Tip**: Visit the interactive API docs at `http://localhost:8000/docs` to explore and test the API easily in your browser.

Example inference:

```bash
curl -X POST "http://localhost:8000/v1/predict" -F "file=@myphoto.jpg"
```

## 📦 Docker notes

The project is Docker-first; `make build` / `make run` are thin helpers. If you prefer raw Docker:

```bash
docker build -t openvision-inference .
docker run -p 8000:8000 openvision-inference
```

## 🔎 Observability & logs

- Structured JSON logs go to `application.log` and stdout.
- Prometheus metrics enabled when `prometheus-fastapi-instrumentator` is installed.

## 🙌 Contributing & etiquette

- Follow the project layout in `app/` for routers, services and utils.
- Run `make lint` and `make test` before opening a PR.
- Keep changes small and focused — one logical batch per PR.

---

For deeper design notes and operational guidance, see `docs/DESIGN.md`, `docs/ASSIGNMENT.md` and `docs/REMARKS.md`.
