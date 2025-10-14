# Simplified Makefile: Docker-first workflows only
.PHONY: help build run clean lint
.PHONY: download

help:
	@echo "Usage: make <target>"
	@echo "Targets:"
	@echo "  build    - build Docker image for app service"
	@echo "  run      - run the app via docker compose (exposes 8000)"
	@echo "  lint     - run linters: isort (black profile), black (check), ruff (installing missing packages if needed)"
	@echo "  test     - run tests"
	@echo "  train    - fine-tune a model using scripts/train_finetune.py"
	@echo "  clean    - stop containers and remove images/volumes for the app service"
	@echo "  stop     - stop the app service"
	@echo "  logs     - show the logs for the app service"
	@echo "  help     - show this help message"


build:
	@echo "Building Docker image 'openvision-inference' using docker compose..."
	docker compose build --pull app

run:
	@echo "Starting app service via docker compose (will start dependencies)..."
	docker compose up --build app --detach

dev:
	@echo "Starting app service via python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
	@pip install -r requirements.txt
	python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

stop:
	@echo "Stopping app service via docker compose..."
	docker compose down

logs:
	@echo "Showing the logs for the app service..."
	docker compose logs -f app

clean:
	@echo "Stopping and removing containers, networks, images and volumes for the app service..."
	docker compose down --rmi local --volumes --remove-orphans
	@echo "Pruning dangling images and unused build cache"
	docker image prune -f || true

lint:
	@echo "Running linters: isort (black profile), black (check), ruff (installing missing packages if needed)"
	@python -m pip install --upgrade isort black ruff flake8
	@python -m isort .
	@python -m black .
	@python -m ruff check .
	@python -m flake8 --max-line-length=88 .

test:
	@echo "Running tests..."
	@pip install -r requirements-ci.txt
	@python -m pytest -q

train:
	@echo "Run fine-tuning script (CPU-friendly, <=4GB RAM recommended):"
	@echo "  This target uses a small model, low batch size and minimal workers to fit low-memory machines"
	@echo "Starting training (cpu, batch_size=4, workers=0)..."
	@export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; \
	python3 scripts/train_finetune.py \
	  --data-dir ./data \
	  --model efficientnet_b0 \
	  --epochs 5 \
	  --batch-size 4 \
	  --workers 0 \
	  --device cpu \
	  --output ./checkpoints \
	  --export-torchscript

download:
	@echo "Downloading and preparing Oxford-IIIT Pet dataset into ./data"
	@python3 scripts/bootstrap_oxford_pets.py --output ./data --val-split 0.2
