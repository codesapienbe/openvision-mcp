# Simplified Makefile: Docker-first workflows only
.PHONY: help build run clean lint

help:
	@echo "Usage: make <target>"
	@echo "Targets:"
	@echo "  build    - build Docker image for app service"
	@echo "  run      - run the app via docker-compose (exposes 8000)"
	@echo "  lint     - run linters: isort (black profile), black (check), ruff (installing missing packages if needed)"
	@echo "  test     - run tests"
	@echo "  clean    - stop containers and remove images/volumes for the app service"
	@echo "  stop     - stop the app service"
	@echo "  logs     - show the logs for the app service"
	@echo "  help     - show this help message"


build:
	@echo "Building Docker image 'robovision-inference' using docker-compose..."
	docker-compose build --pull app

run:
	@echo "Starting app service via docker-compose (will start dependencies)..."
	docker-compose up --build app --detach

stop:
	@echo "Stopping app service via docker-compose..."
	docker-compose down

logs:
	@echo "Showing the logs for the app service..."
	docker-compose logs -f app

clean:
	@echo "Stopping and removing containers, networks, images and volumes for the app service..."
	docker-compose down --rmi local --volumes --remove-orphans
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
	@python -m pip install --upgrade pip
	@python -c "import pathlib,sys,subprocess; p=pathlib.Path('requirements-ci.txt');
	if p.exists(): subprocess.check_call([sys.executable,'-m','pip','install','-r','requirements-ci.txt'])"
	@python -m pytest -q
