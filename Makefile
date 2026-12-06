# Inner Makefile — invoked by the workspace-root Makefile.
# Run directly from here if you are already inside xai-credit-risk/.

VENV    := .venv
PYTHON  := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
PIP_EXTRA := --extra-index-url https://download.pytorch.org/whl/cpu

.PHONY: install lint format typecheck test test-cov train train-serving lock api demo drift docker promote smoke

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install $(PIP_EXTRA) -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src api tests
	$(PYTHON) -m ruff format --check src api tests

format:
	$(PYTHON) -m ruff check --fix src api tests
	$(PYTHON) -m ruff format src api tests

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest --cov=src --cov=api --cov-fail-under=80

test-cov:
	$(PYTHON) -m pytest --cov=src --cov=api --cov-fail-under=80 --cov-report=html
	open htmlcov/index.html || xdg-open htmlcov/index.html

train:
	$(PYTHON) main.py

train-serving:  ## calibrated bundle + metadata + MODEL_CARD.md (what Docker ships)
	$(PYTHON) -m src.train_serving

lock:  ## re-pin serving deps for the Docker image (python 3.11, clean venv)
	rm -rf /tmp/xai-lock-venv && python3.11 -m venv /tmp/xai-lock-venv
	/tmp/xai-lock-venv/bin/pip install -q --upgrade pip && /tmp/xai-lock-venv/bin/pip install -q .
	{ echo "# Pinned serving dependencies for the production image."; \
	  echo "# Regenerate: make lock   (resolves pyproject [project.dependencies] on python 3.11)"; \
	  /tmp/xai-lock-venv/bin/pip freeze --exclude-editable | grep -vi '^xai-credit-risk'; } > requirements/serve.lock.txt

api:
	$(VENV)/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

demo:
	$(VENV)/bin/streamlit run app.py

drift:
	$(PYTHON) -m src.drift_report

docker:
	docker compose up --build

smoke:  ## hit a running API (default http://localhost:8000, override URL=...)
	./scripts/smoke_test.sh $(or $(URL),http://localhost:8000)

promote:
	$(PYTHON) -m src.mlflow_utils $(RUN_ID)
