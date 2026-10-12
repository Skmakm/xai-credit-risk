# Inner Makefile — invoked by the workspace-root Makefile.
# Run directly from here if you are already inside xai-credit-risk/.

VENV    := .venv
PYTHON  := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
PIP_EXTRA := --extra-index-url https://download.pytorch.org/whl/cpu

.PHONY: install lint format typecheck test test-cov train api demo drift docker promote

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

api:
	$(VENV)/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

demo:
	$(VENV)/bin/streamlit run app.py

drift:
	$(PYTHON) -m src.drift_report

docker:
	docker compose up --build

promote:
	$(PYTHON) -m src.promote_model $(RUN_ID)
