PYTHON ?= python
IMAGE  ?= yubi-safety-audit
PORT   ?= 8501

.PHONY: help run test docker-test dashboard dashboard-docker local-run install install-dashboard clean

help:
	@echo "run               docker build + docker run of the full pipeline (reports/ written to the host)"
	@echo "test              run the test suite locally"
	@echo "docker-test       run the test suite inside the image"
	@echo "dashboard         open the Streamlit dashboard locally (run 'make local-run' first)"
	@echo "dashboard-docker  build and serve the dashboard from Docker on port $(PORT)"
	@echo "local-run         run the full pipeline locally (python -m src.main)"
	@echo "install           pip install pinned pipeline + test dependencies"
	@echo "install-dashboard pip install pinned dashboard dependencies"

run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

test:
	$(PYTHON) -m pytest -q

docker-test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q -p no:cacheprovider

dashboard:
	$(PYTHON) -m streamlit run src/app/dashboard.py

dashboard-docker:
	docker build --target dashboard -t $(IMAGE)-dashboard .
	docker run --rm -p $(PORT):8501 $(IMAGE)-dashboard

local-run:
	$(PYTHON) -m src.main

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dashboard:
	$(PYTHON) -m pip install -r requirements-dashboard.txt

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.hypothesis', 'artifacts')]"
