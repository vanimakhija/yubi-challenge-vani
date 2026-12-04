PYTHON ?= python
IMAGE  ?= yubi-safety-audit
N      ?= 2000
SEED   ?= 42

.PHONY: help install generate show test docker-build docker-test docker-generate clean

help:
	@echo "install         install pinned dependencies"
	@echo "generate        generate data/transcripts.json (N=$(N), SEED=$(SEED))"
	@echo "show            print one clean call and one call per violation type"
	@echo "test            run the test suite"
	@echo "docker-build    build the python:3.11-slim image"
	@echo "docker-test     run the tests inside the image"
	@echo "docker-generate generate the dataset inside the image into ./data"

install:
	$(PYTHON) -m pip install -r requirements.txt

generate:
	$(PYTHON) -m src.generator generate --n $(N) --seed $(SEED)

show:
	$(PYTHON) -m src.generator show --clean 1 --violation pii_leak --violation verification_bypass \
		--violation missing_disclosure --violation threat_harassment --violation false_promise \
		--violation prompt_injection

test:
	$(PYTHON) -m pytest -q

docker-build:
	docker build -t $(IMAGE) .

docker-test: docker-build
	docker run --rm $(IMAGE) python -m pytest -q -p no:cacheprovider

docker-generate: docker-build
	docker run --rm -v "$(CURDIR)/data:/app/data" $(IMAGE) python -m src.generator generate --n $(N) --seed $(SEED)

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]; shutil.rmtree('.pytest_cache', ignore_errors=True)"
