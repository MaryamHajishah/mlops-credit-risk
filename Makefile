export MLFLOW_TRACKING_URI ?= sqlite:///mlflow.db
export MLFLOW_DISABLE_TELEMETRY ?= true
ZIZMOR ?= zizmor==1.33.1
IMAGE ?= credit-risk-api:local
RUNS  ?= dist/runs.jsonl
SELECTION ?= dist/selection.json

MODEL ?= dist/model
MANIFEST ?= dist/manifest.json

.PHONY: install demo data train pipeline audit ui serve test faults lint export image smoke kind

install:   ; uv sync --locked --all-extras                        # create .venv from uv.lock, as CI does
demo:      ; uv run --locked python -m credit_risk.demo           # a weaker model loses and a better one wins
data:      ; uv run python -m credit_risk.data                    # download and fingerprint the dataset
train:     ; uv run python -m credit_risk.train                   # an experiment: logged, never released
ui:        ; uv run mlflow ui --backend-store-uri $(MLFLOW_TRACKING_URI)
serve:     ; uv run uvicorn credit_risk.serve:app
test:      ; uv run pytest -q
faults:    ; uv run python scripts/planted_faults.py              # put back repaired faults: the tests must see them
lint:      ; uv run ruff check . && uv run ruff format --check . && uvx $(ZIZMOR) --offline .github  # workflow security

pipeline:                                                         # choose a model, then release it if it is better
	@mkdir -p $(dir $(RUNS)) && rm -f $(RUNS) $(SELECTION)
	uv run python -m credit_risk.select --out $(SELECTION)
	uv run python -m credit_risk.train --selection $(SELECTION) --out $(RUNS)

export:                                                           # champion -> dist/model, and its manifest
	uv run python -m credit_risk.export --dst $(MODEL) --runs $(RUNS) --manifest $(MANIFEST)

audit:                                                            # the exported model against no model
	uv run python -m credit_risk.audit --model $(MODEL) --selection $(SELECTION)

image: export                                                     # image with the champion inside
	docker build -t $(IMAGE) .

smoke:                                                            # run the image and check it from outside
	docker run -d --rm --name credit-risk-smoke -p 127.0.0.1:8001:8000 $(IMAGE)
	python3 scripts/smoke.py http://127.0.0.1:8001 --manifest $(MANIFEST); status=$$?; docker stop credit-risk-smoke; exit $$status

kind:                                                             # deploy the image to a local cluster
	python3 scripts/deploy.py $(IMAGE)
