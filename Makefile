export MLFLOW_TRACKING_URI ?= sqlite:///mlflow.db
export MLFLOW_DISABLE_TELEMETRY ?= true
ZIZMOR ?= zizmor==1.33.1
IMAGE ?= credit-risk-api:local
RUNS  ?= dist/runs.jsonl

.PHONY: install data train pipeline audit ui serve test lint export image smoke kind

install:   ; uv sync --all-extras                                 # create .venv from uv.lock
data:      ; uv run python -m credit_risk.data                    # download and fingerprint the dataset
train:     ; uv run python -W ignore -m credit_risk.train         # one run with the model in params.yaml
audit:     ; uv run python -W ignore -m credit_risk.audit         # cost, stability and fairness tables
ui:        ; uv run mlflow ui --backend-store-uri $(MLFLOW_TRACKING_URI)
serve:     ; uv run uvicorn credit_risk.serve:app
test:      ; uv run pytest -q
lint:      ; uv run ruff check . && uv run ruff format --check . && uvx $(ZIZMOR) --offline .github  # workflow security
export:    ; uv run python -W ignore -m credit_risk.export        # champion -> dist/model

pipeline:                                                         # three candidates, one champion
	@mkdir -p $(dir $(RUNS)) && rm -f $(RUNS)
	uv run python -W ignore -m credit_risk.train --model baseline --out $(RUNS)
	uv run python -W ignore -m credit_risk.train --model logistic_regression --out $(RUNS)
	uv run python -W ignore -m credit_risk.train --model gradient_boosting --out $(RUNS)

image: export                                                     # image with the champion inside
	docker build -t $(IMAGE) .

smoke:                                                            # run the image and check it from outside
	docker run -d --rm --name credit-risk-smoke -p 127.0.0.1:8001:8000 $(IMAGE)
	python3 scripts/smoke.py http://127.0.0.1:8001; status=$$?; docker stop credit-risk-smoke; exit $$status

kind:                                                             # deploy the image to a local cluster
	kind get clusters | grep -qx credit-risk || kind create cluster --name credit-risk --wait 120s
	kind load docker-image $(IMAGE) --name credit-risk
	kubectl --context kind-credit-risk apply -f deploy/k8s.yaml
	kubectl --context kind-credit-risk rollout status deployment/credit-risk --timeout 180s
