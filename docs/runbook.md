# Runbook

For the person who releases and runs the model. Commands start in the repository, after `make install data`.

## Release a model

```bash
make pipeline export     # choose, train, compare, then write dist/model and dist/manifest.json
python3 scripts/check_results.py --summary
```

`dist/manifest.json` has the outcome (`first release`, `promoted`, `refused` or `gate failed`), the reason, and the incumbent, the challenger and the winner, each with its run, files, threshold and held-out decisions. The winner is always scored from the exported file.

To release a model that you trained yourself, say so:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -m credit_risk.train --model gradient_boosting --promote
```

It has to pass the same checks and beat the champion. The search for a fairer version is skipped. Without `--promote` it is an experiment, in MLflow only.

## Roll back

In a registry, point the champion at an earlier version. The API follows within a minute:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('credit-risk-sgc', 'champion', '1')"
```

An image has its model inside and ignores this command. There, deploy the earlier image again:

```bash
python3 scripts/deploy.py EARLIER_IMAGE
```

The script gives each image a tag made from its ID, so Kubernetes has to replace the pods, and then checks the image and the model run of every replica.

CI does this on a local cluster (kind) in the `image` job: it rolls out one image, replaces it and goes back. That passed on `main` on 25 December 2026 ([run 51845653645](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51845653645)). It has not been tried on a cloud or multi-node cluster.

## Check for drift

This compares the latest 400 predictions of the latest roll-out with the training data. The log holds what applicants answered, and [nothing deletes it](../SECURITY.md#prediction-log).

```bash
PREDICTION_LOG=predictions.jsonl make serve                      # terminal 1
uv run python scripts/traffic.py http://localhost:8000 --shift   # terminal 2
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -m credit_risk.monitor predictions.jsonl
```

| Exit code | Meaning | What to do |
|---|---|---|
| 0 | no drift | nothing |
| 1 | act: a column moved by 0.25 or more | check the source data, then retrain |
| 2 | error | read the message. Nothing was compared |
| 3 | watch: a column moved by 0.10 to 0.25 | look again with more predictions |
| 4 | under 200 predictions | wait. This says nothing about drift |

`--last` and `--hours` change the window. After a roll back, the predictions from before it are left out, even if the same model made them.

## If signing fails on main

`latest` stays on the image released before. Run the failed job again.
