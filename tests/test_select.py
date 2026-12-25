import json

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import credit_risk.select as select
from credit_risk.config import load_config
from credit_risk.evaluate import mark_penalty, mean_cost_per_row, out_of_fold
from credit_risk.select import choose
from credit_risk.train import fitter, load_split
from credit_risk.train import run as train

ORDER = ["baseline", "logistic_regression", "gradient_boosting"]


def costs(baseline, logistic, boosting) -> dict:
    return dict(zip(ORDER, (np.asarray(c, float) for c in (baseline, logistic, boosting)), strict=True))


def chosen(table) -> str:
    return table.loc[table["chosen"], "candidate"].item()


@pytest.mark.parametrize("candidates", [ORDER, ["logistic_regression"]])  # the second searches a penalty
def test_the_choice_never_sees_a_held_out_row(workspace, edit, monkeypatch, candidates):
    edit("selection.candidates", candidates)
    fit, predict = ColumnTransformer.fit_transform, Pipeline.predict_proba
    seen = {"fit": set(), "scored": set()}

    def spy_fit(self, X, *args, **kwargs):  # every fit starts here, with or without a penalty
        seen["fit"].update(X.index)
        return fit(self, X, *args, **kwargs)

    def spy_predict(self, X):
        seen["scored"].update(X.index)
        return predict(self, X)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", spy_fit)
    monkeypatch.setattr(Pipeline, "predict_proba", spy_predict)
    result = select.run(workspace)
    assert len(candidates) > 1 or len(result["penalties"]) == 2
    (X_train, X_test, *_), *_ = load_split(load_config(workspace))
    assert seen["fit"] == seen["scored"] == set(X_train.index)
    assert not (seen["fit"] | seen["scored"]) & set(X_test.index)


def test_a_row_is_never_scored_by_a_model_that_was_fitted_on_it(workspace, monkeypatch):
    fit, predict, overlaps = Pipeline.fit, Pipeline.predict_proba, []

    def spy_fit(self, X, y):
        self.rows = set(X.index)
        return fit(self, X, y)

    def spy_predict(self, X):
        overlaps.append(len(self.rows & set(X.index)))
        return predict(self, X)

    monkeypatch.setattr(Pipeline, "fit", spy_fit)
    monkeypatch.setattr(Pipeline, "predict_proba", spy_predict)
    cfg = load_config(workspace)
    (X, _, y, _), *_ = load_split(cfg)
    fit_model = fitter(cfg.model, X, ["duration", "status"])
    proba = out_of_fold(fit_model, X[["duration", "status"]], y, 3, 2, 42)
    assert overlaps == [0] * 6 and proba.shape == (len(X), 2)
    assert not np.array_equal(proba[:, 0], proba[:, 1])  # the second repeat uses other folds


def test_the_order_of_the_run_does_not_change_the_choice(workspace):
    cfg = load_config(workspace)
    (X, _, y, _), *_ = load_split(cfg)

    def costs_in(order):
        probas = {kind: select.unseen_proba(cfg, kind, X, y) for kind in order}
        return {k: mean_cost_per_row(y, p, cfg.costs.threshold, cfg.costs) for k, p in probas.items()}

    forward, backward = costs_in(ORDER), costs_in(reversed(ORDER))
    assert choose(forward, ORDER).equals(choose(backward, ORDER))


def test_the_simplest_candidate_within_one_standard_error_is_chosen():
    noise = np.tile([0.0, 1.0], 50)
    # Boosting is best by 0.02, with a standard error of 0.05: a tie, so the simpler model wins.
    table = choose(costs(noise + 1, 0.52 + noise * 0, noise), ORDER)
    assert table["difference"].round(3).tolist() == [1.0, 0.02, 0.0]
    assert table["standard_error"].round(2).tolist() == [0.0, 0.05, 0.0]
    assert chosen(table) == "logistic_regression"


def test_a_clearly_better_complex_candidate_is_chosen():
    noise = np.tile([0.0, 1.0], 50)
    assert chosen(choose(costs(noise + 1, noise + 0.5, noise), ORDER)) == "gradient_boosting"
    # The standard error is that of the difference: both costs vary, and the difference does not.
    table = choose(costs(noise + 1, noise + 0.02, noise), ORDER)
    assert chosen(table) == "gradient_boosting"


def test_the_candidates_must_be_listed_simplest_first(workspace, edit):
    edit("selection.candidates", ORDER[::-1])
    with pytest.raises(ValidationError, match="in this order"):
        load_config(workspace)


def test_the_chosen_model_is_trained(workspace, tmp_path):
    choice = select.run(workspace, tmp_path / "selection.json")
    result = train(workspace, selection=tmp_path / "selection.json")
    assert result["model"] == choice["chosen"] != "baseline" and result["registered"]
    runs = MlflowClient().search_runs(["1"], f"tags.chosen = '{choice['chosen']}'")
    assert len(runs) == 1 and runs[0].data.metrics["baseline_cost"] == pytest.approx(0.7, abs=0.01)


def test_training_takes_the_choice_and_not_the_params_file(workspace, tmp_path, edit):
    edit("selection.candidates", ["baseline"])
    select.run(workspace, tmp_path / "selection.json")
    assert load_config(workspace).model.type == "logistic_regression"
    result = train(workspace, selection=tmp_path / "selection.json")
    assert result["model"] == "baseline" and result["outcome"] == "gate failed"


def test_a_chosen_boosting_goes_through_the_whole_release(workspace, tmp_path, edit):
    """It has no penalty search. That is right for this type, and a missing one is an error for the other."""
    edit("selection.candidates", ["gradient_boosting"])
    path = tmp_path / "selection.json"
    assert select.run(workspace, path)["penalties"] == []
    result = train(workspace, selection=path)
    assert result["model"] == "gradient_boosting" and result["promoted"] and result["penalty"] is None


def every(key: str, change: dict):
    """The choice with `change` made to every row of one of its tables."""
    return lambda choice: choice | {key: [row | change for row in choice[key]]}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda c: c | {"penalties": []}, "not each penalty"),
        (lambda c: c | {"penalties": c["penalties"][:1]}, "not each penalty"),
        (lambda c: c | {"candidates": c["candidates"][1:]}, "not each candidate"),
        (lambda c: c | {"chosen": "baseline"}, "names baseline"),
        (lambda c: c | {"penalty": 99.0}, "names logistic_regression with penalty 99"),
        (every("candidates", {"chosen": True}), "marks the candidate"),
        (every("penalties", {"chosen": False}), "marks the penalty"),
        (every("candidates", {"difference": 1, "standard_error": 0}), "the rule gives"),
        (lambda c: c | {"penalties": [{"penalty": r["penalty"]} for r in c["penalties"]]}, "without"),
    ],
)
def test_a_choice_that_contradicts_itself_stops_the_training(workspace, tmp_path, edit, change, problem):
    edit("selection.candidates", ORDER[:2])  # the logistic regression wins, so a penalty is searched
    path = tmp_path / "selection.json"
    choice = select.run(workspace, path)
    path.write_text(json.dumps(change(choice)))
    with pytest.raises(ValueError, match=problem):
        train(workspace, selection=path)
    assert MlflowClient().search_registered_models() == []


def test_training_stops_without_a_valid_choice(workspace, tmp_path, edit):
    path = tmp_path / "selection.json"
    with pytest.raises(ValueError, match="is missing"):
        train(workspace, selection=path)
    choice = select.run(workspace, path)
    path.write_text(json.dumps(choice | {"dataset_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="other data"):
        train(workspace, selection=path)
    path.write_text(json.dumps(choice))
    edit("costs.false_approve", 4)
    with pytest.raises(ValueError, match="other settings"):
        train(workspace, selection=path)
    assert MlflowClient().search_registered_models() == []


def search(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["penalty", "difference", "standard_error", "ratio_if_good"])


@pytest.mark.parametrize(
    ("rows", "penalty"),
    [
        # The smallest that reaches the target, and not the cheapest or the fairest.
        ([(0, 0.0, 0.0, 0.7), (0.1, 0.01, 0.02, 0.8), (1, 0.01, 0.02, 0.9)], 0.1),
        # A penalty that costs more than one standard error is out, although it reaches the target.
        ([(0, 0.0, 0.0, 0.7), (0.1, 0.01, 0.02, 0.75), (1, 0.03, 0.02, 0.9)], 0.1),
        # None reaches it: the highest ratio, which is not always the largest penalty.
        ([(0, 0.0, 0.0, 0.6), (0.1, 0.0, 0.1, 0.7), (1, 0.0, 0.1, 0.65)], 0.1),
        # No penalty is needed.
        ([(0, 0.0, 0.0, 0.85), (0.1, 0.0, 0.1, 0.9), (1, 0.0, 0.1, 0.95)], 0),
        # The groups are too small to judge.
        ([(0, 0.0, 0.0, np.nan), (0.1, 0.0, 0.1, np.nan)], 0),
    ],
)
def test_the_penalty_is_chosen_by_the_rule(rows, penalty):
    table = mark_penalty(search(*rows), 0.8)
    assert table.loc[table["chosen"], "penalty"].tolist() == [penalty]


def test_no_penalty_is_searched_for_another_model_type(workspace, edit):
    edit("selection.candidates", ["gradient_boosting"])
    result = select.run(workspace)
    assert result["penalty"] is None and result["penalties"] == []


@pytest.mark.parametrize("penalties", [[], [0.1, 0.3], [0, 0.3, 0.1], [0, 0.1, 0.1]])
def test_the_penalties_start_at_0_and_rise(workspace, edit, penalties):
    edit("fairness.penalties", penalties)
    with pytest.raises(ValidationError, match="penalties"):
        load_config(workspace)
