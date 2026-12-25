import pytest
from pydantic import ValidationError

from credit_risk.config import load_config
from credit_risk.train import run


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gates.min_roc_auc", float("nan")),  # every comparison is false, so the gate would never block
        ("gates.min_brier_skill", float("nan")),
        ("gates.min_roc_auc", 70),  # a percentage
        ("costs.false_approve", float("inf")),  # a threshold of 0
        ("fairness.penalties", [0, float("inf")]),
        ("data.sha256", ""),  # would skip the check of the data
        ("data.sha256", "a38ed3a1"),
    ],
)
def test_a_value_that_would_switch_a_check_off_is_refused(workspace, edit, key, value):
    edit(key, value)
    with pytest.raises(ValidationError, match=key):
        load_config(workspace)


@pytest.mark.parametrize(
    ("kind", "settings"),
    [
        ("logistic_regression", {"C": 1.0, "class_weight": "balanced"}),  # the penalised fit ignores it
        ("logistic_regression", {"c": 1.0}),
        ("logistic_regression", {"C": 0}),
        ("gradient_boosting", {"n_estimators": "many"}),
        ("gradient_boosting", {"random_state": 1}),  # set in the code
    ],
)
def test_a_wrong_hyperparameter_fails_before_training(workspace, edit, kind, settings):
    edit(f"model.{kind}", settings)
    with pytest.raises(ValidationError, match=f"model.{kind}"):
        load_config(workspace)


def test_an_unknown_model_type_is_named_in_the_error(workspace):
    with pytest.raises(ValidationError, match="'baseline', 'logistic_regression' or 'gradient_boosting'"):
        run(workspace, "logistic")


def test_the_hyperparameters_reach_the_model(workspace, edit):
    edit("model.logistic_regression", {"C": 0.5, "max_iter": 200})
    model = load_config(workspace).model
    assert model.hyperparameters() == {"C": 0.5, "max_iter": 200}
    model.type = "baseline"
    assert model.hyperparameters() == {}
