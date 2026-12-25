import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_frame
from credit_risk.monitor import build_reference, column_psi, drift_report, main, psi
from credit_risk.schema import FEATURES


def test_psi_by_hand():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert psi([0.5, 0.5], [0.8, 0.2]) == pytest.approx(expected)
    assert np.isfinite(psi([1.0, 0.0], [0.0, 1.0]))


def test_same_population_is_stable_and_a_shift_is_not():
    X = synthetic_frame(2000, seed=1)[FEATURES]
    reference = build_reference(X, X["duration"] / 100)
    same = synthetic_frame(1000, seed=2)[FEATURES]
    assert drift_report(reference, same, same["duration"] / 100).status.eq("stable").all()

    shifted = same.assign(amount=same.amount * 3)
    report = drift_report(reference, shifted, same["duration"] / 100).set_index("column")
    assert report.loc["amount", "status"] == "act"
    assert report.drop(index="amount").status.eq("stable").all()


def test_a_shift_on_a_short_numeric_scale_is_seen():
    X = pd.DataFrame({"scale": [1.0, 2.0] * 100})
    reference = build_reference(X, np.linspace(0, 1, 200))["scale"]
    assert column_psi(reference, [1, 2] * 100) == pytest.approx(0)  # 1 and 1.0 are the same value
    assert column_psi(reference, [1.0, 10.0] * 100) > 0.25


def test_an_unseen_category_counts_as_drift():
    reference = build_reference(pd.DataFrame({"x": ["a", "b"] * 100}), np.linspace(0, 1, 200))["x"]
    assert column_psi(reference, ["a", "b"] * 100) == pytest.approx(0)
    assert column_psi(reference, ["c"] * 200) > 1


def test_whole_numbers_that_differ_in_the_last_digit_are_different_levels():
    reference = build_reference(pd.DataFrame({"x": [1000001, 1000002] * 100}), np.linspace(0, 1, 200))["x"]
    assert column_psi(reference, [1000001.0, 1000002.0] * 100) == pytest.approx(0)
    assert column_psi(reference, [1000002] * 200) > 0.25


def test_an_input_that_is_missing_from_the_log_is_an_error_and_not_stable():
    X = synthetic_frame(400)[FEATURES]
    reference = build_reference(X, np.linspace(0, 1, 400))
    with pytest.raises(ValueError, match="no values for amount, duration"):
        drift_report(reference, X.drop(columns=["duration", "amount"]), np.linspace(0, 1, 400))
    extra = X.assign(note="x")  # an answer the model does not use is no problem
    assert set(drift_report(reference, extra, np.linspace(0, 1, 400)).column) == {"score", *FEATURES}


def write_log(path, runs) -> None:
    """One made-up prediction per run id, all with version 1, as every fresh registry gives."""
    X = synthetic_frame(len(runs), seed=2)[FEATURES].to_dict("records")
    scores = np.linspace(0, 1, len(runs))
    rows = zip(X, scores, runs, strict=True)
    lines = [
        {"model_version": "1", "model_run_id": run, "features": f, "default_probability": s}
        for f, s, run in rows
    ]
    path.write_text("\n".join(map(json.dumps, lines)))


@pytest.fixture
def model(monkeypatch):
    X = synthetic_frame(2000, seed=1)[FEATURES]
    reference = build_reference(X, np.linspace(0, 1, 2000))
    monkeypatch.setattr("credit_risk.registry.model_metadata", lambda _: {"reference": reference})
    monkeypatch.setattr("credit_risk.registry.model_run_id", lambda _: "new")


def test_predictions_are_only_compared_with_the_model_that_made_them(tmp_path, monkeypatch, capsys, model):
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(sys, "argv", ["monitor", str(log)])
    write_log(log, ["new"] * 1000)
    main()
    assert "no drift" in capsys.readouterr().out
    write_log(log, ["new"] * 500 + ["old"] * 500)  # a roll back, and the champion alias moved on
    with pytest.raises(SystemExit, match="of run old, and .* is from run new"):
        main()


def test_two_models_with_the_same_version_number_are_not_mixed(tmp_path, monkeypatch, model):
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(sys, "argv", ["monitor", str(log)])
    write_log(log, ["old"] * 900 + ["new"] * 100)
    with pytest.raises(SystemExit, match="100 predictions logged"):
        main()


@pytest.mark.parametrize(("factor", "message"), [(1, None), (3, "drift: .*amount")])
def test_command_fails_on_drift(tmp_path, monkeypatch, capsys, factor, message):
    X = synthetic_frame(2000, seed=1)[FEATURES]
    reference = build_reference(X, np.linspace(0, 1, 2000))
    monkeypatch.setattr("credit_risk.registry.model_metadata", lambda _: {"reference": reference})
    now = synthetic_frame(1000, seed=2)[FEATURES].assign(amount=lambda d: d.amount * factor)
    log = tmp_path / "predictions.jsonl"
    scores = np.linspace(0, 1, 1000)
    rows = zip(now.to_dict("records"), scores, strict=True)
    log.write_text("\n".join(json.dumps({"features": f, "default_probability": s}) for f, s in rows))
    monkeypatch.setattr(sys, "argv", ["monitor", str(log)])
    if message:
        with pytest.raises(SystemExit, match=message):
            main()
    else:
        main()
        assert "no drift" in capsys.readouterr().out


def test_command_refuses_a_small_sample(tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    log.write_text(json.dumps({"features": {}, "default_probability": 0.1}))
    monkeypatch.setattr(sys, "argv", ["monitor", str(log)])
    with pytest.raises(SystemExit, match="at least 200"):
        main()
