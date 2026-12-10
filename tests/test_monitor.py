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

    shifted = same.assign(credit_amount=same.credit_amount * 3)
    report = drift_report(reference, shifted, same["duration"] / 100).set_index("column")
    assert report.loc["credit_amount", "status"] == "act"
    assert report.drop(index="credit_amount").status.eq("stable").all()


def test_a_shift_on_a_short_numeric_scale_is_seen():
    X = pd.DataFrame({"existing_credits": [1.0, 2.0] * 100})
    reference = build_reference(X, np.linspace(0, 1, 200))["existing_credits"]
    assert column_psi(reference, [1, 2] * 100) == pytest.approx(0)  # 1 and 1.0 are the same value
    assert column_psi(reference, [1.0, 10.0] * 100) > 0.25


def test_an_unseen_category_counts_as_drift():
    reference = build_reference(pd.DataFrame({"x": ["a", "b"] * 100}), np.linspace(0, 1, 200))["x"]
    assert column_psi(reference, ["a", "b"] * 100) == pytest.approx(0)
    assert column_psi(reference, ["c"] * 200) > 1


@pytest.mark.parametrize(("factor", "message"), [(1, None), (3, "drift: .*credit_amount")])
def test_command_fails_on_drift(tmp_path, monkeypatch, capsys, factor, message):
    X = synthetic_frame(2000, seed=1)[FEATURES]
    reference = build_reference(X, np.linspace(0, 1, 2000))
    monkeypatch.setattr("credit_risk.registry.model_metadata", lambda _: {"reference": reference})
    now = synthetic_frame(1000, seed=2)[FEATURES].assign(credit_amount=lambda d: d.credit_amount * factor)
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
