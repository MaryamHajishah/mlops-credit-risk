import json
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import ROOT, synthetic_frame
from credit_risk.monitor import (
    ACTED,
    ERROR,
    STABLE,
    TOO_FEW,
    WATCHED,
    build_reference,
    column_psi,
    drift_report,
    main,
    psi,
)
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


def lines(runs, start=0, loaded=None, factor=1) -> list[dict]:
    """One made-up prediction per run id and minute, all with version 1, as every fresh registry gives."""
    frame = synthetic_frame(len(runs), seed=2)[FEATURES].assign(amount=lambda d: d.amount * factor)
    scores = np.random.default_rng(3).permutation(np.linspace(0, 1, len(runs)))
    began = datetime(2026, 1, 1, tzinfo=UTC)
    made = []
    for i, (run, answers, score) in enumerate(zip(runs, frame.to_dict("records"), scores, strict=True)):
        time = (began + timedelta(minutes=start + i)).isoformat()
        made.append({"time": time, "model_version": "1", "model_run_id": run, "features": answers})
        made[-1] |= {"default_probability": score}
        if loaded is not None:
            made[-1]["model_loaded_at"] = (began + timedelta(minutes=loaded)).isoformat()
    return made


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    """monitor(records, "--hours", "1") runs the command with the model of run "new": its exit code."""
    X = synthetic_frame(2000, seed=1)[FEATURES]
    reference = build_reference(X, np.linspace(0, 1, 2000))
    monkeypatch.setattr("credit_risk.registry.model_metadata", lambda _: {"reference": reference})
    monkeypatch.setattr("credit_risk.registry.model_run_id", lambda _: "new")
    log = tmp_path / "predictions.jsonl"

    def _monitor(records, *arguments) -> int:
        log.write_text("\n".join(map(json.dumps, records)))
        monkeypatch.setattr(sys, "argv", ["monitor", str(log), "--model-uri", "models:/m/1", *arguments])
        with pytest.raises(SystemExit) as stopped:
            main()
        return stopped.value.code

    return _monitor


def test_predictions_are_only_compared_with_the_model_that_made_them(capsys, monitor):
    assert monitor(lines(["new"] * 1000)) == STABLE
    assert "no drift" in capsys.readouterr().out
    # a roll back, and the champion alias moved on
    assert monitor(lines(["new"] * 500) + lines(["old"] * 500, start=500)) == ERROR
    problem = capsys.readouterr().err
    assert "of run old, and models:/m/1 is from run new" in problem


def test_two_models_with_the_same_version_number_are_not_mixed(capsys, monitor):
    assert monitor(lines(["old"] * 900) + lines(["new"] * 100, start=900)) == TOO_FEW
    assert "too few predictions: 100 in the window" in capsys.readouterr().out


@pytest.mark.parametrize("loaded", [(None, None, None), (0, 1000, 2000)])  # old lines have no load time
def test_after_a_roll_back_only_the_last_roll_out_counts(capsys, monitor, loaded):
    """new, old, new: the first roll-out of the same model saw other applicants."""
    first = lines(["new"] * 1000, 0, loaded[0], factor=3)
    second = lines(["old"] * 1000, 1000, loaded[1])
    assert monitor(first + second + lines(["new"] * 1000, 2000, loaded[2])) == STABLE
    assert "400 of 1000 predictions of the latest roll-out, run new" in capsys.readouterr().out
    assert monitor(first + second + lines(["new"] * 50, 2000, loaded[2])) == TOO_FEW


def test_a_late_request_of_the_replaced_model_starts_no_roll_out(capsys, monitor):
    current = lines(["new"] * 500, start=1000, loaded=1000)
    late = lines(["old"], start=1200, loaded=0)
    assert monitor(lines(["old"] * 500, loaded=0) + current[:200] + late + current[200:]) == STABLE
    assert "400 of 500 predictions of the latest roll-out, run new" in capsys.readouterr().out


def test_a_restart_with_the_same_model_goes_on_with_its_roll_out(capsys, monitor):
    parts = lines(["old"] * 300, loaded=0), lines(["new"] * 150, 300, 300), lines(["new"] * 150, 450, 450)
    assert monitor(sum(parts, [])) == STABLE
    assert "300 of 300 predictions" in capsys.readouterr().out


def test_old_predictions_do_not_hide_a_recent_shift(capsys, monitor):
    normal, shifted = lines(["new"] * 8000), lines(["new"] * 400, start=8000, factor=3)
    assert monitor(normal + shifted) == ACTED
    assert "act: amount" in capsys.readouterr().out
    assert monitor(normal + shifted, "--last", "8400") == STABLE  # which is why the window is short


def test_hours_leave_older_predictions_out(monitor):
    records = lines(["new"] * 300, factor=3) + lines(["new"] * 300, start=10_000)
    assert monitor(records, "--hours", "5") == STABLE
    assert monitor(records, "--hours", "1") == TOO_FEW  # one prediction a minute


@pytest.mark.parametrize(("factor", "code", "word"), [(1, STABLE, "no drift"), (3, ACTED, "act: amount")])
def test_the_exit_code_says_what_was_found(capsys, monitor, factor, code, word):
    assert monitor(lines(["new"] * 1000, factor=factor)) == code
    shown = capsys.readouterr().out
    assert word in shown and "2026-01-01T10:00:00+00:00 to 2026-01-01T16:39:00+00:00" in shown


def test_a_small_shift_is_not_reported_as_no_drift(capsys, monitor):
    records = lines(["new"] * 400)
    for record in records[::6]:
        record["features"]["amount"] = 17_999
    assert monitor(records) == WATCHED
    shown = capsys.readouterr().out
    assert "watch: amount" in shown and "no drift" not in shown


def test_a_small_sample_and_a_broken_log_have_their_own_codes(tmp_path, capsys, monitor):
    assert monitor(lines(["new"] * 199)) == TOO_FEW
    assert "says nothing about drift" in capsys.readouterr().out
    (tmp_path / "predictions.jsonl").write_text('{"time": "2026-01-01')
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == ERROR and "line 1 of" in capsys.readouterr().err
    assert len({STABLE, ACTED, ERROR, WATCHED, TOO_FEW}) == 5


def test_the_champion_that_the_settings_name_is_the_default(tmp_path, monkeypatch, monitor, capsys):
    monitor(lines(["new"] * 300))
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    params["promotion"] |= {"registered_model": "other", "alias": "live"}
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    asked = []
    reference = {"score": build_reference(pd.DataFrame(), np.linspace(0, 1, 300))["score"]}
    monkeypatch.setattr(
        "credit_risk.registry.model_metadata", lambda uri: asked.append(uri) or {"reference": reference}
    )
    log = str(tmp_path / "predictions.jsonl")
    monkeypatch.setattr(sys, "argv", ["monitor", log, "--params", str(tmp_path / "params.yaml")])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == STABLE and asked == ["models:/other@live"]
