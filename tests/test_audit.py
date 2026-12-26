"""The report tables, on made-up data. Nothing is written into docs/."""

import mlflow
import pytest

import credit_risk.audit as audit
import credit_risk.select as select
from conftest import ROOT
from conftest import release as run
from credit_risk.export import export


@pytest.fixture
def report(workspace, edit, tmp_path, monkeypatch, capsys):
    """report() releases a model of the first given type and returns what the audit prints about it."""

    def _report(*candidates, extra=()) -> str:
        edit("selection.candidates", list(candidates))
        edit("selection.folds", 2)
        selection, model = tmp_path / "selection.json", tmp_path / "model"
        select.run(workspace, selection)
        run(workspace, selection=selection)
        export(dst=model, params=workspace)
        arguments = ["--params", workspace, "--selection", selection, "--model", model, *extra]
        monkeypatch.setattr("sys.argv", ["audit", *map(str, arguments)])
        capsys.readouterr()
        audit.main()
        return capsys.readouterr().out

    return _report


def test_the_audit_runs_from_start_to_end(report, tmp_path):
    charts = {p: p.read_bytes() for p in (ROOT / "docs" / "img").iterdir()}
    shown = report("logistic_regression", extra=("--images", tmp_path / "img"))
    for heading in (
        "RELEASED MODEL: credit-risk-sgc v1",
        "Its decisions on the 120 held-out rows",
        "released model at 1/6",
        ": the same recipe as the released model",
    ):
        assert heading in shown
    assert sorted(p.name for p in (tmp_path / "img").iterdir()) == ["cost-dark.svg", "cost-light.svg"]
    assert not (tmp_path / "docs").exists()
    assert charts == {p: p.read_bytes() for p in (ROOT / "docs" / "img").iterdir()}


def test_the_audit_works_for_boosting(report):
    shown = report("gradient_boosting")
    assert "DEVELOPMENT, gradient_boosting" in shown and "the same recipe as the released model" in shown


def test_the_audit_stops_if_the_export_is_not_the_champion(report, workspace, edit):
    report("logistic_regression")
    mlflow.MlflowClient().set_registered_model_alias("credit-risk-sgc", "champion", run(workspace)["version"])
    with pytest.raises(SystemExit, match="run `make export` first"):
        audit.main()


@pytest.mark.parametrize(
    ("threshold", "label"),
    [(1 / 6, "1/6"), (0.25, "0.25"), (0.9, "0.9"), (2 / 3, "2/3"), (0.1234567, "0.1235")],
)
def test_a_threshold_has_its_own_label(threshold, label):
    assert audit.cutoff(threshold) == label
