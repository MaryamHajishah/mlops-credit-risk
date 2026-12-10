import pytest
from pydantic import ValidationError

from conftest import synthetic_frame
from credit_risk.config import load_config
from credit_risk.data import fingerprint, load
from credit_risk.train import run
from credit_risk.validate import DataValidationError, validate


def test_valid_frame_passes(frame):
    stats = validate(frame)
    assert stats["rows"] == len(frame)
    assert 0.2 < stats["bad_rate"] < 0.4


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("age", 7.0, "age"),
        ("credit_amount", -1.0, "credit_amount"),
        ("duration", None, "duration"),
        ("housing", None, "housing"),
        ("purpose", "banana", "purpose"),
        ("class", "unknown", "class"),
    ],
)
def test_bad_value_is_rejected(frame, column, value, message):
    frame.loc[0, column] = value
    with pytest.raises(DataValidationError, match=message):
        validate(frame)


def test_missing_and_extra_columns_are_rejected(frame):
    with pytest.raises(DataValidationError, match="age"):
        validate(frame.drop(columns=["age"]))
    with pytest.raises(DataValidationError, match="surprise"):
        validate(frame.assign(surprise=1))


def test_dataset_level_checks(frame):
    with pytest.raises(DataValidationError, match="enough_rows"):
        validate(frame.head(50))
    with pytest.raises(DataValidationError, match="plausible_bad_rate"):
        validate(frame.assign(**{"class": "bad"}))
    frame.iloc[1] = frame.iloc[0]
    with pytest.raises(DataValidationError, match="no_duplicate_rows"):
        validate(frame)


def test_every_failure_is_reported_at_once(frame):
    frame.loc[0, "age"] = 7.0
    frame.loc[1, "purpose"] = "banana"
    with pytest.raises(DataValidationError) as exc:
        validate(frame)
    assert "age" in str(exc.value) and "purpose" in str(exc.value)


@pytest.mark.parametrize("column", ["housing", "duration"])
def test_an_empty_cell_in_the_csv_reaches_validation(tmp_path, frame, column):
    """Loading must not turn a missing value into the text 'nan', which would pass as a category."""
    frame.loc[0, column] = None
    frame.to_csv(tmp_path / "credit.csv", index=False)
    with pytest.raises(DataValidationError, match=column):
        validate(load(tmp_path / "credit.csv"))


def test_text_in_a_numeric_column_reaches_validation(tmp_path, frame):
    frame["duration"] = frame["duration"].astype(object)
    frame.loc[0, "duration"] = "twelve"
    frame.to_csv(tmp_path / "credit.csv", index=False)
    with pytest.raises(DataValidationError, match="duration"):
        validate(load(tmp_path / "credit.csv"))


def test_fingerprint_follows_values_not_formatting(tmp_path, frame):
    frame.to_csv(tmp_path / "a.csv", index=False)
    frame.to_csv(tmp_path / "b.csv", index=False, float_format="%.3f")
    assert fingerprint(load(tmp_path / "a.csv")) == fingerprint(load(tmp_path / "b.csv"))
    frame.loc[0, "duration"] += 1
    frame.to_csv(tmp_path / "c.csv", index=False)
    assert fingerprint(load(tmp_path / "a.csv")) != fingerprint(load(tmp_path / "c.csv"))


def test_training_stops_when_the_dataset_changed(workspace, edit):
    edit("data.sha256", "0" * 64)
    with pytest.raises(DataValidationError, match="dataset changed"):
        run(workspace)


def test_unknown_setting_is_rejected(workspace, edit):
    edit("gates.min_roc_auk", 0.9)
    with pytest.raises(ValidationError, match="min_roc_auk"):
        load_config(workspace)


@pytest.mark.parametrize("exclude", [[], ["personal_status", "age", "foreign_workr"], ["age"]])
def test_protected_attributes_cannot_be_included_by_mistake(workspace, edit, exclude):
    edit("features.exclude", exclude)
    with pytest.raises(ValidationError, match="exclude"):
        load_config(workspace)


def test_synthetic_data_is_reproducible():
    assert synthetic_frame(seed=1).equals(synthetic_frame(seed=1))
