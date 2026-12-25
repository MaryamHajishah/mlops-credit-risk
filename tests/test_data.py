import hashlib
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

import credit_risk.data as data
from conftest import synthetic_frame
from credit_risk.config import load_config
from credit_risk.data import decode, download, fingerprint, load
from credit_risk.schema import CODES, COLUMNS, NUMERIC, SOURCE_NAMES, TARGET, TARGET_CODES
from credit_risk.train import run
from credit_risk.validate import DataValidationError, validate

# The code table inside the UCI zip, only without its trailing spaces and carriage returns.
# South German Credit, https://doi.org/10.24432/C5X89F, CC BY 4.0.
CODE_TABLE = Path(__file__).with_name("codetable.txt")


def published_code_table() -> dict[str, tuple[str, dict[int, str]]]:
    """English name: (German name, code -> label exactly as published)."""
    table, codes = {}, {}
    for line in CODE_TABLE.read_text().splitlines():
        if header := re.fullmatch(r"\$`(\w+) = (\w+)`", line):
            codes = {}
            table[header[2]] = (header[1], codes)
        elif entry := re.fullmatch(r"\s*(\d+) : (.+)", line):
            codes[int(entry[1])] = entry[2]
        else:
            assert not line.strip(), f"unread line: {line}"
    return table


def tidy(label: str) -> str:
    """The only changes schema.py makes: single spaces, x for the dots, `or` for a slash between spaces."""
    label = re.sub(r"^\.\.\. ", "", label).replace("0<=", "0 <=").replace("...", "x")
    return re.sub(r"\s+", " ", label).replace(" / ", " or ").replace(" : ", ": ")


def raw_rows() -> pd.DataFrame:
    """Two made-up applicants in the layout of the source file: the lowest and the highest codes."""
    low = {c: min(codes) for c, codes in CODES.items()} | {
        "duration": 10,
        "amount": 1000,
        "age": 30,
        TARGET: 0,
    }
    high = {c: max(codes) for c, codes in CODES.items()} | {
        "duration": 20,
        "amount": 2000,
        "age": 50,
        TARGET: 1,
    }
    return pd.DataFrame([low, high])[list(SOURCE_NAMES)].rename(columns=SOURCE_NAMES)


@pytest.fixture
def uci(monkeypatch):
    """Serve a made-up zip in place of the UCI file. Returns its SHA-256."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as files:
        files.writestr(data.MEMBER, raw_rows().to_csv(sep=" ", index=False))
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(buffer.getvalue()))
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def test_every_label_is_the_one_in_the_published_code_table():
    published = published_code_table()
    ours = {c: (SOURCE_NAMES[c], CODES.get(c, {})) for c in COLUMNS}
    ours["credit_risk"] = (SOURCE_NAMES[TARGET], TARGET_CODES)  # the pipeline calls this column `class`
    assert set(ours) == set(published) and len(published) == 21
    for column, (german, codes) in published.items():
        assert ours[column] == (german, {code: tidy(label) for code, label in codes.items()}), column
    assert {c for c, (_, codes) in published.items() if not codes} == set(NUMERIC)


def test_sample_codes_are_decoded():
    df = decode(raw_rows())
    assert list(df) == [*COLUMNS, TARGET]
    low, high = df.iloc[0], df.iloc[1]
    assert (low["class"], high["class"]) == ("bad", "good")
    assert (low["status"], high["status"]) == (
        "no checking account",
        ">= 200 DM or salary for at least 1 year",
    )
    assert (low["credit_history"], high["credit_history"]) == (
        "delay in paying off in the past",
        "all credits at this bank paid back duly",
    )
    assert (low["property"], high["property"]) == ("unknown or no property", "real estate")
    assert (low["foreign_worker"], high["foreign_worker"]) == ("yes", "no")
    assert (low["people_liable"], high["people_liable"]) == ("3 or more", "0 to 2")
    assert (low["duration"], high["amount"], high["age"]) == (10, 2000, 50)


def test_an_unknown_code_or_a_missing_column_stops_the_decoding():
    with pytest.raises(ValueError, match="purpose has codes .*11"):
        decode(raw_rows().assign(verw=11))
    with pytest.raises(ValueError, match="no column .*laufkont"):
        decode(raw_rows().drop(columns="laufkont"))


def test_download_decodes_the_file(uci, tmp_path):
    saved = load(download(tmp_path / "data" / "credit.csv", sha256=uci))
    assert saved["status"].tolist() == ["no checking account", ">= 200 DM or salary for at least 1 year"]


def test_a_file_with_the_wrong_hash_is_refused(uci, tmp_path):
    with pytest.raises(ValueError, match="changed: expected sha256 0b40d40e"):
        download(tmp_path / "credit.csv")
    assert not (tmp_path / "credit.csv").exists()


@pytest.mark.parametrize("failures", [2, 3])
def test_the_download_is_tried_three_times(monkeypatch, failures):
    calls = []

    def flaky(url, timeout):
        calls.append(timeout)
        if len(calls) <= failures:
            raise TimeoutError("no answer")
        return io.BytesIO(b"file")

    monkeypatch.setattr(data.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    if failures == 3:
        with pytest.raises(TimeoutError):
            data.fetch()
    else:
        assert data.fetch() == b"file"
    assert len(calls) == 3 and all(calls)  # every attempt has a timeout


def test_valid_frame_passes(frame):
    stats = validate(frame)
    assert stats["rows"] == len(frame)
    assert 0.2 < stats["bad_rate"] < 0.4


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("age", 7.0, "age"),
        ("amount", -1.0, "amount"),
        ("duration", None, "duration"),
        ("duration", 12.5, "duration"),  # a loan runs for whole months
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


@pytest.mark.parametrize("exclude", [[], ["personal_status_sex", "age", "foreign_workr"], ["age"]])
def test_protected_attributes_cannot_be_included_by_mistake(workspace, edit, exclude):
    edit("features.exclude", exclude)
    with pytest.raises(ValidationError, match="exclude"):
        load_config(workspace)


def test_synthetic_data_is_reproducible():
    assert synthetic_frame(seed=1).equals(synthetic_frame(seed=1))
