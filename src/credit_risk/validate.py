"""Checks the data against the contract in schema.py before training. Any failure stops the run."""

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from .schema import CATEGORICAL, NEGATIVE, NUMERIC, POSITIVE, TARGET, WHOLE

MIN_ROWS = 200


class DataValidationError(ValueError):
    pass


def contract() -> pa.DataFrameSchema:
    whole = pa.Check(lambda values: values % 1 == 0, name="whole_number")
    columns = {
        c: pa.Column(float, [pa.Check.in_range(lo, hi), *([whole] if c in WHOLE else [])])
        for c, (lo, hi) in NUMERIC.items()
    }
    columns |= {c: pa.Column(str, pa.Check.isin(levels)) for c, levels in CATEGORICAL.items()}
    columns[TARGET] = pa.Column(str, pa.Check.isin([POSITIVE, NEGATIVE]))
    return pa.DataFrameSchema(
        columns,
        strict=True,  # an extra column is a problem too
        checks=[
            pa.Check(lambda df: len(df) >= MIN_ROWS, name="enough_rows"),
            pa.Check(lambda df: 0.05 <= (df[TARGET] == POSITIVE).mean() <= 0.60, name="plausible_bad_rate"),
            pa.Check(lambda df: not df.duplicated().any(), name="no_duplicate_rows"),
        ],
    )


def validate(df: pd.DataFrame) -> dict:
    """Return basic stats, or raise with every failed check at once."""
    try:
        contract().validate(df, lazy=True)
    except SchemaErrors as exc:
        failures = exc.failure_cases
        summary = []
        for (column, check), rows in failures.groupby(["column", "check"], dropna=False):
            examples = ", ".join(sorted(rows["failure_case"].astype(str).unique())[:3])
            summary.append(f"{'dataset' if pd.isna(column) else column}: {check} ({examples})")
        raise DataValidationError("; ".join(summary)) from exc
    return {"rows": len(df), "bad_rate": float((df[TARGET] == POSITIVE).mean())}
