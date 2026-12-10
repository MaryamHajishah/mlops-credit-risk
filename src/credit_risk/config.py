"""Typed view of params.yaml. A wrong key or value fails before any training starts."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .schema import COLUMNS, PROTECTED


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Data(_Strict):
    path: Path
    sha256: str | None = None
    test_size: float = Field(gt=0, lt=1)
    random_state: int


class Features(_Strict):
    exclude: list[str]

    @field_validator("exclude")
    @classmethod
    def _keeps_protected_attributes_out(cls, exclude: list[str]) -> list[str]:
        """A typo here would train on a protected attribute without anyone noticing."""
        if unknown := set(exclude) - set(COLUMNS):
            raise ValueError(f"not a column: {sorted(unknown)}")
        if missing := set(PROTECTED) - set(exclude):
            raise ValueError(f"protected attributes must be excluded: {sorted(missing)}")
        return exclude


class Model(_Strict):
    type: Literal["baseline", "logistic_regression", "gradient_boosting"]
    logistic_regression: dict = {}
    gradient_boosting: dict = {}

    def hyperparameters(self) -> dict:
        return {} if self.type == "baseline" else getattr(self, self.type)


class Costs(_Strict):
    false_approve: float = Field(gt=0)
    false_review: float = Field(gt=0)

    @property
    def threshold(self) -> float:
        """Review when the expected loss of approving, p * false_approve, is larger than the expected
        loss of reviewing, (1 - p) * false_review. Valid when the probabilities are calibrated."""
        return self.false_review / (self.false_approve + self.false_review)


class Gates(_Strict):
    min_roc_auc: float
    min_brier_skill: float


class Promotion(_Strict):
    registered_model: str
    alias: str
    min_confidence: float = Field(ge=0.5, lt=1)


class Config(_Strict):
    data: Data
    features: Features
    model: Model
    costs: Costs
    gates: Gates
    promotion: Promotion


def load_config(path: str | Path = "params.yaml") -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
