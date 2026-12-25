"""Typed view of params.yaml. A wrong key or value fails before any training starts."""

from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .schema import COLUMNS, PROTECTED

ModelType = Literal["baseline", "logistic_regression", "gradient_boosting"]  # from simplest to most complex


class _Strict(BaseModel):
    """No unknown key, no nan or infinity (every comparison with nan is false, so it would switch a gate
    off), and the same checks when a value is replaced later, as `--model` does."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class Data(_Strict):
    path: Path
    sha256: str | None = Field(None, pattern="^[0-9a-f]{64}$")  # an empty text would skip the check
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


class LogisticRegression(_Strict):
    """Only settings that the fit with a penalty keeps to as well (penalty.py). It would ignore any other,
    such as class_weight, while the run records it."""

    C: float = Field(1.0, gt=0)
    max_iter: int = Field(1000, ge=1)  # the fit with a penalty has its own limit and fails if it is reached


class GradientBoosting(_Strict):
    n_estimators: int = Field(100, ge=1)
    learning_rate: float = Field(0.1, gt=0)
    max_depth: int = Field(3, ge=1)


class Model(_Strict):
    type: ModelType
    logistic_regression: LogisticRegression = LogisticRegression()
    gradient_boosting: GradientBoosting = GradientBoosting()

    def hyperparameters(self) -> dict:
        return {} if self.type == "baseline" else getattr(self, self.type).model_dump()


class Selection(_Strict):
    candidates: list[ModelType] = Field(min_length=1)
    folds: int = Field(ge=2)
    repeats: int = Field(ge=1)

    @field_validator("candidates")
    @classmethod
    def _simplest_first(cls, candidates: list[str]) -> list[str]:
        """The order decides a tie, so a list in another order would choose another model."""
        if candidates != [kind for kind in get_args(ModelType) if kind in candidates]:
            raise ValueError(f"list each candidate once, in this order: {', '.join(get_args(ModelType))}")
        return candidates


class Costs(_Strict):
    false_approve: float = Field(gt=0)
    false_review: float = Field(gt=0)

    @property
    def threshold(self) -> float:
        """Review when the expected loss of approving, p * false_approve, is larger than the expected
        loss of reviewing, (1 - p) * false_review. Valid when the probabilities are calibrated."""
        return self.false_review / (self.false_approve + self.false_review)


class Gates(_Strict):
    min_roc_auc: float = Field(ge=0, le=1)
    min_brier_skill: float = Field(le=1)
    min_saving_confidence: float = Field(0.90, ge=0.5, lt=1)  # a new key, so an older file still works


class Fairness(_Strict):
    attribute: Literal["age"]
    target_ratio: float = Field(gt=0, le=1)
    penalties: list[float] = Field(min_length=1)

    @field_validator("penalties")
    @classmethod
    def _no_penalty_first(cls, penalties: list[float]) -> list[float]:
        """Without the 0, the price of a penalty could not be seen."""
        if penalties[0] != 0 or penalties != sorted(set(penalties)):
            raise ValueError("list 0 first, then larger penalties in rising order")
        return penalties


class Promotion(_Strict):
    registered_model: str
    alias: str
    min_confidence: float = Field(ge=0.5, lt=1)


class Config(_Strict):
    data: Data
    features: Features
    model: Model
    selection: Selection
    costs: Costs
    gates: Gates
    fairness: Fairness
    promotion: Promotion

    def selection_settings(self) -> dict:
        """Every setting the choice of a model and a penalty depends on, as plain JSON values."""
        return {
            "data": self.data.model_dump(mode="json", include={"test_size", "random_state"}),
            "features": self.features.model_dump(mode="json"),
            "model": self.model.model_dump(mode="json", exclude={"type"}),
            "selection": self.selection.model_dump(mode="json"),
            "fairness": self.fairness.model_dump(mode="json"),
            "costs": self.costs.model_dump(mode="json"),
        }


def load_config(path: str | Path = "params.yaml") -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
