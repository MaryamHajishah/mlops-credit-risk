"""Metrics, decision cost, champion/challenger comparison and the fairness audit."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from .config import Costs, Gates

YOUNG = 26  # the audit compares applicants under this age with the others
MIN_GROUP = 50  # a rate over fewer applicants is too uncertain to judge
CALIBRATION_LIMIT = (
    1.96  # standard errors between the observed and the predicted risk of a group (record 0024)
)


def cost_per_row(y, proba, threshold: float, costs: Costs) -> np.ndarray:
    """What each decision cost: approving a bad applicant, or reviewing a good one."""
    y, review = np.asarray(y), np.asarray(proba) >= threshold
    return np.where(~review & (y == 1), costs.false_approve, 0) + np.where(
        review & (y == 0), costs.false_review, 0
    )


def mean_cost_per_row(y, proba: np.ndarray, threshold: float, costs: Costs) -> np.ndarray:
    """Cost of the decisions on each applicant, averaged over the repeats (the columns of proba)."""
    return np.mean([cost_per_row(y, p, threshold, costs) for p in proba.T], axis=0)


def trivial_cost(y, costs: Costs) -> float:
    """Cost per applicant of the better policy that needs no model: approve everyone or review everyone."""
    bad_rate = float(np.mean(y))
    return min(bad_rate * costs.false_approve, (1 - bad_rate) * costs.false_review)


def saving_over_no_model(y, model_cost, costs: Costs) -> dict[str, float]:
    """What the model saves per applicant against the better policy that needs no model, with its bootstrap
    interval and confidence. That policy is chosen once, on these rows, and not again in each resample."""
    nobody, everybody = (cost_per_row(y, np.zeros(len(y)), t, costs) for t in (np.inf, 0.0))
    return paired_bootstrap(min(nobody, everybody, key=np.mean), model_cost)


def metrics(y, proba, threshold: float, costs: Costs) -> dict[str, float]:
    y, proba = np.asarray(y), np.asarray(proba)
    review = proba >= threshold
    brier, base_rate = brier_score_loss(y, proba), y.mean()
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "brier": float(brier),
        "brier_skill": float(1 - brier / (base_rate * (1 - base_rate))),
        "precision": float(precision_score(y, review, zero_division=0)),
        "recall": float(recall_score(y, review)),
        "approval_rate": float(1 - review.mean()),
        "cost": float(cost_per_row(y, proba, threshold, costs).mean()),
        "trivial_cost": trivial_cost(y, costs),
    }


def out_of_fold(
    fit: Callable, X: pd.DataFrame, y: pd.Series, folds: int, repeats: int, seed: int
) -> np.ndarray:
    """Default probability of every row from models that did not see it: one column per repeat.

    fit(X, y) returns a fitted model. The whole pipeline is refitted in each fold, so scaling and encoding
    never see the scored rows either. The same seed gives the same folds for every model.
    """
    proba = np.empty((len(X), repeats))
    splits = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(X, y)
    for i, (seen, unseen) in enumerate(splits):
        fitted = fit(X.iloc[seen], y.iloc[seen])
        proba[unseen, i // folds] = fitted.predict_proba(X.iloc[unseen])[:, 1]
    return proba


def failed_gates(m: dict[str, float], gates: Gates) -> list[str]:
    """`m` has the metrics of the held-out rows, and `saving_confidence` from the training rows: the
    confidence that out-of-fold decisions cost less than the better no-model policy (record 0028)."""
    failures = []
    if m["roc_auc"] < gates.min_roc_auc:
        failures.append(f"roc_auc {m['roc_auc']:.3f} is below {gates.min_roc_auc}")
    if m["brier_skill"] < gates.min_brier_skill:
        failures.append(f"brier_skill {m['brier_skill']:.3f} is below {gates.min_brier_skill}")
    if m["cost"] >= m["trivial_cost"]:
        failures.append(f"cost {m['cost']:.3f} does not beat the no-model policy {m['trivial_cost']:.3f}")
    if m["saving_confidence"] < gates.min_saving_confidence:
        failures.append(
            f"confidence {m['saving_confidence']:.2f} of saving over the no-model policy "
            f"on the training rows is below {gates.min_saving_confidence:.2f}"
        )
    return failures


def paired_bootstrap(champion_cost, challenger_cost, n: int = 5000, seed: int = 0) -> dict[str, float]:
    """Resample the hold-out rows and see how often the challenger costs less than the champion.

    Both models are scored on the same rows, so resampling their per-row difference keeps the pairing.
    A tie counts as no improvement, so a copy of the champion gets a confidence of 0.
    """
    saving = np.asarray(champion_cost) - np.asarray(challenger_cost)
    rows = np.random.default_rng(seed).integers(0, len(saving), size=(n, len(saving)))
    means = saving[rows].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "saving": float(saving.mean()),
        "low": float(low),
        "high": float(high),
        "confidence": float((means > 0).mean()),
    }


def fairness_audit(applicants: pd.DataFrame, y, proba, threshold: float) -> pd.DataFrame:
    """Approval rates by protected group, for all applicants and for the good ones, and the mean
    predicted risk next to the observed bad rate. `standard_errors` is how far the observed rate lies above
    the predicted risk p, in units of sqrt(p * (1 - p) / n).

    `proba` has one value per applicant, or one column per repeat: rates are then averaged over the repeats.
    A ratio is a group's rate divided by the highest rate within its attribute. A group under MIN_GROUP rows
    is shown without a ratio and is never the reference. For the second ratio, its good applicants count.

    Only groups that the data records. Sex cannot be recovered from personal status, because one of its
    four codes covers people of both sexes, so no group by sex may be derived here (record 0018).
    """
    proba = np.asarray(proba).reshape(len(applicants), -1)
    approved, risk = (proba < threshold).mean(axis=1), proba.mean(axis=1)
    good = np.asarray(y) == 0
    groups = {
        "age": np.where(applicants["age"] < YOUNG, "under 26", "26 and over"),
        "foreign_worker": applicants["foreign_worker"].to_numpy(),
        "personal_status": applicants["personal_status_sex"].to_numpy(),
    }
    tables = []
    for attribute, values in groups.items():
        rows = []
        for group in sorted(set(values)):
            member = values == group
            n, n_good = int(member.sum()), int((member & good).sum())
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "n": n,
                    "too_small": n < MIN_GROUP,
                    "bad_rate": 1 - n_good / n,
                    "predicted_risk": risk[member].mean(),
                    "approval_rate": approved[member].mean(),
                    "n_good": n_good,
                    "too_small_if_good": n_good < MIN_GROUP,
                    "approval_rate_if_good": approved[member & good].mean() if n_good else np.nan,
                }
            )
        table = pd.DataFrame(rows)
        for suffix in ("", "_if_good"):
            judged = table[f"approval_rate{suffix}"].where(~table[f"too_small{suffix}"])
            highest = judged.max()
            table[f"ratio{suffix}"] = judged / highest if highest > 0 else np.nan
        p = table["predicted_risk"].where(~table["too_small"])
        table["standard_errors"] = (table["bad_rate"] - p) / np.sqrt(p * (1 - p) / table["n"])
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def attribute_ratio(audit: pd.DataFrame, attribute: str, column: str = "ratio_if_good") -> float:
    """The lowest ratio of an attribute, or nan when one of its groups is too small to judge."""
    ratios = audit.loc[audit["attribute"] == attribute, column]
    return float("nan") if ratios.isna().any() else float(ratios.min())


def fairness_warnings(audit: pd.DataFrame, target: float, searched: bool) -> list[str]:
    """Every judged ratio below the target. They are published and never block a release (record 0021)."""
    warnings = []
    for row in audit.to_dict("records"):
        for column, who in (("ratio", "applicants"), ("ratio_if_good", "good applicants")):
            if row[column] < target:  # false for nan, the ratio of a group that is not judged
                warnings.append(
                    f"{row['attribute']} {row['group']}: approval ratio among {who} {row[column]:.3f} "
                    f"is below the target {target:.2f}"
                )
    if warnings and not searched:
        warnings.append("no fairer version of this model was searched")
    return warnings


def calibration_warnings(audit: pd.DataFrame) -> list[str]:
    """Every judged group whose observed bad rate is far from its mean predicted risk (record 0024).

    A screen, not a proof: each group is tested by itself, so about one well calibrated group in twenty is
    flagged by chance. The warnings are published and never block a release."""
    warnings = []
    for row in audit.to_dict("records"):
        apart = row["standard_errors"]
        if abs(apart) > CALIBRATION_LIMIT:  # false for nan, a group that is not judged
            warnings.append(
                f"{row['attribute']} {row['group']}: observed bad rate {row['bad_rate']:.3f} is "
                f"{abs(apart):.2f} standard errors {'above' if apart > 0 else 'below'} "
                f"the mean predicted risk {row['predicted_risk']:.3f}"
            )
    return warnings
