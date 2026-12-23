"""Metrics, decision cost, champion/challenger comparison and the fairness audit."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import Costs, Gates

MIN_GROUP = 50  # a rate over fewer applicants is too uncertain to judge


def cost_per_row(y, proba, threshold: float, costs: Costs) -> np.ndarray:
    """What each decision cost: approving a bad applicant, or reviewing a good one."""
    y, review = np.asarray(y), np.asarray(proba) >= threshold
    return np.where(~review & (y == 1), costs.false_approve, 0) + np.where(
        review & (y == 0), costs.false_review, 0
    )


def trivial_cost(y, costs: Costs) -> float:
    """Cost per applicant of the better policy that needs no model: approve everyone or review everyone."""
    bad_rate = float(np.mean(y))
    return min(bad_rate * costs.false_approve, (1 - bad_rate) * costs.false_review)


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


def failed_gates(m: dict[str, float], gates: Gates) -> list[str]:
    failures = []
    if m["roc_auc"] < gates.min_roc_auc:
        failures.append(f"roc_auc {m['roc_auc']:.3f} is below {gates.min_roc_auc}")
    if m["brier_skill"] < gates.min_brier_skill:
        failures.append(f"brier_skill {m['brier_skill']:.3f} is below {gates.min_brier_skill}")
    if m["cost"] >= m["trivial_cost"]:
        failures.append(f"cost {m['cost']:.3f} does not beat the no-model policy {m['trivial_cost']:.3f}")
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
    """Approval rates by protected group. `ratio` is the rate divided by the best-treated group's rate.

    Only groups that the data records. Sex cannot be recovered from personal status, because one of its
    four codes covers people of both sexes, so no group by sex may be derived here (record 0018).
    """
    approved = pd.Series(np.asarray(proba) < threshold, index=applicants.index)
    good = pd.Series(np.asarray(y) == 0, index=applicants.index)
    groups = {
        "age": np.where(applicants["age"] < 26, "under 26", "26 and over"),
        "foreign_worker": applicants["foreign_worker"],
        "personal_status": applicants["personal_status_sex"],
    }
    rows = []
    for attribute, values in groups.items():
        values = pd.Series(values, index=applicants.index)
        rates = approved.groupby(values).mean()
        for group, rate in rates.items():
            member = values == group
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "n": int(member.sum()),
                    "too_small": bool(member.sum() < MIN_GROUP),
                    "bad_rate": round(float(1 - good[member].mean()), 3),
                    "approval_rate": round(float(rate), 3),
                    "ratio": round(float(rate / rates.max()), 3) if rates.max() else float("nan"),
                    "approval_rate_if_good": round(float(approved[member & good].mean()), 3),
                }
            )
    return pd.DataFrame(rows)
