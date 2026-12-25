"""Check the decision rule: what each policy costs, when the model is worth using, how certain that is, and
what the protected columns and each answer add."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn import model_selection as ms
from sklearn.metrics import roc_auc_score

from .config import Config, load_config
from .evaluate import (
    YOUNG,
    attribute_ratio,
    cost_per_row,
    fairness_audit,
    mean_cost_per_row,
    out_of_fold,
    trivial_cost,
)
from .schema import COLUMNS, POSITIVE, TARGET
from .train import build_model, chosen_model, fitter, load_split

SPLITS = 50
RESAMPLES = 5000
STAFF = (0, 0.1, 0.25, 0.5, 1)  # r: staff time for one review, whoever the applicant is
EXTRA = (0, 1)  # g: what a review costs on top for a good applicant. The cost matrix has r = 0 and g = 1
BAD_SHARES = (0.30, 0.10, 0.05, 0.02)
THREE = ["status", "duration", "credit_history"]  # picked after the data had been seen (record 0027)
# Text, muted text, grid, line, and the GitHub page colour used for the ring around a marker.
THEMES = {
    "light": ("#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#ffffff"),
    "dark": ("#f0efec", "#c3c2b7", "#2c2c2a", "#3987e5", "#0d1117"),
}
# Fixed ids and the font that ships with matplotlib: the same data always gives the same file.
STYLE = {"svg.fonttype": "none", "svg.hashsalt": "credit-risk", "font.sans-serif": ["DejaVu Sans"]}


def score(cfg: Config, split, features: list[str], penalty=None, kind: str = "logistic_regression"):
    X_train, X_test, y_train, _ = split
    fit = fitter(cfg.model.model_copy(update={"type": kind}), X_train, features, penalty)
    return fit(X_train[features], y_train).predict_proba(X_test[features])[:, 1]


def unseen(cfg: Config, X, y, features: list[str], fit) -> np.ndarray:
    """Out-of-fold predictions, on the folds and repeats of the model choice."""
    folds = (cfg.selection.folds, cfg.selection.repeats, cfg.data.random_state)
    return out_of_fold(fit, X[features], y, *folds)


def policies(cfg: Config, split, features: list[str], penalty) -> pd.DataFrame:
    """A policy is a threshold: nobody reaches infinity, everybody reaches zero."""
    y, proba, rows = split[3], score(cfg, split, features, penalty), {}
    thresholds = {"approve everyone": np.inf, "review everyone": 0.0, "released model at 0.50": 0.5}
    for name, t in (thresholds | {"released model at 1/6": cfg.costs.threshold}).items():
        approved = proba < t
        rows[name] = {
            "cost per applicant": f"{cost_per_row(y, proba, t, cfg.costs).mean():.3f}",
            "approval rate": f"{approved.mean():.1%}",
            "bad approved": f"{(approved & (y == 1)).sum()} of {y.sum()}",
        }
    return pd.DataFrame(rows).T


def policy_cost(y, approved, loss: float, r: float, g: float, bad_share: float | None = None) -> float:
    """Cost per applicant when a review costs r, and g more for a good applicant. `approved` is the share of
    the repeats in which each applicant is approved. The rows are reweighted if `bad_share` is given."""
    bad = np.asarray(y) == 1
    cost = approved * loss * bad + (1 - approved) * (r + g * ~bad)
    if bad_share is None:
        return float(cost.mean())
    return float(bad_share * cost[bad].mean() + (1 - bad_share) * cost[~bad].mean())


def corrected(proba, sample_share: float, bad_share: float) -> np.ndarray:
    """Probabilities for a population with another share of bad applicants (record 0027)."""
    ratio = bad_share / (1 - bad_share) / (sample_share / (1 - sample_share))
    return proba * ratio / (proba * ratio + 1 - proba)


def review_costs(cfg: Config, y, proba) -> tuple[pd.DataFrame, str]:
    """The released decisions against the two policies without a model, for other costs of a review."""
    approved, loss = (proba < cfg.costs.threshold).mean(axis=1), cfg.costs.false_approve
    nobody, everybody = np.zeros(len(y)), np.ones(len(y))
    policies = {"released model": approved, "review everyone": nobody, "approve everyone": everybody}
    rows = {
        (g, r): {name: policy_cost(y, share, loss, r, g) for name, share in policies.items()}
        for g in EXTRA
        for r in STAFF
    }
    table = pd.DataFrame(rows).T.rename_axis(["g", "r"])
    table["cheapest"] = table.idxmin(axis=1)
    # Approving instead of reviewing saves r for everyone and g for a good one, and loses the bad loans.
    per_r, per_g = approved.mean(), (approved * (np.asarray(y) == 0)).mean()
    lost = loss * (approved * (np.asarray(y) == 1)).mean()
    limit = lost / per_r
    text = (
        f"cheaper than reviewing everyone if {per_g:.2f} * g + {per_r:.2f} * r > {lost:.2f}. "
        f"With g = 0 that is r > {limit:.2f}, or {limit / loss:.0%} of the loss from one bad loan"
    )
    return table, text


def base_rates(cfg: Config, y, proba) -> pd.DataFrame:
    """The same policies, with the costs of the matrix, for other shares of bad applicants."""
    cut, costs, rows = cfg.costs.threshold, cfg.costs, {}
    for share in BAD_SHARES:
        after = corrected(proba, float(np.mean(y)), share)
        policies = {
            "released model": (proba < cut).mean(axis=1),
            "with corrected probabilities": (after < cut).mean(axis=1),
            "review everyone": np.zeros(len(y)),
            "approve everyone": np.ones(len(y)),
        }
        rows[f"{share:.0%} bad"] = {
            name: policy_cost(y, approved, costs.false_approve, 0, costs.false_review, share)
            for name, approved in policies.items()
        }
    return pd.DataFrame(rows).T


def ratio_interval(applicants, y, proba, threshold: float, target: float, seed: int = 0) -> dict[str, float]:
    """Approval rate of good applicants under 26 divided by that of the other good ones, with a 95% bootstrap
    interval. It resamples applicants and does not refit the model, so the real uncertainty is larger."""
    approved = (proba < threshold).mean(axis=1)
    young, good = (applicants["age"] < YOUNG).to_numpy(), np.asarray(y) == 0
    rows = np.random.default_rng(seed).integers(0, len(good), size=(RESAMPLES, len(good)))

    def ratio(rows):
        rates = [
            (approved * member)[rows].sum(axis=-1) / member[rows].sum(axis=-1)
            for member in (good & young, good & ~young)
        ]
        return rates[0] / rates[1]

    drawn = ratio(rows)
    low, high = np.percentile(drawn, [2.5, 97.5])
    measured = float(ratio(np.arange(len(good))))
    return {"ratio": measured, "low": low, "high": high, "target or more": float((drawn >= target).mean())}


def stability(cfg: Config, X, y, features: list[str], penalty) -> pd.Series:
    """The same procedure on other splits: the released model, the one without a penalty, and boosting."""
    runs = []
    for seed in range(SPLITS):
        split = ms.train_test_split(X, y, test_size=cfg.data.test_size, random_state=seed, stratify=y)
        released, plain = (score(cfg, split, features, p) for p in (penalty, None))
        boosting = score(cfg, split, features, kind="gradient_boosting")
        sixth = cfg.costs.threshold
        pairs = ((released, 0.5), (released, sixth), (released, 0.0), (plain, sixth))
        costs = [cost_per_row(split[3], proba, t, cfg.costs).mean() for proba, t in pairs]
        runs.append([*costs, roc_auc_score(split[3], plain) - roc_auc_score(split[3], boosting)])
    half, sixth, review, plain, gap = np.array(runs).T
    price = sixth - plain
    rows = {
        "mean cost at 0.50": f"{half.mean():.3f}",
        "mean cost at 1/6": f"{sixth.mean():.3f}",
        "mean cost at 1/6 without the penalty": f"{plain.mean():.3f}",
        "cost of the penalty": f"{price.mean():+.3f} (sd {price.std(ddof=1):.3f})",
        "splits where the penalty costs 0.10 or more": f"{(price > 0.0999).sum()} of {SPLITS}",
        "cost of reviewing everyone": f"{review.mean():.3f}",
        "1/6 cheaper than 0.50": f"{(sixth < half).sum()} of {SPLITS}",
        "0.50 worse than review everyone": f"{(half > review).sum()} of {SPLITS}",
        "1/6 cheaper than review everyone": f"{(sixth < review).sum()} of {SPLITS}",
        "AUC, plain logistic regression minus boosting": f"{gap.mean():+.3f} (sd {gap.std(ddof=1):.3f})",
        "plain logistic regression has the higher AUC": f"{(gap > 0).sum()} of {SPLITS}",
    }
    return pd.Series(rows)


def ranking(cfg: Config, split, X, y, features: list[str], penalty) -> pd.Series:
    fit = fitter(cfg.model.model_copy(update={"type": "logistic_regression"}), X, features, penalty)
    proba = out_of_fold(fit, X[features], y, 5, 5, 0)
    parts = ms.RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(X, y)
    auc = np.array([roc_auc_score(y.iloc[rows], proba[rows, i // 5]) for i, (_, rows) in enumerate(parts)])
    rows = {"hold-out AUC": roc_auc_score(split[3], score(cfg, split, features, penalty))}
    rows |= {"5x5 CV AUC, mean": auc.mean(), "5x5 CV AUC, sd": auc.std(ddof=1)}
    return pd.Series(rows).map("{:.3f}".format)


def by_group(cfg: Config, X, y, features: list[str], penalty) -> pd.DataFrame:
    """Out-of-fold decisions for every applicant, so each group is as large as the data allows."""
    fit = fitter(cfg.model.model_copy(update={"type": "logistic_regression"}), X, features, penalty)
    audit = fairness_audit(X, y, unseen(cfg, X, y, features, fit), cfg.costs.threshold)
    audit = audit.set_index(["attribute", "group"]).drop(columns=["too_small", "too_small_if_good"])
    return audit.round(3).astype(object).where(audit.notna(), "too small")


def reweighed(cfg: Config, applicants, features: list[str]):
    """Weights that make age group and outcome independent in the training rows (Kamiran and Calders)."""

    def fit(X, y):
        young = applicants.loc[X.index, "age"] < YOUNG
        together = pd.DataFrame({"young": young, "y": y})
        joint = together.groupby(["young", "y"])["y"].transform("size") / len(y)
        expected = young.map(young.value_counts(normalize=True)) * y.map(y.value_counts(normalize=True))
        plain = cfg.model.model_copy(update={"type": "logistic_regression"})
        return build_model(plain, features).fit(X, y, model__sample_weight=expected / joint)

    return fit


def alternatives(cfg: Config, X, y, features: list[str], penalty: float) -> pd.DataFrame:
    """Reweighing, each answer left out, and three answers alone, on the training rows and folds of the model
    choice (records 0021 and 0027). Without the penalty, unless the name says so."""
    plain = cfg.model.model_copy(update={"type": "logistic_regression"})
    fits = {"no change": (features, fitter(plain, X, features))}
    fits["reweighing"] = (features, reweighed(cfg, X, features))
    for dropped in features:
        rest = [c for c in features if c != dropped]
        fits[f"without {dropped}"] = (rest, fitter(plain, X, rest))
    fits["three answers"] = (THREE, fitter(plain, X, THREE))
    fits[f"three answers, penalty {penalty:g}"] = (THREE, fitter(plain, X, THREE, penalty))
    rows = {}
    for name, (columns, fit) in fits.items():
        proba = unseen(cfg, X, y, columns, fit)
        audit = fairness_audit(X, y, proba, cfg.costs.threshold)
        rows[name] = {
            "cost": mean_cost_per_row(y, proba, cfg.costs.threshold, cfg.costs).mean(),
            "roc_auc": np.mean([roc_auc_score(y, one) for one in proba.T]),
            "ratio": attribute_ratio(audit, "age", "ratio"),
            "ratio_if_good": attribute_ratio(audit, "age"),
        }
    return pd.DataFrame(rows).T.sort_values("ratio_if_good", ascending=False)


def draw(path: Path, theme: str, y, proba, cfg: Config) -> None:
    ink, muted, grid, line, page = THEMES[theme]
    cut = cfg.costs.threshold
    x = np.union1d(np.linspace(0.02, 0.8, 157), [cut, 0.5])
    cost = {t: mean_cost_per_row(y, proba, t, cfg.costs).mean() for t in (0.0, *x)}
    with matplotlib.rc_context(STYLE | {"axes.labelcolor": muted, "axes.edgecolor": grid}):
        fig = Figure(figsize=(8.4, 4.2), layout="constrained")
        ax = fig.subplots()
        ax.axhline(cost[0.0], color=muted, lw=1)
        ax.text(0.8, cost[0.0] - 0.03, f"review everyone: {cost[0.0]:.3f}", color=muted, ha="right", va="top")
        ax.plot(x, [cost[t] for t in x], color=line, lw=2, solid_capstyle="round", solid_joinstyle="round")
        for t, label, ha in ((cut, "cost threshold 1/6", "center"), (0.5, "default 0.50", "left")):
            ax.plot(t, cost[t], "o", ms=9, color=line, mec=page, mew=2, zorder=3)
            at = {"xytext": (0, -7) if ha == "center" else (8, -12), "textcoords": "offset points"}
            ax.annotate(f"{label}: {cost[t]:.3f}", (t, cost[t]), color=ink, ha=ha, va="top", **at)
        ax.set(xlim=(0.02, 0.8), ylim=(0, 1.5), xlabel="Decision threshold", ylabel="Cost per applicant")
        ax.set_title("Cost per applicant by decision threshold", loc="left", color=ink, weight="bold")
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=muted, length=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, transparent=True, metadata={"Date": None})


def run(
    params: str | Path = "params.yaml",
    selection: str | Path = "dist/selection.json",
    images: str | Path = "docs/img",
) -> None:
    cfg = load_config(params)
    split, _, sha, df = load_split(cfg)
    kind, penalty = chosen_model(selection, cfg, sha)
    if kind != "logistic_regression":
        raise SystemExit(f"this report describes a released logistic regression, and {kind} was chosen")
    X, y = df[COLUMNS], (df[TARGET] == POSITIVE).astype(int)
    safe = [c for c in COLUMNS if c not in cfg.features.exclude]
    table = policies(cfg, split, safe, penalty)
    print(f"Decision policies on the {len(split[3])} held-out rows\n{table.to_string()}")
    print(f"Best policy without a model, which the gate must beat: {trivial_cost(split[3], cfg.costs):.3f}\n")

    plain = cfg.model.model_copy(update={"type": kind})
    X_train, y_train = split[0], split[2]
    proba = unseen(cfg, X_train, y_train, safe, fitter(plain, X_train, safe, penalty))
    table, limit = review_costs(cfg, y_train, proba)
    print(
        "Cost per applicant if a review costs r, and g more for a good applicant (training rows, out of fold)"
    )
    print(f"{table.to_string(float_format='{:.3f}'.format)}\nThe released model is {limit}\n")
    table = base_rates(cfg, y_train, proba).to_string(float_format="{:.3f}".format)
    print(f"Cost per applicant for other shares of bad applicants, r = 0 and g = 1\n{table}\n")
    target = cfg.fairness.target_ratio
    found = ratio_interval(X_train, y_train, proba, cfg.costs.threshold, target)
    print(
        f"Approval ratio by age among good applicants: {found['ratio']:.3f}, "
        f"95% interval {found['low']:.2f} to {found['high']:.2f}\n"
        f"It is {target:.2f} or more in {found['target or more']:.0%} of {RESAMPLES} resamples of the "
        "applicants. The model is not refitted.\n"
    )
    print(f"Stability over {SPLITS} random splits\n{stability(cfg, X, y, safe, penalty).to_string()}\n")
    versions = {
        f"all {len(COLUMNS)} columns": (COLUMNS, None),
        "without protected": (safe, None),
        f"as released, penalty {penalty:g}": (safe, penalty),
    }
    table = pd.DataFrame({name: ranking(cfg, split, X, y, *version) for name, version in versions.items()})
    print(f"Protected attributes\n{table.to_string()}")
    for name, version in versions.items():
        print(f"\nDecisions by group, {name}\n{by_group(cfg, X, y, *version).to_string()}")
    table = alternatives(cfg, X_train, y_train, safe, penalty).round(3)
    print("\nReweighing, each answer left out, and three answers alone, on the training rows")
    print(table.to_string())
    proba = unseen(cfg, X, y, safe, fitter(plain, X, safe, penalty))
    for theme in THEMES:
        draw(Path(images) / f"cost-{theme}.svg", theme, y, proba, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split(":")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--selection", default="dist/selection.json")
    parser.add_argument("--images", default="docs/img", help="write the chart into this folder")
    args = parser.parse_args()
    run(args.params, args.selection, args.images)


if __name__ == "__main__":
    main()
