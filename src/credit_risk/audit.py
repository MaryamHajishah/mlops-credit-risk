"""Check the decision rule: what each policy costs, how stable that is, what the protected columns add."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn import model_selection as ms
from sklearn.metrics import roc_auc_score

from .config import Config, load_config
from .evaluate import cost_per_row, fairness_audit, trivial_cost
from .schema import COLUMNS, POSITIVE, TARGET
from .train import build_model, load_split

SPLITS = 50
# Text, muted text, grid, line, and the GitHub page colour used for the ring around a marker.
THEMES = {
    "light": ("#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#ffffff"),
    "dark": ("#f0efec", "#c3c2b7", "#2c2c2a", "#3987e5", "#0d1117"),
}
# Fixed ids and the font that ships with matplotlib: the same data always gives the same file.
STYLE = {"svg.fonttype": "none", "svg.hashsalt": "credit-risk", "font.sans-serif": ["DejaVu Sans"]}


def model(cfg: Config, features: list[str], kind: str = "logistic_regression"):
    return build_model(cfg.model.model_copy(update={"type": kind}), features)


def score(cfg: Config, split, features: list[str], kind: str = "logistic_regression") -> np.ndarray:
    X_train, X_test, y_train, _ = split
    return model(cfg, features, kind).fit(X_train[features], y_train).predict_proba(X_test[features])[:, 1]


def out_of_fold(cfg: Config, X, y, features: list[str]) -> np.ndarray:
    folds = ms.StratifiedKFold(5, shuffle=True, random_state=0)
    return ms.cross_val_predict(model(cfg, features), X[features], y, cv=folds, method="predict_proba")[:, 1]


def policies(cfg: Config, split, features: list[str]) -> pd.DataFrame:
    """A policy is a threshold: nobody reaches infinity, everybody reaches zero."""
    y, proba, rows = split[3], score(cfg, split, features), {}
    thresholds = {"approve everyone": np.inf, "review everyone": 0.0, "logistic regression at 0.50": 0.5}
    for name, t in (thresholds | {"logistic regression at 1/6": cfg.costs.threshold}).items():
        approved = proba < t
        rows[name] = {
            "cost per applicant": f"{cost_per_row(y, proba, t, cfg.costs).mean():.3f}",
            "approval rate": f"{approved.mean():.1%}",
            "bad approved": f"{(approved & (y == 1)).sum()} of {y.sum()}",
        }
    return pd.DataFrame(rows).T


def stability(cfg: Config, X, y, features: list[str]) -> pd.Series:
    runs = []
    for seed in range(SPLITS):
        split = ms.train_test_split(X, y, test_size=cfg.data.test_size, random_state=seed, stratify=y)
        lr, gb = score(cfg, split, features), score(cfg, split, features, "gradient_boosting")
        costs = [cost_per_row(split[3], lr, t, cfg.costs).mean() for t in (0.5, cfg.costs.threshold, 0.0)]
        runs.append([*costs, roc_auc_score(split[3], lr) - roc_auc_score(split[3], gb)])
    half, sixth, review, gap = np.array(runs).T
    rows = {
        "mean cost at 0.50": f"{half.mean():.3f}",
        "mean cost at 1/6": f"{sixth.mean():.3f}",
        "cost of reviewing everyone": f"{review.mean():.3f}",
        "1/6 cheaper than 0.50": f"{(sixth < half).sum()} of {SPLITS}",
        "0.50 worse than review everyone": f"{(half > review).sum()} of {SPLITS}",
        "1/6 cheaper than review everyone": f"{(sixth < review).sum()} of {SPLITS}",
        "AUC, logistic regression minus boosting": f"{gap.mean():+.3f} (sd {gap.std(ddof=1):.3f})",
        "logistic regression has the higher AUC": f"{(gap > 0).sum()} of {SPLITS}",
    }
    return pd.Series(rows)


def ranking(cfg: Config, split, X, y, features: list[str]) -> pd.Series:
    folds = ms.RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    auc = ms.cross_val_score(model(cfg, features), X[features], y, cv=folds, scoring="roc_auc")
    rows = {"hold-out AUC": roc_auc_score(split[3], score(cfg, split, features))}
    rows |= {"5x5 CV AUC, mean": auc.mean(), "5x5 CV AUC, sd": auc.std(ddof=1)}
    return pd.Series(rows).map("{:.3f}".format)


def by_group(cfg: Config, X, y, features: list[str]) -> pd.DataFrame:
    """Out-of-fold decisions for every applicant, so each group is as large as the data allows."""
    audit = fairness_audit(X, y, out_of_fold(cfg, X, y, features), cfg.costs.threshold)
    audit["too_small"] = audit["too_small"].map({True: "too small to judge", False: ""})
    return audit.rename(columns={"too_small": "note"}).set_index(["attribute", "group"])


def draw(path: Path, theme: str, y, proba, cfg: Config) -> None:
    ink, muted, grid, line, page = THEMES[theme]
    cut = cfg.costs.threshold
    x = np.union1d(np.linspace(0.02, 0.8, 157), [cut, 0.5])
    cost = {t: cost_per_row(y, proba, t, cfg.costs).mean() for t in (0.0, *x)}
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


def main() -> None:
    cfg = load_config()
    split, _, _, df = load_split(cfg)
    X, y = df[COLUMNS], (df[TARGET] == POSITIVE).astype(int)
    safe = [c for c in COLUMNS if c not in cfg.features.exclude]
    print(f"Decision policies on the {len(split[3])} held-out rows\n{policies(cfg, split, safe).to_string()}")
    print(f"Best policy without a model, which the gate must beat: {trivial_cost(split[3], cfg.costs):.3f}\n")
    print(f"Stability over {SPLITS} random splits\n{stability(cfg, X, y, safe).to_string()}\n")
    sets = {f"all {len(COLUMNS)} columns": COLUMNS, "without protected": safe}
    table = pd.DataFrame({name: ranking(cfg, split, X, y, cols) for name, cols in sets.items()})
    print(f"Protected attributes\n{table.to_string()}")
    for name, cols in sets.items():
        print(f"\nDecisions by group, {name}\n{by_group(cfg, X, y, cols).to_string()}")
    for theme in THEMES:
        draw(Path(f"docs/img/cost-{theme}.svg"), theme, y, out_of_fold(cfg, X, y, safe), cfg)


if __name__ == "__main__":
    main()
