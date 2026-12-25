"""Two reports, kept apart.

The release report scores the exported model file itself. The development report describes the recipe in the
selection file, which fits models again, and says whether that recipe is the one of the released model. A
refused challenger leaves its selection behind, so the two are often different.
"""

import argparse
import math
from fractions import Fraction
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mlflow.tracking import MlflowClient
from sklearn import model_selection as ms
from sklearn.metrics import roc_auc_score

from .config import Config, load_config
from .evaluate import (
    YOUNG,
    action_cost,
    attribute_ratio,
    cost_per_row,
    fairness_audit,
    mean_cost_per_row,
    out_of_fold,
    saving_over_no_model,
    share,
    trivial_cost,
)
from .registry import StoredModel, champion_version
from .release import exported
from .schema import COLUMNS, POSITIVE, TARGET
from .scores import positive_scores
from .select import select
from .train import build_model, chosen_model, fitter, load_split, recipe_of

SAME_WORKLOAD = "The same number of reviews for every version, on random splits"
SPLITS = 50
OUTER = (42, 43, 44)  # seeds of the outer folds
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


def cutoff(threshold: float) -> str:
    """The threshold as a person would write it: 1/6 and 0.25, and never a label of another threshold."""
    simple = Fraction(threshold).limit_denominator(20)
    if math.isclose(simple, threshold, rel_tol=1e-12) and round(threshold, 2) != threshold:
        return str(simple)
    return f"{threshold:.4g}"


def score(cfg: Config, split, features: list[str], penalty=None, kind: str = "logistic_regression"):
    """Development only: fits the recipe again. The release report never calls this."""
    X_train, X_test, y_train, _ = split
    fit = fitter(cfg.model.model_copy(update={"type": kind}), X_train, features, penalty)
    return positive_scores(fit(X_train[features], y_train), X_test[features])


def unseen(cfg: Config, X, y, features: list[str], fit) -> np.ndarray:
    """Out-of-fold predictions, on the folds and repeats of the model choice."""
    folds = (cfg.selection.folds, cfg.selection.repeats, cfg.data.random_state)
    return out_of_fold(fit, X[features], y, *folds)


def policies(y, scores, threshold: float, costs, review=None, who: str = "released model") -> pd.DataFrame:
    """The actions of one model next to the policies that need none. `review` holds the model's own actions,
    if an unsupported answer sent somebody to review below the threshold."""
    y, scores = np.asarray(y), np.asarray(scores)
    own = scores >= threshold if review is None else np.asarray(review, dtype=bool)
    actions = {
        "approve everyone": np.zeros(len(y), dtype=bool),
        "review everyone": np.ones(len(y), dtype=bool),
        f"{who} at 0.50": scores >= 0.5,
        f"{who} at {cutoff(threshold)}": own,
    }
    rows = {
        name: {
            "cost per applicant": f"{action_cost(y, sent, costs).mean():.3f}",
            "sent to review": f"{sent.sum()} of {len(y)}",
            "bad approved": f"{(~sent & (y == 1)).sum()} of {(y == 1).sum()}",
        }
        for name, sent in actions.items()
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
    """The decisions at the frozen cutoff against the two policies without a model, for other costs of a
    review. The last column moves the cutoff to (r + g) / (L + g), which is where those costs put it."""
    cut, loss = cfg.costs.threshold, cfg.costs.false_approve
    approved = (proba < cut).mean(axis=1)
    rows = {}
    for g in EXTRA:
        for r in STAFF:
            matching = (proba < (r + g) / (loss + g)).mean(axis=1)
            shares = {
                f"model at {cutoff(cut)}": approved,
                "review everyone": np.zeros(len(y)),
                "approve everyone": np.ones(len(y)),
                "model at the matching cutoff": matching,
            }
            rows[(g, r)] = {name: policy_cost(y, share, loss, r, g) for name, share in shares.items()}
    table = pd.DataFrame(rows).T.rename_axis(["g", "r"])
    # Approving instead of reviewing saves r for everyone and g for a good one, and loses the bad loans.
    per_r, per_g = approved.mean(), (approved * (np.asarray(y) == 0)).mean()
    lost = loss * (approved * (np.asarray(y) == 1)).mean()
    limit = lost / per_r
    text = (
        f"At the frozen cutoff of {cutoff(cut)} the model is cheaper than reviewing everyone if "
        f"{per_g:.2f} * g + {per_r:.2f} * r > {lost:.2f}. With g = 0 that is r > {limit:.2f}, or "
        f"{limit / loss:.0%} of the loss from one bad loan. Another cutoff has another limit"
    )
    return table, text


def base_rates(cfg: Config, y, proba) -> pd.DataFrame:
    """The same policies, with the costs of the matrix, for other shares of bad applicants."""
    cut, costs, rows = cfg.costs.threshold, cfg.costs, {}
    for bad in BAD_SHARES:
        after = corrected(proba, float(np.mean(y)), bad)
        policies = {
            f"model at {cutoff(cut)}": (proba < cut).mean(axis=1),
            "with corrected probabilities": (after < cut).mean(axis=1),
            "review everyone": np.zeros(len(y)),
            "approve everyone": np.ones(len(y)),
        }
        rows[f"{bad:.0%} bad"] = {
            name: policy_cost(y, approved, costs.false_approve, 0, costs.false_review, bad)
            for name, approved in policies.items()
        }
    return pd.DataFrame(rows).T


def ratio_interval(applicants, y, proba, threshold: float, target: float, seed: int = 0) -> dict[str, float]:
    """Approval rate of good applicants under 26 divided by that of the other good ones, with a 95% bootstrap
    interval. This ratio has a direction and can be above 1, unlike evaluate.attribute_ratio, which divides
    the lower rate by the higher. It resamples applicants and does not refit the model, so the real
    uncertainty is larger."""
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
    """The same recipe on other splits, next to the one without a penalty and to boosting."""
    runs, cut, at = [], cfg.costs.threshold, cutoff(cfg.costs.threshold)
    for seed in range(SPLITS):
        split = ms.train_test_split(X, y, test_size=cfg.data.test_size, random_state=seed, stratify=y)
        recipe, plain = (score(cfg, split, features, p) for p in (penalty, None))
        boosting = score(cfg, split, features, kind="gradient_boosting")
        pairs = ((recipe, 0.5), (recipe, cut), (recipe, 0.0), (plain, cut))
        costs = [cost_per_row(split[3], proba, t, cfg.costs).mean() for proba, t in pairs]
        runs.append([*costs, roc_auc_score(split[3], plain) - roc_auc_score(split[3], boosting)])
    half, own, review, plain, gap = np.array(runs).T
    price = own - plain
    rows = {
        "mean cost at 0.50": f"{half.mean():.3f}",
        f"mean cost at {at}": f"{own.mean():.3f}",
        f"mean cost at {at} without the penalty": f"{plain.mean():.3f}",
        "cost of the penalty": f"{price.mean():+.3f} (sd {price.std(ddof=1):.3f})",
        "splits where the penalty costs 0.10 or more": f"{(price > 0.0999).sum()} of {SPLITS}",
        "cost of reviewing everyone": f"{review.mean():.3f}",
        f"{at} cheaper than 0.50": f"{(own < half).sum()} of {SPLITS}",
        "0.50 worse than review everyone": f"{(half > review).sum()} of {SPLITS}",
        f"{at} cheaper than review everyone": f"{(own < review).sum()} of {SPLITS}",
        "AUC, plain logistic regression minus boosting": f"{gap.mean():+.3f} (sd {gap.std(ddof=1):.3f})",
        "plain logistic regression has the higher AUC": f"{(gap > 0).sum()} of {SPLITS}",
    }
    return pd.Series(rows)


def nested(cfg: Config, X, y) -> tuple[pd.Series, pd.DataFrame]:
    """The whole selection, made again inside each outer training part and judged on rows that it never saw.

    The figures of the selection itself come from the folds that made the choice, so they flatter it. The
    three seeds score the same applicants, so the resamples are drawn over applicants."""
    costs, chosen = np.zeros((len(X), len(OUTER))), []
    for column, seed in enumerate(OUTER):
        parts = ms.StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)
        for seen, rest in parts:
            X_seen, y_seen = X.iloc[seen], y.iloc[seen]
            kind, penalty, *_ = select(cfg, X_seen, y_seen)
            features = [c for c in COLUMNS if c not in cfg.features.exclude]
            fit = fitter(cfg.model.model_copy(update={"type": kind}), X_seen, features, penalty)
            proba = positive_scores(fit(X_seen[features], y_seen), X.iloc[rest][features])
            costs[rest, column] = cost_per_row(y.iloc[rest], proba, cfg.costs.threshold, cfg.costs)
            chosen.append(kind if penalty is None else f"{kind}, penalty {penalty:g}")
    saving = saving_over_no_model(y, costs.mean(axis=1), cfg.costs)
    rows = {
        "cost of the selected models on unseen rows": f"{costs.mean():.3f}",
        "best policy without a model": f"{trivial_cost(y, cfg.costs):.3f}",
        "saving": f"{saving['saving']:.3f} ({saving['low']:.3f} to {saving['high']:.3f})",
        "resamples with a saving": share(saving["confidence"]),
    }
    return pd.Series(rows), pd.Series(chosen).value_counts().to_frame(f"chosen in {len(chosen)} outer folds")


def workload(cfg: Config, split, X, y, features: list[str], penalty: float) -> pd.DataFrame:
    """What the extra answers buy if every version may send the same number of applicants to review.

    The number is that of this recipe on the fixed held-out rows. The applicants with the lowest scores are
    approved, and a tie at the last place shares what is left. This is another rule than the cutoff, on
    overlapping splits, and three of its answers were picked after the data had been seen: it explains the
    model and cannot choose one."""
    size, rows = len(split[3]), []
    places = int((score(cfg, split, features, penalty) < cfg.costs.threshold).sum())
    for seed in range(SPLITS):
        other = ms.train_test_split(X, y, test_size=cfg.data.test_size, random_state=seed, stratify=y)
        young, bad = (other[1]["age"] < YOUNG).to_numpy(), other[3].to_numpy() == 1
        for columns in (features, THREE):
            for strength in (penalty, None):
                scores = score(cfg, other, columns, strength)
                last = np.sort(scores)[places - 1]
                below, tied = scores < last, scores == last
                approved = below + tied * ((places - below.sum()) / tied.sum())
                good = [(approved[g & ~bad].sum(), (g & ~bad).sum()) for g in (young, ~young)]
                name = f"{len(columns)} answers, " + (f"penalty {strength:g}" if strength else "no penalty")
                cost = policy_cost(other[3], approved, cfg.costs.false_approve, 0, cfg.costs.false_review)
                rows.append((name, cost, approved[bad].sum(), *good[0], *good[1]))
    mean = pd.DataFrame(rows).groupby(0, sort=False).mean()
    table = pd.DataFrame(
        {
            "cost": mean[1],
            f"bad approved of {size}": mean[2],
            "good under 26 / good others": (mean[3] / mean[4]) / (mean[5] / mean[6]),
        }
    )
    return table.rename_axis(f"{places} approved each time").round(4)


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
        for t, label, ha in ((cut, f"cost threshold {cutoff(cut)}", "center"), (0.5, "default 0.50", "left")):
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


def release_report(cfg: Config, held_out, outcomes, release: dict, model: StoredModel) -> None:
    """Only the exported file is scored here, with its own inputs and its own threshold."""
    print(
        f"RELEASED MODEL: {release['name']} v{model.version} of run {model.run_id}\n"
        f"files {model.sha256[:16]}, threshold {model.threshold!r}\n"
    )
    decided = model.decide(held_out)
    table = policies(outcomes, decided["score"], model.threshold, cfg.costs, decided["review"])
    print(f"Its decisions on the {len(outcomes)} held-out rows\n{table.to_string()}")
    print(f"Best policy without a model, which the gate must beat: {trivial_cost(outcomes, cfg.costs):.3f}")
    print(f"Applicants with an answer it never saw: {decided['unsupported'].map(bool).sum()}\n")


def development_report(cfg: Config, split, X, y, features: list[str], kind: str, penalty) -> None:
    """Everything here is out of fold or fitted again. It describes a recipe and not a released file."""
    fit = fitter(cfg.model.model_copy(update={"type": kind}), split[0], features, penalty)
    X_train, y_train = split[0], split[2]
    proba = unseen(cfg, X_train, y_train, features, fit)
    table, limit = review_costs(cfg, y_train, proba)
    print(
        "Cost per applicant if a review costs r, and g more for a good applicant (training rows, out of fold)"
    )
    print(f"{table.to_string(float_format='{:.3f}'.format)}\n{limit}\n")
    table = base_rates(cfg, y_train, proba).to_string(float_format="{:.3f}".format)
    print(f"Cost per applicant for other shares of bad applicants, r = 0 and g = 1\n{table}\n")
    target = cfg.fairness.target_ratio
    found = ratio_interval(X_train, y_train, proba, cfg.costs.threshold, target)
    print(
        f"Approval rate of good applicants under 26 divided by that of the others: {found['ratio']:.3f}, "
        f"95% interval {found['low']:.2f} to {found['high']:.2f}\n"
        f"It is {target:.2f} or more in {found['target or more']:.0%} of {RESAMPLES} resamples of the "
        "applicants. The model is not refitted.\n"
    )
    if kind != "logistic_regression":
        print(f"Penalty on the gap by age, and the tables that vary it: not applicable to {kind}")
        return
    print(f"Stability over {SPLITS} random splits\n{stability(cfg, X, y, features, penalty).to_string()}\n")
    versions = {
        f"all {len(COLUMNS)} columns": (COLUMNS, None),
        "without protected": (features, None),
        f"this recipe, penalty {penalty:g}": (features, penalty),
    }
    table = pd.DataFrame({name: ranking(cfg, split, X, y, *version) for name, version in versions.items()})
    print(f"Protected attributes\n{table.to_string()}")
    table = by_group(cfg, X, y, features, penalty)
    print(f"\nDecisions by group, this recipe on all {len(X)} applicants\n{table.to_string()}")
    print(f"\n{SAME_WORKLOAD}\n{workload(cfg, split, X, y, features, penalty).to_string()}")
    table = alternatives(cfg, X_train, y_train, features, penalty).round(3)
    print("\nReweighing, each answer left out, and three answers alone, on the training rows")
    print(table.to_string())


def run(
    params: str | Path = "params.yaml",
    selection: str | Path = "dist/selection.json",
    images: str | Path | None = None,
    model: str | Path = "dist/model",
    outer: bool = False,
) -> None:
    """The chart is drawn only if a folder for it is given, and the outer folds take minutes."""
    cfg = load_config(params)
    split, _, sha, df = load_split(cfg)
    release, stored = exported(model)
    name, alias = cfg.promotion.registered_model, cfg.promotion.alias
    champion = champion_version(MlflowClient(), name, alias)
    if release["name"] != name or champion not in (None, stored.version):
        raise SystemExit(
            f"{model} has {release['name']} v{stored.version}, and the champion is {name} v{champion}: "
            "run `make export` first"
        )
    release_report(cfg, split[1], split[3], release, stored)

    kind, penalty = chosen_model(selection, cfg, sha)
    X, y = df[COLUMNS], (df[TARGET] == POSITIVE).astype(int)
    features = [c for c in COLUMNS if c not in cfg.features.exclude]
    chosen = cfg.model_copy(update={"model": cfg.model.model_copy(update={"type": kind})})
    recipe = recipe_of(chosen, features, penalty, sha)
    if not stored.recipe:
        relation = "the released model was stored without its recipe, so nothing below is claimed for it"
    elif stored.recipe == recipe:
        relation = "the same recipe as the released model"
    else:
        relation = "NOT the released model: these are the figures of another recipe"
    named = kind if penalty is None else f"{kind}, penalty {penalty:g}"
    print(f"DEVELOPMENT, {named} on {len(features)} answers: {relation}\n")
    development_report(chosen, split, X, y, features, kind, penalty)
    if outer:
        figures, choices = nested(cfg, split[0], split[2])
        print(f"\nThe whole selection in 5 outer folds, for {len(OUTER)} seeds, on the training rows")
        print(f"{figures.to_string()}\n\n{choices.to_string()}")
    if images is not None:
        proba = unseen(chosen, X, y, features, fitter(chosen.model, X, features, penalty))
        for theme in THEMES:
            draw(Path(images) / f"cost-{theme}.svg", theme, y, proba, chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split(".")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--selection", default="dist/selection.json")
    parser.add_argument("--model", default="dist/model", help="the exported model")
    parser.add_argument("--images", help="also draw the chart, into this folder")
    parser.add_argument("--nested", action="store_true", help="also repeat the selection in outer folds")
    args = parser.parse_args()
    run(args.params, args.selection, args.images, args.model, args.nested)


if __name__ == "__main__":
    main()
