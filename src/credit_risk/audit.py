"""The release report, which scores the exported model file itself, and the chart of costs by threshold.

The chart fits the recipe in the selection file again. A refused challenger leaves its selection behind, so
the audit also says whether that recipe is the one of the released model.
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

from .config import Config, load_config
from .evaluate import (
    action_cost,
    mean_cost_per_row,
    out_of_fold,
    trivial_cost,
)
from .registry import StoredModel, champion_version
from .release import exported
from .schema import COLUMNS, POSITIVE, TARGET
from .train import chosen_model, fitter, load_split, recipe_of

SPLITS = 50  # nothing here reads these two any more: tests/test_release_contracts.py still sets them
RESAMPLES = 5000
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


def run(
    params: str | Path = "params.yaml",
    selection: str | Path = "dist/selection.json",
    images: str | Path | None = None,
    model: str | Path = "dist/model",
) -> None:
    """The chart is drawn only if a folder for it is given."""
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
    if images is not None:
        folds = (cfg.selection.folds, cfg.selection.repeats, cfg.data.random_state)
        proba = out_of_fold(fitter(chosen.model, X, features, penalty), X[features], y, *folds)
        for theme in THEMES:
            draw(Path(images) / f"cost-{theme}.svg", theme, y, proba, chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split(".")[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--selection", default="dist/selection.json")
    parser.add_argument("--model", default="dist/model", help="the exported model")
    parser.add_argument("--images", help="also draw the chart, into this folder")
    args = parser.parse_args()
    run(args.params, args.selection, args.images, args.model)


if __name__ == "__main__":
    main()
