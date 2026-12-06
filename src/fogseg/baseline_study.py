"""Checks that the comparison with Jahani et al. (2025) is fair, on the selection cases only.

Three questions, none of which opens the held-out cases:

1. Tuning: the teacher's and the U-Net's settings were chosen by cross-validation on the selection cases, Jahani's
   came from the paper. A grid of XGBoost settings on Jahani's inputs is cross-validated the same way, and the
   winner is chosen by the same rule (the highest pooled POD at the matched FAR).
2. The 3.9 um band: the same model on Jahani's inputs plus BT10.8 - BT3.9 and its 3 x 3 standard deviation, at the
   paper's setting and at the tuned one, to see how much of the gap to the teacher and the U-Net that band explains.
3. Curves: POD against FAR over every threshold, so the methods are compared along the whole range and not only at
   FAR 0.28. Every method is scored once per selection case, with its mean out-of-fold probability.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fogseg.baseline import BASELINES, JAHANI
from fogseg.experiment import CV_COLUMNS, value_scores, winner
from fogseg.features import feature_names
from fogseg.teacher import TeacherParams, cross_validate_setting, oof_table, teacher_grid

log = logging.getLogger(__name__)

PAPER_OPTIONS = BASELINES[JAHANI][1]
GRID_RATES = (0.05, 0.1, 0.3)
GRID_DEPTHS = (3, 5, 7)
GRID_TREES = (100, 300)
BAND_039 = ["d108_039", "std3_btd"]
STUDY_GROUPS = ["differences", "texture", "jahani"]
# Thresholds of the curves: probabilities, and FogPy's margin in K
CURVE_PROBABILITIES = np.round(np.arange(0.01, 1.0, 0.01), 2)
CURVE_MARGINS = np.round(np.arange(-6.0, 10.01, 0.25), 2)
MIN_PLOTTED_POD = 0.02
# Okabe-Ito colours, safe for colour-blind readers; each method also has its own marker and a legend entry
CURVE_STYLES = {
    "unet": ("#0072B2", "o", "U-Net"),
    "teacher": ("#56B4E9", "s", "Teacher"),
    "jahani_tuned_039": ("#009E73", "^", "Jahani inputs + 3.9 µm (tuned)"),
    "jahani_tuned": ("#E69F00", "v", "Jahani-style (tuned)"),
    "jahani_paper": ("#D55E00", "D", "Jahani-style (paper setting)"),
    "fogpy": ("#CC79A7", "P", "FogPy (threshold shifted)"),
}
POINT_STYLES = {
    "rule": ("#000000", "*", "Rule (phase B)"),
    "fogpy_native": ("#CC79A7", "X", "FogPy, own decision"),
}


def jahani_grid() -> list[tuple[str, dict]]:
    """The XGBoost settings tried on Jahani's inputs, numbered; the paper's is number 1, so a tie keeps it."""
    others = [
        {**PAPER_OPTIONS, "learning_rate": rate, "max_depth": depth, "n_estimators": trees}
        for rate, depth, trees in itertools.product(GRID_RATES, GRID_DEPTHS, GRID_TREES)
    ]
    ordered = [PAPER_OPTIONS, *(options for options in others if options != PAPER_OPTIONS)]
    return [
        (f"{number} {setting_label(options)}", options) for number, options in enumerate(ordered, start=1)
    ]


def setting_label(options: dict) -> str:
    label = f"lr={options['learning_rate']} depth={options['max_depth']} trees={options['n_estimators']}"
    return f"{label} (paper)" if options == PAPER_OPTIONS else label


def jahani_inputs(features: pd.DataFrame, with_039: bool) -> pd.DataFrame:
    """Jahani's eight inputs, with or without the 3.9 um difference and its texture, and the trust columns."""
    names = feature_names([JAHANI]) + (BAND_039 if with_039 else [])
    return features[[*names, "has_era5", "trusted"]]


def cross_validate_grid(
    features: pd.DataFrame,
    cases: pd.DataFrame,
    settings: list[tuple[str, dict]],
    params: TeacherParams,
    stations_cfg: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The cross-validation rows of every setting at its matched p*, and each setting's fold probabilities."""
    tables, probabilities = [], {}
    for name, options in settings:
        table, probabilities[name] = cross_validate_setting(
            features, cases, options, params, stations_cfg, name
        )
        pooled = table.iloc[-1]
        log.info("Setting %s: p* %g, pooled POD %.3f, FAR %.3f", name, pooled.value, pooled.pod, pooled.far)
        tables.append(table.assign(variant=name, options=json.dumps(options)))
    return pd.concat(tables, ignore_index=True)[["variant", "options", *CV_COLUMNS]], probabilities


def tuning_and_ablation(
    features: pd.DataFrame, cases: pd.DataFrame, params: TeacherParams, stations_cfg: dict
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], str]:
    """The grid on Jahani's inputs, then the paper's and the winning setting with the 3.9 um band added.

    Returns the table, with a column `inputs`; the fold probabilities of the paper's setting, the winner and the
    winner with the 3.9 um band, under the names `paper`, `tuned` and `tuned_039`; and the winner's name.
    """
    grid = jahani_grid()
    tuning, probabilities = cross_validate_grid(
        jahani_inputs(features, with_039=False), cases, grid, params, stations_cfg
    )
    best = winner(tuning)
    paper_name = grid[0][0]
    ablation_settings = [(f"1 {setting_label(PAPER_OPTIONS)}", PAPER_OPTIONS)]
    if best != paper_name:
        ablation_settings.append((f"2 {best.split(' ', 1)[1]}", dict(grid)[best]))
    ablation, ablation_probs = cross_validate_grid(
        jahani_inputs(features, with_039=True), cases, ablation_settings, params, stations_cfg
    )
    table = pd.concat(
        [tuning.assign(inputs="jahani"), ablation.assign(inputs="jahani + 3.9 um")], ignore_index=True
    )
    chosen = {
        "paper": probabilities[paper_name],
        "tuned": probabilities[best],
        "tuned_039": ablation_probs[ablation_settings[-1][0]],
    }
    return table, chosen, best


def mean_oof(fold_probs: pd.DataFrame, cases: pd.DataFrame) -> np.ndarray:
    """Each case's mean calibrated out-of-fold probability, as the teacher's `p_oof` is made."""
    return oof_table(fold_probs, cases)["p_oof"].to_numpy()


def oof_at_cases(oof: pd.DataFrame, cases: pd.DataFrame, column: str) -> np.ndarray:
    """A saved out-of-fold probability at each case; the file must hold exactly these cases, in order."""
    same = len(oof) == len(cases) and all(
        (oof[key].to_numpy() == cases[key].to_numpy()).all() for key in ("scene_time", "station")
    )
    if not same:
        raise ValueError(f"The saved out-of-fold {column!r} are not of these selection cases")
    return oof[column].to_numpy()


def curve(p: np.ndarray, cases: pd.DataFrame, thresholds: np.ndarray, method: str) -> pd.DataFrame:
    """POD, FAR and CSI of `p >= threshold` for every threshold, each case scored once, full count."""
    rows = pd.DataFrame({"case": cases["case"].to_numpy(), "p": p})
    everything = pd.Series(True, index=cases.index)
    return value_scores(teacher_grid(rows, thresholds, 0.0), cases, everything).assign(method=method)


def labels_point(labels: np.ndarray, cases: pd.DataFrame, method: str) -> pd.DataFrame:
    """Fixed labels as one point, scored once per case like the curves."""
    grid = pd.DataFrame({"value": 0.0, "case": cases["case"].to_numpy(), "label": labels})
    everything = pd.Series(True, index=cases.index)
    return value_scores(grid, cases, everything).assign(method=method)


def performance_diagram(curves: pd.DataFrame, far_target: float, title: str, path: Path) -> None:
    """POD against success ratio (1 - FAR) for every method, with CSI contours, the FAR target, and the rule
    and FogPy's own decision as points."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    sr, pod = np.meshgrid(np.linspace(0.01, 1, 200), np.linspace(0.01, 1, 200))
    contours = ax.contour(
        sr, pod, 1 / (1 / sr + 1 / pod - 1), levels=np.arange(0.1, 1.0, 0.1), colors="#BBBBBB", linewidths=0.6
    )
    ax.clabel(contours, fmt="CSI %.1f", fontsize=6)
    ax.axvline(1 - far_target, color="#888888", linestyle=":", linewidth=1)
    ax.text(1 - far_target, 0.02, f" FAR {far_target:g}", fontsize=7, color="#555555")
    for method, (colour, marker, label) in CURVE_STYLES.items():
        part = curves[curves["method"] == method].dropna(subset=["pod", "far"])
        # At the highest thresholds a handful of detections make the FAR noise; leave those ends out
        part = part[part["pod"] >= MIN_PLOTTED_POD]
        if part.empty:
            continue
        ax.plot(1 - part["far"], part["pod"], color=colour, linewidth=2, label=label)
        ax.plot(
            1 - part["far"].iloc[::10],
            part["pod"].iloc[::10],
            color=colour,
            marker=marker,
            linestyle="",
            ms=4,
        )
    for method, (colour, marker, label) in POINT_STYLES.items():
        part = curves[curves["method"] == method]
        if not part.empty:
            ax.plot(
                1 - part["far"],
                part["pod"],
                color=colour,
                marker=marker,
                ms=11,
                mec="white",
                ls="",
                label=label,
            )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Success ratio (1 − FAR)", ylabel="POD", title=title)
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
