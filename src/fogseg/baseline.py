"""Methods from the literature, rebuilt on this data and scored exactly as the teacher and the U-Net are.

Jahani et al. (2025, AMT 18, 1927) classify each SEVIRI pixel with XGBoost on four infrared quantities and their
3 x 3 texture, trained on station truth. Here the same model is trained on the selection cases of the night
scenes and scored twice: at its own decision, p >= 0.5, and at the calibrated probability matched to the FAR target,
as every method of this project is. Two differences to the paper: the truth has two classes (FLS or not) instead of
three, since the third class (non-FLS cloud) needs daytime channels to label; and the scenes are night scenes,
which the paper does not evaluate.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from fogseg.experiment import CV_COLUMNS
from fogseg.teacher import (
    TeacherModel,
    TeacherParams,
    calibrated,
    fit_calibrator,
    fold_probabilities,
    fold_value_scores,
    probability_of_cases,
    setting_rows,
    summed_scores,
    teacher_labels,
    usable_rows,
)
from fogseg.tuning import grid_values

JAHANI = "jahani"
# The setting of Jahani et al. (2025), Sect. 3.4, found there by a grid search
BASELINES: dict[str, tuple[list[str], dict]] = {
    JAHANI: (
        ["jahani"],
        {
            "model": "xgboost",
            "learning_rate": 0.3,
            "max_depth": 5,
            "min_child_weight": 1,
            "n_estimators": 100,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
        },
    ),
}
NATIVE_THRESHOLD = 0.5


def baseline_params(teacher_params: TeacherParams, name: str) -> TeacherParams:
    """The teacher settings for a baseline: its feature groups, no ignore band, its own model file."""
    groups, _ = BASELINES[name]
    model_path = Path(teacher_params.model_path).with_name(f"baseline_{name}.joblib")
    return dataclasses.replace(
        teacher_params, feature_groups=groups, ignore_halfwidth=0.0, model_path=str(model_path)
    )


def baseline_paths(data_dir: Path, name: str) -> dict[str, Path]:
    """The files of a baseline: its cross-validation table and record, and its held-out table and record."""
    stem = data_dir / f"baseline_{name}"
    return {
        "cv": Path(f"{stem}_cv.csv"),
        "config": Path(f"{stem}_config.json"),
        "held_out_table": Path(f"{stem}_held_out.csv"),
        "held_out_record": Path(f"{stem}_held_out.json"),
    }


def native_rows(raw: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """The scores at the model's own decision, raw p >= 0.5, on each fold's test part and pooled."""
    fold_scores = fold_value_scores(raw.assign(p=raw["raw"]), cases, np.array([NATIVE_THRESHOLD]), 0.0)
    rows = [
        {"fold": fold, "matched": False, **scores.to_dict("records")[0]}
        for fold, scores in fold_scores.items()
    ]
    rows.append({"fold": "pooled", "matched": False, **summed_scores(list(fold_scores.values())).iloc[0]})
    return pd.DataFrame(rows, columns=CV_COLUMNS)


def cross_validate_baseline(
    features: pd.DataFrame, cases: pd.DataFrame, name: str, params: TeacherParams, stations_cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The blocked cross-validation of a baseline, at the matched FAR and at p >= 0.5, and its calibrated
    out-of-fold probabilities.

    The folds, the calibration and the matched p* are the teacher's; there is no ignore band.
    """
    _, options = BASELINES[name]
    raw = fold_probabilities(features, cases, options, stations_cfg["n_folds"], stations_cfg["seed"], name)
    fold_probs = calibrated(raw, fit_calibrator(raw, cases))
    values = grid_values(params.probability_grid)
    matched = setting_rows(fold_probs, cases, values, 0.0, stations_cfg["matched_far"], f"{name} matched FAR")
    table = pd.concat(
        [
            matched.assign(variant=f"{name} matched FAR"),
            native_rows(raw, cases).assign(variant=f"{name} p >= 0.5"),
        ],
        ignore_index=True,
    )
    return table[["variant", *CV_COLUMNS]], fold_probs


def matched_p_star(table: pd.DataFrame, name: str) -> float:
    """The p* of the matched-FAR row of a baseline's cross-validation table."""
    pooled = table[(table["variant"] == f"{name} matched FAR") & (table["fold"] == "pooled")]
    return float(pooled["value"].iloc[0])


def baseline_labels(model: TeacherModel, features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per case, the labels at the matched p* and at p >= 0.5; 255 where the pixel is untrusted."""
    raw = np.full(len(features), np.nan)
    usable = usable_rows(features)
    if usable.any():
        raw[usable] = model.model.predict_proba(features.loc[usable, model.feature_names])[:, 1]
    return {
        "matched": teacher_labels(probability_of_cases(model, features), model.p_star, 0.0),
        "native": teacher_labels(raw, NATIVE_THRESHOLD, 0.0),
    }
