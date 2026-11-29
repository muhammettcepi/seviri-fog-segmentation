"""Tests for the literature baselines: Jahani et al. (2025) rebuilt on this data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from test_teacher import teacher_args, teacher_config

xgboost = pytest.importorskip("xgboost")

from fogseg.baseline import BASELINES, JAHANI, NATIVE_THRESHOLD, baseline_params
from fogseg.cli import cmd_baseline
from fogseg.features import feature_names, jahani_features
from fogseg.label_store import label_store_path
from fogseg.provenance import input_record, write_record
from fogseg.teacher import TeacherParams, load_teacher

RULE_STORE_ATTRS = {"mode": "fixed", "created": "2026-11-29T00:00:00+00:00"}


def baseline_config(tmp_path: Path) -> dict:
    """`teacher_config` with its label and prediction stores in `tmp_path`, so no real store is read."""
    cfg = teacher_config(tmp_path)
    cfg["labels"]["output_dir"] = str(tmp_path / "labels")
    cfg["unet"]["predictions_path"] = str(tmp_path / "labels" / "predictions_unet.zarr")
    return cfg


def baseline_args(cfg: dict, held_out: bool = False):
    args = teacher_args(cfg, held_out=held_out)
    args.name = JAHANI
    return args


def with_rule_table(cfg: dict, tmp_path: Path) -> None:
    """Give the held-out case table the rule's label and record it as made from a fixed store."""
    table_path = tmp_path / "stations" / "cases_fixed_2023-24_with_held_out.csv"
    cases = pd.read_csv(table_path)
    cases.assign(label=np.arange(len(cases)) % 2).to_csv(table_path, index=False)
    store = label_store_path(Path(cfg["labels"]["output_dir"]), "fixed")
    xr.Dataset(attrs=RULE_STORE_ATTRS).to_zarr(store, mode="w", zarr_format=3, consolidated=False)
    write_record(table_path, input_record(RULE_STORE_ATTRS, None, []))


def test_jahani_features_are_bt120_three_differences_and_their_texture():
    shape = (1, 3, 3)
    band = {
        name: np.full(shape, value)
        for name, value in [("IR_087", 270.0), ("IR_108", 275.0), ("IR_120", 274.0), ("IR_134", 260.0)]
    }
    features = jahani_features(band)
    assert list(features) == feature_names(["jahani"])
    assert features["jahani_bt120"][0, 1, 1] == 274.0
    assert features["jahani_d087_120"][0, 1, 1] == -4.0
    assert features["jahani_d108_120"][0, 1, 1] == 1.0
    assert features["jahani_d120_134"][0, 1, 1] == 14.0
    assert features["jahani_std3_d108_120"][0, 1, 1] == pytest.approx(0.0)


def test_jahani_features_take_no_3_9_um_band():
    # The paper's inputs work by day and by night alike, so the 3.9 um band must not enter
    assert all("039" not in name and "btd" not in name for name in feature_names(["jahani"]))


def test_baseline_params_use_their_features_no_ignore_band_and_their_own_model_file():
    teacher = TeacherParams("/data/processed/teacher.joblib", 0.1, [25.0], ["bt", "era5"], [0.1, 0.9, 0.01])
    params = baseline_params(teacher, JAHANI)
    assert params.feature_groups == ["jahani"]
    assert params.ignore_halfwidth == 0.0
    assert params.model_path == "/data/processed/baseline_jahani.joblib"
    assert params.probability_grid == teacher.probability_grid


def test_jahani_setting_is_the_one_of_the_paper():
    _, options = BASELINES[JAHANI]
    assert options == {
        "model": "xgboost",
        "learning_rate": 0.3,
        "max_depth": 5,
        "min_child_weight": 1,
        "n_estimators": 100,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    }


def test_baseline_command_writes_the_cross_validation_model_and_record(tmp_path, caplog):
    cfg = baseline_config(tmp_path)
    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_baseline(baseline_args(cfg))

    stations = tmp_path / "stations"
    table = pd.read_csv(stations / "baseline_jahani_cv.csv")
    assert set(table["variant"]) == {"jahani matched FAR", "jahani p >= 0.5"}
    pooled = table[table["fold"] == "pooled"].set_index("variant")
    assert pooled.loc["jahani p >= 0.5", "value"] == NATIVE_THRESHOLD
    record = json.loads((stations / "baseline_jahani_config.json").read_text(encoding="utf-8"))
    assert record["teacher"]["feature_groups"] == ["jahani"]
    model = load_teacher(tmp_path / "processed" / "baseline_jahani.joblib", ["jahani"])
    assert model.p_star == pooled.loc["jahani matched FAR", "value"]
    assert model.ignore_halfwidth == 0.0
    assert "Baseline jahani matched FAR" in caplog.text


def test_baseline_held_out_compares_it_with_the_rule_and_logs_the_opening(tmp_path, caplog):
    cfg = baseline_config(tmp_path)
    cmd_baseline(baseline_args(cfg))
    with_rule_table(cfg, tmp_path)

    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_baseline(baseline_args(cfg, held_out=True))

    stations = tmp_path / "stations"
    table = pd.read_csv(stations / "baseline_jahani_held_out.csv")
    assert set(table["source"]) == {"rule", "jahani", "jahani_native"}
    record = json.loads((stations / "baseline_jahani_held_out.json").read_text(encoding="utf-8"))
    assert set(record["comparisons"]) == {"jahani_vs_rule"}
    assert record["note"] == "reported, not used for any choice"
    openings = pd.read_csv(stations / "held_out_openings.csv")
    assert openings["command"].tolist() == ["baseline --name jahani --held-out"]
    assert "predictions_unet.zarr is missing" in caplog.text


def test_baseline_held_out_runs_once(tmp_path):
    cfg = baseline_config(tmp_path)
    cmd_baseline(baseline_args(cfg))
    with_rule_table(cfg, tmp_path)
    cmd_baseline(baseline_args(cfg, held_out=True))

    with pytest.raises(FileExistsError, match="once"):
        cmd_baseline(baseline_args(cfg, held_out=True))
    with pytest.raises(FileExistsError, match="overwrite the record"):
        cmd_baseline(baseline_args(cfg))


def test_baseline_held_out_needs_the_cross_validation_first(tmp_path):
    cfg = baseline_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="fogseg baseline --name jahani"):
        cmd_baseline(baseline_args(cfg, held_out=True))
    assert not (tmp_path / "stations" / "held_out_openings.csv").exists()
