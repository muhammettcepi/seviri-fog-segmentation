"""Tests for the fairness checks of the Jahani comparison: tuning, the 3.9 um band, and the POD-FAR curves."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest
from baseline_helpers import baseline_args, baseline_config
from test_baseline_fogpy import write_fogpy_store

pytest.importorskip("xgboost")

from fogseg.baseline_study import (
    BAND_039,
    PAPER_OPTIONS,
    curve,
    jahani_grid,
    jahani_inputs,
    oof_at_cases,
)
from fogseg.cli import cmd_baseline_study
from fogseg.features import feature_names


def test_grid_starts_with_the_paper_setting_and_has_no_duplicates():
    grid = jahani_grid()
    assert grid[0][1] == PAPER_OPTIONS
    assert grid[0][0].endswith("(paper)")
    assert len(grid) == 18
    assert len({json.dumps(options, sort_keys=True) for _, options in grid}) == 18
    assert [int(name.split()[0]) for name, _ in grid] == list(range(1, 19))


def test_jahani_inputs_add_only_the_3_9_um_difference_and_its_texture():
    names = [*feature_names(["differences", "texture", "jahani"]), "has_era5", "trusted"]
    features = pd.DataFrame(np.zeros((2, len(names))), columns=names)
    without = jahani_inputs(features, with_039=False)
    with_039 = jahani_inputs(features, with_039=True)
    assert list(without.columns) == [*feature_names(["jahani"]), "has_era5", "trusted"]
    assert set(with_039.columns) - set(without.columns) == set(BAND_039)


def test_saved_oof_of_other_cases_is_refused():
    cases = pd.DataFrame({"scene_time": pd.to_datetime(["2023-10-01 21:00"] * 2), "station": ["A", "B"]})
    oof = cases.assign(p=[0.1, 0.9])
    assert oof_at_cases(oof, cases, "p").tolist() == [0.1, 0.9]
    with pytest.raises(ValueError, match="not of these selection cases"):
        oof_at_cases(oof.iloc[::-1].reset_index(drop=True), cases, "p")


def test_curve_counts_each_case_once_and_untrusted_as_a_miss():
    cases = pd.DataFrame({"case": [0, 1, 2, 3], "truth_fls": [1, 1, 0, 0]})
    scores = curve(np.array([0.9, np.nan, 0.6, 0.1]), cases, np.array([0.5]), "m").iloc[0]
    assert scores["pod"] == 0.5  # the NaN case under a fog report is a miss
    assert scores["far"] == 0.5
    assert scores["n_cases"] == 4


def test_baseline_study_writes_its_tables_record_and_figure(tmp_path, caplog):
    cfg = baseline_config(tmp_path)
    cfg["stations"]["matched_far"] = 0.99  # the tiny test data reaches no lower FAR
    write_fogpy_store(cfg)
    table_path = tmp_path / "stations" / "cases_fixed_2023-24.csv"
    cases = pd.read_csv(table_path)
    cases.assign(label=np.arange(len(cases)) % 2).to_csv(table_path, index=False)
    figure = tmp_path / "diagram.png"
    args = baseline_args(cfg, "jahani")
    args.figure = str(figure)
    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_baseline_study(args)

    stations = tmp_path / "stations"
    table = pd.read_csv(stations / "baseline_study_cv.csv")
    assert set(table["inputs"]) == {"jahani", "jahani + 3.9 um"}
    assert table[table["inputs"] == "jahani"]["variant"].nunique() == 18
    curves = pd.read_csv(stations / "baseline_study_curves.csv")
    assert {"jahani_paper", "jahani_tuned", "jahani_tuned_039", "fogpy", "fogpy_native", "rule"} <= set(
        curves["method"]
    )
    record = json.loads((stations / "baseline_study_config.json").read_text(encoding="utf-8"))
    assert record["teacher"]["tuned"] in set(table["variant"])
    assert figure.stat().st_size > 0
    assert "teacher_oof.csv is missing" in caplog.text
    assert not (stations / "held_out_openings.csv").exists()
