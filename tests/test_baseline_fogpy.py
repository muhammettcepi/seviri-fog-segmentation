"""Tests for the FogPy baseline: its stored margin, scored like every other method."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from baseline_helpers import baseline_args, baseline_config, with_rule_table

from fogseg.baseline import (
    FOGPY,
    MARGIN_GRID,
    NATIVE_MARGIN,
    check_store_baseline,
    margin_labels,
    store_baseline_path,
)
from fogseg.cli import cmd_baseline
from fogseg.labels import IGNORE


def write_fogpy_store(cfg: dict, season: str | None = None, source_created: str | None = None) -> Path:
    """A FogPy store over every scene of the test dataset, with margins from -4 to 8 K."""
    with xr.open_zarr(cfg["data"]["processed_path"], consolidated=False) as data:
        coords = {name: data[name].values for name in ("time", "y", "x")}
        created = data.attrs.get("created")
    shape = tuple(len(values) for values in coords.values())
    margin = np.random.default_rng(0).uniform(-4.0, 8.0, shape).astype("float32")
    attrs = {
        "mode": FOGPY,
        "season": season or cfg["stations"]["tune_season"],
        "source_created": source_created or created,
        "created": "2026-12-06T00:00:00+00:00",
        "fogpy_commit": "4883d21",
    }
    store = xr.Dataset({"margin": (("time", "y", "x"), margin)}, coords=coords, attrs=attrs)
    path = store_baseline_path(Path(cfg["labels"]["output_dir"]), FOGPY)
    store.to_zarr(path, mode="w", zarr_format=3, consolidated=False)
    return path


def test_margin_labels_are_fogpy_decision_and_the_shifted_one():
    margin = np.array([-1.0, 0.0, 0.5, 2.0, np.nan])
    labels = margin_labels(margin, 1.0)
    assert labels["native"].tolist() == [0, 1, 1, 1, IGNORE]
    assert labels["matched"].tolist() == [0, 0, 0, 1, IGNORE]


def test_store_of_another_season_or_dataset_build_is_refused():
    attrs = {"season": "2023-24", "source_created": "then"}
    check_store_baseline(attrs, {"created": "then"}, "2023-24", Path("store"))
    with pytest.raises(ValueError, match="season"):
        check_store_baseline(attrs, {"created": "then"}, "2024-25", Path("store"))
    with pytest.raises(ValueError, match="another build"):
        check_store_baseline(attrs, {"created": "now"}, "2023-24", Path("store"))


def test_fogpy_baseline_needs_its_store(tmp_path):
    cfg = baseline_config(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"scripts/fogpy_night\.py"):
        cmd_baseline(baseline_args(cfg, FOGPY))


def test_fogpy_baseline_writes_its_cross_validation_and_record(tmp_path):
    cfg = baseline_config(tmp_path)
    store = write_fogpy_store(cfg)
    cmd_baseline(baseline_args(cfg, FOGPY))

    stations = tmp_path / "stations"
    table = pd.read_csv(stations / "baseline_fogpy_cv.csv")
    assert set(table["variant"]) == {"fogpy matched FAR", "fogpy margin >= 0"}
    pooled = table[table["fold"] == "pooled"].set_index("variant")
    assert pooled.loc["fogpy margin >= 0", "value"] == NATIVE_MARGIN
    assert MARGIN_GRID[0] <= pooled.loc["fogpy matched FAR", "value"] <= MARGIN_GRID[1]
    record = json.loads((stations / "baseline_fogpy_config.json").read_text(encoding="utf-8"))
    assert record["teacher"]["store"] == str(store)
    assert record["teacher"]["fogpy_commit"] == "4883d21"
    assert record["teacher"]["margin_grid"] == MARGIN_GRID


def test_fogpy_store_of_another_dataset_build_is_refused(tmp_path):
    cfg = baseline_config(tmp_path)
    write_fogpy_store(cfg, source_created="another build")
    with pytest.raises(ValueError, match="another build"):
        cmd_baseline(baseline_args(cfg, FOGPY))


def test_margin_labels_without_a_matched_shift_have_only_fogpy_decision():
    labels = margin_labels(np.array([-1.0, 1.0]), None)
    assert set(labels) == {"native"}


def test_fogpy_held_out_compares_it_with_the_rule_once(tmp_path):
    cfg = baseline_config(tmp_path)
    cfg["stations"]["matched_far"] = 0.99  # every shift reaches it
    write_fogpy_store(cfg)
    cmd_baseline(baseline_args(cfg, FOGPY))
    with_rule_table(cfg, tmp_path)
    cmd_baseline(baseline_args(cfg, FOGPY, held_out=True))

    stations = tmp_path / "stations"
    table = pd.read_csv(stations / "baseline_fogpy_held_out.csv")
    assert set(table["source"]) == {"rule", "fogpy", "fogpy_native"}
    record = json.loads((stations / "baseline_fogpy_held_out.json").read_text(encoding="utf-8"))
    assert set(record["comparisons"]) == {"fogpy_vs_rule"}
    cv = pd.read_csv(stations / "baseline_fogpy_cv.csv")
    matched = cv[(cv["variant"] == "fogpy matched FAR") & (cv["fold"] == "pooled")]
    assert record["margin_star"] == matched["value"].iloc[0]
    openings = pd.read_csv(stations / "held_out_openings.csv")
    assert openings["command"].tolist() == ["baseline --name fogpy --held-out"]
    with pytest.raises(FileExistsError, match="once"):
        cmd_baseline(baseline_args(cfg, FOGPY, held_out=True))


def test_fogpy_held_out_without_a_matched_shift_compares_its_own_decision(tmp_path):
    cfg = baseline_config(tmp_path)
    cfg["stations"]["matched_far"] = 0.0  # no shift reaches it
    write_fogpy_store(cfg)
    cmd_baseline(baseline_args(cfg, FOGPY))
    with_rule_table(cfg, tmp_path)
    cmd_baseline(baseline_args(cfg, FOGPY, held_out=True))

    stations = tmp_path / "stations"
    table = pd.read_csv(stations / "baseline_fogpy_held_out.csv")
    assert set(table["source"]) == {"rule", "fogpy_native"}
    record = json.loads((stations / "baseline_fogpy_held_out.json").read_text(encoding="utf-8"))
    assert set(record["comparisons"]) == {"fogpy_native_vs_rule"}
    assert record["margin_star"] is None


def test_fogpy_held_out_refuses_a_store_changed_since_the_cross_validation(tmp_path):
    cfg = baseline_config(tmp_path)
    path = write_fogpy_store(cfg)
    cmd_baseline(baseline_args(cfg, FOGPY))
    with_rule_table(cfg, tmp_path)
    zarr.open_group(path, mode="r+").attrs["created"] = "2026-12-07T00:00:00+00:00"
    with pytest.raises(ValueError, match="created"):
        cmd_baseline(baseline_args(cfg, FOGPY, held_out=True))
    assert not (tmp_path / "stations" / "held_out_openings.csv").exists()
