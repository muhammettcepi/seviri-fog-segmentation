"""Tests for the threshold grid, its scores and the decision to change a value."""

import argparse
import dataclasses
import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
from helpers import (
    GRID_LAT0,
    GRID_LON0,
    PLANTED_CLEAR_PIXEL,
    PLANTED_FOG_PIXEL,
    PLANTED_PATCH_BTD,
    PLANTED_PEAK,
    PLANTED_STRIP_BTD,
    PLANTED_STRIP_PIXEL,
    TEST_DYNAMIC,
    TEST_PARAMS,
    make_planted_dataset,
    save_splits,
)

from fogseg import tuning
from fogseg.build import CHUNK_TIME
from fogseg.cli import cmd_tune
from fogseg.config import load_config
from fogseg.dynamic_threshold import scene_threshold
from fogseg.label_store import label_dataset, label_store_path
from fogseg.splits import grid_cells, make_splits, splits_path, station_cell
from fogseg.tuning import Decision, decide, grid_labels, grid_values
from fogseg.validation import season_days

# 80 pixels only: the clear background alone is 47. The clamp is wide so no offset of the grid is cut.
PLANTED_DYNAMIC = dataclasses.replace(TEST_DYNAMIC, min_pixels=20, clamp=(2.0, 6.0))
PLANTED_PARAMS = dataclasses.replace(TEST_PARAMS, btd_fixed=5.0)
OFFSETS = grid_values([0.5, 4.0, 0.25])
SCENE_TIMES = pd.to_datetime(["2023-11-20T21:00", "2023-11-21T00:00", "2023-11-21T03:00"])
STATION_PIXELS = {
    "FOG": (PLANTED_FOG_PIXEL, 1),
    "STRIP": (PLANTED_STRIP_PIXEL, 0),
    "CLEAR": (PLANTED_CLEAR_PIXEL, 0),
}


def test_grid_values_includes_stop():
    assert grid_values([0.5, 1.0, 0.25]).tolist() == [0.5, 0.75, 1.0]


def test_grid_values_are_rounded_so_they_compare_equal_to_decimals():
    assert grid_values([0.1, 0.4, 0.1]).tolist() == [0.1, 0.2, 0.3, 0.4]


def test_scene_threshold_clamps_and_falls_back():
    clamp = (3.5, 6.0)

    assert scene_threshold(2.125, 1.5, 5.0, clamp) == pytest.approx(3.625)
    assert scene_threshold(1.0, 1.5, 5.0, clamp) == 3.5
    assert scene_threshold(5.0, 3.0, 5.0, clamp) == 6.0
    assert scene_threshold(float("nan"), 1.5, 7.0, clamp) == 7.0


def planted_cases(stations=tuple(STATION_PIXELS)) -> pd.DataFrame:
    """Each of `stations` at every scene, all on one night."""
    rows = [
        {
            "scene_time": time,
            "night": np.datetime64("2023-11-20"),
            "station": station,
            "iy": pixel[0],
            "ix": pixel[1],
            "truth_fls": truth,
        }
        for time in SCENE_TIMES
        for station, (pixel, truth) in STATION_PIXELS.items()
        if station in stations
    ]
    return pd.DataFrame(rows)


def planted_grid(
    tmp_path, parameter, values, mode, dynamic=PLANTED_DYNAMIC, stations=tuple(STATION_PIXELS)
) -> pd.DataFrame:
    dataset_path = make_planted_dataset(tmp_path / "planted.zarr")
    with xr.open_zarr(dataset_path, consolidated=False) as data:
        return grid_labels(data, planted_cases(stations), PLANTED_PARAMS, dynamic, parameter, values, mode)


def labels_at(grid: pd.DataFrame, value: float) -> list[int]:
    return grid[np.isclose(grid["value"], value)]["label"].unique().tolist()


def test_grid_labels_repeat_the_cases_per_value(tmp_path):
    grid = planted_grid(tmp_path, "offset", OFFSETS, "dynamic")

    assert list(grid.columns) == ["value", "night", "label", "truth_fls"]
    assert len(grid) == len(OFFSETS) * len(planted_cases())
    assert (grid.groupby("value").size() == len(planted_cases())).all()


def test_grid_labels_move_with_the_offset(tmp_path):
    grid = planted_grid(tmp_path, "offset", OFFSETS, "dynamic")
    patch = grid[grid["truth_fls"] == 1]

    assert patch.groupby("value")["label"].first().loc[[0.5, 2.0, 3.0, 4.0]].tolist() == [1, 1, 255, 0]


def test_grid_finds_planted_threshold(tmp_path):
    grid = planted_grid(tmp_path, "offset", OFFSETS, "dynamic")

    table, decision = decide(grid, "offset", current=4.0, n_samples=50, seed=0)

    # The patch is fog (label 1) for a threshold up to patch BTD - band, the strip is no fog (label 0)
    # from strip BTD + band on. Offsets between the two bounds get both right.
    band = PLANTED_PARAMS.uncertainty_band
    lowest = PLANTED_STRIP_BTD + band - PLANTED_PEAK
    highest = PLANTED_PATCH_BTD - band - PLANTED_PEAK
    assert lowest <= decision.best <= highest
    assert decision.csi_best == 1.0
    assert decision.csi_current == 0.0
    assert decision.changed
    assert table.set_index("value").loc[decision.best, "csi"] == 1.0


def test_grid_in_fixed_mode_uses_the_value_as_threshold(tmp_path):
    values = grid_values([4.0, 5.0, 0.5])
    strip = planted_grid(tmp_path, "btd_fixed", values, "fixed", stations=["STRIP"])
    patch = planted_grid(tmp_path, "btd_fixed", values, "fixed", stations=["FOG"])

    # 3.6 K is within the band of 4.0 K, so the strip is ignored there; 4.5 K labels it 0 and the patch 1
    assert labels_at(strip, 4.0) == [255]
    assert labels_at(strip, 4.5) == [0]
    assert labels_at(patch, 4.5) == [1]
    assert labels_at(patch, 5.0) == [255]


def test_fallback_grid_in_dynamic_mode_equals_fixed_mode_where_there_is_no_peak(tmp_path):
    values = grid_values([4.0, 6.0, 0.5])
    no_peak = dataclasses.replace(PLANTED_DYNAMIC, min_pixels=1000)

    dynamic_grid = planted_grid(tmp_path, "btd_fixed", values, "dynamic", no_peak)
    fixed_grid = planted_grid(tmp_path, "btd_fixed", values, "fixed")

    pd.testing.assert_frame_equal(dynamic_grid, fixed_grid)


@pytest.mark.parametrize(
    ("parameter", "mode"), [("offset", "fixed"), ("clamp", "dynamic"), ("offset", "other")]
)
def test_grid_labels_reject_a_parameter_and_mode_that_do_not_go_together(tmp_path, parameter, mode):
    with pytest.raises(ValueError, match=parameter):
        planted_grid(tmp_path, parameter, OFFSETS, mode)


@pytest.mark.parametrize("chunk_time", [CHUNK_TIME, 2], ids=["one chunk", "cases in a later chunk"])
def test_grid_labels_at_the_current_offset_equal_the_label_store(tmp_path, monkeypatch, chunk_time):
    monkeypatch.setattr(tuning, "CHUNK_TIME", chunk_time)
    dataset_path = make_planted_dataset(tmp_path / "planted.zarr")
    store = tmp_path / "labels_dynamic.zarr"
    label_dataset(dataset_path, store, "dynamic", PLANTED_PARAMS, PLANTED_DYNAMIC)
    cases = planted_cases()

    with (
        xr.open_zarr(dataset_path, consolidated=False) as data,
        xr.open_zarr(store, consolidated=False) as labels,
    ):
        grid = grid_labels(
            data,
            cases,
            PLANTED_PARAMS,
            PLANTED_DYNAMIC,
            "offset",
            np.array([PLANTED_DYNAMIC.offset]),
            "dynamic",
        )
        scene = pd.Index(labels["time"].values).get_indexer(cases["scene_time"])
        stored = labels["label"].values[scene, cases["iy"], cases["ix"]]

    assert grid["label"].tolist() == stored.tolist()


def grid_of_nights(n_nights: int, labels: dict[float, int]) -> pd.DataFrame:
    """Per value, one FLS case per night with the given label."""
    nights = pd.date_range("2023-11-01", periods=n_nights).to_numpy()
    return pd.concat(
        [
            pd.DataFrame({"value": value, "night": nights, "label": label, "truth_fls": 1})
            for value, label in labels.items()
        ],
        ignore_index=True,
    )


def test_decide_keeps_current_without_evidence():
    grid = grid_of_nights(20, {1.0: 1, 1.5: 1})

    table, decision = decide(grid, "offset", current=1.5, n_samples=100, seed=0)

    assert table["csi"].tolist() == [1.0, 1.0]
    assert decision.best == 1.5
    assert not decision.changed


def test_decide_changes_with_clear_evidence():
    grid = grid_of_nights(20, {1.0: 1, 1.5: 0})

    table, decision = decide(grid, "offset", current=1.5, n_samples=100, seed=0)

    assert decision.best == 1.0
    assert (decision.csi_best, decision.csi_current) == (1.0, 0.0)
    assert decision.difference_low > 0
    assert decision.changed
    assert table.set_index("value").loc[1.5, ["hits", "misses"]].tolist() == [0, 20]


def test_decide_does_not_change_when_the_difference_interval_reaches_zero():
    grid = grid_of_nights(20, {1.0: 1, 1.5: 1})
    two_first_nights = grid["night"] < grid["night"].min() + pd.Timedelta(days=2)
    grid.loc[(grid["value"] == 1.5) & two_first_nights, "label"] = 0

    _, decision = decide(grid, "offset", current=1.5, n_samples=200, seed=0)

    assert decision.best == 1.0
    assert decision.csi_best > decision.csi_current
    assert decision.difference_low <= 0
    assert not decision.changed


def test_decide_table_columns_and_ignored_cases():
    grid = grid_of_nights(4, {1.0: 255, 1.5: 1})

    table, _ = decide(grid, "offset", current=1.5, n_samples=20, seed=0)

    assert list(table.columns) == [
        "value",
        "n_cases",
        "hits",
        "misses",
        "false_alarms",
        "correct_negatives",
        "pod",
        "far",
        "csi",
        "csi_low",
        "csi_high",
        "bias",
        "hss",
        "pss",
        "n_ignored",
    ]
    assert table["n_cases"].tolist() == [0, 4]
    assert table["n_ignored"].tolist() == [4, 0]
    assert np.isnan(table.loc[0, "csi"])


def test_decision_carries_the_ignored_cases_of_the_current_and_the_best_value():
    grid = grid_of_nights(4, {1.0: 255, 1.5: 1})

    _, decision = decide(grid, "offset", current=1.0, n_samples=20, seed=0)

    assert (decision.current, decision.best) == (1.0, 1.5)
    assert (decision.ignored_current, decision.ignored_best) == (4, 0)


def test_decide_breaks_ties_towards_the_current_value():
    grid = grid_of_nights(5, {1.0: 1, 1.5: 1, 2.0: 1, 2.5: 1})

    _, decision = decide(grid, "offset", current=2.0, n_samples=20, seed=0)

    assert decision.best == 2.0


def test_decide_rejects_a_current_value_outside_the_grid():
    grid = grid_of_nights(5, {1.0: 1, 1.5: 1})

    with pytest.raises(ValueError, match=r"1\.25"):
        decide(grid, "offset", current=1.25, n_samples=20, seed=0)


def test_decision_changed_needs_a_different_value_and_a_positive_lower_bound():
    decision = Decision("offset", 1.5, 2.0, 0.5, 0.6, 0.01, 0.2, 0, 0)

    assert decision.changed
    assert not dataclasses.replace(decision, difference_low=0.0).changed
    assert not dataclasses.replace(decision, best=1.5).changed
    assert not dataclasses.replace(decision, difference_low=float("nan")).changed


def tune_config(tmp_path, dataset_path, offset: float, mode: str = "dynamic") -> argparse.Namespace:
    cfg = load_config("configs/default.yaml")
    cfg["labels"]["mode"] = mode
    cfg["data"]["processed_path"] = str(dataset_path)
    cfg["data"]["log_dir"] = str(tmp_path / "logs")
    cfg["labels"] |= dataclasses.asdict(PLANTED_PARAMS)
    cfg["labels"]["output_dir"] = str(tmp_path / "labels")
    cfg["labels"]["dynamic"] = {
        **{
            name: list(value) if isinstance(value, tuple) else value
            for name, value in dataclasses.asdict(PLANTED_DYNAMIC).items()
        },
        "offset": offset,
    }
    cfg["stations"] |= {
        "data_dir": str(tmp_path / "stations"),
        "offset_grid": [0.5, 4.0, 0.25],
        "btd_fixed_grid": [4.0, 6.0, 0.5],
        "bootstrap_samples": 20,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return argparse.Namespace(config=config_path)


def write_observations(tmp_path, visibilities: dict[str, float]) -> None:
    rows = [
        {
            "source": "metar",
            "station": station,
            "time": scene_time + pd.Timedelta(minutes=12),
            "lat": GRID_LAT0 - 0.1 * STATION_PIXELS[station][0][0],
            "lon": GRID_LON0 + 0.1 * STATION_PIXELS[station][0][1],
            "elevation_m": 100.0,
            "visibility_m": visibility,
            "ceiling_m": np.inf,
        }
        for scene_time in SCENE_TIMES
        for station, visibility in visibilities.items()
    ]
    data_dir = tmp_path / "stations"
    data_dir.mkdir()
    pd.DataFrame(rows).to_csv(data_dir / "observations_metar.csv", index=False)


def write_splits(args: argparse.Namespace, held_out_stations: tuple[str, ...] = ()) -> None:
    """The split file of the tuning season: every case is selection but those of `held_out_stations`."""
    cfg = load_config(args.config)
    stations_cfg = cfg["stations"]
    with xr.open_zarr(cfg["data"]["processed_path"], consolidated=False) as data:
        cells = grid_cells(data["lon"].values, data["lat"].values, stations_cfg["station_cell_deg"])
    splits = make_splits(*season_days(cfg, "2023-24"), cells, stations_cfg).assign(fold=1)
    pixels = [STATION_PIXELS[station][0] for station in held_out_stations]
    held_out_cells = station_cell(
        [GRID_LON0 + 0.1 * pixel[1] for pixel in pixels],
        [GRID_LAT0 - 0.1 * pixel[0] for pixel in pixels],
        stations_cfg["station_cell_deg"],
    )
    splits.loc[splits["key"].isin(held_out_cells), "fold"] = stations_cfg["n_folds"]
    save_splits(cfg, splits)


def tune_setup(tmp_path, offset: float = 4.0, mode: str = "dynamic") -> argparse.Namespace:
    """A planted dataset, observations, and only the label store of `mode`, which the config names."""
    dataset_path = make_planted_dataset(tmp_path / "data.zarr")
    params = PLANTED_PARAMS
    dynamic = dataclasses.replace(PLANTED_DYNAMIC, offset=offset)
    label_dataset(dataset_path, label_store_path(tmp_path / "labels", mode), mode, params, dynamic)
    write_observations(tmp_path, {"FOG": 500.0, "STRIP": 9999.0, "CLEAR": 9999.0})
    args = tune_config(tmp_path, dataset_path, offset, mode)
    write_splits(args)
    return args


def test_tune_reads_the_label_store_of_the_configured_mode(tmp_path):
    args = tune_setup(tmp_path, mode="fixed")
    assert not label_store_path(tmp_path / "labels", "dynamic").exists()

    cmd_tune(args)

    assert (tmp_path / "stations" / "tuning_offset.csv").exists()


def test_tune_gives_the_same_tables_from_either_label_store(tmp_path):
    tables = {}
    for mode in ["dynamic", "fixed"]:
        args = tune_setup(tmp_path / mode, mode=mode)
        cmd_tune(args)
        tables[mode] = pd.read_csv(tmp_path / mode / "stations" / "tuning_btd_fixed_fixed_mode.csv")

    pd.testing.assert_frame_equal(tables["dynamic"], tables["fixed"])


def test_tune_writes_three_tables_and_logs_each_decision(tmp_path, caplog):
    args = tune_setup(tmp_path)

    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_tune(args)

    data_dir = tmp_path / "stations"
    offsets = pd.read_csv(data_dir / "tuning_offset.csv")
    fallbacks = pd.read_csv(data_dir / "tuning_btd_fixed.csv")
    fixed_mode = pd.read_csv(data_dir / "tuning_btd_fixed_fixed_mode.csv")
    assert offsets["value"].tolist() == OFFSETS.tolist()
    assert fallbacks["value"].tolist() == [4.0, 4.5, 5.0, 5.5, 6.0]
    assert fixed_mode["value"].tolist() == fallbacks["value"].tolist()
    assert offsets.loc[offsets["value"] == 1.5, "n_ignored"].tolist() == [3]
    decisions = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Tune ")]
    assert [message.split(":")[0] for message in decisions] == [
        "Tune offset",
        "Tune btd_fixed",
        "Tune btd_fixed (fixed mode)",
    ]


def test_tune_reports_the_fixed_mode_without_deciding_and_shows_the_ignored_cases(tmp_path, caplog):
    args = tune_setup(tmp_path)

    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_tune(args)

    lines = {
        record.getMessage().split(":")[0]: record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Tune ")
    }
    fixed_mode = lines["Tune btd_fixed (fixed mode)"]
    assert fixed_mode.endswith("report only")
    assert "changed" not in fixed_mode
    assert "kept" not in fixed_mode
    assert lines["Tune btd_fixed"].endswith(("changed", "kept"))
    assert "ignored 3 -> 0" in fixed_mode


def test_tune_changes_the_offset_where_the_current_one_misses_the_fog(tmp_path, caplog):
    args = tune_setup(tmp_path, offset=4.0)

    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_tune(args)

    offset_line = next(
        record.getMessage() for record in caplog.records if "Tune offset" in record.getMessage()
    )
    assert "current 4, best 2.5" in offset_line
    assert offset_line.endswith("changed")


def test_tune_lists_the_on_grid_stations_without_a_case_in_the_season(tmp_path, caplog):
    args = tune_setup(tmp_path)
    path = tmp_path / "stations" / "observations_metar.csv"
    observations = pd.read_csv(path, parse_dates=["time"])
    late = observations[observations["station"] == "FOG"].assign(
        station="LATE", time=pd.Timestamp("2024-03-01T00:12")
    )
    pd.concat([observations, late]).to_csv(path, index=False)

    with caplog.at_level(logging.INFO, logger="fogseg"):
        cmd_tune(args)

    assert "1 of 4 on-grid stations have no case in season 2023-24" in caplog.text
    assert "Stations without a case: LATE" in caplog.text


def test_tune_warns_and_stops_when_no_case_matches(tmp_path, caplog):
    args = tune_setup(tmp_path)
    data_dir = tmp_path / "stations"
    pd.read_csv(data_dir / "observations_metar.csv").assign(lat=60.0).to_csv(
        data_dir / "observations_metar.csv", index=False
    )

    with caplog.at_level(logging.WARNING, logger="fogseg"):
        cmd_tune(args)

    assert "2023-24" in caplog.text
    assert not list(data_dir.glob("tuning_*.csv"))


@pytest.mark.parametrize(
    ("option", "value"),
    [("texture", "blob"), ("fog_index", "emissivity"), ("split_window", "kma"), ("temporal_relax", 0.5)],
)
def test_tune_refuses_a_label_rule_other_than_the_default(tmp_path, option, value):
    args = tune_setup(tmp_path)
    cfg = load_config(args.config)
    cfg["labels"][option] = value
    args.config.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"labels\.{option}.*default BTD rule"):
        cmd_tune(args)
    assert not list((tmp_path / "stations").glob("tuning_*.csv"))


def test_tune_without_a_split_file_names_the_command(tmp_path):
    args = tune_setup(tmp_path)
    splits_path(tmp_path / "stations", "2023-24").unlink()

    with pytest.raises(FileNotFoundError, match="fogseg split"):
        cmd_tune(args)
    assert not list((tmp_path / "stations").glob("tuning_*.csv"))


def test_tune_refuses_a_split_drawn_with_other_settings(tmp_path):
    args = tune_setup(tmp_path)
    cfg = load_config(args.config)
    cfg["stations"]["n_folds"] = 4
    args.config.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="n_folds 5 -> 4"):
        cmd_tune(args)


def test_tune_never_sees_the_held_out_cases(tmp_path, monkeypatch):
    args = tune_setup(tmp_path)
    cfg = load_config(args.config)
    cfg["stations"]["station_cell_deg"] = 0.25  # one cell per station
    args.config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_splits(args, held_out_stations=("FOG",))
    tuned_stations = set()

    def recording_tune_parameter(data, cases, *rest):
        tuned_stations.update(cases["station"])
        return original_tune_parameter(data, cases, *rest)

    original_tune_parameter = tuning.tune_parameter
    monkeypatch.setattr(tuning, "tune_parameter", recording_tune_parameter)

    cmd_tune(args)

    assert tuned_stations == {"STRIP", "CLEAR"}
