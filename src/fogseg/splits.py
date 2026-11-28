"""Frozen evaluation split of the tuning season: night blocks and station cells dealt to folds."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

NIGHT_BLOCK, STATION_CELL = "night_block", "station_cell"
# A station is used up to 5 km from its pixel centre, so it can lie just beyond the edge pixels of the grid
CELL_PAD_DEG = 0.1
# The config values that decide the folds; the split file records them, so a later config edit cannot
# silently move cases between the selection and the held-out set
SPLIT_CONFIG_KEYS = ("n_folds", "night_block_days", "station_cell_deg", "seed")


def splits_path(data_dir: Path, season: str) -> Path:
    return data_dir / f"splits_{season}.csv"


def parameters_path(split_path: Path) -> Path:
    """The file next to the split file that records what it was drawn with."""
    return split_path.with_suffix(".json")


def split_parameters(
    stations_cfg: dict, season: str, first_day: np.datetime64, last_day: np.datetime64
) -> dict:
    """What a split of `season` is drawn with: its days and the config values in `SPLIT_CONFIG_KEYS`."""
    return {
        "season": season,
        "first_day": str(np.datetime64(first_day, "D")),
        "last_day": str(np.datetime64(last_day, "D")),
        **{key: stations_cfg[key] for key in SPLIT_CONFIG_KEYS},
    }


def write_splits(path: Path, splits: pd.DataFrame, parameters: dict) -> None:
    """Write the split file and, next to it, the parameters it was drawn with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)
    parameters_path(path).write_text(
        json.dumps(parameters, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def read_splits(path: Path, parameters: dict) -> pd.DataFrame:
    """The split file that `fogseg split` wrote; nothing may be fitted or chosen without it.

    It must have been drawn with `parameters` (see `split_parameters`): with another fold count, seed,
    cell size or block length, other cases would be held out than the file says.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `fogseg split` first")
    recorded_path = parameters_path(path)
    if not recorded_path.exists():
        raise FileNotFoundError(
            f"{recorded_path} not found: {path} was drawn before its parameters were recorded. Redraw it with "
            "`fogseg split --overwrite`; the same config draws the same folds"
        )
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    differing = {
        key: (recorded.get(key), value) for key, value in parameters.items() if recorded.get(key) != value
    }
    if differing:
        changes = ", ".join(f"{key} {old!r} -> {new!r}" for key, (old, new) in differing.items())
        raise ValueError(
            f"{path} was drawn with other settings than the config has now ({changes}), so other cases would "
            "be held out. Restore the config, or redraw with `fogseg split --overwrite` only if the "
            "evaluation is meant to change"
        )
    return pd.read_csv(path)


def night_block_start(night: np.ndarray, season_start: np.datetime64, block_days: int) -> np.ndarray:
    """The first night of the block each night belongs to; blocks are `block_days` long from the season start."""
    days = (np.asarray(night, dtype="datetime64[D]") - np.datetime64(season_start, "D")).astype(int)
    return np.datetime64(season_start, "D") + (days // block_days) * np.timedelta64(block_days, "D")


def cell_key(col: int, row: int) -> str:
    return f"c{col}_{row}"


def station_cell(lon: np.ndarray, lat: np.ndarray, cell_deg: float) -> np.ndarray:
    """Cell ids like "c4_25": the `cell_deg` square of each station, counted from 0 deg E and 0 deg N.

    The squares are absolute, so a station anywhere gets its own cell, whatever the extent of the grid.
    """
    cols = np.floor(np.asarray(lon, dtype=float) / cell_deg).astype(int)
    rows = np.floor(np.asarray(lat, dtype=float) / cell_deg).astype(int)
    return np.array([cell_key(col, row) for col, row in zip(cols, rows, strict=True)], dtype=object)


def grid_cells(lon: np.ndarray, lat: np.ndarray, cell_deg: float, pad_deg: float = CELL_PAD_DEG) -> list[str]:
    """The cells of the rectangle that holds every pixel centre of the grid, widened by `pad_deg`.

    The rectangle follows the real grid, which is wider than the region bbox it was cropped with
    (1.5 to 27.6 deg E for the bbox's 2 to 20 deg E), so no station is pushed into an edge cell.
    """
    first_col, last_col = np.floor(np.array([np.nanmin(lon) - pad_deg, np.nanmax(lon) + pad_deg]) / cell_deg)
    first_row, last_row = np.floor(np.array([np.nanmin(lat) - pad_deg, np.nanmax(lat) + pad_deg]) / cell_deg)
    return [
        cell_key(col, row)
        for col in range(int(first_col), int(last_col) + 1)
        for row in range(int(first_row), int(last_row) + 1)
    ]


def make_splits(
    season_start: np.datetime64, season_end: np.datetime64, cells: list[str], stations_cfg: dict
) -> pd.DataFrame:
    """Folds of every night block and of the station `cells`: blocks in turn, cells in a seeded random order."""
    n_folds = stations_cfg["n_folds"]
    block_days = stations_cfg["night_block_days"]
    last_night = np.datetime64(season_end, "D")
    starts = np.arange(
        np.datetime64(season_start, "D"), last_night + np.timedelta64(1, "D"), np.timedelta64(block_days, "D")
    )
    blocks = pd.DataFrame(
        {
            "kind": NIGHT_BLOCK,
            "key": np.datetime_as_string(starts, unit="D"),
            "fold": np.arange(len(starts)) % n_folds + 1,
        }
    )

    shuffled = np.random.default_rng(stations_cfg["seed"]).permutation(np.array(cells))
    cells = pd.DataFrame(
        {"kind": STATION_CELL, "key": shuffled, "fold": np.arange(len(shuffled)) % n_folds + 1}
    )
    return pd.concat([blocks, cells], ignore_index=True)


def fold_of(keys: np.ndarray, splits: pd.DataFrame, kind: str) -> np.ndarray:
    """The fold of each key; a key that is not in the split file is an error naming it."""
    folds = splits[splits["kind"] == kind].set_index("key")["fold"]
    found = pd.Series(keys).map(folds)
    if found.isna().any():
        missing = sorted(set(np.asarray(keys)[found.isna().to_numpy()]))
        raise ValueError(f"The split file has no {kind} for {', '.join(missing)}; redraw it with --overwrite")
    return found.to_numpy().astype(int)


def assign_folds(
    cases: pd.DataFrame, splits: pd.DataFrame, season_start: np.datetime64, stations_cfg: dict
) -> pd.DataFrame:
    """The case table with the fold of its night block and of its station cell."""
    nights = pd.to_datetime(cases["night"]).values.astype("datetime64[D]")
    blocks = night_block_start(nights, season_start, stations_cfg["night_block_days"])
    cells = station_cell(cases["lon"].to_numpy(), cases["lat"].to_numpy(), stations_cfg["station_cell_deg"])
    return cases.assign(
        night_fold=fold_of(np.datetime_as_string(blocks, unit="D"), splits, NIGHT_BLOCK),
        station_fold=fold_of(cells, splits, STATION_CELL),
    )


def held_out(cases: pd.DataFrame, n_folds: int) -> pd.Series:
    """Cases whose night or station is in the last fold; nothing may be fitted or chosen on them."""
    return (cases["night_fold"] == n_folds) | (cases["station_fold"] == n_folds)


def selection_cases(
    cases: pd.DataFrame, splits: pd.DataFrame, season_start: np.datetime64, stations_cfg: dict
) -> pd.DataFrame:
    """The cases outside the held-out fold, with their folds."""
    with_folds = assign_folds(cases, splits, season_start, stations_cfg)
    is_selection = held_out_part(with_folds, stations_cfg["n_folds"]) == "selection"
    return with_folds[is_selection].reset_index(drop=True)


def held_out_part(cases: pd.DataFrame, n_folds: int) -> pd.Series:
    """Where a case belongs: "selection", or "nights", "stations", "both" for what is unseen in a held-out case."""
    unseen_night = cases["night_fold"] == n_folds
    unseen_station = cases["station_fold"] == n_folds
    part = pd.Series("selection", index=cases.index)
    part[unseen_night] = "nights"
    part[unseen_station] = "stations"
    part[unseen_night & unseen_station] = "both"
    return part


def cv_folds(cases: pd.DataFrame, n_folds: int) -> Iterator[tuple[int, pd.Series, pd.Series]]:
    """Blocked cross-validation on the selection cases: (k, train, test) boolean masks for each fold k."""
    selection = ~held_out(cases, n_folds)
    for k in range(1, n_folds):
        in_k = (cases["night_fold"] == k) | (cases["station_fold"] == k)
        yield k, selection & ~in_k, selection & in_k
