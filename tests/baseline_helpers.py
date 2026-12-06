"""Shared setup of the baseline tests: a config whose stores live in `tmp_path`, and the rule's held-out table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from test_teacher import teacher_args, teacher_config

from fogseg.label_store import label_store_path
from fogseg.provenance import input_record, write_record

RULE_STORE_ATTRS = {"mode": "fixed", "created": "2026-11-29T00:00:00+00:00"}


def baseline_config(tmp_path: Path) -> dict:
    """`teacher_config` with its label and prediction stores in `tmp_path`, so no real store is read."""
    cfg = teacher_config(tmp_path)
    cfg["labels"]["output_dir"] = str(tmp_path / "labels")
    cfg["unet"]["predictions_path"] = str(tmp_path / "labels" / "predictions_unet.zarr")
    return cfg


def baseline_args(cfg: dict, name: str, held_out: bool = False):
    args = teacher_args(cfg, held_out=held_out)
    args.name = name
    return args


def with_rule_table(cfg: dict, tmp_path: Path) -> None:
    """Give the held-out case table the rule's label and record it as made from a fixed store."""
    table_path = tmp_path / "stations" / "cases_fixed_2023-24_with_held_out.csv"
    cases = pd.read_csv(table_path)
    cases.assign(label=np.arange(len(cases)) % 2).to_csv(table_path, index=False)
    store = label_store_path(Path(cfg["labels"]["output_dir"]), "fixed")
    xr.Dataset(attrs=RULE_STORE_ATTRS).to_zarr(store, mode="w", zarr_format=3, consolidated=False)
    write_record(table_path, input_record(RULE_STORE_ATTRS, None, []))
