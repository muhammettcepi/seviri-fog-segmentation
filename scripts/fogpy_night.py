"""Run FogPy's night fog/low-stratus algorithm on the dataset scenes of the training season.

FogPy (https://github.com/pytroll/fogpy) implements the night scheme of Cermak & Bendix (2007): fog/low stratus
where BT10.8 - BT3.9 is above a threshold found in the scene's own histograms, one threshold per band of solar
zenith angle, smoothed by a straight line over the angle. Its satpy compositor `fls_night` passes the 3.9 and
10.8 um channels, the latitude and longitude, the scene start time and the solar zenith angle from pyorbital at
that time; this script passes the same, from the cropped scenes of the dataset, to the same class.

FogPy's last release (2021) predates NumPy 2, so it runs in its own environment, never in the project's:

    python3 -m venv ~/.venvs/fogpy
    ~/.venvs/fogpy/bin/pip install numpy scipy matplotlib pyorbital pyresample xarray zarr pandas pyyaml requests
    ~/.venvs/fogpy/bin/pip install --no-deps git+https://github.com/pytroll/fogpy@4883d21
    ~/.venvs/fogpy/bin/python scripts/fogpy_night.py --config configs/local.yaml

The store holds, per pixel, the margin BT10.8 - BT3.9 minus FogPy's threshold, in K: FogPy calls a pixel
fog/low stratus where the margin is >= 0. `fogseg baseline --name fogpy` scores it like every other method.
Only the training season is run: the test season is scored once, with every method together.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

log = logging.getLogger("fogpy_night")

FOGPY_COMMIT = "4883d21"
CHUNK_TIME = 8
TIME_ENCODING = {"units": "minutes since 2000-01-01", "dtype": "int64"}
SHIMS = (
    "trollbufr and cv2 stubbed (only FogPy's report reader and cloud-motion filter use them); "
    "np.alen = len(np.atleast_1d(a)); matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap"
)


def import_fogpy():
    """FogPy's night algorithm class, with the shims its 2021 code needs on current NumPy and matplotlib."""
    import matplotlib as mpl
    from matplotlib import cm

    mpl.use("Agg")
    for name in ("trollbufr", "trollbufr.bufr", "cv2"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["trollbufr"].load_file = None
    sys.modules["trollbufr.bufr"].Bufr = None
    cm.get_cmap = mpl.colormaps.get_cmap
    np.alen = lambda a: len(np.atleast_1d(a))

    from fogpy.algorithms import NightFogLowStratusAlgorithm

    return NightFogLowStratusAlgorithm


def season_scenes(cfg: dict, season: str, times: np.ndarray) -> np.ndarray:
    """Indices of the scenes from noon of the season's first day to noon after its last."""
    seasons = {entry["name"]: entry for entry in cfg["time"]["seasons"]}
    noon = np.timedelta64(12, "h")
    start = np.datetime64(seasons[season]["start"], "D") + noon
    end = np.datetime64(seasons[season]["end"], "D") + np.timedelta64(1, "D") + noon
    in_season = np.flatnonzero((times >= start) & (times < end))
    if in_season.size == 0:
        raise ValueError(f"The dataset has no scenes in season {season}")
    return in_season


def run_scene(algorithm, ir039: np.ndarray, ir108: np.ndarray, lat, lon, time: dt.datetime) -> dict:
    """FogPy's margin and threshold line of one scene, with the inputs its compositor would pass."""
    from pyorbital.astronomy import sun_zenith_angle

    algo = algorithm(
        ir108=np.ma.masked_invalid(ir108),
        ir039=np.ma.masked_invalid(ir039),
        sza=sun_zenith_angle(time, lon, lat),
        lat=lat,
        lon=lon,
        time=time,
    )
    algo.run()
    margin = np.ma.filled(algo.bt_diff - algo.thres_linreg, np.nan).astype("float32")
    is_fls = ~np.ma.filled(algo.flsmask, True)
    valid = np.isfinite(margin)
    if not np.array_equal(is_fls[valid], margin[valid] >= 0):
        raise RuntimeError(f"{time}: FogPy's mask and the margin disagree")
    return {
        "margin": margin,
        "slope": algo.slope,
        "intercept": algo.intercept,
        "sza_bin_width": algo.distance,
        "status": "ok",
    }


def failed_scene(shape: tuple[int, int], error: Exception) -> dict:
    nan = float("nan")
    margin = np.full(shape, np.nan, dtype="float32")
    return {
        "margin": margin,
        "slope": nan,
        "intercept": nan,
        "sza_bin_width": nan,
        "status": f"failed: {error}",
    }


def fogpy_dataset(data: xr.Dataset, scenes: np.ndarray, algorithm) -> xr.Dataset:
    lat = data["lat"].values.astype("float64")
    lon = data["lon"].values.astype("float64")
    results = []
    for i, scene in enumerate(scenes):
        bt = data["bt"].isel(time=scene).sel(channel=["IR_039", "IR_108"]).values.astype("float64")
        time = data["time"].values[scene].astype("datetime64[us]").item()
        try:
            results.append(run_scene(algorithm, bt[0], bt[1], lat, lon, time))
        except Exception as error:  # noqa: BLE001 - one failed scene is recorded, not fatal
            log.warning("%s: FogPy failed: %s", time, error)
            results.append(failed_scene(lat.shape, error))
        if (i + 1) % 50 == 0:
            log.info("%d of %d scenes", i + 1, len(scenes))

    def per_scene(key: str, dtype: str) -> np.ndarray:
        return np.array([result[key] for result in results], dtype=dtype)

    return xr.Dataset(
        {
            "margin": (
                ("time", "y", "x"),
                np.stack([result["margin"] for result in results]),
                {"units": "K", "long_name": "BT10.8 - BT3.9 minus FogPy's threshold; FogPy's FLS where >= 0"},
            ),
            "slope": (
                ("time",),
                per_scene("slope", "float64"),
                {"long_name": "threshold line slope, K/degree"},
            ),
            "intercept": (("time",), per_scene("intercept", "float64"), {"units": "K"}),
            "sza_bin_width": (("time",), per_scene("sza_bin_width", "float64"), {"units": "degree"}),
            "status": (("time",), per_scene("status", "str")),
        },
        coords={"time": data["time"].values[scenes], "y": data["y"].values, "x": data["x"].values},
    )


def store_attrs(cfg: dict, season: str, data: xr.Dataset, dataset_path: Path) -> dict:
    import fogpy

    source = Path(fogpy.__file__).resolve().parent
    commit = subprocess.run(
        ["git", "-C", str(Path.home() / "src" / "fogpy"), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "mode": "fogpy",
        "season": season,
        "fogpy_commit": commit or FOGPY_COMMIT,
        "fogpy_installed_from": str(source),
        "fogpy_class": "fogpy.algorithms.NightFogLowStratusAlgorithm (defaults: minrange 0.5, trange 500, fcr 2)",
        "fogpy_inputs": "IR_039, IR_108 (NaN masked), lat, lon, scene time, pyorbital solar zenith angle at it",
        "shims": SHIMS,
        "numpy_version": np.__version__,
        "night_min_sza": cfg["labels"]["night_min_sza"],
        "source_dataset": str(dataset_path),
        "source_created": data.attrs.get("created", "unknown"),
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("fogpy").setLevel(logging.WARNING)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    season = cfg["stations"]["tune_season"]
    dataset_path = Path(cfg["data"]["processed_path"])
    out_path = Path(cfg["labels"]["output_dir"]) / "baseline_fogpy.zarr"
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"{out_path} exists; pass --overwrite to replace it")

    algorithm = import_fogpy()
    with xr.open_zarr(dataset_path, consolidated=False) as data:
        scenes = season_scenes(cfg, season, data["time"].values)
        log.info("Running FogPy on %d scenes of season %s", len(scenes), season)
        result = fogpy_dataset(data, scenes, algorithm)
        result.attrs = store_attrs(cfg, season, data, dataset_path)

    failed = int((result["status"] != "ok").sum())
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    shutil.rmtree(tmp_path, ignore_errors=True)
    encoding = {
        "margin": {"chunks": (CHUNK_TIME, result.sizes["y"], result.sizes["x"])},
        "time": TIME_ENCODING,
    }
    result.to_zarr(tmp_path, mode="w", encoding=encoding, zarr_format=3, consolidated=False)
    shutil.rmtree(out_path, ignore_errors=True)
    tmp_path.rename(out_path)
    log.info("Wrote %s: %d scenes, %d failed", out_path, result.sizes["time"], failed)


if __name__ == "__main__":
    main()
