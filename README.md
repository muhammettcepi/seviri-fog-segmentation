# Night-time fog detection from Meteosat SEVIRI

[![CI](https://github.com/muhammettcepi/seviri-fog-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammettcepi/seviri-fog-segmentation/actions/workflows/ci.yml)

Segmenting fog and low stratus at night from Meteosat SEVIRI infrared imagery over Central Europe:
a physics-based baseline (the 10.8 − 3.9 µm brightness temperature difference), weak labels derived
from it, a small U-Net trained on them, and an evaluation of both against independent station
observations (METAR and SYNOP).

> **Status: work in progress.** Data access, preprocessing, weak labels, their check against
> station observations, station-trained teacher labels and a U-Net trained on them work
> ([`docs/notes/unet.md`](docs/notes/unet.md)). The test season 2024-25 has not been scored with the U-Net yet.

![Night Microphysics RGB, fog labels, BTD histogram and solar zenith angle for 7 November 2024, 05:00 UTC](docs/notes/figures/showcase_20241107T0500_dynamic.png)

*7 November 2024, 05:00 UTC, dynamic labels. Top left: the Night Microphysics RGB, where fog and low
cloud are pale yellow-green. Top right: the labels over it, with fog in cyan and ignored pixels
hatched (the eastern part is twilight). Bottom left: the BTD histogram with the threshold used.
A dense low-stratus deck lay over almost all of Germany that morning
([Donnerwetter.de, 7 Nov 2024](https://www.donnerwetter.de/wetter-aktuell/wenig-wind-wolken-und-kuehle-temperaturen_cid_110468.html)),
and the labels cover it (92.9 % of the decided pixels in a box over Germany are fog, while 21 % of the box is
ignored, see [`label_check.md`](docs/notes/label_check.md)). This night is from the **test season**: it was looked at only after all
thresholds were fixed and never used to set one. It shows how the labels behave, it does not
measure their accuracy. Contains modified EUMETSAT Meteosat SEVIRI data (2024-25).*

## Why this works at night

Small water droplets emit less efficiently at 3.9 µm than at 10.8 µm. At night, the brightness
temperature difference BTD = BT(10.8) − BT(3.9) is therefore higher over fog and low stratus than
over the ground. A warm cloud top (high BT 10.8) tells us the cloud is low. During the day,
reflected sunlight at 3.9 µm hides this signal, so the project is night-only.

Clear ground does not sit at zero. For the uncorrected difference used here, the 3.9 µm band
overlaps CO₂ absorption and land emits less well at 3.9 µm, so clear ground has a positive BTD.
On the 304 night scenes of the training season its peak is at a median of 3.6 K, and it moves
from night to night (1.9 to 4.6 K between the 1st and 99th percentile); low cloud is at about
5 to 8 K. A single fixed threshold cannot follow that, so the labels can compare each scene with
its own clear-ground level. The measurements are in
[`docs/notes/btd_exploration.md`](docs/notes/btd_exploration.md).

## Fog labels

Every pixel of every scene gets one of four labels: `1` fog or low stratus, `0` not fog, `2` obscured
(a cold top or thin cirrus hides what is below), `255` ignore (twilight, missing data, or too close to
the threshold to call). A pixel is fog if its BTD is above a threshold, its cloud top is warm, it is
not thin cirrus and the top is smooth; small patches and the pixels within 0.5 K of the threshold (on
either side) are ignored. Two modes exist:

- `fixed`: the threshold is 4.0 K for every scene.
- `dynamic`: the threshold is the scene's clear-ground peak plus 1.5 K, and 4.0 K when no peak can
  be found.

A third mode, `teacher`, replaces the threshold with a classifier trained on the station truth; it is the
configured mode and the U-Net's training labels ([below](#the-u-net)).

A clean training-season example, with two humps in the histogram and the threshold between them, is
[29 February 2024, 03:00 UTC](docs/notes/figures/check_20240229T0300_dynamic.png).

The rule, the thresholds, and per-season statistics are in the
[dataset card](docs/DATASET_CARD.md#labels). How the thresholds were measured is in
[`docs/notes/btd_exploration.md`](docs/notes/btd_exploration.md); how the labels were checked by eye on
15 training-season scenes is in [`docs/notes/label_check.md`](docs/notes/label_check.md).

These are **weak labels**: a rule on satellite data, not an observation on the ground. A satellite
sees cloud tops, so fog and low stratus cannot be told apart, and fog under higher cloud cannot be
seen: it is labelled `2`, obscured.

## Validation against stations

The labels were scored against 1167 airport (METAR) and weather stations (SYNOP) in the domain. A
report counts as fog or low stratus when visibility is below 1 km or a broken or overcast deck has its
base below 1 km. The BTD threshold was tuned on the training season 2023-24 only, and the test season
2024-25 was scored in one final run at the end. Cases the satellite can see:

| Labels | Season | POD | FAR | CSI (95 % interval) |
|---|---|---|---|---|
| before: `dynamic`, peak + 1.5 K, fallback 5.0 K | training | 0.27 | 0.19 | 0.26 (0.20–0.32) |
| now: `fixed`, 4.0 K | training | 0.50 | 0.28 | 0.42 (0.37–0.47) |
| now: `fixed`, 4.0 K | **test** | 0.70 | 0.19 | 0.60 (0.55–0.64) |

Some limits:

- **The test season was easier,** with wide low-stratus decks and less fog under high cloud. The gap between the seasons
  says that one season's score is only a rough measure of the labels.

- **The threshold was chosen on HSS / PSS.** CSI alone peaks at 3.5 K, but there half of the
  cloud-free ground in the north is labelled fog, so 4.0 K was chosen instead.
- **Clear ground in the north still gets false fog.** A quarter of it is labelled fog at 4.0 K, against 5 % in the
  south (viewing-angle drift).
- **Half of the reported fog lies under high cloud**, where the labels say `2`, obscured.

Everything, including the test-season result, is in
[`docs/notes/station_validation.md`](docs/notes/station_validation.md).

The work on better labels before a model is trained is in
[`docs/notes/better_labels.md`](docs/notes/better_labels.md): a held-out set of nights and stations, a full count in
which an ignored pixel under a fog report is a miss (POD 0.45 at FAR 0.28 on the held-out cases for the 4.0 K
labels), and why the visible fog is missed (half of it has a BTD where clear ground sits, mostly broken decks).
A repaired rule (no smoothness test, the 3.9 µm emissivity index) raised that to POD 0.50 at FAR 0.27. A teacher
trained on the station truth, with ERA5 among its inputs, reaches POD 0.873 at FAR 0.293. The pre-registered keep rule
does not allow its higher FAR, but the difference is not significant, so its labels were kept as a stated exception:
`labels.mode` is `teacher`, and the rule's store stays as the fallback.

## The U-Net

A small U-Net (depth 4, 16 channels at the top, 1.97 M weights) maps one night scene to a fog map. Its 14 input
channels per pixel are the 8 IR brightness temperatures, three differences, terrain height, solar zenith angle and a
trusted flag. It trains on the teacher labels of the 248 scenes in night folds 1–4 of 2023-24. Four losses were
cross-validated over those folds. The winner adds the raw station truth of the training stations to the soft teacher
target. Every run is tracked with MLflow; training takes about 30 minutes on an RTX 5060 Laptop GPU. Held-out cases,
full count:

| Labels | POD | FAR | CSI |
|---|---|---|---|
| rule (kept phase B rule) | 0.500 | 0.271 | 0.422 |
| teacher store | 0.873 | 0.293 | 0.641 |
| **U-Net** | **0.837** | **0.267** | **0.641** |
| U-Net, both night and station unseen | 0.873 | 0.307 | 0.630 |

From the image alone, without ERA5 or station data at inference, the U-Net keeps almost all of the teacher's gain over
the rule (+0.34 POD at a FAR that is not higher) and trades 0.036 POD against the teacher for 0.026 less FAR. The
held-out cases are spent for choosing; every opening is listed in `stations/held_out_openings.csv`. The test season
2024-25 is still closed and is the clean test. Protocol, cross-validation, maps and caveats are in
[`docs/notes/unet.md`](docs/notes/unet.md).

The model of Jahani et al. (2025), XGBoost on SEVIRI infrared bands without the 3.9 µm channel, rebuilt on the same
night cases, reaches POD 0.546 at FAR 0.268 on the held-out cases: the U-Net finds 0.29 more of the fog (95 % interval
+0.24 to +0.35) at the same FAR. FogPy's night scheme (Cermak & Bendix 2007), run unchanged on the same scenes, reaches
POD 0.724 at FAR 0.520 and no shift of its threshold brings its FAR near 0.28: the U-Net finds 0.11 more of the fog
(+0.02 to +0.15) with a FAR 0.25 lower. On the selection cases, tuning Jahani's model adds about 0.02 to 0.06 and
the 3.9 µm band 0.08 to 0.10, and the U-Net's POD-FAR curve lies above every Jahani curve along the whole range.
Details in [`docs/notes/baselines.md`](docs/notes/baselines.md).

## How the parts fit together

```mermaid
flowchart LR
    store["EUMETSAT Data Store"] --> fetch["fogseg fetch"]
    fetch --> scenes["cropped scenes<br/>one NetCDF each"]
    scenes --> build["fogseg build"]
    build --> data["seviri_ceu.zarr<br/>bt, sza"]
    config["configs/default.yaml<br/>labels section"] --> label["fogseg label"]
    data --> label
    label --> fixed["labels_fixed.zarr"]
    label --> dynamic["labels_dynamic.zarr"]
    data --> inspect["fogseg inspect<br/>check figure of one scene"]
    fixed --> inspect
    dynamic --> inspect
    dynamic --> select["fogseg select-scenes"]
    data --> select
    select --> check["configs/check_scenes.yaml"]
    iem["IEM METAR, Ogimet SYNOP"] --> stations["fogseg stations"]
    stations --> obs["observations_*.csv"]
    obs --> validate["fogseg validate / tune"]
    fixed --> validate
    dynamic --> validate
    data --> validate
    validate --> scores["scores, cases, tuning grids"]
    glo["Copernicus GLO-90 (AWS)"] --> dem["fogseg dem"]
    dem --> demstore["dem_ceu.zarr"]
    demstore --> validate
    cds["Copernicus CDS, ERA5"] --> era5["fogseg era5"]
    era5 --> era5store["era5_ceu.zarr"]
    split["fogseg split"] --> folds["splits_2023-24.csv"]
    folds --> validate
    scores --> diagnose["fogseg diagnose"]
    folds --> diagnose
    era5store --> diagnose
    diagnose --> diagnosis["diagnosis_2023-24.csv"]
    folds --> experiment["fogseg experiment --phase B"]
    data --> experiment
    experiment --> expB["experiment_B.csv, experiment_B_held_out.csv"]
    folds --> teacher["fogseg teacher"]
    data --> teacher
    demstore --> teacher
    teacher --> model["teacher.joblib"]
    model --> labelteacher["fogseg label --mode teacher"]
    data --> labelteacher
    labelteacher --> teacherstore["labels_teacher.zarr<br/>label, fog_probability"]
    teacherstore --> train["fogseg train"]
    data --> train
    demstore --> train
    folds --> train
    train --> unet["unet.pt, unet_cv.csv<br/>MLflow runs"]
    unet --> predict["fogseg predict"]
    data --> predict
    predict --> predstore["predictions_unet.zarr"]
    predstore --> evaluate["fogseg evaluate"]
    teacherstore --> evaluate
    fixed --> evaluate
    evaluate --> heldout["unet_held_out.csv / .json"]
```

## What exists so far

| Part | Where |
|---|---|
| Access a first scene with `eumdac` + `satpy` (Colab how-to) | [`notebooks/01_access_seviri_data.ipynb`](notebooks/01_access_seviri_data.ipynb) |
| Resumable bulk download → crop → small NetCDF per scene | `fogseg fetch` ([`src/fogseg/cli.py`](src/fogseg/cli.py)) |
| Quick access test (token, search, 1 KB download) | `fogseg check` |
| Stack all scenes into one ML-ready Zarr store | `fogseg build` ([`src/fogseg/build.py`](src/fogseg/build.py)) |
| Where clear ground and low cloud sit in the BTD, and the thresholds measured from it | [`notebooks/02_explore_btd.ipynb`](notebooks/02_explore_btd.ipynb), [`docs/notes/btd_exploration.md`](docs/notes/btd_exploration.md) |
| Weak fog labels (`0` / `1` / `2` / `255`), one Zarr store per mode, `fixed` or `dynamic` threshold | `fogseg label` ([`src/fogseg/label_store.py`](src/fogseg/label_store.py), [`labels.py`](src/fogseg/labels.py), [`dynamic_threshold.py`](src/fogseg/dynamic_threshold.py)) |
| Check figure of one scene: RGB, labels, BTD histogram, solar zenith angle | `fogseg inspect` ([`src/fogseg/inspect.py`](src/fogseg/inspect.py)) |
| Pick the 15 training-season scenes to check by eye, with a fixed rule | `fogseg select-scenes` → [`configs/check_scenes.yaml`](configs/check_scenes.yaml) |
| The visual check of the labels | [`docs/notes/label_check.md`](docs/notes/label_check.md) |
| Download METAR and SYNOP reports for the stations in the domain (resumable) | `fogseg stations` ([`observations.py`](src/fogseg/observations.py), [`metar.py`](src/fogseg/metar.py), [`synop.py`](src/fogseg/synop.py)) |
| Score a label store against the stations: POD, FAR, CSI with bootstrap intervals over nights | `fogseg validate` ([`validation.py`](src/fogseg/validation.py), [`scores.py`](src/fogseg/scores.py)) |
| Tune the BTD threshold on the training season | `fogseg tune` ([`tuning.py`](src/fogseg/tuning.py)) |
| Held-out nights and stations of the training season, and the cross-validation folds | `fogseg split` ([`splits.py`](src/fogseg/splits.py)) |
| Pixel-mean terrain height from Copernicus GLO-90 | `fogseg dem` ([`dem.py`](src/fogseg/dem.py)) |
| ERA5 2 m temperature, skin temperature, dewpoint and snow depth at each scene, on the grid | `fogseg era5` ([`era5.py`](src/fogseg/era5.py)) |
| Why visible station fog is missed, on the selection cases | `fogseg diagnose` ([`diagnosis.py`](src/fogseg/diagnosis.py)) |
| Label-rule variants cross-validated at matched FAR, then the winner against the configured rule on the held-out cases, once | `fogseg experiment --phase B` ([`experiment.py`](src/fogseg/experiment.py)) |
| A per-pixel teacher trained on the station truth, cross-validated, then scored once on the held-out cases; an optional local correction | `fogseg teacher` ([`teacher.py`](src/fogseg/teacher.py), [`features.py`](src/fogseg/features.py)) |
| Dense teacher labels `labels_teacher.zarr` (`label` and `fog_probability`), the labels the U-Net trains on (`labels.mode: teacher`) | `fogseg label --mode teacher` ([`teacher_labels.py`](src/fogseg/teacher_labels.py)) |
| A U-Net on the teacher labels: four loss settings cross-validated over the night folds, then the winner fitted and saved, tracked with MLflow | `fogseg train` ([`unet.py`](src/fogseg/unet.py), [`unet_data.py`](src/fogseg/unet_data.py), [`unet_train.py`](src/fogseg/unet_train.py), [`unet_cv.py`](src/fogseg/unet_cv.py), [`tracking.py`](src/fogseg/tracking.py)) |
| The U-Net's fog probability and label of every pixel, `predictions_unet.zarr` | `fogseg predict` ([`unet_predict.py`](src/fogseg/unet_predict.py)) |
| The U-Net against the teacher and the rule on the held-out cases, once | `fogseg evaluate` ([`unet_eval.py`](src/fogseg/unet_eval.py)) |
| The U-Net protocol, its cross-validation and held-out results | [`docs/notes/unet.md`](docs/notes/unet.md) |
| Methods from the literature (Jahani et al. 2025, FogPy) scored on the same cases | `fogseg baseline` ([`baseline.py`](src/fogseg/baseline.py)), [`scripts/fogpy_night.py`](scripts/fogpy_night.py), [`docs/notes/baselines.md`](docs/notes/baselines.md) |
| A wider U-Net on a Colab GPU, compared on the cross-validation | [`notebooks/03_train_unet_colab.ipynb`](notebooks/03_train_unet_colab.ipynb) |
| The protocol, the re-scored baseline, the miss diagnosis and the phase B and C results | [`docs/notes/better_labels.md`](docs/notes/better_labels.md) |
| The station check, the tuning decisions and where the labels fail | [`docs/notes/station_validation.md`](docs/notes/station_validation.md) |
| All settings (region, channels, seasons, night slots, label thresholds, paths) | [`configs/default.yaml`](configs/default.yaml) |
| Tests on tiny synthetic scenes (no data or credentials needed) | `pytest` ([`tests/`](tests/)) |

Dataset: 608 night scenes (two fog seasons, Oct–Feb 2023/24 and 2024/25, 4 slots per night,
every second night), 8 IR channels on SEVIRI's native grid, cropped to 2–20°E, 43–55°N
(241 × 462 pixels), with per-pixel solar zenith angle and lat/lon. The labels are stored next to
it. See the [dataset card](docs/DATASET_CARD.md).

## Quickstart (Linux / WSL)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# EUMETSAT API consumer key + secret (https://api.eumetsat.int/api-key); never commit them
read -s EUMETSAT_KEY && read -s EUMETSAT_SECRET && export EUMETSAT_KEY EUMETSAT_SECRET

fogseg check                          # can we log in, search and download?
fogseg fetch --dry-run                # how many scenes would be fetched
fogseg fetch --workers 2              # download + crop all scenes (resumable)
fogseg build                          # stack them into one Zarr store

fogseg label --mode fixed             # labels_fixed.zarr, the 4.0 K rule; without --mode: labels.mode
fogseg label --mode dynamic           # the dynamic-threshold version; --overwrite replaces a store
fogseg select-scenes                  # write configs/check_scenes.yaml (uses labels.mode, or --labels); --overwrite replaces it
fogseg inspect --time 2024-02-29T03:00 --labels dynamic   # one check figure, a PNG in labels.figures_dir

fogseg stations                       # METAR and SYNOP reports (no account needed; SYNOP takes many hours)
fogseg dem                            # terrain height per pixel (public AWS bucket, ~3 min)
fogseg era5                           # ERA5 fields per scene; needs a CDS key in ~/.cdsapirc
fogseg split                          # held-out nights and stations, written once
fogseg validate --season 2023-24      # score labels.mode against the stations (held-out cases left out)
fogseg diagnose                       # why visible fog is missed, selection cases only
fogseg experiment --phase B           # label variants on the selection cases; add --held-out once for the winner
fogseg teacher                        # the station-trained teacher, cross-validated on the selection cases
fogseg teacher --held-out             # the teacher against the rule on the held-out cases, once
fogseg label --mode teacher           # labels_teacher.zarr, the U-Net's training labels (labels.mode: teacher)
fogseg tune                           # tuning grids on the selection cases of the training season

# the U-Net needs torch and mlflow: pip install -e ".[model]" (with CUDA, install torch from pytorch.org first)
fogseg train                          # 4 settings x 4 night folds, then the winner on all of them (~30 min on an RTX 5060 Laptop GPU)
fogseg predict                        # predictions_unet.zarr for the training season; the test season needs --final
fogseg evaluate                       # the U-Net, the teacher and the rule on the held-out cases, once
mlflow ui --backend-store-uri sqlite:////mnt/d/fogseg-data/mlflow/mlflow.db   # the runs, losses and files

pip install -e ".[dev]" && pytest     # run the tests
```

Paths in `configs/default.yaml` point to `/mnt/d/...` (a Windows D: drive seen from WSL); change
them for your machine. Satellite data is never committed to this repository.

## Training a wider U-Net on Colab

[`notebooks/03_train_unet_colab.ipynb`](notebooks/03_train_unet_colab.ipynb) runs `fogseg train` on a Colab GPU with
`unet.base_channels` 32 or 48. It reads these files from `MyDrive/fogseg`:

| On this machine | On Drive, in `MyDrive/fogseg` | Size |
|---|---|---|
| `processed/seviri_ceu.zarr` | `processed/seviri_ceu.zarr` | 803 MB, 229 files |
| `processed/labels_teacher.zarr` | `processed/labels_teacher.zarr` | 36 MB, 487 files |
| `processed/dem_ceu.zarr` | `processed/dem_ceu.zarr` | 1.5 MB, 17 files |
| `stations/cases_fixed_2023-24.csv` | `stations/cases_fixed_2023-24.csv` | 41 MB |
| `stations/cases_fixed_2023-24.json` | `stations/cases_fixed_2023-24.json` | 1 KB, its input record |
| `stations/splits_2023-24.csv` | `stations/splits_2023-24.csv` | 1.4 KB |
| `stations/splits_2023-24.json` | `stations/splits_2023-24.json` | 1 KB, the split's parameters |

Copy these seven and nothing else from `stations`. The `cases_*_2024-25.csv` tables belong to the closed test season,
and `fogseg train` refuses a folder with `unet_held_out.*`; the notebook stops if the Drive folder holds anything else.
The two stores hold the imagery and labels of both seasons, because `fogseg train` checks them scene by scene, but it
reads only the scenes of 2023-24.

With Google Drive for desktop, in PowerShell (the folder is `G:\Drive'ım` on a Turkish system):

```powershell
$drive = "G:\My Drive\fogseg"
foreach ($store in "seviri_ceu.zarr", "labels_teacher.zarr", "dem_ceu.zarr") {
    robocopy "D:\fogseg-data\processed\$store" "$drive\processed\$store" /E
}
robocopy D:\fogseg-data\stations "$drive\stations" cases_fixed_2023-24.csv cases_fixed_2023-24.json splits_2023-24.csv splits_2023-24.json
```

Wait until Drive for desktop reports the upload as finished before starting the notebook. Without Drive for desktop,
upload the three `.zarr` folders and the two files at [drive.google.com](https://drive.google.com) into those folders.

Each width writes to its own folder `MyDrive/fogseg/runs/unet_base<width>`, and the MLflow runs go to
`MyDrive/fogseg/mlflow/mlflow.db`, experiment `fogseg-unet-colab`. A wider model is judged on the cross-validation
only; see [the notes](docs/notes/unet.md#a-wider-u-net-on-colab).

## Branches, CI and releases

`main` is the production branch: only released code lands there. Day-to-day work goes into
`develop` through pull requests from feature branches (`feature/...`, `ci/...`).

Code follows [`docs/CODING_GUIDELINES.md`](docs/CODING_GUIDELINES.md): simple, explicit code first,
checked by `ruff check` and `ruff format`.

Every push to `main` or `develop` and every pull request runs `ruff`, `pytest` on Python 3.11–3.13,
and a package build ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)). To release, bump
`version` in `pyproject.toml` on `develop`, merge `develop` into `main`, and tag the result on `main`:

```bash
git switch main && git pull && git tag v0.2.0 && git push origin v0.2.0
```

[`release.yml`](.github/workflows/release.yml) then checks the tag is on `main` and matches the
version, reruns CI, publishes the package to PyPI and creates a GitHub Release with the built files.

## Data

Meteosat SEVIRI Level 1.5 data (`EO:EUM:DAT:MSG:HRSEVIRI`) from the EUMETSAT Data Store, used under
the EUMETSAT data licence. Downloading requires a free EUMETSAT account with the licences accepted. Figures in this repository contain modified EUMETSAT Meteosat SEVIRI data.

## License

Code: [MIT](LICENSE).
