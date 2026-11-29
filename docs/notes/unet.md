# A U-Net trained on the teacher labels

The model of [the design](../superpowers/specs/2026-11-07-unet-design.md): a small U-Net that maps one SEVIRI night
scene to a fog / low-stratus map, trained on the dense teacher labels of
[phase C](better_labels.md#phase-c-station-trained-teacher), tracked with MLflow and scored against the station truth with
the same full count, blocked folds and held-out cases as the label work.

Everything is measured on the 2023-24 training season. The 2024-25 test season was not opened.

These are the results of the second round: the redrawn split, and the teacher labels of phase C with ERA5 among the
teacher's inputs. The first round (first split, teacher without ERA5) is superseded.

**Result.** On the held-out cases the U-Net reaches **POD 0.837 at FAR 0.267**, against 0.873 at 0.293 for the teacher
labels and 0.500 at 0.271 for the kept phase B rule. It keeps almost all of the teacher's gain over the rule with fewer
false alarms, from the satellite image, terrain and sun angle alone: unlike the teacher, it has no ERA5 and no station
data at inference. On stations no label, teacher or loss ever saw it reaches 0.762 at 0.264.

## Protocol

The rulings, with why and the cost if wrong, are in the design. In short:

- **Labels:** `labels_teacher.zarr`, the configured labels (`labels.mode: teacher`). The rule stages (`diagnose`,
  `experiment`, `teacher`) still study the fixed rule.
- **Scenes:** the 248 scenes of the training season whose night is in night folds 1–4. Night fold 5 is never trained
  on, and the test season is never read.
- **Inputs, 14 channels per pixel:** the 8 brightness temperatures; IR10.8 − IR3.9, IR10.8 − IR12.0 and
  IR10.8 − WV6.2; terrain height; solar zenith angle; and a trusted flag. Each is standardized over the trusted pixels
  of the 248 scenes. No latitude, longitude, time or ERA5.
- **Network:** a plain U-Net, depth 4, 16 channels at the top, 1.97 M weights (7.5 MB). Whole scenes, padded to
  256 × 464. Batch 4, AdamW at 1e-3 with weight decay 1e-4, cosine decay, 40 epochs. No augmentation and no early
  stopping.
- **Four loss settings:**
  - 1: binary cross-entropy against `fog_probability` / 250 ("soft");
  - 2: against `label` 0 / 1 ("hard");
  - 3 and 4: the soft loss plus 0.25 or 1.0 times the cross-entropy at the station cases of the training scenes.

  Untrusted, obscured and undefined pixels are left out of the loss, and so are station cases at such pixels; 49,139
  station points remain.
- **Cross-validation over the four night folds:** fold *k* trains on the other three folds and predicts the scenes of
  fold *k*. It is scored on the selection cases of fold *k*, with the full count; an untrusted or obscured case pixel
  counts as "no", as in the saved labels. p* is where the pooled FAR is highest without passing 0.28. The winner has
  the highest pooled POD.
- **Final model:** the winner's setting on all 248 scenes. Its labels are 1 where p ≥ p*, 0 below, 255 at untrusted
  pixels and 2 where the rule says obscured. There is **no ignore band**.
- **`fogseg evaluate`** scores the rule, the teacher store and the U-Net on the held-out cases once. It writes a record
  that blocks a rerun, refuses a held-out case table made from another fixed store, and is listed in
  `stations/held_out_openings.csv`.

## Cross-validation

| Setting | p* | Pooled POD | Pooled FAR | Pooled CSI | POD per fold 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| 1 soft | 0.44 | 0.837 | 0.280 | 0.631 | 0.817 / 0.797 / 0.832 / 0.892 |
| 2 hard | 0.90 | 0.827 | 0.283 | 0.623 | 0.784 / 0.774 / 0.856 / 0.880 |
| 3 soft + points 0.25 | 0.43 | 0.842 | 0.279 | 0.635 | 0.817 / 0.785 / 0.856 / 0.895 |
| **4 soft + points 1.0** | **0.39** | **0.848** | **0.278** | **0.639** | 0.822 / 0.788 / 0.860 / 0.905 |

- **The point loss helps a little, and more weight helps more:** setting 4 beats setting 1 by 0.01 POD pooled. In the
  first round the gain was 0.05; with the stronger teacher there is less for the raw station truth to add.
- **Hard targets do worst.** Setting 2 cannot reach a FAR of 0.28 on the grid; it falls back to p* 0.90 at FAR 0.283.
- **These scores lean optimistic and are not comparable with the teacher's CV** (0.854). p* is chosen on the rows the
  table scores. The teacher that made the labels was trained on the selection cases of every fold, including fold
  *k*'s. The table ranks the settings; the held-out table is the measurement.

![Training and test-fold loss per epoch for the four CV folds of setting 4](figures/unet_learning_curves.png)

The training loss includes the point term, while the test-fold loss is the pixel loss alone, so the two sit at
different levels. The test-fold loss falls slowly to about epoch 25 and is flat after, while the training loss keeps
falling: the last epochs fit the training nights more closely without a gain on new nights.

## Held-out cases

Scored once, by `fogseg evaluate` (`stations/unet_held_out.csv` and `.json`):

| Labels | Part | Cases | POD | FAR | CSI |
|---|---|---|---|---|---|
| rule (kept phase B rule) | all held-out | 25,590 | 0.500 | 0.271 | 0.422 |
| teacher store | all held-out | 25,590 | 0.873 | 0.293 | 0.641 |
| **U-Net** | **all held-out** | 25,590 | **0.837** | **0.267** | **0.641** |
| rule | unseen nights | 10,005 | 0.567 | 0.255 | 0.475 |
| teacher store | unseen nights | 10,005 | 0.936 | 0.289 | 0.678 |
| U-Net | unseen nights | 10,005 | 0.898 | 0.263 | 0.681 |
| rule | unseen stations | 13,029 | 0.410 | 0.289 | 0.352 |
| teacher store | unseen stations | 13,029 | 0.795 | 0.292 | 0.599 |
| U-Net | unseen stations | 13,029 | 0.762 | 0.264 | 0.598 |
| rule | both unseen | 2,556 | 0.576 | 0.287 | 0.467 |
| teacher store | both unseen | 2,556 | 0.907 | 0.321 | 0.635 |
| U-Net | both unseen | 2,556 | 0.873 | 0.307 | 0.630 |

Paired bootstrap over the night blocks, all held-out cases:

| U-Net against | POD gain (95 % interval) | FAR difference (95 % interval) |
|---|---|---|
| teacher store | −0.036 (−0.048 to −0.018) | −0.026 (−0.037 to −0.015) |
| rule | +0.337 (+0.253 to +0.455) | −0.004 (−0.048 to +0.012) |

The rule and teacher rows reproduce the phase B and phase C held-out rows exactly (0.500 / 0.271 and 0.873 / 0.293), so
the scoring is the same.

- **Against the rule** the U-Net gains 0.34 POD at a FAR that is not higher: it would pass the keep rule.
- **Against the teacher store** it trades 0.036 POD for 0.026 less FAR, both significant, and the same CSI (0.641).
  The teacher sees ERA5 and was fitted on the stations; the U-Net sees only the image. That it lands this close, with
  fewer false alarms, means most of what the teacher knows is visible in the satellite data.

### The teacher without its ignore band

The teacher store writes 255 within ±0.1 of its p* (0.25), which the full count scores as a miss. Decided at every
pixel at p* (`docs/notes/figures/unet_figures.py`; reported after the evaluation, not used for any choice, no interval):

| Part | U-Net POD / FAR | Teacher without its band POD / FAR | Teacher store POD / FAR |
|---|---|---|---|
| all held-out | 0.837 / 0.267 | 0.906 / 0.330 | 0.873 / 0.293 |
| unseen nights | 0.898 / 0.263 | 0.961 / 0.318 | 0.936 / 0.289 |
| unseen stations | 0.762 / 0.264 | 0.837 / 0.340 | 0.795 / 0.292 |
| both unseen | 0.873 / 0.307 | 0.942 / 0.352 | 0.907 / 0.321 |

Without its band the teacher finds more fog again, but at a FAR of 0.32 to 0.35, well above the 0.28 target. The U-Net
sits at a different point of the same trade-off: less POD, much less FAR.

## Example maps

The two scenes of unseen nights with the most station fog reports. The U-Net map is smoother than the teacher's, follows
the same decks, and has no hatched band.

![7 December 2023, 05:00 UTC: rule, teacher and U-Net labels with the station reports](figures/unet_example_20231207T0500.png)

![1 December 2023, 03:00 UTC: rule, teacher and U-Net labels with the station reports](figures/unet_example_20231201T0300.png)

## Caveats

- **The held-out cases are spent for choosing.** `stations/held_out_openings.csv` lists the openings of this round:
  the phase B winner, the teacher, and this evaluation, each preceded where needed by `validate --open-held-out` for
  the case table. Nothing was chosen after this look: setting, p* and epochs were fixed before it, and the band check
  above only reads it. The 2024-25 test season remains the clean test; it has not been opened.
- **What "unseen stations" means here.** No truth from those stations reached the teacher, the point loss or any
  choice. But the scenes of that part are training scenes: the U-Net was fitted on those images, with teacher targets
  at those pixels. Only the "both unseen" part (2,556 cases) is unseen in both images and stations.
- **Location without location inputs.** The U-Net has no latitude, longitude or time, but terrain height and the image
  itself carry geography, and the point loss used the selection stations on other nights.
- **One season, one model.** About 60 scenes per night fold. The CV folds spread by 0.12 POD, so one season's
  held-out score is a rough measure.
- **The width.** 16 top-level channels were chosen to fit the 4 GB GTX 1050 Ti of the first round. A wider net
  is compared on the cross-validation only, [below](#a-wider-u-net-on-colab).

## A wider U-Net on Colab

[`notebooks/03_train_unet_colab.ipynb`](../../notebooks/03_train_unet_colab.ipynb) trains the same protocol with
`unet.base_channels` 32 (7.85 M weights) or 48 (17.66 M weights). What has to be on Drive, and how to copy it, is in
[the README](../../README.md#training-a-wider-u-net-on-colab). Only the width changes. The second round ran the same
protocol locally instead, on the RTX 5060 Laptop GPU, in its own folder `runs/unet_base32`.

- **A wider model is compared on the CV over night folds 1–4 only**, as pooled POD at FAR ≤ 0.28, from `unet_cv.csv`.
  The notebook does not run `fogseg predict` or `fogseg evaluate`. A held-out score would be a fifth look at spent
  cases, unless the owner agrees to judge the wider model on the test season instead.
- **The test season stays closed.** Its case tables are never copied to Drive. The notebook stops if the Drive
  stations folder holds anything but the case table and the split file of 2023-24 with their `.json` records.
- **The local record is safe.** `fogseg train` refuses a stations folder with `unet_held_out.*`, so each run has its
  own stations folder, `runs/unet_base<width>/stations`, with copies of the four files and without that record. The
  stations folder of the 16-channel run is not touched.
- **Same inputs.** The notebook checks the sha256 of the four files and the creation time of the label store against
  the record of the 16-channel run before training.

**Result of the second round: 32 channels did not beat 16.** On the current teacher labels the winner is again the
same setting, with pooled POD 0.842 against 0.848 at FAR 0.279 against 0.278, so by the rule of the highest pooled POD
the 16-channel model stays. Width 48 has not been run.

| Top channels | Setting | p* | Pooled POD | Pooled FAR | Pooled CSI | POD per fold 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|
| 16 | 1 soft | 0.44 | 0.837 | 0.280 | 0.631 | 0.817 / 0.797 / 0.832 / 0.892 |
| 32 | 1 soft | 0.46 | 0.832 | 0.277 | 0.631 | 0.803 / 0.777 / 0.851 / 0.882 |
| 16 | 2 hard | 0.90 | 0.827 | 0.283 | 0.623 | 0.784 / 0.774 / 0.856 / 0.880 |
| 32 | 2 hard | 0.90 | 0.838 | 0.283 | 0.629 | 0.799 / 0.767 / 0.884 / 0.882 |
| 16 | 3 soft + points 0.25 | 0.43 | 0.842 | 0.279 | 0.635 | 0.817 / 0.785 / 0.856 / 0.895 |
| 32 | 3 soft + points 0.25 | 0.44 | 0.839 | 0.277 | 0.635 | 0.808 / 0.774 / 0.866 / 0.891 |
| **16** | **4 soft + points 1.0** | **0.39** | **0.848** | **0.278** | **0.639** | 0.822 / 0.788 / 0.860 / 0.905 |
| 32 | 4 soft + points 1.0 | 0.39 | 0.842 | 0.279 | 0.634 | 0.821 / 0.790 / 0.842 / 0.899 |

- **Four times the weights bought nothing measurable, again.** The two widths differ by 0.011 POD or less in every
  setting, in both directions: the wider net is ahead on the hard targets and behind on the other three. In the
  winning setting it is behind by 0.006 pooled, within 0.002 in three folds and 0.018 behind in the fourth.
- **The order of the settings is nearly the same**, and the point loss helps at both widths.
- **Each row is one training per fold**, now on the same GPU, but the run-to-run noise was still not measured, so a
  difference of 0.006 POD is not proof that the wider net is worse. It only shows no sign that it is better.
- **The held-out cases and the test season were not used.** The 32-channel `unet.pt` stays in `runs/unet_base32` and
  has not been applied to any held-out or test scene; `held_out_openings.csv` has no entry for it.

The training took 1 h 7 min on the RTX 5060 Laptop GPU (about 15.5 min per setting), against 1 h 57 min on the Colab
GPU in the first round, where 32 channels scored 0.807 against 0.821 for 16. MLflow experiment `fogseg-unet-colab` in
the local `mlflow.db`.

## Reproduce

```bash
pip install -e ".[model]"   # torch from the CUDA 12.8 index for an RTX 50-series card
fogseg train      # 31 min on an RTX 5060 Laptop GPU (about 7.5 min per setting, then the winner); ~4.5 h on CPU
fogseg predict    # predictions_unet.zarr for the 304 scenes of 2023-24
fogseg validate --season 2023-24 --labels fixed --open-held-out   # the held-out case table of the current rule
fogseg evaluate   # once; writes stations/unet_held_out.csv and .json
python docs/notes/figures/unet_figures.py --config configs/default.yaml   # these figures and the band check
mlflow ui --backend-store-uri sqlite:////mnt/d/fogseg-data/mlflow/mlflow.db
```

MLflow experiment `fogseg-unet`: the latest `train` run holds the 16 CV runs and the `final` run, which also holds the
held-out scores. An earlier `train` run on the CPU was stopped after 8 minutes, before it wrote anything; it is
marked as not finished.
