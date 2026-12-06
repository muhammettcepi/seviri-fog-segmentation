# Baselines from the literature

Methods from published work, rebuilt (Jahani) or run unchanged (FogPy) on this project's data and scored exactly as
the rule, the teacher and the U-Net are: the same night scenes, stations, pixel matching, fog truth, blocked folds and held-out cases. Numbers quoted from
other papers are not comparable with these tables (other seasons, daytime scenes, other shares of fog); a method run on
the same cases is.

Everything is measured on the 2023-24 training season. The 2024-25 test season was not opened.

## Jahani et al. (2025)

Jahani, B., Karalus, S., Fuchs, J., Zech, T., Zara, M., Cermak, J. (2025): Algorithm for continual monitoring of fog
based on geostationary satellite imagery. *Atmos. Meas. Tech.* 18, 1927–1941,
<https://amt.copernicus.org/articles/18/1927/2025/>.

**Their method.** XGBoost (learning rate 0.3, depth 5, 100 trees, min child weight 1, alpha 0, lambda 1) on eight SEVIRI
inputs: BT12.0, BT8.7 − BT12.0, BT10.8 − BT12.0 and BT12.0 − BT13.4, each with its standard deviation in a 3 × 3
window. The 3.9 µm band is left out on purpose, so the same model runs by day and by night. Trained on METAR truth over
Europe (visibility below 1 km, or a cloud base below 1 km with more than 5 oktas), with three classes: FLS, other
cloud, clear. Validated by **day only**: their labels for "other cloud" need solar channels, and the paper states that
its accuracy at night was not evaluated. Reported: POD 0.82, FAR 0.31, CSI 0.60 on held-out winters; fog was about 4 %
of their cases.

**Here.** `fogseg baseline --name jahani` trains the same model with the same setting and inputs on the selection
cases of the night scenes, with the teacher's blocked folds and isotonic calibration. Two differences: the truth has
two classes (FLS or not), since the third needs daytime channels; and the scenes are night scenes. It is scored at its
own decision (raw p ≥ 0.5) and at the calibrated probability matched to FAR 0.28, as every method here is. Fog is
41 % of the held-out cases.

### Cross-validation (selection cases)

| Method | Threshold | Pooled POD | Pooled FAR | Pooled CSI | POD per fold 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| Jahani-style, matched FAR | p* 0.64 | 0.462 | 0.275 | 0.393 | 0.456 / 0.466 / 0.457 / 0.471 |
| Jahani-style, own decision | p ≥ 0.5 | 0.674 | 0.325 | 0.509 | 0.637 / 0.664 / 0.695 / 0.696 |

For reference, in the same cross-validation: the phase B rule winner 0.434, the teacher without ERA5 0.723, the
teacher with ERA5 0.854 and the U-Net 0.848, all at FAR about 0.28 ([better_labels.md](better_labels.md),
[unet.md](unet.md)).

### Held-out cases

Scored once by `fogseg baseline --name jahani --held-out`, next to the rule, the teacher and the U-Net
(`stations/baseline_jahani_held_out.csv` and `.json`; listed in `stations/held_out_openings.csv`). Full count; nothing
was chosen after this look.

| Labels | All held-out POD / FAR / CSI | Unseen nights | Unseen stations | Both unseen |
|---|---|---|---|---|
| Rule (kept phase B rule) | 0.500 / 0.271 / 0.422 | 0.567 / 0.255 | 0.410 / 0.289 | 0.576 / 0.287 |
| **Jahani-style, matched FAR** | **0.546 / 0.268 / 0.455** | 0.598 / 0.262 | 0.478 / 0.266 | 0.587 / 0.305 |
| Jahani-style, own decision | 0.750 / 0.335 / 0.545 | 0.811 / 0.321 | 0.673 / 0.341 | 0.792 / 0.379 |
| Teacher (with ERA5) | 0.873 / 0.293 / 0.641 | 0.936 / 0.289 | 0.795 / 0.292 | 0.907 / 0.321 |
| **U-Net** | **0.837 / 0.267 / 0.641** | 0.898 / 0.263 | 0.762 / 0.264 | 0.873 / 0.307 |

25,590 cases (10,005, 13,029 and 2,556 in the parts). Paired bootstrap over the night blocks, all held-out cases:

| Candidate against reference | POD gain (95 % interval) | FAR, candidate against reference (difference interval) |
|---|---|---|
| Jahani-style against the rule | +0.045 (−0.001 to +0.106) | 0.268 against 0.271 (−0.037 to +0.014) |
| U-Net against Jahani-style | **+0.292 (+0.243 to +0.354)** | 0.267 against 0.268 (−0.042 to +0.025) |
| Teacher against Jahani-style | +0.328 (+0.283 to +0.376) | 0.293 against 0.268 (−0.023 to +0.058) |

- **At the same false alarms, the U-Net finds 0.29 more of the night fog than Jahani's model**, 84 % against 55 %,
  and the gain is far outside the noise. On unseen stations it is 0.76 against 0.48.
- **Jahani's model is barely better than the rule at night:** +0.045, with an interval that touches zero.
- **At its own decision it finds more fog (0.75) at a much higher FAR (0.34),** a worse trade-off than the U-Net's
  0.84 at 0.27.
- **Why.** The model gives up the 3.9 µm band to work by day and night alike, and at night the 3.9 µm signal
  (BT10.8 − BT3.9) is the strongest fog signal there is. A gradient-boosted model of the same kind with that band, the
  teacher without ERA5, reaches 0.72 in the cross-validation against Jahani's 0.46.

### Caveats

- This is a rebuild from the paper's description, not the authors' trained model or code. The inputs, the model and
  its setting are the paper's; the training data, the two-class truth and the night scenes are this project's.
- Like every method here, it is scored with the full count: an untrusted pixel under a fog report is a miss.
- The held-out cases have been looked at before (the openings log lists each look). This one chose nothing; the
  2024-25 test season remains the clean test for every method together.

### Is the comparison fair? Three checks on the selection cases

Three objections a reader can raise: Jahani's setting was tuned on their data, not ours, while ours were chosen by
cross-validation here; the gap might be only the missing 3.9 µm band; and one FAR of 0.28 is a single operating
point. `fogseg baseline-study` checks all three on the selection cases only. It opens nothing held out and changes no
saved model (`stations/baseline_study_cv.csv`, `_curves.csv`, `_config.json`).

**1. Tuning.** 18 XGBoost settings on Jahani's inputs (learning rate 0.05 / 0.1 / 0.3, depth 3 / 5 / 7, 100 / 300
trees), cross-validated and chosen exactly as the teacher's settings were: the highest pooled POD at the matched FAR.
The paper's setting is number 1, so a tie would keep it.

| Inputs | Setting | Pooled POD | Pooled FAR |
|---|---|---|---|
| Jahani's eight | paper: lr 0.3, depth 5, 100 trees | 0.462 | 0.275 |
| Jahani's eight | **tuned: lr 0.1, depth 3, 300 trees** | **0.525** | 0.280 |
| Jahani's eight | range over all 18 settings | 0.336 to 0.525 | 0.264 to 0.280 |

The tuned setting gains 0.06 at the matched FAR. Part of that, and much of the spread over the grid, comes from how
the matched point is found: the calibrated probabilities come in steps, and one step of p* (0.01) can move the
matched POD by 0.05. The curves below, which use every threshold, put the tuned setting only 0.02 above the paper's
at FAR 0.28 (0.538 against 0.518), with the same best CSI (0.555 against 0.553). **Tuning helps Jahani's model a
little; it does not close the gap.**

**2. The 3.9 µm band.** The same model on Jahani's inputs plus BT10.8 − BT3.9 and its 3 × 3 standard deviation:

| Inputs | Setting | Pooled POD | Pooled FAR |
|---|---|---|---|
| Jahani's eight + 3.9 µm | paper | 0.563 | 0.275 |
| Jahani's eight + 3.9 µm | tuned | **0.608** | 0.280 |
| for reference: teacher without ERA5 | its own CV | 0.723 | ≈ 0.28 |
| for reference: teacher / U-Net | their own CV | 0.854 / 0.848 | ≈ 0.28 |

The 3.9 µm band adds 0.08 to 0.10, and with tuning 0.15 over the paper's setting: a quarter to a third of the gap
between Jahani's model (0.46) and the U-Net (0.85). The rest comes from what else the teacher and the U-Net use: the other band differences, ERA5, terrain,
the viewing geometry and, for the U-Net, the spatial context.

**3. Curves over every threshold.** Each method is scored once per selection case (50,896), with its mean
out-of-fold probability (the teacher's `p_oof`, the U-Net's saved out-of-fold `p`, and the same for the three Jahani
models), full count. The pooled numbers above count a case that is in two test parts twice, so the two differ a
little.

![Performance diagram: POD against success ratio on the selection cases](../figures/performance_diagram_2023-24.png)

| Method | POD at FAR ≤ 0.28 | Best CSI (POD, FAR there) |
|---|---|---|
| Rule (phase B), one point | 0.410 at 0.256 | 0.359 |
| Jahani-style, paper setting | 0.518 | 0.553 (0.831, 0.376) |
| Jahani-style, tuned | 0.538 | 0.555 (0.834, 0.376) |
| Jahani inputs + 3.9 µm, tuned | 0.616 | 0.575 (0.839, 0.354) |
| Teacher | 0.865 | 0.649 (0.840, 0.259) |
| U-Net | 0.848 | 0.640 (0.838, 0.270) |
| FogPy, any shift | none (lowest FAR 0.457) | 0.411 (0.968, 0.584) |

The teacher's and the U-Net's curves lie above all the Jahani curves along the whole range: at every FAR they find
more fog. **The ranking does not depend on choosing FAR 0.28.** Jahani's model is at its best (CSI 0.55) only at a
FAR of 0.38. The teacher and the U-Net reach CSI 0.64 to 0.65 at FAR 0.26 to 0.27.

**What stays unequal.** The methods do not see the same information: by design, Jahani's model uses no 3.9 µm band,
no weather data and no terrain. The comparison is between methods as published and as used at night, not between
model types on equal inputs. Check 2 measures how much the 3.9 µm band alone is worth. Proposed for the 2024-25 test
season: score the paper setting (the saved model) next to every other method, with the tuned setting beside it as a
check.

## FogPy (night scheme of Cermak & Bendix 2007)

FogPy: <https://github.com/pytroll/fogpy>, commit 4883d21 (June 2021, after release 1.2.0), GPL-3.0. Its night
algorithm implements Cermak, J., Bendix, J. (2007): Dynamical nighttime fog/low stratus detection based on Meteosat
SEVIRI data: a feasibility study. *Pure Appl. Geophys.* 164, 1179–1192, doi:10.1007/s00024-007-0213-8.

**Their method.** Fog/low stratus where BT10.8 − BT3.9 is above a threshold taken from the scene itself. The scene is
cut into bands of solar zenith angle, each wide enough to hold 500 pixels. In each band the threshold is the valley
of the BT10.8 − BT3.9 histogram (or, without one, the point where the histogram's slope turns). A straight line over the
angle smooths the band thresholds. There are no trained parameters and no station data; the method is meant to work
on any night scene.

**Here.** [`scripts/fogpy_night.py`](../../scripts/fogpy_night.py) calls FogPy's own class
`NightFogLowStratusAlgorithm` with what its satpy compositor `fls_night` passes: the 3.9 and 10.8 µm channels (NaN
masked), latitude, longitude, the scene time and the solar zenith angle from pyorbital at that time. The scenes are the
dataset's cropped night scenes of 2023-24 (304 scenes, none failed). It stores the margin, BT10.8 − BT3.9 minus FogPy's
threshold, in K. FogPy's own decision is margin ≥ 0, and the script checks that this agrees with FogPy's mask on
every pixel. `fogseg baseline --name fogpy` scores the margin on the same cases, with untrusted pixels counted as
misses, as for every method.

FogPy's last release predates NumPy 2, so it has its own environment, and the script adds four small shims. Two
modules FogPy imports but the night scheme never uses are stubbed (trollbufr, its station-report reader, which no
longer builds; OpenCV, used only by its cloud-motion filter). Two renamed calls are mapped to their current names
(`np.alen`, `matplotlib.cm.get_cmap`). The algorithm itself is unchanged.

**Direction.** On the selection cases the share of fog reports rises steadily with the margin, from 40 % below −2 K
to 50 % above +4 K, so margin ≥ 0 is FogPy's fog side, as its code says (its confidence rises with the margin).

### Cross-validation (selection cases)

| Method | Threshold | Pooled POD | Pooled FAR | Pooled CSI | POD per fold 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| FogPy, own decision | margin ≥ 0 | 0.723 | 0.538 | 0.392 | 0.730 / 0.714 / 0.718 / 0.729 |
| FogPy, threshold raised 8 K | margin ≥ 8 K | 0.062 | 0.467 | 0.059 | 0.071 / 0.063 / 0.039 / 0.075 |

**No shift of FogPy's threshold reaches FAR 0.28.** The search runs from −4 to +8 K in steps of 0.05 K. Even the
pixels furthest above FogPy's threshold are only about half fog, so its FAR stays between about 0.47 and 0.57
wherever the threshold is put. There is no matched-FAR point to compare at. FogPy is therefore compared at its own
decision; its FAR is reported next to it, and the 8 K row only shows the lowest FAR it can reach.

### Held-out cases

Scored once by `fogseg baseline --name fogpy --held-out` (`stations/baseline_fogpy_held_out.csv` and `.json`; listed
in `stations/held_out_openings.csv`). Full count; nothing was chosen after this look.

| Labels | All held-out POD / FAR / CSI | Unseen nights | Unseen stations | Both unseen |
|---|---|---|---|---|
| Rule (kept phase B rule) | 0.500 / 0.271 / 0.422 | 0.567 / 0.255 | 0.410 / 0.289 | 0.576 / 0.287 |
| Jahani-style, matched FAR | 0.546 / 0.268 / 0.455 | 0.598 / 0.262 | 0.478 / 0.266 | 0.587 / 0.305 |
| **FogPy, own decision** | **0.724 / 0.520 / 0.406** | 0.731 / 0.410 | 0.718 / 0.601 | 0.718 / 0.540 |
| Teacher (with ERA5) | 0.873 / 0.293 / 0.641 | 0.936 / 0.289 | 0.795 / 0.292 | 0.907 / 0.321 |
| **U-Net** | **0.837 / 0.267 / 0.641** | 0.898 / 0.263 | 0.762 / 0.264 | 0.873 / 0.307 |

The Jahani row is from its own held-out run on the same 25,590 cases. Paired bootstrap over the night blocks, all
held-out cases:

| Candidate against reference | POD gain (95 % interval) | FAR, candidate against reference (difference interval) |
|---|---|---|
| FogPy against the rule | +0.224 (+0.123 to +0.354) | 0.520 against 0.271 (+0.190 to +0.328) |
| U-Net against FogPy | **+0.113 (+0.019 to +0.152)** | **0.267 against 0.520 (−0.362 to −0.181)** |
| Teacher against FogPy | +0.149 (+0.054 to +0.191) | 0.293 against 0.520 (−0.338 to −0.151) |

- **The U-Net is better than FogPy on both counts at once:** it finds 0.11 more of the fog and its FAR is 0.25 lower.
  Both intervals exclude zero, so no choice of threshold is needed to rank them.
- **FogPy finds more fog than the rule (0.72 against 0.50) but at almost twice the FAR (0.52 against 0.27).** It
  calls 42 % of all night pixels fog/low stratus on average. Its CSI (0.41) is about the rule's (0.42).
- **On unseen stations its FAR is 0.60, against 0.41 on unseen nights.** Not examined further; a likely reason is
  that the threshold comes from each scene's histogram, which is the same for every station of a scene, so stations
  in regions that differ from the scene as a whole are thresholded badly.

### Caveats

- FogPy's documentation describes the zenith angle as the satellite's; its compositor passes the solar one. This
  follows the compositor, which is how `fls_night` is run in practice.
- The histograms are those of the cropped region (43–55° N, 2–20° E), as for a satpy scene loaded on that area. On a
  larger area the bands and their thresholds would differ.
- FogPy's day scheme, with its cloud-top-height and microphysics filters, is not part of this comparison: the
  scenes are night scenes, and its night product is the BT10.8 − BT3.9 test alone.

## Reproduce

```bash
pip install -e ".[baselines]"                    # xgboost
fogseg baseline --name jahani                    # cross-validation on the selection cases, ~10 s
fogseg baseline --name jahani --held-out         # once; next to the rule, the teacher and the U-Net

# FogPy in its own environment (see the docstring of scripts/fogpy_night.py), ~30 s for 304 scenes
~/.venvs/fogpy/bin/python scripts/fogpy_night.py --config configs/local.yaml
fogseg baseline --name fogpy                     # cross-validation of its margin on the selection cases
fogseg baseline --name fogpy --held-out          # once; at its own decision when no shift reaches the FAR

# Fairness checks on the selection cases only, ~1 min: tuning, the 3.9 um band, POD-FAR curves
fogseg baseline-study --figure docs/figures/performance_diagram_2023-24.png
```
