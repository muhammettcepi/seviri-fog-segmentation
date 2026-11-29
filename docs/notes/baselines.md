# Baselines from the literature

Methods from published work, rebuilt on this project's data and scored exactly as the rule, the teacher and the U-Net
are: the same night scenes, stations, pixel matching, fog truth, blocked folds and held-out cases. Numbers quoted from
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

## Reproduce

```bash
pip install -e ".[baselines]"                    # xgboost
fogseg baseline --name jahani                    # cross-validation on the selection cases, ~10 s
fogseg baseline --name jahani --held-out         # once; next to the rule, the teacher and the U-Net
```
