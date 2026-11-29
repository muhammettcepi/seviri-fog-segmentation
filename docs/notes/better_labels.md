# Better fog labels from the station network

Phases A, B and C of [the design](../superpowers/specs/2026-10-31-better-labels-design.md). Phase A built an evaluation
protocol that can tell a real gain from noise, cleaner matching between stations and pixels, an `obscured` label, the
terrain and ERA5 data the later phases need, and a diagnosis of the missed fog. Phase B tried ten repairs of the label
rule against that protocol ([below](#phase-b-rule-repair-and-time)); none passed the keep rule, so the labels are still
the fixed 4.0 K baseline. Phase C trained a teacher on the station truth
([below](#phase-c-station-trained-teacher)): it finds far more fog, but the FAR clause of the keep rule stopped it, so
the configured labels stay as they were.

Everything is measured on the 2023-24 training season. The 2024-25 test season was not opened.

## Protocol

`fogseg split` writes `stations/splits_2023-24.csv` once:

- **Night blocks:** 14-day blocks of the season's nights, dealt to folds 1–5 in turn (block *i* → fold *i* mod 5 + 1),
  so every fold holds early and late winter.
- **Station cells:** absolute 2° × 2° squares (cell `c4_25` is 8–10° E, 50–52° N) covering the whole pixel grid, which
  reaches 1.5–27.6° E and 42.5–56.2° N, wider than the 2–20° E region bbox it was cropped with. The 112 cells are dealt
  to folds 1–5 in a random order fixed by `stations.seed`; 4 of the 32 cells east of 20° E are held out, which puts
  25 eastern stations (7,420 cases) in the held-out set.
- **Held-out:** every case whose night or station is in fold 5, 33 % of the cases. From now on nothing is chosen on
  it, and each phase opens it once, for its one winner. It is reported in three parts: unseen nights only, unseen
  stations only, both.
- **Selection:** nights and stations both in folds 1–4. Every threshold and variant of phases B and C is chosen here,
  with a blocked four-fold cross-validation. `fogseg tune` and `fogseg diagnose` read only these cases and refuse to
  run without the split file.

The code holds to this:

- `fogseg split` records what it drew the folds with (season, `n_folds`, `night_block_days`, `station_cell_deg`,
  `seed`) in `splits_2023-24.json`. Every reader refuses a split whose record differs from the config, since other
  cases would then be held out.
- `fogseg validate` leaves the held-out cases out of its tables. `--open-held-out` scores them too: it writes
  `*_with_held_out.csv` and adds a line to `held_out_openings.csv`, so every opening is on record.
- `validate` records the inputs of its case table (label store, split file, observation tables) in
  `cases_<mode>_<season>.json`, and `diagnose` refuses a case table whose inputs have changed since.

**The split was redrawn on 22 November 2026.** The first version built its cells from the region bbox and pushed
every station east of 20° E into the 18–20° E column, whose six cells all drew folds 2–4: no eastern station was ever
held out by station, and folds 2 and 4 were larger. The baseline table and the first causes of the misses below are
from the redrawn split, and so is the comparison of the low-BTD misses. Against the first split, the held-out
full-count POD moved from 0.43 to 0.45 and the FAR from 0.25 to 0.28; the unseen-stations FAR rose most, from 0.25 to
0.30.

One caveat: the baseline's 4.0 K was chosen in PR #5 on all 2023-24 cases, before the split existed, so the held-out
cases have seen that choice. This favours the baseline, which makes a later gain over it harder to show, not easier.

The main score is the **full count**: label `1` is "fog", and `0`, `2` and `255` are all "no fog". An ignored pixel
under a fog report is then a miss, which the old decided-only count did not see. Phases B and C compare at the same
FAR, 0.28 (`stations.matched_far`), and report the POD gain with a paired bootstrap over the 14-day night blocks.
Why ignored pixels are left out of training and scored this way, with the literature: [`references_masked_loss.md`](references_masked_loss.md).

## Matching fixes

These change how a station finds its pixel. They move the baseline and every later variant alike, so they are not label
progress.

- **Parallax:** a station now looks up the pixel where a cloud top 500 m above the station appears from the satellite
  at 0° E: about 1 km north, slightly east, of the station at 50° N (0.96 km north, 0.19 km east at Frankfurt), 1.5 km
  at Lviv. That is a fifth of a pixel or less.
- **Terrain:** `elevation_diff_m` is the station elevation minus the mean Copernicus GLO-90 elevation of its pixel.
- **New METAR columns**, re-parsed from the cached reports: `auto` (an automatic station), `ceiling_amount` (`BKN`,
  `OVC` or `VV` of the lowest ceiling) and `shallow_fog` (`MIFG` or `BCFG`).

The parallax shift barely moves the scores: POD 0.504, FAR 0.278, CSI 0.422 against 0.50, 0.28 and 0.42 before. The
shift is a fraction of a pixel.

## Baseline: fixed 4.0 K

The rule of PR #5, re-scored with this protocol. Visible cases only (the pixel passes the warm-top and cirrus tests),
one case per pixel and scene; 95 % intervals from a bootstrap over nights. "Cases" is the full count; the decided-only
POD, FAR and CSI leave out the cases labelled `255`.

| Set | Cases | POD | FAR | CSI | Full-count POD | Full-count FAR | Full-count CSI |
|---|---|---|---|---|---|---|---|
| all | 76,486 | 0.50 | 0.28 | 0.42 | 0.40 (0.35–0.46) | 0.28 (0.24–0.32) | 0.35 |
| selection | 50,896 | 0.48 | 0.28 | 0.41 | 0.38 (0.32–0.44) | 0.28 (0.23–0.34) | 0.33 |
| **held-out** | 25,590 | 0.55 | 0.28 | 0.45 | **0.45 (0.38–0.51)** | **0.28 (0.23–0.33)** | 0.39 |
| held-out, unseen nights only | 10,005 | 0.58 | 0.26 | 0.48 | 0.50 (0.38–0.59) | 0.26 (0.19–0.32) | 0.43 |
| held-out, unseen stations only | 13,029 | 0.51 | 0.30 | 0.42 | 0.40 (0.34–0.45) | 0.30 (0.24–0.37) | 0.34 |
| held-out, both | 2,556 | 0.54 | 0.29 | 0.44 | 0.49 (0.33–0.60) | 0.29 (0.16–0.45) | 0.41 |

The held-out full-count POD interval is 0.13 wide. A later phase has to gain more than a few hundredths before the
paired interval clears zero; a smaller gain is reported but not claimed.

Counted with the hidden cases (fog under a pixel that fails the high-cloud tests, now label `2`), POD falls to 0.20:
51 % of the fog and low-stratus reports lie under such a pixel. No IR rule can see them, so the visible cases remain
the main score.

### Strata

Full-count scores per fixed stratum, all cases:

| Stratum | Group | Cases | POD | FAR |
|---|---|---|---|---|
| METAR station | automatic | 18,564 | 0.40 | 0.29 |
| | no `AUTO` group | 11,547 | 0.45 | 0.36 |
| Lowest ceiling (FLS by ceiling only) | `BKN` | 5,637 | 0.37 | – |
| | `OVC` | 3,891 | 0.52 | – |
| | `VV` | 495 | 0.46 | – |
| Shallow or patchy fog reported | `MIFG` / `BCFG` | 455 | 0.36 | 0.51 |
| Station minus pixel terrain | below −100 m | 2,756 | 0.30 | 0.32 |
| | −100 to 100 m | 53,164 | 0.41 | 0.28 |
| | 100 m and more | 2,046 | 0.36 | 0.19 |

- **Broken decks are missed more than overcast ones:** POD 0.37 for `BKN` against 0.52 for `OVC`. A broken deck fills
  part of a 3 km pixel, so its BTD and texture mix cloud and ground.
- **Valley stations** (more than 100 m below their pixel's mean terrain) score worst; the pixel averages the valley
  with the slopes around it. They are 5 % of the cases.
- **Shallow fog** is half false alarms by the full count; a fog layer a few metres deep is a poor match for a pixel
  label either way.

## Why visible fog is missed

`fogseg diagnose` on the selection cases, one case per pixel and scene as in the score table (12,968 misses). A miss
is a visible fog or low-stratus report whose pixel is not labelled `1`; its first cause, in this order:

| First cause | Rule | Share of misses |
|---|---|---|
| twilight | solar zenith angle 95° or less | 4 % |
| low BTD | BTD ≤ 3.5 K | **51 %** |
| band | BTD below 4.5 K, smooth top | 28 % |
| texture | 3 × 3 standard deviation of IR10.8 at least 1.5 K | 15 % |
| small blob or other | | 2 % |

Half of the misses have a BTD of 3.5 K or less, where clear ground sits. For those, the missed fog and the cloud-free
reports at the same BTD (selection cases, night) compare as follows:

| Variable | Missed fog, BTD ≤ 3.5 K | No fog, BTD ≤ 3.5 K |
|---|---|---|
| lowest ceiling `BKN` | 23 % | 8 % |
| lowest ceiling `OVC` | 11 % | 2 % |
| lowest ceiling `VV` | 3 % | 0 % |
| lowest ceiling unknown (SYNOP, or no ceiling) | 63 % | 90 % |
| fog at the same pixel in another slot of the night | 25 % | 11 % |
| IR10.8 − WV6.2, median (middle half) | 33 K (30–37) | 38 K (33–42) |
| ERA5 T2m − IR10.8, median (middle half) | 15 K (11–20) | 6 K (3–11) |
| station minus pixel terrain, median (10th–90th percentile) | 3 m (−21 to 50) | 2 m (−34 to 38) |

- **Partial cover dominates.** A low-BTD miss is nearly three times as likely as a cloud-free report to have a broken
  ceiling. These are decks that fill too little of the pixel to raise its BTD. A pixel rule cannot recover most of
  them; the teacher of phase C can at best learn their other signs.
- **Time helps.** A quarter of the low-BTD misses have fog at the same pixel in another slot of the same night,
  against a tenth of the cloud-free cases. This is the signal of phase B's time step.
- **The water-vapour contrast separates a little.** IR10.8 − WV6.2 is about 4.5 K smaller at the missed fog, but the
  middle halves overlap. It is a feature for the teacher, not a threshold.
- **ERA5 separates best.** At the missed fog, IR10.8 is about 15 K colder than the ERA5 2 m temperature; at the
  cloud-free reports, about 6 K. The middle halves barely touch (10.9–19.8 K against 3.2–11.4 K), while the
  10th–90th percentiles overlap widely (6–23 K against 2–19 K). A top that much colder than the surface air is a low cloud some
  distance above the ground rather than fog at the surface, which fits the broken ceilings above. ERA5 is hourly on a
  0.25° grid, so the difference also carries the inversion and the grid's smoothing; it is a teacher feature too.
- **Terrain is not the cause** of the low-BTD misses; the two terrain distributions are close.
- **The band** (28 %) is the 0.5 K ignore band and the BTD just above 4.0 K. Phase B's rule options (an emissivity
  index, a latitude-dependent threshold) aim at it; the first-cause shares cap what they can gain at about a quarter
  of the misses.

## Phase B: rule repair and time

`fogseg experiment --phase B` relabels the case nights of each variant at every threshold of its grid and scores it
with a blocked four-fold cross-validation on the selection cases: each fold picks the threshold whose full-count FAR is
highest without passing 0.28 on its training part, and is scored on its test part. The pooled row adds up the four
test parts. The case set is the same for every variant, so a variant that calls a case obscured gets "no" for it.

The label options are new settings in the `labels:` section; their code defaults give exactly the old labels. The
config now sets the kept winner (see below): `texture: none`, `fog_index: emissivity`, `emissivity_max: 0.81`.

| Option | Values |
|---|---|
| `texture` | `ir108_std3` (default), `btd_std3`, `ir108_mad5` (median deviation in 5 × 5), `blob` (median spread per fog patch), `none` |
| `fog_index` | `btd` (default), `emissivity`: the 3.9 µm pseudo-emissivity B(IR3.9) / B(IR10.8), turned into a BTD threshold per pixel |
| `split_window` | `fixed` (default), `kma`: IR10.8 − IR12.0 within ±1 K of −37.48 + 0.1329 · IR10.8 |
| `temporal_relax` | K, default 0: a near miss becomes fog if the same pixel is fog in the stored scene before or after and IR10.8 changed by less than 2 K |

### Cross-validation

These are the results on the redrawn split (22 November). Phase B first ran on the first split, where the winner was
variant 10 and was not kept (held-out POD gain +0.038, interval −0.004 to +0.069); that run is superseded, since part
of its selection cases are held out now.

| Variant | Threshold per fold | Pooled POD | Pooled FAR | Pooled CSI |
|---|---|---|---|---|
| 1 baseline | 4.00, 4.00, 4.25, 4.25 K | 0.35 | 0.27 | 0.31 |
| 2 texture `btd_std3` | same as 1 | 0.39 | 0.27 | 0.34 |
| 3 texture `ir108_mad5` | same as 1 | 0.39 | 0.27 | 0.34 |
| 4 texture `blob` | same as 1 | 0.39 | 0.27 | 0.34 |
| 5 texture `none` | same as 1 | 0.39 | 0.27 | 0.34 |
| 6 band 0.25 K | 4.25, 4.25, 4.50, 4.50 K | 0.35 | 0.27 | 0.31 |
| 7 emissivity | 0.82, 0.82, 0.81, 0.81 | 0.39 | 0.26 | 0.34 |
| 8 split window `kma` | 4.00, 4.25, 4.25, 4.75 K | 0.03 | 0.31 | 0.02 |
| **9 = 5 + 7** | 0.82, 0.82, 0.81, 0.81 | **0.43** | 0.27 | **0.37** |
| 10 = 9 + relax 0.5 K | 0.81, 0.81, 0.80, 0.80 | 0.42 | 0.26 | 0.36 |
| 10 = 9 + relax 1.0 K | 0.81, 0.81, 0.80, 0.80 | 0.43 | 0.27 | 0.37 |
| 10 = 9 + relax 1.5 K | 0.81, 0.81, 0.80, 0.80 | 0.43 | 0.28 | 0.37 |

89,384 scored selection cases. The baseline scores lower here than in the phase A table (0.38 on the selection cases)
because two folds had to raise the threshold to 4.25 K to keep the training FAR at 0.28; the phase A row is the
configured 4.0 K.

- **The smoothness test costs POD.** All four texture options gain about 0.04 at the same FAR, and dropping the test
  gains as much as any. At matched FAR the threshold, not the texture, keeps the false alarms down.
- **A narrower uncertainty band changes nothing.** With 0.25 K each fold picks a threshold 0.25 K higher and lands on
  the same POD and FAR.
- **The emissivity index helps** (+0.04 alone, at a slightly lower FAR): the same BTD is a weaker signal on a warm top,
  which a fixed BTD threshold ignores. Without the smoothness test the two gains add up to +0.08.
- **The KMA split window fails on SEVIRI as written.** On the first split's selection cases the median IR10.8 − IR12.0
  at the visible fog reports was +0.37 K (10–90 %: −0.12 to 1.06 K), while the KMA line expects −1.9 K at their median
  IR10.8 of 268 K; only 6 % lay within its ±1 K. Nearly all fog becomes obscured.
- **Time no longer helps.** Relaxing the threshold next to fog in the slot before or after does not beat variant 9 at
  any of 0.5, 1.0 or 1.5 K; on the first split 0.5 K had added 0.02.

The emissivity grid of the design, 0.80–1.00, ended too early on the first split: variants 9 and 10 found no threshold
within it that kept the FAR at 0.28 on every training part. The grid is now 0.70–1.00 (`stations.emissivity_grid`),
the same reach as the 7 K end of the BTD grid. Only the grid's range was changed, after reading the first split's
selection cases; some of those are held out on the redrawn split. The winner's threshold, 0.81, lies inside the old
grid, so the wider grid did not decide the result.

### Held-out comparison

`fogseg experiment --phase B --held-out` chose the winner's threshold at FAR 0.28 on all selection cases (emissivity
0.81) and scored it once against the configured rule, fixed 4.0 K, on the held-out cases. Full count; the POD and FAR
differences come from a paired bootstrap over the 11 night blocks of the held-out cases.

| Part | Cases | Baseline POD | Winner POD | Baseline FAR | Winner FAR | Baseline CSI | Winner CSI |
|---|---|---|---|---|---|---|---|
| **held-out** | 25,590 | 0.45 | **0.50** | 0.28 | **0.27** | 0.39 | **0.42** |
| unseen nights only | 10,005 | 0.50 | 0.57 | 0.26 | 0.26 | 0.42 | 0.47 |
| unseen stations only | 13,029 | 0.40 | 0.41 | 0.30 | 0.29 | 0.34 | 0.35 |
| both | 2,556 | 0.49 | 0.58 | 0.29 | 0.29 | 0.41 | 0.47 |

- POD gain **+0.047**, 95 % interval **+0.004 to +0.080**.
- FAR difference −0.007, 95 % interval −0.027 to +0.006.

The keep rule needs the POD-gain interval above zero and a FAR that is not higher. Both hold, so **the winner is
kept**: the labels are now made without the smoothness test and with the emissivity index at 0.81
(`labels.texture: none`, `labels.fog_index: emissivity`, `labels.emissivity_max: 0.81`). The lower end of the interval
is close to zero; the gain is real by the rule, but small. It sits mostly on unseen nights (+0.07) and barely on
unseen stations (+0.01).

The baseline rows repeat the phase A held-out table exactly, so the two phases score the same cases the same way.
`stations/held_out_openings.csv` lists this phase's two openings: `validate --open-held-out`, which wrote the held-out
case table and showed only the baseline already known from phase A, and the one held-out run for the winner.

With the new labels, `fogseg validate` gives on the selection cases POD 0.56, FAR 0.26 decided-only and POD 0.41,
FAR 0.26 by the full count (0.48, 0.28 and 0.38, 0.28 with the 4.0 K labels). `fogseg diagnose` and `fogseg tune`
refuse the new rule: their cause bands and grids are set for the BTD rule. The 4.0 K store is kept as
`processed/labels_fixed_btd4.zarr`.

## What phase B meant for phase C

- The target is the full-count POD at FAR 0.28 on the held-out cases: 0.50 with the kept phase B labels.
- A rule change bought +0.05. The low-BTD half of the misses is mostly partial cover, which only extra information
  (time, water vapour, ERA5, the stations themselves) can help with; the teacher should get the emissivity index and
  the neighbouring slots as inputs.
- Unseen stations score lower than unseen nights (POD 0.41 against 0.57), and phase B's rule barely moved them. The
  station-trained teacher of phase C has to be judged on that part, since it is the one where fitting to the stations
  shows.

## Phase C: station-trained teacher

`fogseg teacher` trains a per-pixel classifier on the station truth of the selection cases and scores it with the same
blocked four-fold cross-validation. The cases are the 50,896 scored selection cases, one per pixel and scene. A case
that lies in a night fold and a station fold is tested twice, as in phase B, so the pooled out-of-fold set has 89,384
rows. These are the results on the redrawn split; the first phase C run, on the first split and without ERA5, is
superseded.

**Features.** The groups `bt`, `differences`, `texture`, `geometry`, `terrain`, `time`, `rule` (the label of the kept
phase B rule) and `era5` (2 m temperature, skin temperature, dewpoint and snow depth at the pixel and hour). ERA5 was
missing in the first run; with `fogseg era5` done it is in.

**Models and threshold.** Eight settings: logistic regression on standardized features (C 0.1 and 1) and
`HistGradientBoostingClassifier` (learning rate 0.05 and 0.1, 15, 31 and 63 leaves). The out-of-fold probabilities are
calibrated with isotonic regression, and p* is the probability at which the out-of-fold full-count FAR is 0.28. Pixels
within `teacher.ignore_halfwidth` (0.1) of p* get 255 and count as misses.

### Cross-validation

| Setting | p* | Pooled POD | Pooled FAR | Pooled CSI |
|---|---|---|---|---|
| 1 logistic C 0.1 | 0.36 | 0.773 | 0.279 | 0.595 |
| 2 logistic C 1 | 0.38 | 0.770 | 0.278 | 0.594 |
| 3 hgb lr 0.05, 15 leaves | 0.29 | 0.843 | 0.274 | 0.640 |
| 4 hgb lr 0.05, 31 leaves | 0.27 | 0.851 | 0.276 | 0.642 |
| **5 hgb lr 0.05, 63 leaves** | **0.25** | **0.854** | **0.278** | **0.642** |
| 6 hgb lr 0.1, 15 leaves | 0.27 | 0.847 | 0.277 | 0.639 |
| 7 hgb lr 0.1, 31 leaves | 0.27 | 0.843 | 0.276 | 0.639 |
| 8 hgb lr 0.1, 63 leaves | 0.31 | 0.843 | 0.275 | 0.639 |

**These scores are not comparable with phase B's.** p* is chosen on the same out-of-fold rows the table scores, so they
lean optimistic; phase B matched the threshold on the training part of each fold. The table ranks the settings; the
held-out table below is the honest comparison.

- **Boosted trees beat logistic regression by about 0.07 to 0.08 POD** at the same FAR. Among the trees the settings
  are within 0.01; setting 5 is the winner.
- **ERA5 adds about 0.13 POD.** The same eight settings without the `era5` group (a separate run on a copy of the
  inputs) reach at best POD 0.723 at FAR 0.279, close to the first run's 0.696.

**Is the ERA5 gain the stations echoing themselves?** ERA5's 2 m fields are analysed with screen-level reports of
SYNOP stations, the same stations that give the truth. If ERA5 mostly echoed them, its gain would be largest at SYNOP
stations and fade away from them. On the out-of-fold predictions of both teachers (each case once, each teacher at its
own p*):

| Stations | Stations n | FLS reports | POD with ERA5 | POD without | Gain | FAR with | FAR without |
|---|---|---|---|---|---|---|---|
| SYNOP stations | 354 | 12,539 | 0.874 | 0.767 | +0.11 | 0.24 | 0.24 |
| METAR, SYNOP within 5 km | 101 | 4,155 | 0.861 | 0.671 | +0.19 | 0.31 | 0.30 |
| METAR, nearest SYNOP 5–25 km | 50 | 1,939 | 0.853 | 0.735 | +0.12 | 0.36 | 0.34 |
| METAR, nearest SYNOP 25 km or more | 53 | 2,232 | 0.853 | 0.741 | +0.11 | 0.36 | 0.34 |

The gain is the same at SYNOP stations and at airports 25 km or more from any SYNOP station, so it is mostly signal,
not echo. Two limits: whether ECMWF also assimilates METARs is not checked here, and 25 km is within one ERA5 cell.

### Local correction

The correction spreads the residuals truth − p at the selection stations of the same scene: Δ = Σ wᵢ rᵢ / (1 + Σ wᵢ)
with w = exp(−d / L) within 3 L, added to p and re-thresholded at p* (0.25). The residual uses the out-of-fold p. In the
cross-validation the feeding stations exclude the test fold's and the held-out station folds, and any station within 5 km
of the target.

| L | POD | FAR | CSI |
|---|---|---|---|
| none | 0.854 | 0.278 | 0.642 |
| 25 km | 0.866 | 0.272 | 0.654 |
| 50 km | 0.872 | 0.264 | 0.664 |
| **100 km (chosen)** | **0.873** | **0.262** | **0.666** |

100 km is the edge of the grid (25, 50, 100); the grid was not widened.

### Held-out comparison

`fogseg teacher --held-out` scored the winner (setting 5, p* 0.25) once on the held-out cases against the configured
rule, the kept phase B rule (emissivity 0.81), with the 100 km correction on the unseen-stations part. Full count;
intervals from a paired bootstrap over the night blocks.

| Labels | Part | POD | FAR | CSI | Cases |
|---|---|---|---|---|---|
| Rule, kept phase B rule | held-out | 0.500 | 0.271 | 0.422 | 25,590 |
| **Teacher** | **held-out** | **0.873** | **0.293** | **0.641** | 25,590 |
| Teacher | unseen nights | 0.936 | 0.289 | 0.678 | 10,005 |
| Teacher | unseen stations | 0.795 | 0.292 | 0.599 | 13,029 |
| Teacher | both unseen | 0.907 | 0.321 | 0.635 | 2,556 |
| Rule | unseen nights | 0.567 | 0.255 | 0.475 | 10,005 |
| Rule | unseen stations | 0.410 | 0.289 | 0.352 | 13,029 |
| Rule | both unseen | 0.576 | 0.287 | 0.467 | 2,556 |
| Corrected teacher | unseen stations | 0.799 | 0.283 | 0.607 | 13,029 |

- **Teacher against the rule:** POD gain **+0.373**, 95 % interval +0.298 to +0.475. FAR 0.293 against 0.271; the
  difference has an interval of −0.026 to +0.045.
- **Corrected teacher against teacher, unseen stations:** POD gain +0.004, 95 % interval −0.002 to +0.009. FAR 0.283
  against 0.292 (−0.026 to +0.004). Not kept; dense labels carry no correction.

**The keep rule says no, and the teacher is kept anyway, as a stated exception.** The rule needs the POD-gain interval
above zero, which it clears by far, and a held-out FAR that is not higher than the rule's. The teacher's FAR point
estimate is 0.022 higher, and also above the 0.28 target, but the difference is not significant. The owner judged that
the FAR clause, meant to stop a variant from buying POD with false alarms, was tripped by noise here: the teacher finds
75 % more of the fog, and on unseen stations, where fitting to known locations would show, it doubles the POD (0.41 to
0.80) at the same FAR (0.292 against 0.289). So `labels.mode` is `teacher`. This decision was taken after the held-out
result was known; the 2024-25 test season, scored once at the very end, is the independent check of it.
`labels_fixed.zarr` (the rule) stays as the fallback and benchmark.

`stations/held_out_openings.csv` lists the three openings of this round: `validate --open-held-out` (the held-out case
table), the phase B winner and this teacher.

### Dense labels

`fogseg label --mode teacher` writes `labels_teacher.zarr`: 608 scenes in 147 s. `label` is `0`, `1`, `2` or `255`:
untrusted pixels are `255` and obscured pixels `2` as in the rule, and `255` also marks the band of ±0.1 around
p* = 0.25. `fog_probability` is `uint8`, round(p × 250), and 255 where p is undefined. No correction is applied. Share
of all pixels:

| Store | 0 | 1 | 2 | 255 | Fog among decided |
|---|---|---|---|---|---|
| `labels_fixed_btd4` (4.0 K rule, phase A) | 0.301 | 0.151 | 0.394 | 0.154 | 0.334 |
| `labels_fixed` (kept phase B rule) | 0.293 | 0.156 | 0.394 | 0.156 | 0.347 |
| **`labels_teacher` (configured)** | 0.222 | 0.276 | 0.394 | 0.108 | **0.555** |

The teacher calls fog or low stratus on 55 % of the decided pixels, against 35 % for the rule. That is closer to how
often the stations report it under a visible pixel, and it is the largest change any phase made to the labels. The
obscured share is identical by construction.

## What this means next

- The configured labels are the teacher's: held-out POD 0.87 at FAR 0.29, against 0.50 at 0.27 for the rule.
- The rule stages (`diagnose`, `experiment`, `teacher`) always study the fixed rule: they read the case table and the
  store of `labels_fixed`, whatever `labels.mode` is, and refuse only the dynamic mode. With `mode: teacher` set,
  `fogseg validate --labels fixed` writes their case table. `fogseg diagnose` and `fogseg tune` still refuse any rule
  but the default.
- The correction's best length scale is the edge of its grid, and it adds nothing on the held-out set.
- A U-Net trained on `labels_teacher.zarr` learns from labels that find most of the visible fog; the 2024-25 season
  is the one independent test left.

## Reproduce

Phase A and B ran with the 4.0 K rule (`texture: ir108_std3`, `fog_index: btd`, `emissivity_max: null` in the
config), and phases B and C with `labels.mode: fixed`; the config now holds the kept rule and `mode: teacher`.

```bash
fogseg label --overwrite                     # labels_fixed.zarr, now with the obscured class 2
fogseg stations --source metar               # re-parses the cached METARs into the new columns
fogseg dem                                   # dem_ceu.zarr, ~3 min, 405 GLO-90 tiles from AWS
fogseg era5                                  # era5_ceu.zarr, needs ~/.cdsapirc
fogseg split                                 # stations/splits_2023-24.csv, once (--overwrite redraws it)
fogseg validate --season 2023-24             # selection cases and scores, with folds and strata
fogseg diagnose                              # stations/diagnosis_2023-24.csv, selection cases only
fogseg experiment --phase B                  # stations/experiment_B.csv, ~8 min, selection cases only
fogseg validate --season 2023-24 --open-held-out   # the held-out case table; logged in held_out_openings.csv
fogseg experiment --phase B --held-out       # stations/experiment_B_held_out.csv and .json, once per phase
fogseg label --mode fixed --overwrite        # labels_fixed.zarr with the kept phase B rule
fogseg teacher                               # phase C (mode fixed): cross-validation, correction, teacher.joblib
fogseg teacher --held-out                    # the teacher against the rule on the held-out cases, once
fogseg label --mode teacher                  # labels_teacher.zarr, the configured labels, 608 scenes in ~2.5 min
```
