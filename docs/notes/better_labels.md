# Better fog labels from the station network

Phase A of [the design](../superpowers/specs/2026-10-31-better-labels-design.md): an evaluation protocol that can tell
a real gain from noise, cleaner matching between stations and pixels, an `obscured` label, the terrain and ERA5 data the
later phases need, and a diagnosis of the missed fog. Nothing here changes which pixels are labelled fog; phases B
(rule repair and time) and C (a station-trained teacher) do that and are scored against the baseline below.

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
FAR, 0.28 (`stations.matched_far`), and report the POD gain with a paired bootstrap over nights.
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

## What this means for phases B and C

- The target is the full-count POD at FAR 0.28 on the held-out cases: 0.45 now.
- The band and the texture causes (43 % of the misses) are what a better rule can reach. The low-BTD half is mostly
  partial cover, which only extra information (time, water vapour, ERA5, the stations themselves) can help with.
- Unseen stations score lower than unseen nights (POD 0.40 against 0.50) and have the most false fog (FAR 0.30 against
  0.26). The FAR rose from 0.25 when the redraw put 25 eastern stations into this part; there the satellite looks at
  a steeper angle, where false fog was already known to be more common. The station-trained teacher of phase C has to
  be judged on this part, since it is the one where fitting to the stations shows.

## Reproduce

```bash
fogseg label --overwrite                     # labels_fixed.zarr, now with the obscured class 2
fogseg stations --source metar               # re-parses the cached METARs into the new columns
fogseg dem                                   # dem_ceu.zarr, ~3 min, 405 GLO-90 tiles from AWS
fogseg era5                                  # era5_ceu.zarr, needs ~/.cdsapirc
fogseg split                                 # stations/splits_2023-24.csv, once (--overwrite redraws it)
fogseg validate --season 2023-24             # selection cases and scores, with folds and strata
fogseg validate --season 2023-24 --open-held-out   # the held-out cases too: once per phase, logged
fogseg diagnose                              # stations/diagnosis_2023-24.csv, selection cases only
```
