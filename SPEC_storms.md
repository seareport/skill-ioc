# Storm-event skill: specification

Status: draft, not implemented.

## Context and findings

- **Storm catalogue does not overlap the model runs.** `../auto_reports/auto_reports/_storms.py` (`STORMS`) covers 2022–2024, with a single 2021 entry. The model runs cover 2019-11 → 2020-12: `r1201-elev` ends 2020-09-26, `r1205-elev` ends 2020-05-03, `100` ends 2020-12-26. 2020 events must be added (see §4), otherwise every event stays unnamed.
- **Event counts per station.** Obs TWL over the default window (2020-01-08 → 2020-09-30), 72 h declustering, quantiles q90 / q95 / q99:

  | station | q90 | q95 | q99 |
  |---|---|---|---|
  | cuxh_flt | 17 | 22 | 7 |
  | abas_rad | 19 | 22 | 11 |
  | ajac_rad | 12 | 14 | 10 |
  | alme_rad | 12 | 16 | 12 |

  Per-station R1/R3 are usable. Contingency scores built from about 10 events are noisy, so regional pooling (§5) is required.
- **q00 storm metrics are redundant.** At `quantile=0` the POT threshold is the series minimum, so pyextremes returns a single cluster: `R1_q00 = R3_q00 = error_q00`.
- **`n_extremes` is lost.** `compute_full_stats` computes it, but `stats_to_xarray` drops it.
- **`match_extremes` has three limits.** It only matches from obs to sim, so false alarms are never counted. Its ±`cluster/2` window (36 h) can contain about 3 semidiurnal high waters. Its `tdiff` output is never exported.
- **`assess` cannot run on a subset.** The docstring documents `--stations` / `--stations-file`, but neither exists, and the body always runs `default_stations()`.

## Data flow

```
assess (per station, heavy)  ── stats.zarr (schema v2: §1–3)
                             └─ events/<station>.parquet (per-event rows, §3)
storms (post-processing, light) ── events.parquet (with ocean, event_id, storm name; §4)
                                ├─ regional.parquet, paired.parquet (§5)
                                └─ html/events/<event_id>.html
dashboard ── new "Storms" tab reads stats.zarr + the three parquets
```

§1–3 change the store schema and need one full regeneration. §4–5 are post-processing only.

## 1. Fix the existing storm metrics

### Constants

| name | value |
|---|---|
| `QUANTILES` | `(0.90, 0.95, 0.99)` |
| `STORM_WL_TYPES` | `("twl", "surge", "skew")` |
| `MIN_EVENTS` | `3` |
| `SCHEMA_VERSION` | `2` |

### Changes

- **Drop q00.**
- **No storm metrics on `tide`.** Peaks of a pure tide only measure spring tides. FES is only compared on `tide`, so it gets no storm metrics.
- **Match once.** Today `match_extremes` runs twice per (wl_type, source, quantile): once inside `get_stats`, once more for `n_extremes`. Run it once and compute the 9 seastats `STORM_METRICS_ALL` from the resulting table, using the same formulas as seastats.
- **New metrics,** with the usual `_qNN` suffix:
  - `tdiff_qNN`: mean timing error in hours, positive when the model is late.
  - `tdiff_abs_qNN`: mean absolute timing error in hours.
  - `R1_tdiff_qNN`: timing error of the largest event.
- **R3 rule:** R3 metrics are NaN when there are fewer than 3 events. Today seastats silently averages fewer than 3.
- **New store variables** on a new `quantile` dimension:
  - `n_extremes(station, wl_type, source, quantile)`, integer.
  - `threshold(station, wl_type, quantile)`: the obs POT threshold, in metres.
- **Mixed-store guard.** Set `ds.attrs["schema_version"] = 2`. `save_stats` refuses to upsert into a store with a different version, so v1 and v2 stations never share a store.
- **CLI:** add `--stations/-s` and `--stations-file` to `assess`, as the docstring already describes.
- **Dashboard:**
  - Map marker size scales with `n_extremes` when a storm metric is selected.
  - A "min events" slider (default `MIN_EVENTS`) masks stations below it.

### Checks

- On two stations, R1/R3/error from the single matching equal `seastats.get_stats` exactly.
- For `r1201-elev` at q99, `n_extremes` is close to the obs counts above. Small differences are allowed only where model and obs do not overlap.

## 2. Skew surge (`wl_type="skew"`)

### Definition

- **Reference tide:** predict the obs harmonic fit on a regular 5-min grid over the window. Use the fitted coefficients, not `obs_tide`, which inherits the obs gaps.
- **High waters:** `scipy.signal.find_peaks` on the predicted tide.
  - Form factor F = (K1+O1)/(M2+S2), from the obs constants.
  - Minimum peak distance: 0.6 × 12.42 h if F ≤ 3, 0.6 × 24.84 h if F > 3.
- **Tidal-cycle window for high water i:** from the midpoint with high water i−1 to the midpoint with high water i+1.
- **Obs skew surge:** maximum obs TWL in the window minus the predicted high water. NaN when obs coverage in the window is below `HW_COVERAGE = 0.9`.
- **Model skew surge:** uses the same windows (taken from the obs prediction).
  - Value: maximum model TWL in the window minus the maximum of the model's own harmonic prediction in that window. This matches the current `surge` definition.
  - Both series share the obs high-water timestamps, so they pair directly.
- **Datum:** skew surge is a difference within each series, so the gauge datum cancels. This removes the IOC arbitrary-datum problem.

### Storage

- `WL_TYPES = ("twl", "tide", "surge", "skew")`.
- General metrics and storm metrics are computed on the paired skew series, about 2 values per day.
- New station coordinates, used to filter out microtidal stations:
  - `form_factor`
  - `mean_tidal_range`: mean high water minus mean low water of the obs prediction.
- Microtidal stations still get skew surge, where it is close to the maximum residual.
- Diagnostic `hw_lag` = time of the TWL maximum minus the predicted high-water time. It goes on the per-event rows (§3), not into the metric cube.

### Station page

A fourth panel showing skew surge against time (obs as black dots, models as coloured markers), next to an obs-vs-model skew scatter.

### Checks

- Synthetic M2+S2 tide plus known surge pulses gives the known skew values.
- A tide-only series gives skew close to 0.
- Adding +1 m to the obs datum changes nothing.

## 3. Two-way event matching and contingency counts

### Definition

Applies per (station, wl_type ∈ `STORM_WL_TYPES`, source, quantile), on the aligned series from `sim_on_obs`.

- **Threshold:** u = obs quantile q, applied to both series. An event means exceeding a fixed level, which is the warning question.
- **Events:** obs events and model events are each found by POT at u, with `CLUSTER = 72` h declustering.
- **Matching:** obs events are taken by decreasing magnitude.
  - Each is paired with the nearest unused model event within `MATCH_WINDOW_H = 24` h; that is a **hit**.
  - Leftover obs events are **misses**; leftover model events are **false alarms**.
- **Edge and gap rule:** drop any event whose ±`MATCH_WINDOW_H` window is less than 90 % covered by the aligned index. Otherwise gaps and series edges produce fake misses.
- **No-event periods:** N = covered duration / `CLUSTER`, and correct negatives = max(N − H − M − F, 0). This is an approximation and is recorded in the store attributes.
- **Scores:**
  - POD = H/(H+M)
  - FAR = F/(H+F), SR = 1 − FAR
  - CSI = H/(H+M+F)
  - FBI = (H+F)/(H+M)
  - PSS (Peirce skill score) and ETS (equitable threat score)

### Storage

- **In the cube,** all with the `_qNN` suffix: `hits, misses, false_alarms, correct_neg, pod, far, csi, fbi, pss, ets`. Raw counts are kept so §5 can sum them.
- **Per-event rows** in `events/<station>.parquet`:
  - Columns: `station, wl_type, source, quantile, status ∈ {hit, miss, false_alarm}, t_obs, obs_peak, t_sim, sim_peak, error, tdiff, hw_lag`.
  - For misses, `sim_peak` is the model maximum within ±`MATCH_WINDOW_H` (the current `match_extremes` behaviour), so peak errors stay defined.
  - One file per station keeps the current upsert behaviour: re-running a station only replaces its own file.

### Interpretation

- On `twl`, the counts answer the warning question: did the model exceed the flood-relevant level?
- On `surge` and `skew`, they measure the model physics.

### Checks

- Synthetic pulses with injected misses and false alarms give exact H/M/F.
- The result does not depend on the order of the input events.

## 4. Event catalogue from `_storms.py`

### Catalogue

- **File:** `skill_ioc/storms.csv`, columns `ocean,name,date`, one row per date (multi-date storms get several rows).
  - Ported from `STORMS`; shipped as package data, not imported from auto_reports.
  - `ocean` values already match those of `_utils.assign_oceans()` (Atlantic NE, Mediterranean, …).
- **Fixes during the port:**
  - Atlantic South "27 Apr 22" is dated 2022-03-23.
  - "Fiurin" (Atlantic NE) and "Flurin" (Mediterranean) share 2023-03-14; probably a typo.
  - `2022-06-9` needs zero-padding.
  - Drop the unused `THRESHOLDS`, and drop the hardcoded `observed > 0.5` from `assign_storms`, which removes most Mediterranean events.

### Grouping station events into regional events

- **Signal:** obs-only peaks of `EVENT_WL_TYPE = "skew"` (fallback `surge`) at `EVENT_QUANTILE = 0.99`. This is independent of any model.
- **Clustering:** within each `ocean`, single-linkage clustering (`scipy.cluster.hierarchy`).
  - Scaled space-time distance: d = √((Δt / 24 h)² + (Δx / 1000 km)²).
  - Cut at d = 1. Both scales are constants.
- **Event id:** `"{ocean}|{date of the largest peak}"`.

### Naming

- An event takes the catalogue name from the same `ocean` whose day ±`STORM_MATCH_H = 48` h overlaps the event's time span.
- If several names match, the closest to the event peak wins; exact ties are joined as `"A/B"`.
- Events with no match are labelled `unnamed`.

### Linking per-event rows (§3) to events

- Each row gets the `event_id` of the nearest event peak at the same station within ±36 h.
- False alarms with no event become their own single-event group, needed for the resampling in §5.

### Finding 2020 events

`skill-ioc storms --list-events [--ocean …]` prints unnamed events ranked by n_stations × max obs peak, so 2020 rows can be added to `storms.csv`.

Expected candidates; dates must be checked against the data:
- Gloria, Ciara, Dennis, Jorge, Amphan, Isaias, Laura, Sally, Ianos, Maysak/Haishen.
- Alex (Oct 2020) is only covered by run `100`.

### Outputs

- **`events.parquet`:** all per-event rows plus `ocean, sector, event_id, storm, event_peak_time, n_stations`.
- **Event pages** `html/events/<event_id>.html`:
  - Map of the event's stations, coloured by peak error per model and sized by obs peak. Misses are crosses, false alarms triangles.
  - Peak-vs-peak scatter with 1:1 and ±20 % bands.
  - Summary table.
  - Links to station pages built for the event span ± 4 days. `station_page_name` includes the time window, so these never overwrite the `assess` pages.
- **Dashboard "Storms" tab:**
  - Ocean selector, then an event selector labelled `YYYY-MM-DD – Name (n stations)`, then the event-page content.
  - Timeline of obs peaks against time, coloured by event (as in `../auto_reports/test_storm_attrib.ipynb`).

## 5. Regional pooling, confidence intervals, paired model comparison

### Regions

- The `ocean` station coordinate (`_utils.assign_oceans()`), plus a `Global` group.
- Stations without an ocean are excluded and counted. They are stored as the string `"None"` after `astype(str)`.

### Pooled metrics per (ocean, wl_type, source, quantile)

- **Contingency:** sum H, M, F and correct negatives, then compute POD, SR, CSI, FBI, PSS, ETS. Pooling counts is more robust than averaging per-station scores.
- **Peak errors** on obs events (hits + misses):
  - bias, MAE, normalised MAE, median |error|
  - slope of model vs obs peaks (OLS through the origin)
  - median |tdiff|
- **Sample sizes:** `n_events`, `n_stations`, `n_clusters`.

### Confidence intervals

- **Resampling unit:** whole regional events (`event_id`), not station rows. One storm produces correlated errors at many stations, and resampling rows would make the intervals too narrow.
- **Settings:** `BOOTSTRAP_N = 1000`, fixed `BOOTSTRAP_SEED`, 95 % percentile intervals.
- **Computation:** every pooled metric is recomputed for each replicate, vectorised over index arrays.
- **Minimum sample:** values are flagged (greyed out) when `n_events < 10` or `n_clusters < 3`.

### Paired comparison of models A and B

- **Event set:** only obs events where both A and B have aligned data.
  - Reason: `r1205` stops in May, so unpaired regional numbers mix seasons (`r1201` includes the Aug–Sep tropical cyclone season). The paired test is the only fair comparison.
- **Statistic:** Δ = |error_A| − |error_B| per event. Report mean and median Δ, with event-level resampled intervals.
- **Significance:**
  - Wilcoxon signed-rank p-value, labelled indicative because events are not independent.
  - Exact McNemar test (`scipy.stats.binomtest` on the discordant pairs) for hit/miss differences.
- **Model pairs:** all source pairs by default, or `--pair A B`.

### Outputs

- `regional.parquet`: `ocean, wl_type, source, quantile, metric, value, lo, hi, n_events, n_stations, n_clusters, t_start, t_end`.
- `paired.parquet`: `ocean, wl_type, model_a, model_b, quantile, metric, delta, lo, hi, p_wilcoxon, p_mcnemar, n_pairs`.

### Plots (Storms tab)

- **Performance diagram** (Roebber 2009): SR on x, POD on y, with CSI contours and frequency-bias lines. One marker per (source, ocean) with interval whiskers, and a quantile selector.
- **Forest plot** of paired Δ per ocean.
- **Dot plot** of pooled peak MAE with intervals.

## Open decisions (default in brackets)

1. Where the two-way matching lives [prototype in `skill_ioc/_events.py`, move it into `seastats.storms` once stable].
2. Event threshold [obs quantile applied to both series; the alternative is each series' own quantile, which removes bias from detection].
3. `MATCH_WINDOW_H` [24 h].
4. Tide used for model skew surge [the model's own harmonic fit].
5. Event clustering scales [24 h / 1000 km].

## Rollout

1. **Order:** §1 + §2 + §3 together (one store schema change), then §4, then §5.
2. **Trial run:**
   ```
   skill-ioc assess -s cuxh_flt ajac_rad abas_rad --stats-store stats_v2.zarr
   ```
   Time it, then run the full set into `stats_v2.zarr`; this is run manually, not by the agent. Expect it to take somewhat longer than the current `assess`: skew surge and two-way matching add work, but the matching that currently runs twice now runs once.
3. **Post-processing:** `skill-ioc storms` reads only the parquets, so it should be fast.
4. **Tests** (pytest, none exist yet):
   - the synthetic cases in §2 and §3
   - equivalence with seastats (§1)
   - the tie rule for storm names (§4)
   - resampling is reproducible with the fixed seed (§5)
