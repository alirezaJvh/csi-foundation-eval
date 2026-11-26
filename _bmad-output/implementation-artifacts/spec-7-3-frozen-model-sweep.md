---
title: 'Frozen-model sweep'
type: 'feature'
created: '2026-11-26'
status: 'done'
baseline_commit: 'ab9bc5aa3f3039fb9f513dd69f1a23adb7724fe0'
route: 'dispatch'
review_loop_iteration: 0
context:
  - '{project-root}/_bmad-output/implementation-artifacts/epic-7-context.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The final table is spread over 16 experiment files and a store of ~6,800 runs, so nobody can regenerate it with one command, and WavesFM and Mantis have no runs beyond smoke tests.

**Approach:** Add `experiments/full_comparison.yaml`: a list-form sweep whose items are the classical, paper-reference and LWM grids already committed (so their run ids match the existing runs and resume skips them) plus new WavesFM and Mantis grids on the same cells. `csi-bench sweep … --device mps` then `csi-bench report` produces every (dataset, protocol) section.

## Boundaries & Constraints

**Always:**
- Cells: `tor_vergata` time_block `e31e1b7dd9b4` (r1, r2, mixed) + room_holdout `1e8688472a1f`, `c4faaf799ad5`; random_window `499148ef70db` reference rows (paper method, `role: reference`); Padova room_holdout `725a12be6b83`, `99d235eb2f0e`; Padova time_block; `csi_bench_hp` time_block `d6b97e4f25b3` (8 room sets).
- Classical, reference and LWM items are copied verbatim (same base fields and axes) from their committed files, so every expanded run id already exists in `runs/`. A test pins this: each such item's run ids ⊆ the run ids of the source file's expansion.
- WavesFM and Mantis use exactly the windows, strides, splits and room sets of the classical cells; `pooler: null`, `feature_selection: null`, `seeds: [0]`, `role: comparison`; no LWM rescale presets (they take amplitude).
- File header states: purpose, every item and its run count, total run count, new-run count, and estimated Mac time (`--device mps`), measured from timed foundation-model runs, not guessed.
- **Decision (2026-11-26): LWM = the full committed grids**: `lwm.yaml` (4,500) on `tor_vergata`, `padova_lwm.yaml` + `padova_lwm_long.yaml`, `csi_bench_hp_lwm.yaml`.
- **Decision (2026-11-26): Padova time_block uses both plans**: `b6010d87ce4d` (short windows, from `padova_classical_baseline.yaml`/`padova_lwm.yaml`) and `5cfd50d7d8ae` (long, from `padova_long_windows.yaml`/`padova_lwm_long.yaml`); two report sections.
- **Decision (2026-11-26): foundation-model variants**: heads logreg/mlp/svm × `ant2`/`ant4` (`ant2` only on `csi_bench_hp`) × {WavesFM `embedding` cls, patch_mean; Mantis `embedding: cls` with `channel_adapter` rand (`n_channels` default 8), mean}.
- **Decision (2026-11-26): add `csi-bench report --sweep <file>`**: keeps only rows whose run id is in that file's expansion; without it, behaviour is unchanged. An unreadable/invalid sweep file → exit 2 with the error, nothing printed.
- `report` output is unchanged in format: per section, the best variant per method on tuning-stage val macro-F1, test F1/acc with 95% intervals, published row in the reference table, one `csi-bench run runs/…/config.yaml` line per best row.

**Never:**
- No change to extractors, heads, splitters, committed plans or existing experiment files. No new plans. No `padova_sharp` / `padova_s1` cells (SHARP side study). No fine-tuning (Epic 8).

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Resume on populated store | `sweep full_comparison.yaml` | classical/reference/LWM runs reported as skipped; only WavesFM/Mantis execute | N/A |
| Fresh store | empty `runs/` | every run executes | per-run failures logged; sweep exits 1 |
| `report --sweep` | populated store with extra runs | only the sweep's run ids are reported | bad file → exit 2 |
| Rerun one row | its `csi-bench run runs/…/config.yaml` in a fresh store | same `run_id`, same metrics (atol 1e-9) | N/A |

</frozen-after-approval>

## Code Map

- `experiments/classical_cross_room.yaml`, `classical_baseline.yaml`, `paper_reproduction.yaml`, `lwm.yaml`, `padova_cross_room.yaml`, `padova_classical_baseline.yaml` / `padova_long_windows.yaml`, `padova_lwm.yaml` / `padova_lwm_long.yaml`, `csi_bench_hp_long_windows.yaml`, `csi_bench_hp_lwm.yaml` -- sources of the verbatim items; their header style (counts, stride rule, plan notes) is the model for the new header.
- `src/csi_bench/config/sweep.py:68` `expand_sweep` -- list-form `sweep:` (items unioned, deduped by run id); paired axes `"@name"`. Each list item overrides the shared base, so items whose base differs (dataset, preprocessing, pooler, extractors) must set those fields in the item.
- `src/csi_bench/config/experiment.py:465` -- run id excludes seeds and git commit; includes adapter `VERSION`, `WEIGHTS_REVISION`, `VENDOR_HASH`.
- `src/csi_bench/runner/report.py:320` `report()` -- gains `sweep_path=None`; filter `rows` by the expanded run ids (`expand_sweep` on the YAML, as `cli.py`'s sweep command loads it) before `shown`. `_best`/`_comparison`/`_section_key` unchanged. `runner/cli.py:152` -- add `--sweep` to the `report` parser and pass it through.
- `tests/test_sweep.py:156` `test_example_sweep_expands` -- pattern for a committed-file expansion test.
- `src/csi_bench/adapters/extractors/wavesfm/adapter.py:181`, `mantis.py` -- `Params` (embedding, channel_adapter, n_channels).
- Store (`runs/index.parquet`): all classical/LWM/reference cells above are `done`; no WavesFM/Mantis runs.

## Tasks & Acceptance

**Execution:**
- [x] `experiments/full_comparison.yaml` -- list-form sweep per Boundaries + decisions; header with counts and measured Mac estimate.
- [x] `tests/test_full_comparison.py` -- expands without error; total and per-item run counts equal the header; verbatim items' run ids ⊆ source files' expansions; WavesFM/Mantis cells use the classical cells' (dataset, split, rooms, window, stride) set; every expanded config passes extractor `requires`/`min_window_len`.
- [x] `src/csi_bench/runner/report.py`, `src/csi_bench/runner/cli.py` -- `report --sweep` per Decision.
- [x] `tests/test_report.py` -- `--sweep` keeps only expanded run ids; bad file exits 2; no flag = old output.
- [x] `tests/test_run.py` (or the new file) -- run one small config twice into two fresh stores: same `run_id`, equal metrics.
- [ ] Run the sweep with `--device mps` on the real store; record timings, failures and report excerpt in Implementation Notes.

**Acceptance Criteria:**
- Given the populated store, when `csi-bench sweep experiments/full_comparison.yaml --device mps` then `csi-bench report --sweep experiments/full_comparison.yaml` run, then each section (`tor_vergata` time_block / room_holdout / random_window, `padova` room_holdout / time_block / time_block gap 865, `csi_bench_hp` time_block gap 610) lists classical, LWM, WavesFM and Mantis methods with intervals, the reference table carries the published row, and each best row has its `csi-bench run` command.

## Implementation Notes

- **Shared base = `lwm.yaml`'s base.** `lwm.yaml` sweeps sub-paths (`preprocessing.0`, `preprocessing.1`, `extractors.0.params.embedding`), and an item cannot set both a field and a sub-path of it, so the file base is lwm.yaml's and every other item sets its differing base fields as single-value axes (`dataset`, `split`, `role`, `preprocessing`, `stride`, `pooler: [null]`, ...). `classical_baseline.yaml` names no split, so item 0 sets `split: [null]` (same resolved plan, same run id). Verified on the real store: all 6,536 ids of items 0-11 are `done` and `sweep` reported them as skipped (about 3 min).
- **FM cells = the classical grids' cells** (items 0, 1, 5, 6, 7, 10). The single w56 paper-method cross-room cell (`classical_cross_room.yaml` item 1) is the paper's method, not a grid cell, so WavesFM/Mantis do not run at w56; the test asserts set equality with the grid cells. Judgment call: adding w56 room_holdout would be +48 runs.
- **Mantis variants** read as `embedding: cls` × `channel_adapter` ∈ {rand (n_channels default 8, not set explicitly), mean}.
- **`report --sweep`**: `sweep_run_ids()` in `runner/report.py` runs `discover()` + `expand_sweep` + `compute_run_id(config, split_root)`; resolved before `refresh_index`, so a bad file exits 2 with `error: …` on stderr and nothing on stdout. The index is still refreshed over the whole store; only the printed rows are filtered.
- **Tests that call `discover()`** reset the registry and drop cached adapter modules first (as `tests/test_run.py` does), since earlier tests leave the registry empty with modules still cached.
- **Timing (Mac, `--device mps`)**: WavesFM ~950 windows/s at w20-50 (ant2 ≈ ant4), ~575/s at w610; Mantis rand ~470/s ant2, ~440/s ant4 at w20-50, ~270/s at w610; Mantis mean ~3350/s ant2; heads on cached features 2-6 s per 38k windows. 28.2 M windows to extract → ~13 h (11-16 h). Feature cache (`.cache/features/`): ~1.2 kB/window (WavesFM, Mantis mean), ~8.3 kB/window (Mantis rand) → ~84 GB for the 544 new feature sets. `report --sweep` notes on stderr how many sweep runs it cannot report.
- **Sweep run (2026-11-26, started 22:38)**: in progress at hand-off; first ~80 FM runs (item 12, tor_vergata time_block) done, 0 failed. The working tree was dirty (this story uncommitted), so these runs carry `git.dirty: true`: `report` hides them without `--include-dirty`, and after the commit a re-sweep reruns them (`_sweep_action` → `rerun`), reusing the cached features (heads only). Run the canonical sweep from a clean tree after committing.
- **Report excerpt** (`report --sweep experiments/full_comparison.yaml --include-dirty`, partial store): `tor_vergata / time_block` lists classical, LWM, `wavesfm | none | logreg` (F1 99.06 [98.03, 100.00] r1, 99.13 r2, 96.33 mixed) and `mantis | none | logreg` (F1 89.66 r1, 89.47 r2, 82.33 mixed) with intervals and `csi-bench run runs/…/config.yaml` lines; `tor_vergata / random_window` carries the published row (99.41 / 99.59 / 97.37). Other sections show classical + LWM only until the sweep reaches items 13-17.

## Spec Change Log

## Review Triage Log

Review 2026-11-26 (Blind Hunter, Edge Case Hunter, Verification Gap).

| # | Finding | Verdict | Evidence | Route |
|---|---------|---------|----------|-------|
| 1 | VG: `report --sweep` test takes expected ids from `sweep_run_ids` itself; no round trip with `run_sweep` | medium | `test_report.py` builds fixture runs from `sweep_run_ids` output; nothing compares with ids `run_sweep` writes | patch |
| 2 | VG: `--sweep` only tested with `--all-variants`, not on the default best-variant table | medium | only `--all-variants` calls in the `--sweep` tests; out-of-sweep `zzz` is the r1 top scorer | patch |
| 3 | BH+ECH: header says "Items 0-10 are copied" but item 11 is copied too | low | header line vs item list and `SOURCES` | patch |
| 4 | BH+ECH: `report --sweep` silently prints a partial table when sweep runs are missing, failed, dirty or unfinished | medium | filter narrows `shown` only; with a ~15 h sweep and dirty runs, a partial table looks complete | patch |
| 5 | BH: header has no disk estimate for the feature cache | medium | new FM cache entries are 0.18–0.49 GB each (8.7 GB in ~3 h); 544 sets ≈ tens of GB; 291 GiB free | patch |
| 6 | BH: header says head-outermost makes mlp/svm reuse logreg features; reuse happens in any order | low | cache is keyed by features, not order; real reason is a full logreg table first (as in `lwm.yaml`) | patch |
| 7 | BH: "Mantis (rand and mean together)" rate is ambiguous | low | wording only; direct correction | patch |
| 8 | BH+ECH: copied-item test (len + subset) can pass with a missing id | false | `expand_sweep` dedups by run id within and across items (`sweep.py:169`), so no duplicates; equal length + subset ⇒ equality | reject |
| 9 | BH: Mantis `n_channels 8` not pinned; default change would keep run ids | false | `compute_run_id` hashes `model_dump` of resolved params (`experiment.py:263`), defaults included | reject |
| 10 | BH: empty / non-mapping sweep file gives a traceback | false | `expand_sweep` raises `ConfigError("config must be a mapping")` for `None`/list, caught → exit 2 | reject |
| 11 | BH+ECH: `split_root` not passed to `expand_sweep`'s internal dedup id | low | CLI never passes a non-default `split_root` to `report` or `sweep`; fix adds a parameter | reject |
| 12 | ECH: `discover()` ConfigError loses "adapter discovery failed" prefix | low | still exit 2 with the error; message wording only, adds a branch | reject |
| 13 | ECH: registry-reset fixtures may leave an empty registry for later tests | maybe-false | full suite passed (816) in default order; would need a randomized-order run to show a leak; if real, low (tests only) | reject |
| 14 | ECH: requirements test ignores `requires["phase"]` | false | WavesFM and Mantis declare `phase: False`; the test also asserts FM configs are amplitude-only | reject |
| 15 | BH+ECH: `_close` mishandles NaN / None | low | fake-backend metrics are finite floats; test passes; fix adds branches | reject |
| 16 | BH: flagless test compares two identical code paths | low | default path covered by the existing report tests | reject |
| 17 | BH: adapter-reset fixture duplicated in two test files | low | test-only duplication, no named harm | reject |
| 18 | BH: cost of expanding 8,168 configs for `report --sweep` unmeasured | false | measured: `sweep_run_ids` on the full file takes 6.7 s | reject |
| 19 | BH: spec/sprint-status outside the diff; no README for `--sweep`; no test of real skip | low | workflow files by design; flag documented in `--help` and the sweep header; real skip verified manually (6,536 skipped in ~3 min) | reject |

## Verification

**Commands:**
- `uv run pytest tests/test_full_comparison.py tests/test_sweep.py tests/test_report.py` -- pass
- `uv run pytest` -- full suite passes (known unrelated failure: untracked notebook import test)
- `uv run ruff check . && uv run ruff format --check . && uv run lint-imports` -- clean
