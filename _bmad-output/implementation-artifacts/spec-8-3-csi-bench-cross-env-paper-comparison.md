---
title: 'CSI-Bench cross-environment comparison matching the CSI-Bench paper'
type: 'feature'
created: '2026-11-30'
status: 'done'
baseline_commit: 'bc24b2db00a34b223cf5333e9ac7f87be9aff4c0'
route: 'dispatch'
review_loop_iteration: 0
context:
  - '{project-root}/_bmad-output/implementation-artifacts/epic-8-context.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** CSI-Bench has no cross-environment results for classical ML, frozen LWM, WavesFM or Mantis-8M. The only E05 runs are fine-tuned LWM, so nothing can be compared with the CSI-Bench paper's Table 13 (HAR cross-env).

**Approach:** Follow the paper's protocol on our HP recordings: train on E01 E02 E03 E04 E06 E27 without user U02 (the paper's cross-user hold-out, absent from its official `train_id.json`), test on all of E05, 5 s windows (w610). Run classical ML, frozen LWM, WavesFM and Mantis in one 31-run sweep on MPS, and show the paper's Table 13 cross-env rows next to ours in `report`.

**Decisions (human, 2026-11-30):** frozen LWM only, no fine-tuned LWM in this comparison. Official split verified from the Kaggle release (`data/csi_bench/official_har/splits`). Table 13 verified verbatim from arXiv 2505.21866v2.

## Boundaries & Constraints

**Always:** The existing plan `fac6f49a120e` and its fine-tuned LWM runs stay valid and keep their hash, `run_id`s and report column. A plan without exclusions dumps the same params as today. New runs get a report column distinct from the U02-inclusive one, so the "different split hashes in one column" check never fires. Paper numbers are labelled as all-10-device, weighted F1, mean ± std over 3 runs.

**Never:** No fine-tuned LWM runs here. No use of the paper's amplitude-only h5 samples (LWM needs complex CSI). No change to windowing, evaluator or heads. Do not edit `epics.md`.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|---|---|---|---|
| Exclude a user | `RoomHoldout(exclude=["user_U02"])` on csi_bench_hp | every recording with path segment `user_U02` has three empty blocks; others as before | N/A |
| No exclusion | `exclude` empty | params and hash identical to today (`fac6f49a120e` regenerates) | N/A |
| Exclusion removes a class from a part | pattern drops all of a class | existing `class X has no train packets` DataError | DataError |
| Report columns | old lwm_ft runs + new runs | two columns: `E01+…+E27→E05` and `E01+…+E27→E05 -user_U02` | N/A |

</frozen-after-approval>

## Code Map

- `src/csi_bench/adapters/splitters/room_holdout.py` -- Params gain `exclude: list[str] = []` (match on `/`-separated segments of `recording_id`); matched recordings get `dict.fromkeys(PARTS, EMPTY)`; drop the key from `params` when empty so old hashes hold.
- `src/csi_bench/core/results_schema.py:347` `room_direction` -- optional `exclude`, appended as ` -<seg>` per segment; `run_slug` sanitises it (space → `_`).
- `src/csi_bench/runner/run.py:937` `_direction`, `src/csi_bench/runner/report.py:66` `_room_column` -- pass `params.get("exclude")`.
- `src/csi_bench/runner/report.py` `_cell` :190 -- add `wF1 <mean> [lo, hi]` when the row's weighted F1 is not NaN (old runs unchanged). `_section` :493 -- after the `csi_bench_hp / room_holdout` comparison, print the Table 13 block from the reference file when present.
- `experiments/published_reference.yaml` -- new sibling key `csi_bench_hp_cross_env` (Table 13: model → acc, acc_std, f1, f1_std, plus source/notes). `_load_reference` :341 reads only `published` — keep it so.
- `splits/csi_bench_hp/<new>.json` -- `RoomHoldout(train_rooms=[E01,E02,E03,E04,E06,E27], test_rooms=[E05], gap_packets=610, exclude=["user_U02"])` via `write_split_plan`; pin in `tests/test_csi_bench_hp.py:262` beside `fac6f49a120e`.
- `experiments/csi_bench_hp_cross_env.yaml` -- never run; retarget to the new plan at w610 stride 305 (repo rule stride = window/2, as `csi_bench_hp_long_windows.yaml`); keep items 0 (frozen LWM, 3) and 1 (classical, 18); add item 2: WavesFM cls/patch_mean × logreg/mlp/svm and Mantis rand/mean × logreg/mlp (`@model` pairs as `full_comparison.yaml` item 14 `&fm_models`), `preprocessing [[ant2]]`, `pooler [null]`, `feature_selection [null]`. 31 runs.
- `tests/test_sweep.py:776` `test_csi_bench_hp_cross_env_sweep_expands` -- update to 31 runs, new hash, (610, 305), and the FM pairs.
- `docs/running-lwm-fine-tune.md:46` -- step 3 note now points to the paper-protocol sweep.
- `experiments/csi_bench_hp_lwm_ft_paper.yaml`, `tests/test_sweep.py` -- 2 `lwm_ft` runs on the same plan and column (added after approval, see Spec Change Log).

## Tasks & Acceptance

**Execution:**
- [x] `room_holdout.py` + `tests/test_room_holdout*` -- `exclude` param and the matrix rows.
- [x] `results_schema.py`, `run.py`, `report.py` + tests -- direction label/slug with exclusion; `wF1` in cells; Table 13 block.
- [x] `splits/csi_bench_hp/<new>.json`, `tests/test_csi_bench_hp.py` -- generate and pin the U02-free plan; assert no `user_U02` recording has non-empty blocks, E05 is test only.
- [x] `experiments/published_reference.yaml` -- Table 13 cross-env rows (values below).
- [x] `experiments/csi_bench_hp_cross_env.yaml`, `tests/test_sweep.py` -- 31-run sweep.
- [x] `docs/running-lwm-fine-tune.md`, `sprint-status.yaml` (`8-2…: done`, add `8-3-csi-bench-cross-env-paper-comparison`), `epic-8-context.md` stories list.
- [x] After commit on a clean tree: `caffeinate -i uv run csi-bench sweep experiments/csi_bench_hp_cross_env.yaml --device mps` in the background.

**Acceptance Criteria:**
- Given the sweep file, when expanded, then 31 distinct run_ids on the new plan, w610/stride 305, `selection.rooms` = all 7.
- Given finished runs and `report`, then the csi_bench_hp room_holdout section shows the `-user_U02` column with F1, acc and wF1 per method, followed by the Table 13 block.
- Given `pytest`, `ruff check src tests`, `ty`, `lint-imports`, then no new failures (known: `test_notebooks_import_only_results_api`).

## Design Notes

Table 13, cross-env HAR, Acc / F1 (mean ± std %, 3 runs, all 10 devices, weighted F1): LSTM 53.65±0.89 / 46.22±0.72; MLP 52.15±0.85 / 43.45±1.40; PatchTST 56.85±0.63 / 49.55±0.47; ResNet18 57.98±0.87 / 50.90±0.96; TimeSformer-1D 54.65±0.93 / 46.63±0.79; Transformer 54.92±0.98 / 47.17±1.12; ViT 58.87±1.12 / 51.86±1.31.

Segment match, not glob: `user_U02` is a path segment of `csi_bench_hp/user_U02/act_…`; this is exact and dataset-agnostic.

## Verification

**Commands:**
- `uv run pytest -q` -- expected: only the known notebook failure.
- `uv run ruff check src tests && uv run lint-imports` -- expected: clean.
- `uv run csi-bench report` -- expected: unchanged output for existing sections apart from `wF1` on rows that have it.

## Implementation Notes

- New plan hash `e860715541d5` (63 U02 recordings, all in E01, get empty blocks). `fac6f49a120e` regenerates unchanged; splitter `VERSION` not bumped (output unchanged without `exclude`).
- Report column: `E01+E02+E03+E04+E06+E27→E05 -user_U02`; slug part `e01+…+e27_to_e05_-user_u02`.
- `_interval` now also prints `[-]` for NaN bounds. `_section` takes an optional `cross_env` block, loaded only when a `csi_bench_hp / room_holdout` section exists; missing file or key skips it.
- `csi-bench report` before/after on the real store: identical apart from `wF1` on rows that have it and the Table 13 block.
- Not done by the implementing agent: the commit and the 31-run MPS sweep (last task).

## Spec Change Log

- 2026-12-02 (human, code review): scope widened to keep fine-tuned LWM in the paper comparison. `experiments/csi_bench_hp_lwm_ft_paper.yaml` (e4f2047) runs `lwm_ft` last_4/last_2 on plan `e860715541d5` at w610 stride 305, max 100 epochs, patience 10. The rows share the `-user_U02` column with the 31-run sweep. This supersedes the 2026-11-30 "frozen LWM only" decision and the Never rule "No fine-tuned LWM runs here". The w122 `lwm_ft` runs on `fac6f49a120e` keep their own column.

## Review Triage Log
- `exclude` entry matching no recording is silently accepted (Blind, Edge) — medium: `split()` only intersects segments; a typo gives a new hash and a `-user_u02` column that removed nothing. Patch: ConfigError.
- `exclude` can empty a listed room without error (Edge) — low: `missing` is computed before exclusion. Patch: compute rooms over kept recordings.
- `exclude` order/duplicates change hash and column (Blind, Edge ×2) — low: params dumped as given. Patch: sort + dedupe in Params (`["user_U02"]` hash unchanged).
- Printed caveat incomplete: HP only but also no U02, 1 seed with bootstrap CI vs paper ±std over 3 runs, variant chosen on val macro F1, compare paper F1 with our wF1 (Blind ×3) — medium: readers would compare unlike quantities. Patch: caveat lines in `_cross_env_table`.
- Malformed reference block path untested (VerifGap) — low, real gap. Patch: test exit 2 + stderr.
- `epic-8-context.md` dependencies omit 8.3 (Blind) — low. Patch: one line.
- `_direction` exclusion untested end to end (VerifGap, Blind) — low: only the folder name is affected; column and run_id are covered. Rejected (needs a full `run()` test).
- Table 13 block shows under the lwm_ft-only section (Blind) — low: transient until the sweep runs; the patched caveat names the `-user_U02` column. Rejected.
- Mantis SVM omitted (Blind) — false as a defect: the approved 31-run scope uses `&fm_models` (header says "without Mantis svm").
- No dataless test of the committed plan (Blind) — low: `test_real_dataset` pins it where the data exists; rejected.
- Official-split match not recorded; spec checks inconsistent (Blind ×2) — rejected: fix edits this build's spec.
- Empty `models` mapping prints an empty table (Edge) — low, unlikely in a hand-maintained file; rejected.
- Malformed optional block aborts the whole report (Edge) — false: loud failure with exit 2, matching `_load_reference`.

### Review Findings

Code review of `bc24b2d..HEAD` (042bf89, e4f2047), 2026-12-02. AC1 and AC2 were checked on the real store: 31 + 2 runs finished, and `report` shows the `-user_U02` column with F1, acc and wF1, then the Table 13 block.

- [x] [Review][Decision] Fine-tuned LWM runs sit in the paper-comparison column — `experiments/csi_bench_hp_lwm_ft_paper.yaml` (e4f2047) runs `lwm_ft` last_4/last_2 on plan `e860715541d5` at w610. Both runs are finished and appear in the `-user_U02` column beside Table 13. This breaks the Never rule "No fine-tuned LWM runs here" and the 2026-11-30 decision "frozen LWM only". Four places still say no lwm_ft runs use this plan: the header of `csi_bench_hp_cross_env.yaml`, `docs/running-lwm-fine-tune.md` step 3, `epic-8-context.md`, and the Code Map. The runbook never mentions the new sweep. Resolved 2026-12-02: keep the runs. The Spec Change Log now records the change, and the cross_env.yaml header, runbook step 3, epic-8-context and Code Map now describe the new sweep.
- [x] [Review][Patch] Add a unit test showing `_direction` passes `exclude` through to the run folder slug [src/csi_bench/runner/run.py:937]
- [x] [Review][Patch] Add a test that a missing reference file skips the Table 13 block and exits 0 [src/csi_bench/runner/report.py:365]

Rejected:
- Class seen only in excluded recordings raises DataError — false: the I/O matrix requires this DataError.
- Table 13 printed when no `-user_U02` column is shown (`--sweep` filter) — low: needs a new guard, and the earlier triage rejected it too.
- Caveat text hard-codes U02 and the column name — low: there is one dataset and one reference key.
- Empty `models` mapping prints an empty table — low: the file is maintained by hand.
- Section with only reference-role rows drops the block — low: this section has no reference rows.
- Spec `status: done` and the ticked sweep task disagree with sprint status `review` — fixing it means editing the spec. The sweep has run since then.
- lwm_ft paper runs use patience 10 and w610, unlike the w122 lwm_ft run — false as a defect: the yaml header records it, and the two runs sit in separate columns.
- No check that w610 is feasible for LWM or MPS — false: all 33 w610 runs finished with metrics.
- ` -user_U02` puts an extra `-` in the slug — false: the run id separator is `--`, and parsing uses `rpartition("--")`.
- Missing reference file silently drops the block — low: this is the documented "missing file skips it" contract. The second patch adds a test for it.
- wF1 CI untested, and `_is_number` could raise TypeError — false: `metrics.py:139` computes the weighted_f1 interval, real runs show wF1 CIs, and index values are floats.
- `exclude` can match a room segment — low, unlikely, and the fix would need a new guard.
- `source_sha256` still lists excluded recordings — low: being conservative here is harmless.
