---
title: 'LWM fine-tune, cross-room on all three datasets'
type: 'feature'
created: '2026-11-28'
status: 'done'
baseline_commit: 'd3f9e3de57fba47cf9aab339281fb649e787b2b8'
route: 'dispatch'
review_loop_iteration: 1
context:
  - '{project-root}/_bmad-output/implementation-artifacts/epic-8-context.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Frozen LWM fails across rooms (tor_vergata 8–34, Padova 6–9 macro-F1) while scoring 82–100 within a room. We cannot tell whether keeping it frozen is the cause, because the harness has no way to train a model end to end. CSI-Bench also has no cross-environment split.

**Approach:** Add a `Trainer` port (AD-19) and an `lwm_ft` adapter: LWM v1.1 → torch `mean_std` pooling → MLP head, trained on the run's train windows with early stopping on val. Score it with the existing evaluator, store and `report`. Commit the CSI-Bench official cross-env plan, and ship one `room_holdout`-only experiment per dataset.

**Decisions (human, 2026-11-28):**
- Cross-room only (`room_holdout`); no `time_block` fine-tune runs. Datasets: tor_vergata (r1→r2, r2→r1), Padova (bedroom→living_room, bedroom→laboratory), csi_bench_hp.
- CSI-Bench split = the official HAR cross-env protocol (CSI-Bench `test_cross_env.json`, paper App. A.9 "Cross-Environment: E05"): `room_holdout` train_rooms `[E01,E02,E03,E04,E06,E27]`, test_rooms `[E05]`, val from train rooms, default fractions (0.75, 0.25).
- Plain fine-tuning: `train_layers: last_2 | all`; AdamW (backbone 1e-4, head 1e-3); ≤20 epochs; early stopping on val macro-F1. No LoRA.
- The 8.2 gate is dropped; all three configs ship here. 8.2 becomes running them on CUDA plus the docs note.
- Store weighted F1 (sklearn `average="weighted"`) beside accuracy and macro-F1, so CSI-Bench rows can sit next to the paper's Table 13.
- CSI-Bench window: w122 / stride 61 (≈1 s). w610 / stride 305 (paper's 5 s) only later, and only if w122 looks promising. The E05 plan uses gap 610, so w610 needs no new plan.
- CSI-Bench gets comparison rows on the same E05 plan in this story: a frozen-LWM sweep and a classical sweep (config only; they run on the Mac).
- Spec kept whole (≈2.1 k tokens, accepted).

## Boundaries & Constraints

**Always:** Inputs match the frozen-LWM runs (`ant2`, `lwm_rescale_phase`, `pooler mean_std`, same window and stride per dataset). Test is never seen before scoring and is scored once, with the AD-11 CI. Device and seeds come from the runner. The best-val-epoch checkpoint goes under the run dir (gitignored); its sha256, epochs run, per-epoch and total seconds and the device go into provenance. `train_layers` and `batch_size` affect `run_id` (batch size changes BatchNorm statistics and the optimizer steps; human amendment 2026-11-28, review finding 1).

**Never:** No change to splitter, windower, preprocessing chain, evaluator logic, or results layout beyond the additive metric. No cross-adapter imports: `lwm_ft` gets its own copy of the LWM `_vendor/` (same files, same `VENDOR_HASH`). No `time_block` fine-tune runs, no LoRA, no running the full grid in this story.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Trainer run | config with `trainer: {name: lwm_ft, ...}`, no `extractors`/`head` | metrics.json, predictions, the `tuning_val_macro_f1` of the best epoch, and provenance with checkpoint hash and timing | N/A |
| Both set | `trainer` plus `extractors` or `head` | rejected before any stage runs | `ConfigError` |
| `last_2` | trains | only the last 2 encoder layers and the head have `requires_grad`; the other params are bit-identical after training | N/A |
| Early stop | val macro-F1 does not improve for `patience` epochs | stops; the best-val epoch is restored | N/A |
| Old run | metrics.json without `weighted_f1` | loads; `report` works | missing → NaN |

</frozen-after-approval>

## Code Map

- `src/csi_bench/core/ports.py` -- add `Trainer` Protocol: `fit(train_windows, train_y, val_windows, val_y, seed) -> TrainedModel` with `predict`, `val_score`, `provenance`.
- `src/csi_bench/config/experiment.py:101` `ExperimentConfig` -- optional `trainer` field; `extractors`/`head` optional, exactly one path set; `validate_registry` :173 and `resolved_body` :258 handle the trainer (vendor_hash, weights_revision).
- `src/csi_bench/runner/run.py` `_execute` :853 -- after `build_windows` :936, branch to a new `_run_trainer_seed` instead of `_extract` + `_run_seed` :780. Reuse `_predictions`, `_write_predictions`, `evaluate`, `run_intervals`, and the provenance block :1005.
- `src/csi_bench/adapters/extractors/lwm/adapter.py` -- source to mirror: `load_model` :58 (undo its `eval`/`requires_grad_(False)` :72-74), `_embed` :144, `patch_maker` (numpy, applied to inputs only), constants :29-39. Do not edit.
- `src/csi_bench/adapters/poolers/mean_std.py:23` -- semantics to match in torch: `[mean | std(ddof=0)]`.
- `src/csi_bench/core/contracts.py:100` `Metrics`, `core/metrics.py:17` `evaluate`, `core/results_schema.py:165-277` -- add `weighted_f1` (dict round-trip, `mean_std` aggregation, index schema).
- `src/csi_bench/runner/report.py` `_method` :32, `_config_row`/`_variant` :38/:62, `results_schema.run_slug` :64; `runner/rescore.py` reuses these -- label trainer runs `lwm_ft[<train_layers>] | none | mlp`.
- `pyproject.toml:93-148` import-linter -- add `csi_bench.adapters.trainers` to the storage-forbidden list.
- `src/csi_bench/adapters/splitters/room_holdout.py`, `core/splitplan.py:112` `write_split_plan` -- generate the CSI-Bench plan (gap ≥ window).
- `experiments/csi_bench_hp_lwm.yaml`, `csi_bench_hp_long_windows.yaml`, `padova_lwm.yaml`, `lwm.yaml`, `full_comparison.yaml` -- templates; room_holdout plans: tor_vergata `1e8688472a1f` (r1→r2), `c4faaf799ad5` (r2→r1); Padova `725a12be6b83` (→living_room), `99d235eb2f0e` (→laboratory).
- `tests/test_run.py:44-80` (fixtures), `tests/contracts/`, `tests/test_sweep.py:647`, `tests/test_csi_bench_hp.py:233`, `tests/test_layering.py:34` -- test patterns.

## Tasks & Acceptance

**Execution:**
- [x] `core/ports.py`, `config/experiment.py`, `runner/run.py` -- Trainer port, config path, runner branch -- AD-19, one pipeline.
- [x] `adapters/trainers/lwm_ft/{adapter.py,_vendor/}` -- `@register("trainer","lwm_ft")`, Params `train_layers`, `max_epochs=20`, `patience=5`, `lr_backbone=1e-4`, `lr_head=1e-3`, `hidden=256`, `batch_size` (result-affecting, ≥ 2). Mini-batched; dropout on in train mode; `torch.Generator` seeded from `seed`.
- [x] `core/{contracts,metrics,results_schema}.py` -- `weighted_f1` and its bootstrap interval.
- [x] `runner/report.py`, `core/results_schema.py` -- trainer row labels and slug.
- [x] `splits/csi_bench_hp/<hash>.json` + pin in `tests/test_csi_bench_hp.py` -- E05 hold-out plan: `RoomHoldout(train_rooms=[E01,E02,E03,E04,E06,E27], test_rooms=[E05], gap_packets=610)`, fractions (0.75, 0.25).
- [x] `experiments/{tor_vergata,padova,csi_bench_hp}_lwm_ft.yaml` -- `room_holdout` plans × `train_layers` [last_2, all], seed 0; tor_vergata w10/stride 1, Padova w10/stride 9 (the best frozen cross-room window), CSI-Bench w122/stride 61.
- [x] `experiments/csi_bench_hp_cross_env.yaml` -- E05 plan, w122/stride 61, `selection.rooms` = all 7: (1) frozen LWM as in `csi_bench_hp_lwm.yaml` (ant2, `lwm_rescale_phase`, cls, mean_std, heads logreg/mlp/svm); (2) the classical grid of `csi_bench_hp_long_windows.yaml` (features × selection × heads). Use a `sweep:` list as in `full_comparison.yaml`.
- [x] `tests/contracts/trainer.py`, `tests/test_lwm_ft.py`, `tests/test_sweep.py`, `tests/test_run.py` -- contract, layer freezing, early stop, config exclusivity, smoke run (1 epoch, few windows, CPU), sweep expansion, old-metrics load.
- [x] `ARCHITECTURE-SPINE.md` AD-1/AD-12 -- add Trainer to ports; trainers use the device.

**Acceptance Criteria:**
- Given the three YAMLs, when `sweep` expands them, then only `room_holdout` plans appear, `selection.rooms` matches each plan, and each has 2 × directions runs.
- Given a finished `lwm_ft` run and `report`, then its row sits beside frozen `lwm` rows in the same direction columns.
- Given `uv run lint-imports`, `ruff`, `ty` and `pytest`, then all pass.

### Review Findings

_Code review 2026-11-29: Blind Hunter, Edge Case Hunter, Verification Gap and Acceptance Auditor on 788b791 vs d3f9e3d._

- [x] [Review][Patch] Nothing tests that lwm_ft trains on the runner's non-CPU device. If the `.to(device)` calls were dropped, MPS/CUDA runs would silently train on CPU while provenance still says `mps`/`cuda`. Add a `skipif`-guarded MPS/CUDA test, like `test_lwm.py::test_gpu_matches_cpu`, asserting parameter device and `provenance["device"]` [tests/test_lwm_ft.py]
- [x] [Review][Patch] The trainer's val macro-F1 forces `labels=range(n_classes)`, so a class missing from val adds a zero. `tuning_val_macro_f1` then no longer matches the head path, which scores present labels only (`core/head_search.py:16`). Drop the `labels=` argument [src/csi_bench/adapters/trainers/lwm_ft/adapter.py:215]
- [x] [Review][Patch] Both lwm_ft smoke tests skip on `.cache/weights`, which any model's weights create. On a machine with only Mantis/WavesFM weights they try an HF download instead of skipping. Check `.cache/weights/models--wi-lab--lwm-v1.1`, as in `test_lwm_ft.py` [tests/test_run.py:1650, tests/test_run.py:2076]
- [x] [Review][Defer] `batch_size` counts windows. The transformer sees `batch_size × window_len` sequences, i.e. 3,904 at w122 with the default of 32, so `train_layers: all` on CSI-Bench may run out of memory on MPS or a rented GPU [experiments/csi_bench_hp_lwm_ft.yaml] — deferred: unverified (would be medium); settle it with one `all` epoch on the target device before the paid run
- [x] [Review][Defer] AC3 is not literally clean. `ruff check` reports 356 errors, all in tracked `notebooks/`. `ty check` reports 12 diagnostics (`runner/intervals.py:22`, `tests/test_run.py:1138,1813,1817`, `tests/test_sweep.py:338`) — deferred: pre-existing, none introduced by this diff
- [x] [Review][Defer] Spine drift: AD-3 (line 98) still lists `batch_size` as `affects_result=False`, contradicting the amended Boundaries and the code. AD-13's run-directory layout omits `seeds/<seed>/checkpoint.pt` and `provenance.trainer` [ARCHITECTURE-SPINE.md:98,250] — deferred: fix edits the architecture spine
- [x] [Review][Defer] `epic-8-context.md` still describes the 8.2 gate as active and lists the Padova/CSI-Bench YAMLs as 8.2 deliverables. It still says `batch_size` is `affects_result=False` and leaves the vendor-reach question open. Sprint keys still say "own-dataset" / "gated" [_bmad-output/implementation-artifacts/epic-8-context.md] — deferred: fix edits context docs; update before speccing 8.2

**Rejected:**
- `rescore-report` would flag pre-8.1 runs as mismatches once `weighted_f1` exists (low): only on a new rescore migration. The fix adds key filtering to a one-off tool.
- Old/mixed-seed runs keep `weighted_f1` null (low): the spec accepts NaN/null for old runs. The CSI-Bench comparison configs are new runs, so they get the field.
- CUDA backward is non-deterministic (false): `_setup_runtime` sets `use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG` and the cudnn flags for every run (`runner/run.py:387`).
- Provenance stores raw rather than resolved trainer params (low): this matches the extractor and preprocessing provenance convention. Resolved values are in `config.yaml` and the `run_id` body.
- Report `_variant` uses raw trainer params (low): heads do the same. Not worth a special case.
- Checkpoint has no `hidden`/`train_layers`/version and no `load` (low): `config.yaml` sits beside it, and reloading is outside the spec.
- Training logs nothing per epoch and has no mid-run checkpoint (low): this adds plumbing. Per-epoch F1 and seconds are in provenance.
- Weight decay applies to norms and biases (false): a design choice, not a defect.
- `ConfigBuilder` has no `trainer()` (low): YAML is the supported path, and the spec does not ask for a builder.
- Slug and label format the trainer part twice; `trainer_layers` falls back to `"default"` (low): cosmetic, single trainer today.
- Test-only class can never be predicted (false): inherent to supervised training. The evaluator still scores it as a miss, which is correct.
- Two report rows `lwm_ft[last_2]`/`lwm_ft[all]` rather than one `lwm_ft` (false): matches the spec's Code Map.
- No CPU training test without the weights (low): the weights are cached here, so the tests run; random-init injection adds a parameter.
- Spec says `status: done` while sprint says `review` (false): normal workflow state before review closes.

## Design Notes

Tokenisation (`patch_maker`) stays numpy and is applied per batch to the preprocessed windows; gradients start at token embeddings. Forward per window: tokens `(B·W, P+1, 32)` → LWM → CLS `(B·W,128)` → reshape `(B,W,128)` → mean/std over W → MLP(256→hidden→classes). The embedding stays `cls`, the best frozen setting.

## Verification

**Commands:**
- `uv run pytest -q` -- all pass, smoke run included
- `uv run lint-imports && uv run ruff check && uv run ty check` -- clean
- `uv run csi-bench run <tiny lwm_ft config> --device mps` then `report` -- `lwm_ft` row appears

## Implementation Notes

- Port: `Trainer.fit(...) -> TrainedModel`; `TrainedModel` also has `save(path)` so the runner (not the adapter) decides where the checkpoint goes (`results_schema.checkpoint_path` = `seeds/<seed>/checkpoint.pt`) and hashes it. Trainer provenance lives under `provenance.json` → `trainer.seeds.<seed>` (checkpoint sha256, epochs run, best epoch, per-epoch val macro-F1 and seconds, total seconds, device); resumed seeds carry theirs over.
- Config: a trainer config has no `extractors`/`head`/`pooler`/`feature_selection` (all rejected with `trainer: cannot be combined with ...`); the mean_std pooling is inside the trainer. `train_layers` is required. Extractor + head configs keep their `run_id` and saved `config.yaml` (no `trainer` key is added).
- Head = `BatchNorm1d(256) → Linear → ReLU → Dropout(0.1) → Linear`. The BatchNorm was added after a real-data sanity run: pooled LWM CLS features vary across windows by ~4e-4 around offsets ~0.05, so an unscaled MLP only learned the class prior (val F1 flat at 0.13); with it, val macro-F1 rose to 0.65 in 5 epochs. It plays the role of the StandardScaler inside the sklearn heads. A final train batch of one row is merged into the previous one.
- std pooling uses `sqrt(max(var, 1e-12))` so its gradient stays finite; otherwise identical to `mean_std` (ddof=0).
- CSI-Bench E05 plan: `splits/csi_bench_hp/fac6f49a120e.json`. YAMLs: `{tor_vergata,padova,csi_bench_hp}_lwm_ft.yaml` (4, 4, 2 runs), `csi_bench_hp_cross_env.yaml` (3 frozen LWM + 18 classical = 21 runs).
- Weighted F1: `Metrics.weighted_f1` (NaN default), stored as null for old seeds, `mean_std.<split>.weighted_f1`, `intervals.test.weighted_f1`, and six index columns appended after the interval fields (NaN when missing).

## Spec Change Log

- 2026-11-28, review finding 1 (intent_gap): `batch_size` changes training results but was declared not to affect `run_id`. The human amended the frozen Boundaries (batch_size is result-affecting) and chose an in-place patch instead of reverting. Known-bad state avoided: different results under one `run_id`. KEEP: everything else in the implementation (trainer port, runner branch, adapter, BatchNorm head, weighted F1, plan `fac6f49a120e`, YAMLs, tests).

## Review Triage Log

| # | Finding (layer) | Verdict | Evidence | Route |
|---|---|---|---|---|
| 1 | `batch_size` is `affects_result=False` but changes training (BatchNorm stats, step count) (blind, impl report) | high | Two runs differing only in `batch_size` get different metrics under one `run_id`; the frozen Boundaries say "`batch_size` does not" affect `run_id`. | intent_gap → human chose: amend the decision and patch in place (no revert) |
| 2 | `last_2`: frozen embedding + layers 0–9 keep dropout active under `net.train()` (blind, edge) | medium | Vendored `lwm_model.py:68,88` has `nn.Dropout(0.1)`; `_Net.forward` only wraps them in `no_grad`, so frozen features are noisy at train time, unlike the frozen extractor. | patch |
| 3 | Weighted F1 (point + bootstrap) never checked against sklearn (verification-gap, blind) | medium | `tests/test_metrics.py` oracle compares accuracy and macro_f1 only; a wrong weighting would pass. | patch |
| 4 | Index `*_weighted_f1_*` columns untested for new runs (verification-gap) | medium | Only the NaN path (`test_run.py:2148`) reads them. | patch |
| 5 | Trainer resume (adding a seed) never run (verification-gap, blind) | medium | No test touches `_previous_trainer_seeds`/`_execute_trainer` resume. | patch |
| 6 | AdamW default `weight_decay=0.01` hidden, not recorded (blind) | low | Not in Params or provenance; applies to pretrained backbone. Direct fix: pin explicitly and record in provenance. | patch |
| 7 | `batch_size=1` crashes BatchNorm (edge) | low | `batch_bounds` merges only the last single-row batch; `ge=1` allows 1. Direct fix `ge=2`. | patch |
| 8 | Trainer raises `ExtractorError` (blind) | low | Misleading error type in logs; direct swap to `DataError`. | patch |
| 9 | `padova_lwm_ft.yaml` says "both directions" but both plans train on bedroom (blind) | low | Plans `725a12be6b83`, `99d235eb2f0e` are bedroom→living_room, bedroom→laboratory. Comment fix. | patch |
| 10 | No test that test windows never reach `fit` (blind) | low | Code passes only `slices(train_i)`, `slices(val_i)`; but leakage is the core invariant and a spy test is cheap. | patch |
| 11 | `metrics_document` docstring says val is from a train∪val refit; trainer val is the val-selected model (edge) | low | Docstring correction only. | patch |
| 12 | Test windows not validated in `predict` (blind) | low | Windows come from the same preprocessed recordings as train/val; a mismatch fails loudly in `np.stack`. Fix adds guards. | reject |
| 13 | Device read from global default, not passed (blind) | false | Same contract as the frozen extractors (AD-12, `lwm/adapter.py:136`); the runner sets the default device. | reject |
| 14 | Core hard-codes `TRAINER_HEAD="mlp"`/`train_layers` (blind) | low | One trainer exists; generalising adds surface for no current caller. | reject |
| 15 | `_variant` keeps `batch_size`, drops preprocessing ids (blind) | low | Display key only; `run_id` is identity. Moot after #1. | reject |
| 16 | Weighted F1 not rendered in text report (blind) | low | Intent asks to store it; it is in `metrics.json` and the index. | reject |
| 17 | No CPU warning for trainer runs (blind) | low | Adds a branch; YAMLs already say run on CUDA/MPS. | reject |
| 18 | Vendor and split files absent from the diff (blind) | false | Excluded from the review diff on purpose; `diff -r` of the two `_vendor/` dirs shows only `.pyc` differences, and the plan params were checked (E05 test, gap 610, 0.75/0.25). | reject |
| 19 | `VAR_FLOOR` makes std 1e-6 not 0 (edge) | low | Negligible after BatchNorm; fix changes semantics. | reject |
| 20 | train/val shape mismatch unreported (edge) | false | All windows are slices of one preprocessed recording set with fixed antennas/subcarriers and `window_len`. | reject |
| 21 | Resume with missing provenance silently drops seed records (edge) | low | Needs a deleted/corrupt provenance.json; adds a guard. | reject |
| 22 | Seed counted done when `checkpoint.pt` is missing (edge) | low | Needs a manually deleted checkpoint; adds a guard. | reject |
| 23 | Trainer input needs (complex, ≤4 antennas) not checked at config time (edge) | low | Fails loudly in `_validate` at fit; adds config-time plumbing. | reject |
