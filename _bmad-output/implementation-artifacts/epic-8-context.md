# Epic 8 Context: Adapting LWM

<!-- Compiled from planning artifacts. Edit freely. Regenerate with compile-epic-context if planning docs change. -->

## Goal

Fine-tune LWM v1.1 end to end with a classifier head on the same splits, windows, preprocessing and metrics as every other method, to test whether keeping LWM frozen is why it fails across rooms. Frozen LWM is strong within a room (Padova 0.86–0.97, CSI-Bench `time_block` 0.90–0.99) but collapses cross-room (tor_vergata `room_holdout` median macro-F1 ~0.20–0.25, Padova 5.5–9.4 %, below the classical paper method). Together with the Epic 7 models (another wireless model, and a non-wireless model that has seen activity data), this answers the supervisor's question of why LWM fails across rooms. Fine-tuned runs get their own method key, `lwm_ft`, and appear as rows next to frozen LWM and classical methods in `report`.

## Stories

- Story 8.1: Trainable-model path and LWM fine-tune on the own dataset
- Story 8.2: LWM fine-tune on the public datasets (gated)

## Requirements & Constraints

- **What trains:** LWM v1.1 → `mean_std` pooling (fixed, no weights) → MLP head, trained end to end on windows. `train_layers: last_2` (last 2 transformer layers + head) or `all`. Only those layers and the head get gradients.
- **Optimiser:** AdamW, lr 1e-4 for the backbone and 1e-3 for the head; at most 20 epochs; early stopping on validation macro-F1.
- **No LoRA/QLoRA, no pretraining.** `last_2` is the cheap adapter-like variant. LoRA would only come in if full fine-tuning overfits the train room.
- **Leakage rules still hold:** test is never seen before scoring and is scored once, with the recording-bootstrap 95 % CI. In `room_holdout`, validation comes from the train room only (strict OOD, no oracle selection).
- **Inputs match the best frozen LWM:** preprocessing `lwm_rescale_phase`, `ant2`, the best frozen-LWM window length, seed 0 (seeds 1–2 only if time allows).
- **Provenance must record:** checkpoint hash, epochs run, per-epoch and total time, and the device. Checkpoints are saved under `runs/` (gitignored).
- **Test suite:** a tiny smoke config (1 epoch, few windows) runs on CPU.
- **Grid scope — note a newer user decision (2026-11-28) that overrides the written 8.1 grid; confirm when speccing:** fine-tuning runs **cross-room only** (`room_holdout`), with no `time_block` fine-tune runs, on tor_vergata, Padova and CSI-Bench. CSI-Bench has only a `time_block` split today, so it needs a new cross-environment split (train on some environments, test on a held-out one). The written plan instead has 8.1 on tor_vergata `time_block` + both `room_holdout` directions, and 8.2 on Padova `room_holdout` with CSI-Bench only if time remains.
- **8.2 gate:** 8.2 runs only if 8.1 beats frozen LWM in at least one tor_vergata `room_holdout` direction. If not, close 8.2 with the 8.1 result recorded as the finding and no public-dataset runs. Raise the gate for the user to confirm.
- **8.2 deliverables:** `experiments/padova_lwm_ft.yaml` (8.1 grid under Padova `room_holdout` plans), `experiments/csi_bench_hp_lwm_ft.yaml`, and a short `docs/` note on running on a rented CUDA server (`uv sync`, copy `data/`, `--device cuda`, copy `runs/` back).
- **Risk:** 19 recordings can overfit; early stopping and the gate both matter. Server time costs money, so check 8.1 on the Mac (MPS) with a tiny run first.

## Technical Decisions

- **New `Trainer` port (a spine amendment to the fixed port list).** A `Trainer` adapter (`trainers/lwm_ft`) takes train and validation windows after the preprocessing chain and returns a fitted predictor. The runner scores it with the same evaluator and results store as heads. `method: lwm_ft` must reuse splitter, windower, preprocessing chain, evaluator, results store and `report` with **no change to them** — no second pipeline.
- **Adapter rules apply:** self-registration via `@register`, pydantic `Params`, integer `VERSION` bumped on output-changing edits, all params validated before any stage runs. `train_layers` is a result-affecting param; `batch_size`, `threads`, `device` are `affects_result=False`. `run_id` hashes the resolved config, adapter `VERSION`s and `_vendor/` hashes.
- **Device and seeds come from the runner** (`cpu` default; `--device`/`CSI_BENCH_DEVICE` for `mps`/`cuda`; never changes `run_id`). Adapters never set device, threads, determinism flags or global RNGs. Same device reproduces metrics; across devices only floating-point noise differences are acceptable.
- **Frozen vs trainable:** frozen extractors stay in `eval()` + `inference_mode()` with the checksum contract test; only `Trainer` adapters update weights.
- **Vendored code:** `lwm_ft` reuses the existing `lwm` vendor code (model def + `patch_maker`, `module.` prefix stripped, `map_location="cpu"`, `make_sample` never called), with weights at the pinned HF sha in `.cache/weights/`. Note the tension with the rule that an adapter imports only `core` and its own `_vendor/` — resolve how `lwm_ft` reaches the `lwm` vendor code without breaking import-linter contracts.
- **Results layout:** `runs/<dataset>/<splitter>/<slug>--<run_id>/…`, defined only in `core/results_schema.py`. `report` cells show the variant with the best tuning-stage val macro-F1 and its test score with CI; `room_holdout` sections have direction columns; dirty runs are excluded by default.
- **Sweeps** use an explicit `sweep:` block of dotted paths; `seeds` cannot be swept; sweeps are resumable and failure-isolated.
- **Quality gates:** ruff and ty pass (`_vendor/` excluded); the new port gets a contract test that its adapters run.

## Cross-Story Dependencies

- 8.2 depends on 8.1's trainable path, its grid, and its gate result.
- Builds on: Epic 4 (`room_holdout` splitter, bootstrap CIs, readable run layout), Epic 5 (frozen LWM extractor, vendor code, `lwm_rescale_phase` preset, best frozen window), Epic 6 (Padova/CSI-Bench loaders, device option and parallel-safe cache from 6.5, Padova long-window plans), Epic 7.3 (frozen-model sweep runs on the Mac in parallel; `lwm_ft` rows sit beside those results).
- A CSI-Bench cross-environment split (if the cross-room-only scope is confirmed) is new splitter/plan work, not just a config.
