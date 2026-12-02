# Epic 8 Context: Adapting LWM

<!-- Compiled from planning artifacts. Edit freely. Regenerate with compile-epic-context if planning docs change. -->

## Goal

Fine-tune LWM v1.1 end to end with a classifier head on the same splits, windows, preprocessing and metrics as every other method, to test whether keeping LWM frozen is why it fails across rooms. Frozen LWM is strong within a room (Padova 0.86–0.97, CSI-Bench `time_block` 0.90–0.99) but collapses cross-room (tor_vergata `room_holdout` median macro-F1 ~0.20–0.25, Padova 5.5–9.4 %, below the classical paper method). Together with the Epic 7 models (another wireless model, and a non-wireless model that has seen activity data), this answers the supervisor's question of why LWM fails across rooms. Fine-tuned runs get their own method key, `lwm_ft`, and appear as rows next to frozen LWM and classical methods in `report`.

## Stories

- Story 8.1: LWM fine-tune, cross-room on all three datasets (trainer, configs, CSI-Bench E05 plan) — done
- Story 8.2: LWM fine-tune runs on the Mac (MPS), staged — runbook `docs/running-lwm-fine-tune.md` — done
- Story 8.3: CSI-Bench cross-environment comparison with the CSI-Bench paper (Table 13) — `RoomHoldout` `exclude` param, U02-free E05 plan `e860715541d5`, 31-run sweep `experiments/csi_bench_hp_cross_env.yaml` (w610; classical, frozen LWM, WavesFM, Mantis), 2-run `experiments/csi_bench_hp_lwm_ft_paper.yaml` (`lwm_ft` last_4/last_2 on the same plan, w610), paper rows in `report`
- Story 8.4: CSI-Bench cross-environment on all devices — new `csi_bench_har` source (10 devices, 4 rows, complex), `RoomHoldout.train_exclude`, official-split E05 plan, w500 stride 250, seeds 0–2, frozen LWM / WavesFM / Mantis / `amplitude_stats`, Table 13 block

## Requirements & Constraints

- **What trains:** LWM v1.1 → `mean_std` pooling (fixed, no weights) → MLP head, trained end to end on windows. `train_layers: last_2` (last 2 transformer layers + head) or `all`. Only those layers and the head get gradients.
- **Optimiser:** AdamW, lr 1e-4 for the backbone and 1e-3 for the head; at most 20 epochs; early stopping on validation macro-F1.
- **No LoRA/QLoRA, no pretraining.** `last_2` is the cheap adapter-like variant. LoRA would only come in if full fine-tuning overfits the train room.
- **Leakage rules still hold:** test is never seen before scoring and is scored once, with the recording-bootstrap 95 % CI. In `room_holdout`, validation comes from the train room only (strict OOD, no oracle selection).
- **Inputs match the best frozen LWM:** preprocessing `lwm_rescale_phase`, `ant2`, the best frozen-LWM window length, seed 0 (seeds 1–2 only if time allows).
- **Provenance must record:** checkpoint hash, epochs run, per-epoch and total time, and the device. Checkpoints are saved under `runs/` (gitignored).
- **Test suite:** a tiny smoke config (1 epoch, few windows) runs on CPU.
- **Grid scope (decided 2026-11-28, built in 8.1):** cross-room only (`room_holdout`), no `time_block` fine-tune runs. `experiments/tor_vergata_lwm_ft.yaml` (r1→r2, r2→r1, w10 stride 1), `experiments/padova_lwm_ft.yaml` (bedroom→living_room, bedroom→laboratory, w10 stride 9), `experiments/csi_bench_hp_lwm_ft.yaml` (official HAR cross-env split: E01–E04, E06, E27 → E05, plan `fac6f49a120e`, w122 stride 61). Each sweeps `train_layers: last_2 | all`, seed 0.
- **No 8.2 gate:** dropped by the user in 8.1 (2026-11-28); all three configs run.
- **8.2 (decided 2026-11-29):** run the three sweeps on the Mac (M5 Pro, MPS), staged: tor_vergata first; Padova and CSI-Bench only after the user reviews tor_vergata. Measured worst case at the 20-epoch cap: tor_vergata ≈5 h, Padova ≈12.5 h per target, CSI-Bench ≈28 h; `all` on CSI-Bench peaks ≈10 GiB on MPS. A rented CUDA server is optional (speed only). Runbook: `docs/running-lwm-fine-tune.md`.
- **Risk:** 19 recordings can overfit; early stopping matters. Both Padova targets train on the same bedroom train/val, so they train the same model twice (accepted cost).

## Technical Decisions

- **New `Trainer` port (a spine amendment to the fixed port list).** A `Trainer` adapter (`trainers/lwm_ft`) takes train and validation windows after the preprocessing chain and returns a fitted predictor. The runner scores it with the same evaluator and results store as heads. `method: lwm_ft` must reuse splitter, windower, preprocessing chain, evaluator, results store and `report` with **no change to them** — no second pipeline.
- **Adapter rules apply:** self-registration via `@register`, pydantic `Params`, integer `VERSION` bumped on output-changing edits, all params validated before any stage runs. `train_layers` and the trainer's `batch_size` affect `run_id` (batch size changes BatchNorm statistics and optimiser steps); the trainer has no device or thread params (both come from the runner). `run_id` hashes the resolved config, adapter `VERSION`s and `_vendor/` hashes.
- **Device and seeds come from the runner** (`cpu` default; `--device`/`CSI_BENCH_DEVICE` for `mps`/`cuda`; never changes `run_id`). Adapters never set device, threads, determinism flags or global RNGs. Same device reproduces metrics; across devices only floating-point noise differences are acceptable.
- **Frozen vs trainable:** frozen extractors stay in `eval()` + `inference_mode()` with the checksum contract test; only `Trainer` adapters update weights.
- **Vendored code:** `lwm_ft` keeps its own byte-identical copy of the `lwm` `_vendor/` (model def + `patch_maker`, `module.` prefix stripped, `map_location="cpu"`, `make_sample` never called), same `VENDOR_HASH`, so no cross-adapter import. Weights at the pinned HF sha in `.cache/weights/`.
- **Results layout:** `runs/<dataset>/<splitter>/<slug>--<run_id>/…`, defined only in `core/results_schema.py`. `report` cells show the variant with the best tuning-stage val macro-F1 and its test score with CI; `room_holdout` sections have direction columns; dirty runs are excluded by default.
- **Sweeps** use an explicit `sweep:` block of dotted paths; `seeds` cannot be swept; sweeps are resumable and failure-isolated.
- **Quality gates:** ruff and ty pass (`_vendor/` excluded); the new port gets a contract test that its adapters run.

## Cross-Story Dependencies

- 8.2 depends on 8.1's trainer and its three configs.
- 8.3 depends on the 8.1 cross-env plan (`fac6f49a120e`) and the sweep it retargets (`experiments/csi_bench_hp_cross_env.yaml`), and on the Epic 7 WavesFM/Mantis extractors and the `full_comparison.yaml` `&fm_models` grid.
- 8.4 depends on 8.3 (`exclude`, `wF1` cells, the Table 13 block) and keeps 8.3's HP-only plan and runs unchanged.
- Builds on: Epic 4 (`room_holdout` splitter, bootstrap CIs, readable run layout), Epic 5 (frozen LWM extractor, vendor code, `lwm_rescale_phase` preset, best frozen window), Epic 6 (Padova/CSI-Bench loaders, device option and parallel-safe cache from 6.5, Padova long-window plans), Epic 7.3 (frozen-model sweep runs on the Mac in parallel; `lwm_ft` rows sit beside those results).
- The CSI-Bench cross-environment plan (`fac6f49a120e`) and its frozen-LWM and classical comparison configs (`experiments/csi_bench_hp_cross_env.yaml`) were added in 8.1. Story 8.3 retargeted that sweep to the paper protocol (plan `e860715541d5`, without user U02, w610); the w122 `lwm_ft` runs stay on `fac6f49a120e`, and `experiments/csi_bench_hp_lwm_ft_paper.yaml` adds w610 `lwm_ft` runs on `e860715541d5`.
