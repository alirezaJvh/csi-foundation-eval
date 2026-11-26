# Sprint Change Proposal: two frozen models, then LWM fine-tuning, in one week

Date: 2026-11-25 · Author: Alireza (with Claude) · Mode: Batch · Scope: Moderate · Status: approved 2026-11-25, applied
Inputs: Deep Recon report `research/academic-lit-wifi-csi-har-cross-room-models-2026-11-25/research.md`, `runs/index.parquet`, `spec-4-4-cross-room-classical-baseline.md`, `sprint-change-proposal-2026-11-10.md` (LWM medians), `SPEC.md`, `candidate-models.md`, `ARCHITECTURE-SPINE.md`

## 1. Issue summary

The supervisor asked why LWM fails across rooms and wants a stronger answer than "frozen LWM loses to classical features". The researcher has **one week, full time**, a Mac with a GPU (MPS) and the option to rent a CUDA server.

Evidence:

- **Frozen LWM fails across rooms.**
  - On `tor_vergata` `room_holdout`, the median macro-F1 is about 0.20–0.25 (sprint-change-proposal-2026-11-10, section 1).
  - The paper's classical method scores 37.2 [36.1, 38.3] and 38.8 [23.0, 52.0] in the same setting (`spec-4-4`).
  - On Padova `room_holdout`, the finished 6.7 runs give LWM a test macro-F1 of 5.5–9.4 % (`report`, 2026-11-25), below chance.
  - Within a room, LWM is strong: Padova 0.86–0.97, and CSI-Bench `time_block` 0.90–0.99.
- **The SPEC's conditional next phase is now triggered.** "Next phase (conditional)" starts fine-tuning "if frozen embeddings don't beat classical features across rooms". That is what the results show.
- **The literature supports this direction.**
  - Frozen encoders with a linear probe are the weakest cross-domain setting.
  - Adapters and partial fine-tuning come close to full fine-tuning.
  - No paper applies LWM to Wi-Fi HAR.
- **The time budget does not fit all of Epic 7 plus fine-tuning.** Epic 7 as planned is about 3 days of coding; fine-tuning is about 1 week.

Issue type: new requirement from the study owner, backed by results (a "failed approach" for frozen LWM across rooms).

## 2. Impact analysis

- **Epic 6:** no change. Story 6.7 stays in progress until its sweeps finish on the Mac.
- **Epic 7:**
  - Keep WavesFM (7.1) and Mantis-8M (7.2).
  - Defer the ImageNet extractor (old 7.3) to the Deferred table.
  - Old 7.4 becomes 7.3 "Frozen-model sweep", without ImageNet.
- **New Epic 8, "Adapting LWM":**
  - 8.1 adds a trainable-model path and fine-tunes LWM on `tor_vergata`.
  - 8.2 runs it on Padova (and CSI-Bench if time allows) on a rented CUDA server.
- **SPEC:**
  - CAP-7 drops ImageNet.
  - New CAP-9: fine-tune LWM.
  - The "frozen only", "CPU only" and "no GPU" constraints and non-goals change.
  - The Success signal changes.
- **Architecture (`ARCHITECTURE-SPINE.md`):**
  - New AD-19 for trainable models.
  - AD-8's checksum rule applies to frozen extractors only.
  - Deferred table: "Training deep networks" moves out (fine-tuning only); ImageNet stays deferred.
- **Requirements (`epics.md`):**
  - FR15 changes.
  - New FR21 (FR20 is taken).
  - NFR4 and NFR5 change.
- **`candidate-models.md`:** ImageNet moves to "Not used in this phase".
- **Results store:** no existing run changes. Fine-tuned runs get their own method key, `lwm_ft`.
- **UI/UX:** not applicable.

## 3. Recommended approach

**Direct adjustment.** Trim Epic 7 and add Epic 8. Coding happens in sequence; compute runs in parallel on two machines.

### Why WavesFM and Mantis-8M

| Model | Decision | Reason |
|---|---|---|
| **WavesFM** | keep | It is the only other wireless foundation model with public weights and a built-in Wi-Fi activity task, so it is LWM's direct peer. It is pretrained on real data, part of it Wi-Fi, which tests whether real-data pretraining helps across rooms. It has a paper result to compare with: from scratch 98.3 vs frozen 96.2. |
| **Mantis-8M** | keep | A general time-series model with activity-recognition data in its pretraining. It tests whether a model that has seen human motion does better than LWM's channel-only pretraining. It is the cheapest to add (pip package, 8M parameters). |
| ImageNet ViT/ResNet | defer | It is a generic transfer baseline, and it tells us least about why LWM fails. It can be added later as one extractor. |
| AmbientFM, CSI-JEPA, Scale What Counts, WirelessGPT, WiLLM | not possible | No public weights (`candidate-models.md` watch list). |
| WirelessSenseLLM, Wi-Chat, MOMENT | out of scope | 7B LLM fine-tunes, a prompt-based LLM, and a 385M-parameter model that is slow and beaten by Mantis. |
| LWM-Spectro | not applicable | Needs I/Q signals, not CSI. |

Together the two models answer the professor's question from two sides: **another wireless model** (is the problem LWM's synthetic pretraining?) and **a non-wireless model that has seen activities** (is the problem pretraining on channels instead of motion?). Fine-tuning then tests the third side: **is the problem keeping the model frozen?**

### Fine-tuning design, kept to one week

- **What trains:** LWM v1.1 plus the `mean_std` pooling (a fixed operation) plus an MLP head, trained end to end on windows.
  - Two variants: `train_layers: last_2` (the last 2 transformer layers and the head) and `all`.
  - LoRA is not included. `last_2` is the cheap adapter-like variant.
- **Training:**
  - AdamW, with learning rate 1e-4 for the backbone and 1e-3 for the head.
  - At most 20 epochs, with early stopping on validation macro-F1. In `room_holdout`, validation comes from the train room only.
  - Seed 0. Seeds 1 and 2 only if time allows.
- **Data and splits:** the same splits, windows and preprocessing (`lwm_rescale_phase`, `ant2`) as the best frozen LWM runs, scored and reported like every other method, with confidence intervals.
- **Gate:** 8.2 runs only if 8.1 beats frozen LWM on `tor_vergata` `room_holdout` in at least one direction. If it does not, that negative result is the finding and 8.2 is skipped.

### One-week plan

| Day | Coding (researcher + Claude) | Mac (MPS) | Rented CUDA server |
|---|---|---|---|
| 1 | 7.1 WavesFM extractor | 6.7 LWM sweeps keep running | — |
| 2 | 7.2 Mantis extractor, then the 7.3 sweep file | start the 7.3 frozen-model sweep | — |
| 3 | 8.1 trainable path + LWM fine-tune; smoke run on the Mac | 7.3 sweep | set up (clone repo, `uv sync --extra cuda`, copy `data/`) |
| 4 | 8.1 finish; review | 7.3 sweep, then `report` | 8.1 on `tor_vergata` (a few hours) |
| 5 | 8.2 configs (Padova `room_holdout`) | free | 8.2 on Padova (gate permitting) |
| 6 | report, figures for the supervisor | — | 8.2 CSI-Bench only if Padova finished |
| 7 | buffer | — | — |

- **Effort:** medium. 7.1 and 7.2 are about half a day to one day each. 8.1 is the only large story (2–3 days).
- **Risk:** medium.
  - Fine-tuning on 19 recordings can overfit, so early stopping on validation and the gate both matter.
  - Results from MPS and CUDA differ by floating-point noise (AD-12 already covers this).
  - Server time costs money, so 8.1 is first checked on the Mac with a tiny run.

## 4. Detailed change proposals

### 4.1 Stories (`epics.md`)

**Epic 7 intro.** OLD:

> The researcher can add WavesFM, Mantis-8M and an ImageNet model as rows in the same table, each as one new extractor.

NEW:

> The researcher can add WavesFM and Mantis-8M as rows in the same table, each as one new extractor. The ImageNet model is deferred (sprint-change-proposal-2026-11-25).

The same edit applies to the Epic List entry for Epic 7.

**Story 7.3 ImageNet vision-model extractor:** REMOVE from Epic 7. It moves to the spine's Deferred table (4.3).

**Story 7.4 Full comparison sweep:** RENUMBER to **Story 7.3: Frozen-model sweep**. In the acceptance criteria, OLD:

> **Given** `experiments/full_comparison.yaml` (classical, paper reference, LWM, WavesFM, Mantis, ImageNet), run under `time_block` and both `room_holdout` plans on `tor_vergata`, and under `time_block` on each verified public dataset

NEW:

> **Given** `experiments/full_comparison.yaml` (classical, paper reference, LWM, WavesFM, Mantis), run under `time_block` and both `room_holdout` plans on `tor_vergata`, under `room_holdout` on Padova, and under `time_block` on each verified public dataset, with `--device mps`
> **And** a header giving its run count and estimated time on the Mac

The rest of 7.4's criteria are unchanged.

**ADD Epic 8** after Epic 7:

> ## Epic 8: Adapting LWM
>
> The researcher can fine-tune LWM on the same splits, windows and metrics, to test whether keeping it frozen is why it fails across rooms. This is SPEC "Next phase (conditional)", triggered 2026-11-25.
>
> ### Story 8.1: Trainable-model path and LWM fine-tune on the own dataset
>
> As a researcher,
> I want LWM fine-tuned end to end with a classifier head,
> So that I can see whether adapting it fixes the cross-room drop.
>
> **Acceptance Criteria:**
>
> **Given** a new `Trainer` port (AD-19) and the `lwm_ft` adapter
> **When** a run is configured with `method: lwm_ft`
> **Then** it reuses the splitter, windower, preprocessing chain, evaluator, results store and `report`, and needs no change to them
>
> **Given** `train_layers: last_2 | all`
> **When** training runs
> **Then** only those LWM layers and the head get gradients
> **And** training uses AdamW (backbone 1e-4, head 1e-3), at most 20 epochs, and early stopping on validation macro-F1
> **And** in `room_holdout`, validation comes from the train room only
>
> **Given** the trained model
> **When** test is scored
> **Then** test is scored once, with the AD-11 confidence interval
> **And** the checkpoint is saved under `runs/` (gitignored), with its hash in provenance
>
> **Given** `experiments/tor_vergata_lwm_ft.yaml` (`lwm_rescale_phase`, `ant2`, the best frozen-LWM window, `train_layers` both values, `time_block` + both `room_holdout` plans, seed 0)
> **When** `sweep` and then `report` run
> **Then** `lwm_ft` rows appear next to frozen LWM and classical rows
> **And** epoch time and total time per run, with the device, are recorded in provenance
>
> **And** a tiny smoke config (1 epoch, few windows) runs on CPU in the test suite
>
> ### Story 8.2: LWM fine-tune on the public datasets (gated)
>
> As a researcher,
> I want the 8.1 fine-tune run on Padova (and CSI-Bench if time allows) on a CUDA server,
> So that the cross-room result holds beyond the own dataset.
>
> **Acceptance Criteria:**
>
> **Given** 8.1 beats frozen LWM in at least one `tor_vergata` `room_holdout` direction
> **Then** `experiments/padova_lwm_ft.yaml` runs under the Padova `room_holdout` plans with the 8.1 grid
> **And** `experiments/csi_bench_hp_lwm_ft.yaml` exists and runs only if time remains
>
> **Given** the gate fails
> **Then** the story is closed with the 8.1 result recorded as the finding, and no Padova runs happen
>
> **And** a short `docs/` note explains how to run on a rented CUDA server (`uv sync`, copying `data/`, `--device cuda`, copying `runs/` back)

**Execution order**, ADD after the 2026-11-10 "Remaining order" paragraph:

> **Remaining order** (sprint-change-proposal-2026-11-25): Story 7.1 → 7.2 → 7.3 (sweep on the Mac) while 8.1 is built; then 8.1 runs on a CUDA server and 8.2 follows if its gate passes. The ImageNet extractor is deferred. Coding happens in sequence, and runs happen on two machines in parallel.

### 4.2 Requirements (`epics.md`)

- **FR15.** OLD: "Run frozen WavesFM, Mantis-8M and one ImageNet vision model as per-window feature extractors…" NEW: "Run frozen WavesFM and Mantis-8M as per-window feature extractors, with the same windows, classifiers and metrics. [CAP-7]"
- **ADD FR21:** "Fine-tune LWM end to end with a classifier head (`train_layers: last_2 | all`), with early stopping on validation, on the same splits, windows and metrics as the frozen methods. [CAP-9, AD-19]"
- **NFR4.** OLD: "…No fine-tuning in this phase." NEW: "Frozen extractors stay frozen: eval mode, inference mode and the checksum test. Only `Trainer` adapters (AD-19) update weights."
- **NFR5.** OLD: "Runs on the local CPU…" NEW: "Runs on the local CPU by default. LWM embedding and fine-tuning may use MPS or CUDA through the runner's device option (AD-12)."
- **FR coverage map:** `FR15: Epic 7 - WavesFM, Mantis-8M extractors` and `FR21: Epic 8 - LWM fine-tuning`.

### 4.3 SPEC (`SPEC.md`) and `candidate-models.md`

- **CAP-7 intent:** remove "and an ImageNet-pretrained vision model".
- **ADD CAP-9:**
  - **intent:** "Researcher can fine-tune LWM on the same data, splits and metrics, to test whether freezing it explains the cross-room drop."
  - **success:** "`report` shows `lwm_ft` rows (last 2 layers, all layers) next to frozen LWM under `time_block` and `room_holdout` on `tor_vergata`, and on Padova if the gate passes."
- **Constraints.**
  - OLD: "No pretraining, fine-tuning or LoRA in this phase." NEW: "No pretraining or LoRA. LWM fine-tuning is allowed only through CAP-9."
  - OLD: "Runs on the local CPU (…). No GPU dependency." NEW: "CPU by default. MPS on the Mac or a rented CUDA server for LWM embedding and fine-tuning."
- **Non-goals.**
  - "Pretraining or fine-tuning any model" becomes "Pretraining any model, or fine-tuning models other than LWM".
  - "GPU or ROCm setup" becomes "ROCm setup".
- **Success signal:** the models become "LWM, WavesFM, Mantis-8M", plus "and fine-tuned LWM rows".
- **Next phase (conditional):** ADD "Triggered 2026-11-25 for LWM fine-tuning only (CAP-9); the other candidates stay conditional."
- **`candidate-models.md`:** move the ImageNet row to "Not used in this phase" with "Deferred 2026-11-25: generic baseline, least informative about the cross-room question; one extractor to add later."

### 4.4 Architecture (`ARCHITECTURE-SPINE.md`)

**ADD AD-19 — Trainable models sit behind a `Trainer` port**

> - **Binds:** `Trainer`
> - **Prevents:** a second pipeline for fine-tuning, and validation or test leaking into training
> - **Rule:**
>   - A `Trainer` adapter takes train and validation windows (after the preprocessing chain) and returns a fitted predictor. The runner scores it with the same evaluator and store as heads (AD-11, AD-13).
>   - It never sees test before scoring, and it stops early on validation only.
>   - Its config states which weights train (`train_layers`). Its checkpoint hash, epochs run and timing go into provenance.
>   - The device comes from the runner (AD-12). Seeds are set by the runner. Results across devices may differ by floating-point noise.
>   - Third-party model code stays in the adapter's `_vendor/` (AD-15). `lwm_ft` reuses the `lwm` vendor code.

**AD-8.** OLD: "Models are run in `eval()` mode under `torch.inference_mode()`. A contract test checks that parameter checksums are unchanged after extraction." NEW: "Frozen extractors run in `eval()` mode under `torch.inference_mode()`, and a contract test checks that parameter checksums are unchanged after extraction. Weight updates happen only in `Trainer` adapters (AD-19)."

**Deferred table:**

- "Training deep networks (…fine-tuning or LoRA…)": change to "Self-supervised pretraining, LoRA, and CNNs or Transformers on raw CSI. LWM fine-tuning moved to AD-19 on 2026-11-25."
- "GPU / cloud execution": change to "Done for MPS and CUDA (AD-12, Story 6.5). Rented servers are documented in Story 8.2."
- "ImageNet backbone choice": change to "ImageNet extractor deferred 2026-11-25. Pick and pin the backbone if it is added."

**Capability map:**

- CAP-7 becomes `extractors/{wavesfm, mantis}`.
- ADD the row `CAP-9 LWM fine-tuning | trainers/lwm_ft | AD-8, AD-11, AD-12, AD-15, AD-19`.

The overview line "AD-1 to AD-18" in `epics.md` becomes "AD-1 to AD-19".

### 4.5 Tracking (`sprint-status.yaml`)

- ADD the comment: `# Remaining order 2026-11-25 (sprint-change-proposal-2026-11-25): 7.1, 7.2, 7.3 (Mac) in parallel with 8.1 (CUDA server), then 8.2 if gated in`
- Under `epic-7`:
  - REMOVE `7-3-imagenet-vision-model-extractor`.
  - RENAME `7-4-full-comparison-sweep` to `7-3-frozen-model-sweep: backlog`.
- ADD:
  - `epic-8: backlog`
  - `8-1-trainable-path-and-lwm-fine-tune-on-own-dataset: backlog`
  - `8-2-lwm-fine-tune-on-public-datasets-gated: backlog`
  - `epic-8-retrospective: optional`
- `last_updated: 2026-11-25`.

## 5. Implementation handoff

- **Scope:** Moderate. One story is dropped, one epic is added, and the SPEC and spine get amendments. There is no replan.
- **Developer (`bmad-build`, a fresh context per story):** 7.1 → 7.2 → 7.3 → 8.1 → 8.2.
- **Researcher:**
  - Keep 6.7 and then 7.3 running on the Mac (`--device mps`).
  - Rent a CUDA server on day 3 and copy `data/` to it.
  - Copy `runs/` back for `report`.
- **Success criteria:**
  - 7.1 and 7.2: the strict-load and checksum tests pass, and one smoke run per dataset works.
  - 7.3: `report` shows WavesFM and Mantis rows in every section, including both cross-room sections.
  - 8.1: `lwm_ft` rows sit next to frozen LWM on `tor_vergata` under `time_block` and `room_holdout`, with confidence intervals and recorded training time.
  - 8.2: Padova `room_holdout` `lwm_ft` rows exist, or the gate result is recorded.
