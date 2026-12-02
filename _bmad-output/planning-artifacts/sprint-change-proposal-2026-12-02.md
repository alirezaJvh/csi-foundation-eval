# Sprint Change Proposal: CSI-Bench cross-environment on all devices (Story 8.4)

Date: 2026-12-02 · Author: Alireza (with Claude) · Mode: Batch · Scope: Minor · Status: approved 2026-12-02, applied
Inputs: Story 8.3 spec and its `report` section `csi_bench_hp / room_holdout`; CSI-Bench paper (arXiv 2505.21866v2, Tables 7, 13 and Appendix A.9); the official HAR split files in `data/csi_bench/official_har/`; raw `.mat` and `.h5` files from `data/csi_bench/CSI-Bench.zip`; `epics.md` Story 6.4; `ARCHITECTURE-SPINE.md` AD-4; `epic-8-context.md`

## 1. Issue summary

Story 8.3 (status `review`) compares our frozen models and classical ML with the CSI-Bench paper's Table 13 on the E05 cross-environment protocol. Our runs use the HP devices only. The paper trains and tests on the full multi-device data. So the gap between our numbers and the paper's mixes the method with a difference in data. The researcher wants the data side matched, so that only the models differ.

Issue type: new requirement from the study owner, found while reading the 8.3 results against the paper.

Evidence, checked 2026-12-02:

- **The official split uses 8 devices for training and 10 for testing.** The counts below are samples, the paper's 500-step segments:

  | Official file | Samples | Devices | Environments | Users |
  |---|---|---|---|---|
  | `train_id.json` | 21,473 | 8: all except AmazonPlug and EchoSpot; HP 7,117 (33%) | E01–E04, E06, E27 | U01, U03, U04, U05, U06, U22 |
  | `val_id.json` | 4,601 | the same 8 | the same | the same |
  | `test_cross_env.json` | 6,650 | all 10; HP 1,672 (25%) | E05 | U05 |

  AmazonPlug and EchoSpot are the paper's cross-device hold-out. They never appear in training, but they are in the E05 test set. So the cross-environment test also contains two unseen devices.
- **The paper flattens every antenna link into one feature axis and uses 500 time steps for every device.** The paper's h5 samples are `CSI_amps (232, 500, 1)` for HP and `(56, 500, 1)` for the other 9 devices: 232 = 2 tx × 2 rx × 58 subcarriers and 56 = 4 × 14. They are amplitude only. "Antennas not spelled out" therefore means all links are flattened, not a setting we can copy.
- **The raw complex CSI exists for all 10 devices.** HP is `(2 tx, 2 rx, 58, packets)`. The other 9 devices are `(1, 4, 14, packets)`.
- **What the 4 rows of the non-HP devices are is still open.**
  - Neighbouring subcarriers within a row are strongly correlated over time (0.49–0.98).
  - The boundary between rows, and the same column across rows, are not correlated (−0.15 to 0.19).
  - So the rows are not contiguous or interleaved subcarrier groups. They behave like 4 independent channels.
  - Table 7 lists these devices as 1×1 hardware, so the rows are not receive antennas either.
- **Packet rates differ.** Measured from `mactimer` in µs, one file per device:
  - HP: median 8,029 µs between packets, about 124.5 Hz.
  - The 8 regular non-HP devices: median 10,020 µs, about 99.8 Hz.
  - EightreePlug: bursty (median 142 µs, 95th percentile 100 ms), about 99 Hz on average.

  The paper's 500 steps are therefore 4.0 s on HP and about 5.0 s on the other devices.
- **Story 6.4 planned for this.** `epics.md`: *"The 1×4×14 devices are a later, separate adapter."* That story excluded EightreePlug for its timing, but the paper keeps it.

## 2. Impact analysis

- **Epic 8:** add Story 8.4. Story 8.3 stays valid and unchanged as the HP-only result, with plan `e860715541d5`, its run ids and its report column.
- **Other epics:** no change.
- **SPEC (PRD role):** no change. CSI-Bench is already in scope (`datasets.md`).
- **Architecture, AD-4:**
  - The `Recording` contract already fixes the axis order `(antennas, packets, subcarriers)`, not a size, so recordings of different shapes fit.
  - One clarification is needed. In the new adapter, `antenna_ids` holds a **link or row index**, not a receive-antenna index. For HP that is tx×rx links 0–3; for the other devices, raw rows 0–3.
  - This is a one-line note on AD-4, not a new decision.
- **Code:**
  - A new `DatasetSource`, `csi_bench_har`. `csi_bench_hp` stays untouched, so the 8.3 hashes hold.
  - The `room_holdout` splitter gains a `train_exclude` option, because the official split drops AmazonPlug and EchoSpot from training only. The existing `exclude` empties a recording everywhere, test included.
  - A new split plan, a new sweep and a `report` column.
- **Compute:** about 4.5× the training data of 8.3, on MPS. Three seeds cost little more than one for the frozen extractors, because the embeddings are cached and only the heads retrain.

## 3. Recommended approach

**Direct adjustment:** one new story in Epic 8. Effort is about 1.5–2 days of code, plus the sweep time on the Mac.

Risks:
- The meaning of the 4 rows may stay unknown. Mitigation: record it as an open point and treat the rows as 4 channels, as the paper's flattening already does.
- The pipeline may not handle different subcarrier counts within one dataset. Mitigation: the story's first task is a smoke run, which fails fast.
- MPS time. Mitigation: run the cheap heads first, as in earlier sweeps.

Decisions taken in this proposal (change any in review):

| # | Decision | Choice | Why |
|---|---|---|---|
| D1 | Devices | Train and validate on the official 8 devices; test on all 10 in E05 | Exactly the paper's `train_id.json` / `test_cross_env.json` |
| D2 | Input shape | Every recording becomes 4 rows. HP: tx×rx links `[tx0rx0, tx0rx1, tx1rx0, tx1rx1]` × 58 subcarriers. Others: raw rows 0–3 × 14 subcarriers. Complex CSI | Uses all the data the paper uses. LWM takes 1–4 rows and any subcarrier count, with no padding. WavesFM and Mantis average rows, as in 8.3 |
| D3 | Window | 500 packets, stride 250, gap 500 | The paper's sample length, in packets for every device (4.0 s HP, 5.0 s others) |
| D4 | EightreePlug | Include | The paper trains on it (1,858 samples). Its bursty timing is noted in the report |
| D5 | Models | Frozen only: LWM v1.1 (`lwm_rescale_phase`, `cls`, `mean_std`, logreg/mlp/svm), WavesFM (the 8.3 grid), Mantis-8M (the 8.3 grid), classical `amplitude_stats` (knn/rf/svm) | Same grids as 8.3, so the two tables line up. No fine-tuning |
| D6 | `paper_beamforming` | Dropped from 8.4 | It needs 2 real receive antennas, which the 9 other devices don't have. Its HP-only number stays in 8.3 |
| D7 | Seeds | `seeds: [0, 1, 2]`, reported as mean ± std, plus the CI of seed 0 | Matches the paper's 3 runs |
| D8 | Metrics | Macro-F1, weighted F1 and accuracy | The paper's F1 is weighted |

## 4. Detailed change proposals

### 4.1 `epics.md`: add Story 8.4 at the end of Epic 8 (after Story 8.2)

OLD: Epic 8 ends with Story 8.2. Story 8.3 is tracked in `sprint-status.yaml` and `epic-8-context.md` only.

NEW, appended to Epic 8:

```markdown
### Story 8.4: CSI-Bench cross-environment on all devices, matching the paper's data

As a researcher,
I want the CSI-Bench E05 cross-environment comparison rerun on the same devices and samples as the paper's official split,
So that the gap to the paper's Table 13 reflects the models, not a smaller dataset.

**Acceptance Criteria:**

**Given** the raw `Multitask/sub_Human_mat` files of all 10 devices
**When** a new `DatasetSource` `csi_bench_har` loads them
**Then** each recording is complex64 `(4, packets, subcarriers)`: HP as tx×rx links [tx0rx0, tx0rx1, tx1rx0, tx1rx1] × 58, the other devices as raw rows 0–3 × 14
**And** `antenna_ids` holds the link or row index, and `recording_id` keeps the `device_<name>` path segment
**And** it passes the `DatasetSource` contract test, `describe` works, and `csi_bench_hp` is unchanged

**Given** `RoomHoldout` gains `train_exclude: list[str] = []` (segments dropped from train and val only)
**When** the plan is train E01–E04, E06, E27 → test E05, gap 500, `exclude: [user_U02]`, `train_exclude: [device_AmazonPlug, device_EchoSpot]`
**Then** train and val hold exactly the 8 devices and 6 users of the official `train_id.json` / `val_id.json`, and test holds all 10 devices of `test_cross_env.json`
**And** a test checks those device, environment and user sets against the official files
**And** a plan without `train_exclude` dumps the same params and hash as today

**Given** `experiments/csi_bench_har_cross_env.yaml` with window 500, stride 250, seeds [0, 1, 2], and the 8.3 grids for frozen LWM, WavesFM, Mantis-8M and classical `amplitude_stats` (no `paper_beamforming`)
**When** a one-run smoke run passes, then `sweep` and `report` run
**Then** the `csi_bench_har / room_holdout` section shows macro-F1, weighted F1 and accuracy (mean ± std over seeds) next to the Table 13 block
**And** the Table 13 note says the data now matches (8 train devices, 10 test devices, 500-step samples) and that the remaining differences are input (complex vs amplitude), frozen vs trained models, and variant selection

**And** the open question of what the 4 rows of the 1×4×14 devices are is recorded in the story spec, with the correlation evidence
```

Rationale: this is the new requirement; it reuses every pipeline stage.

### 4.2 `ARCHITECTURE-SPINE.md` AD-4: one clarifying line

OLD:
```
- `antenna_ids`: the original receiver antenna index of each row.
```
NEW:
```
- `antenna_ids`: the original receiver antenna index of each row. For devices that report several tx×rx links or unnamed channel rows (`csi_bench_har`), it is the link or row index the `DatasetSource` documents.
```
Rationale: keeps the contract honest for the new adapter; no stage changes.

### 4.3 `epic-8-context.md`: Stories list and dependencies

Add to **Stories**:
```
- Story 8.4: CSI-Bench cross-environment on all devices — new `csi_bench_har` source (10 devices, 4 rows, complex), `RoomHoldout.train_exclude`, official-split E05 plan, w500 stride 250, seeds 0–2, frozen LWM / WavesFM / Mantis / `amplitude_stats`, Table 13 block
```
Add to **Cross-Story Dependencies**:
```
- 8.4 depends on 8.3 (`exclude`, `wF1` cells, the Table 13 block) and keeps 8.3's HP-only plan and runs unchanged.
```

### 4.4 `sprint-status.yaml`

OLD:
```yaml
  8-3-csi-bench-cross-env-paper-comparison: review
  epic-8-retrospective: optional
```
NEW:
```yaml
  8-3-csi-bench-cross-env-paper-comparison: review
  8-4-csi-bench-all-devices-cross-env: backlog
  epic-8-retrospective: optional
```

## 5. Implementation handoff

- **Scope:** Minor. One story inside an in-progress epic; no replan.
- **Route:** Developer agent, `bmad-build` on Story 8.4, in a fresh context. Optionally run `bmad-code-review` on 8.3 first and close it, so 8.4 builds on reviewed code.
- **Success criteria:**
  1. The device, environment and user sets of the new plan equal the official split files.
  2. All sweep runs are `done` and not dirty.
  3. `report` shows the `csi_bench_har / room_holdout` section with mean ± std over 3 seeds, next to Table 13.
  4. The 8.3 column and hashes are unchanged.
