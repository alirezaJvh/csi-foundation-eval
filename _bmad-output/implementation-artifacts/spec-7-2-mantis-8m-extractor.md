---
title: 'Mantis-8M extractor'
type: 'feature'
created: '2026-11-26'
status: 'done'
baseline_commit: '4cf6ac4057b113781b014416a69497269c9da112'
route: 'dispatch'
review_loop_iteration: 0
context:
  - '{project-root}/_bmad-output/implementation-artifacts/epic-7-context.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** The comparison has no general time-series foundation model, so it cannot show whether a model pretrained on generic series (not wireless channels) holds up across rooms where LWM fails.

**Approach:** Add a frozen, per-window `mantis` extractor that loads `paris-noah/Mantis-8M` at the pinned revision through `mantis-tsfm`. It feeds each window's subcarrier amplitude series as input channels, after a channel-reduction step chosen by a param, and returns one feature vector per window.

## Boundaries & Constraints

**Always:**
- Weights: HF `paris-noah/Mantis-8M` `model.safetensors` @ `bc7d5ab40c02133386a28e2c127f35c17c86901d`, into `.cache/weights/` via `hf_hub_download`. Model class `mantis.architecture.MantisV1` with the repo's `config.json` arguments (seq_len 512, hidden 256, 32 patches, depth 6).
- Strict load. The checkpoint's `vit_unit.*` keys are renamed by MantisV1's own load hook. The only keys allowed to be missing are the two non-learned `tokgen_unit.scalar_encoders.{0,1}.scales` buffers, which are filled from the constructor default `[1e-4 … 1e4]`. Any other missing or unexpected key raises `ExtractorError`. The weights must equal what upstream `from_pretrained` loads.
- Frozen: built on the meta device (no global RNG draw), `eval()`, `inference_mode`, `requires_grad=False`, checksum unchanged after extraction. Runs on `torch.get_default_device()`; features return as CPU float32. `parallel_extraction = False`.
- Each channel's series is linearly resized to 512 (`F.interpolate`, `mode="linear"`, `align_corners=False`, as Mantis's own crop-resize does) and embedded independently, as upstream `MantisTrainer.transform` does; per-channel embeddings are concatenated in channel order. No extra normalization: Mantis z-scores each series itself and encodes its mean/std.
- **Decision (2026-11-26): antennas → mean amplitude over the window's antennas**, so the channels are the subcarriers (as WavesFM); the feature count does not depend on the antenna count.
- **Decision (2026-11-26): `channel_adapter: none | mean | rand`, default `rand` with `n_channels = 8`.** `none` = every subcarrier channel; `mean` = mean over subcarriers (1 channel); `rand` = Mantis's `MultichannelProjector(new_num_channels=n_channels, base_projector="rand")` with a fixed `random_state` of 0, fitted on the shape only, so it is data-independent. `n_channels` greater than the subcarrier count raises `ExtractorError`. PCA/SVD/variance selection are excluded.
- `granularity = "per_window"`, `requires = {"phase": False, "n_antennas": "any"}`, `min_window_len = 2`, `VERSION`, `WEIGHTS_REVISION`; `batch_size` is `affects_result=False`. `mantis-tsfm` stays `==1.1.0`. Imported only in `adapters/extractors/mantis.py`.

**Never:**
- No change to other adapters, presets, experiment YAMLs or committed plans; no sweep file (Story 7.3). No fine-tuning, no trainable `LinearChannelCombiner`. No channel reduction fitted across windows (PCA/SVD/variance selector need train-set statistics; extractors compute none).

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Happy path | n complex windows `(ant, w, sc)`, any ant/sc/w ≥ 2 | float32 `(n, C·256)`, names `mantis.<embedding>.c<j>.<i>`, finite | N/A |
| Batching | same windows, any `batch_size`, alone or batched | equal within atol 1e-5 | N/A |
| Constant window | all-equal amplitude | finite features | N/A |
| Bad input | empty list, non-array, non-3-D, real dtype, 0 antennas/subcarriers, < 2 packets, non-finite | rejected before model load | `ExtractorError` |

</frozen-after-approval>

## Code Map

- `src/csi_bench/adapters/extractors/wavesfm/adapter.py` -- template to mirror: `_get_model` device following, batched `inference_mode`, row copy (`np.array(..., copy=True)`) so outputs do not pin batch tensors, `_validate`, `parallel_extraction = False`.
- `.venv/.../mantis/architecture/version1.py` -- `MantisV1(device=..., output_token="cls_token"|"mean_token")`; `TransformerUnit` draws `torch.randn` at init (hence the meta build); load hook `rename_vit_unit_weights_hook`; the overridden `.to(device)` sets `self.device`.
- `.venv/.../mantis/adapters/projector.py` -- `MultichannelProjector` (for `rand`; `fit` uses only the shape with a fixed `random_state`).
- `src/csi_bench/config/experiment.py:291` -- `WEIGHTS_REVISION` enters the run_id body and provenance automatically; no `VENDOR_HASH` (no vendored code).
- `tests/contracts/extractor.py` -- `check_feature_extractor(..., atol=1e-5)`.
- `tests/test_wavesfm.py` -- test layout to mirror (weights pin, strict load, contract, batch invariance, frozen checksum, RNG untouched, device follow, bad input, discovery/config, run_id body, package pin, in-process extraction).
- Verified in planning: meta build leaves the RNG unchanged; strict load after filling `scales` matches `from_pretrained` output exactly (max diff 0).

## Tasks & Acceptance

**Execution:**
- [x] `src/csi_bench/adapters/extractors/mantis.py` -- `@register("extractor", "mantis")`; `Params`: `embedding: cls | mean` (default `cls`), `channel_adapter` (default `rand`), `n_channels` (default 8, ≥ 1), `batch_size` (default 256, `affects_result=False`); `load_model(weights_path=None)` per Boundaries; `window_series` (window → `(C, 512)` float32); `extract` batches series through the model.
- [x] `tests/test_mantis.py` -- mirror `test_wavesfm.py`: weights cached at the pinned revision, strict-load key sets and equality with `from_pretrained`, contract, channel layout and reduction, resize, batch-size invariance, frozen checksum, RNG untouched, device follow, I/O matrix, discovery and config errors, run_id body carries `weights_revision`, `mantis-tsfm==1.1.0` pin, in-process extraction.

**Acceptance Criteria:**
- Given a `mantis` config on each dataset (`tor_vergata`, `padova`, `csi_bench_hp`), when `csi-bench run` executes a small-stride smoke config, then it finishes `done` with finite, non-constant features and provenance records the weights revision.

### Review Findings

Code review 2026-11-26 (Blind Hunter, Edge Case Hunter, Verification Gap, Acceptance Auditor).

- [x] [Review][Patch] `n_channels` enters run_id even when `channel_adapter` is `none`/`mean`: only `rand` reads it, so `{mean}` and `{mean, n_channels: 4}` give identical features under different run_ids. Decided 2026-11-26: reject an explicitly set `n_channels` unless `channel_adapter == "rand"` (model_validator on `Params`; default-hashed run_ids unchanged) [src/csi_bench/adapters/extractors/mantis.py:172]
- [x] [Review][Patch] `extract` materializes every window's resized series (list + `torch.cat` copy) before batching, breaking the epic rule "never hold all inputs at once"; with `none` on 242 subcarriers ≈ 0.5 MB/window ×2. Build series per batch as WavesFM does, and document that `batch_size` counts series [src/csi_bench/adapters/extractors/mantis.py:206]
- [x] [Review][Patch] No test covers `provenance["extractors"]` `vendor_hash` (WavesFM/LWM) or `package_versions["timm"]`; dropping either from `run.py` keeps the suite green. Add a WavesFM provenance test mirroring the Mantis one [src/csi_bench/runner/run.py:453]
- [x] [Review][Patch] Strict-load tests read `CHECKPOINT` without the fixture that downloads it, so they fail with FileNotFoundError when run alone on a fresh checkout; take the `model` fixture [tests/test_mantis.py:123]
- [x] [Review][Patch] `PACKAGES` omits `huggingface-hub` and `safetensors`, which resolve and decode the weights; add them [src/csi_bench/runner/run.py:62]
- [x] [Review][Defer] Weights cache `.cache/weights` is relative to the working directory, and `hf_hub_download` errors surface raw mid-run (tests needing network carry no marker) [src/csi_bench/adapters/extractors/mantis.py:33] — deferred: pre-existing pattern shared with LWM and WavesFM
- [x] [Review][Defer] New epic-7-context bullet ("`mantis-tsfm` … imported only in `mantis.py`") contradicts the next line ("adapters import only `core` and their own `_vendor/`") [_bmad-output/implementation-artifacts/epic-7-context.md:33] — deferred: fix edits an agent-context file; lint-imports passes, so only the wording is off

Rejected:
- false — Provenance lacks extractor params: the runner saves the full config per run (`run.py:893`).
- false — `MODEL_ARGS` vs `config.json` and hard-coded `DEFAULT_SCALES` / own `vit_unit` rename: equality with upstream `from_pretrained` is tested tensor by tensor.
- false — Seed via private `base_projector_`: `fit` does not rebuild it (verified in mantis-tsfm 1.1.0, pinned exactly).
- false — complex128 above float32 max passes validation: unrealistic CSI, and it fails loudly as non-finite features.
- false — Spec `done` vs sprint `review`: status is synced at the end of this review.
- low — `rand` with mixed subcarrier counts uses different projections: each dataset has a fixed subcarrier count, so unreachable; fix adds a guard.
- low — Unknown `channel_adapter` in public `window_series`: `Params` is a `Literal`; fix adds a branch.
- low — No golden value for the `rand` projection: scikit-learn and mantis-tsfm are pinned exactly.
- low — Provenance/run_id logic duplicated between `run.py` and `config/experiment.py`: drift needs a new attribute; fix adds a shared helper.
- low — No Mantis licence record: not a code defect.
- spec — Linear resize without anti-aliasing: the spec mandates upstream's resize.
- spec — Runner change exceeds "nothing else changes": the AC requires provenance to record the revision; disclosed in the notes.
- spec — Smoke runs not in the diff: evidence recorded in the notes; not a code defect.

## Implementation Notes

- Implemented directly in the main session (no subagent). Not committed (user's request). Code review 2026-11-26: 5 patches applied (see Review Findings); full suite 794 passed, 1 skipped, same pre-existing notebook failure.
- Files: `src/csi_bench/adapters/extractors/mantis.py` (new), `tests/test_mantis.py` (new, 67 tests), `src/csi_bench/runner/run.py`, `tests/test_run.py`. Weights cached under `.cache/weights/models--paris-noah--Mantis-8M/`.
- Load path: safetensors → rename `vit_unit.*` → `transf_unit.*` → key sets must match exactly except the two `scales` buffers (a checkpoint carrying them also fails) → buffers filled with `DEFAULT_SCALES` → `load_state_dict(strict=True, assign=True)` on the meta-built model. Test pins equality with upstream `from_pretrained` (every tensor equal).
- Embeddings come from `tokgen_unit` + `transf_unit(..., output_token=...)` directly, so the shared model's `output_token` attribute is never mutated. `rand` projectors are cached per subcarrier count; a call mixing subcarrier counts under `none` raises `ExtractorError` before model load.
- Surprise: the AC "weights revision is recorded in provenance" was not met by the runner for any extractor (LWM/WavesFM included): `WEIGHTS_REVISION` entered only the run_id body. Added `provenance["extractors"]` (name, version, and `vendor_hash`/`weights_revision` when declared) and `timm`/`mantis-tsfm` to `PACKAGES`. Additive only: run_ids unchanged. `test_provenance_git_state` now calls `discover()` because provenance reads the registry.
- Smoke runs (scratchpad store, `--device mps --workers 4`, default `rand`/8 channels/`cls`, `logreg`), all `done`, extraction in-process (`path=slices`): `tor_vergata` r1 ant2 w40/40 (3.8 s, test macro-F1 0.847); `csi_bench_hp` E01 ant2 w122/122 split d6b97e4f25b3 (46 s, 0.721); `padova` bedroom ant4 w173/86 split 5cfd50d7d8ae (44 s total, extraction 35 s). Provenance shows `{'name': 'mantis', 'version': 1, 'weights_revision': 'bc7d5ab4…'}`, `mantis-tsfm 1.1.0`, `timm 1.0.30`.
- Verification: full suite 790 passed, 1 skipped; the one failure (`test_notebooks_import_only_results_api`) is the pre-existing untracked notebook, as in 7.1. `ruff check/format src tests` clean; import-linter 6/6 kept; `ty` 12 pre-existing diagnostics, none in this change.

## Spec Change Log

## Review Triage Log

## Verification

**Commands:**
- `uv run pytest tests/test_mantis.py tests/test_wavesfm.py tests/test_discovery.py tests/test_layering.py` -- pass
- `uv run pytest` -- full suite passes (known unrelated failure: untracked notebook import test)
- `uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run lint-imports` -- clean (ty: only pre-existing diagnostics)
