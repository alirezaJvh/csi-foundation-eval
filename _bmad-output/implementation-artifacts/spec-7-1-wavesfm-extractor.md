---
title: 'WavesFM extractor'
type: 'feature'
created: '2026-11-26'
status: 'done'
baseline_commit: 'e30c0343fd9f92c3bf5c24d0b938bbdc5bf0fc4d'
route: 'dispatch'
review_loop_iteration: 0
context:
  - '{project-root}/_bmad-output/implementation-artifacts/epic-7-context.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Only LWM represents wireless foundation models in the comparison; WavesFM, the one other wireless FM with public weights and a built-in WiFi sensing task, has no extractor, so it cannot appear as a row.

**Approach:** Add a frozen, per-window `wavesfm` extractor adapter: vendor the pinned model code, load the pinned pretraining checkpoint with an explicit key remap, turn each window's amplitude into one 224×224 image inside the adapter, and return one encoder feature vector per window.

## Boundaries & Constraints

**Always:**
- `_vendor/` holds `models_vit.py` and `pos_embed.py` from `AhmedTarek62/wavesfm` @ `0279d3b11afd7691f2565a8361a5d0d60b3ae363`; the only edit is `from pos_embed import` → `from .pos_embed import`. `SOURCE.md` records URL, sha, that edit, file sha256s and the model args (`vit_multi_small`, `modality="vision"`, 1 channel, 224/16, `use_conditional_ln=True`, `global_pool="token"`).
- Weights: HF `ahmedaboulfo/wavesfm` `wavesfm-v1p0.pth` @ `6a63011e7cbc4ea05ec664d02643e7330c9cc503`, `map_location="cpu"`, into `.cache/weights/`. Remap `vis_patch_embed.0.*` → `vis_patch_embed.*` in the adapter. Missing keys may be only `head.*`; no unexpected keys after an explicit, enumerated drop of pretraining-only keys (MAE decoder, `mask_token`, IQ branch, and the non-persistent `vis_pos_embed`, which must equal the recomputed buffer).
- Frozen: built on the meta device (no global RNG draw), `eval()`, `inference_mode`, `requires_grad=False`; checksum unchanged after extraction. Model runs on `torch.get_default_device()`; features return as CPU float32.
- **Decision (2026-11-26): antennas → one channel by mean amplitude** over the window's antennas (256 features for any antenna count; matches upstream's `avg` channel-adapter init).
- **Decision (2026-11-26): per-window z-score** of each resized image (zero mean, unit std; a constant image maps to zeros). Upstream's fixed dataset constants are not used.
- `granularity = "per_window"`, `requires = {"phase": False, "n_antennas": "any"}`, `min_window_len = 2`, `VERSION`, `VENDOR_HASH`, `WEIGHTS_REVISION`; `batch_size` is `affects_result=False`. timm stays `==1.0.30`.

**Never:**
- No change to other adapters, presets, experiment YAMLs or committed plans; no sweep file (Story 7.3). No fine-tuning, no channel adapter, no upstream `hub.from_pretrained`.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Happy path | n complex windows `(ant, w, sc)`, any ant/sc | float32 `(n, 256)`, names `wavesfm.<embedding>.<i>`, finite | N/A |
| Batching | same windows, any `batch_size`, alone or batched | equal within atol 1e-5 | N/A |
| Constant window | all-equal amplitude | finite features (no divide-by-zero) | N/A |
| Bad input | empty list, non-array, non-3-D, real dtype, 0 packets/subcarriers, non-finite | rejected before model load | `ExtractorError` |

</frozen-after-approval>

## Code Map

- `src/csi_bench/adapters/extractors/lwm/adapter.py` -- template: `vendor_hash`, `load_model` (meta build, `assign=True`), `_get_model` device following, batched `inference_mode`, `_validate`.
- `src/csi_bench/adapters/extractors/amplitude_stats.py` -- per-window `extract(window_slices) -> FeatureMatrix` shape.
- `src/csi_bench/runner/run.py:591` -- workers>1 forks per-window extractors (`_extract_parallel`); a torch model must stay in-process (fork after torch/MPS init is unsafe, and each child would reload the model).
- `src/csi_bench/config/experiment.py:289` -- `VENDOR_HASH`/`WEIGHTS_REVISION` enter the run_id body automatically.
- `tests/contracts/extractor.py` -- `check_feature_extractor` compares single vs batch at atol 0; batched ViT matmul is not bit-exact (measured 7.7e-7).
- `tests/test_lwm.py` -- test layout to mirror (vendor, weights, contract, frozen, RNG, device, bad input, config).
- Upstream `preprocessing/preprocess_csi_sensing.py` -- image layout `(subcarriers, time)` rows×cols, bicubic antialiased resize to 224.

## Tasks & Acceptance

**Execution:**
- [x] `src/csi_bench/adapters/extractors/wavesfm/_vendor/{models_vit.py, pos_embed.py, __init__.py, SOURCE.md}` -- vendor per Boundaries.
- [x] `src/csi_bench/adapters/extractors/wavesfm/{__init__.py, adapter.py}` -- `@register("extractor", "wavesfm")`; `Params`: `embedding: cls | patch_mean` (default `cls`), `batch_size` (default 64); `load_model`, `remap_keys`, `PRETRAINING_ONLY` key set; `extract` builds `(n, 1, 224, 224)` images on CPU (amplitude, layout subcarriers × time, `F.interpolate` bicubic antialias), runs `forward_features` in batches; `parallel_extraction = False`.
- [x] `src/csi_bench/runner/run.py` -- skip `_extract_parallel` when `getattr(extractor, "parallel_extraction", True)` is false.
- [x] `tests/contracts/extractor.py` -- `atol` kwarg on `check_feature_extractor` (default 0).
- [x] `tests/test_wavesfm.py` -- mirror `test_lwm.py`: vendor bytes/edit, strict-load key sets, pos-embed equality, contract, embeddings, batch-size invariance, frozen checksum, RNG untouched, device follow, I/O matrix, run_id body, timm pin, in-process extraction.

**Acceptance Criteria:**
- Given a `wavesfm` config on each dataset (`tor_vergata`, `padova`, `csi_bench_hp`), when `csi-bench run` executes a small-stride smoke config, then it finishes `done` with finite, non-constant features.
- Given `workers > 1`, when a `wavesfm` run extracts, then extraction runs in-process.

### Review Findings

Code review 2026-11-26 (Blind Hunter, Edge Case Hunter, Verification Gap, Acceptance Auditor). Vendored `models_vit.py`/`pos_embed.py` bodies excluded from the reviewed diff.

- [x] [Review][Decision] Vendored code ships without its upstream license — `pos_embed.py` keeps Meta's header pointing at a LICENSE file that is not vendored (MAE code has been released under CC-BY-NC 4.0), and `SOURCE.md` records no license for the WavesFM code or the HF weights. The repo has a GitHub remote, so the copy is redistributed. Options: vendor the upstream LICENSE file(s) and record licenses in SOURCE.md (outside `VENDOR_FILES`, so `VENDOR_HASH`/run_ids stay); add it to `VENDOR_FILES` (changes run_ids); or record only in SOURCE.md. LWM's `_vendor/` has the same gap. **Resolved (option 1):** upstream checked 2026-11-26: WavesFM repo has no license at the pinned commit; `pos_embed.py` is MAE (CC BY-NC 4.0) → `_vendor/LICENSE-MAE` added (outside `VENDOR_FILES`); weights Apache-2.0 per HF card; all recorded in SOURCE.md's Licenses section. Editing SOURCE.md changes `VENDOR_HASH` (no wavesfm results exist yet). LWM deferred.
- [x] [Review][Patch] Load-time drop of pretraining-only keys uses category prefixes, not the enumerated set; absence is never checked [src/csi_bench/adapters/extractors/wavesfm/adapter.py:49-50, 93-97] — `PRETRAINING_ONLY_PREFIXES` silently excuses any `decoder_*`/`iq_*`/`vis_decoder_pred.*` key, a checkpoint missing the MAE keys loads without error (contradicting the "match exactly" note), and a checkpoint without `vis_pos_embed` raises a bare `KeyError` instead of `ExtractorError`. Fix: enumerate the top-level names (the test's `DROPPED_TOPS`) in the adapter and require the dropped top-level set to equal it exactly before the pos-embed comparison.
- [x] [Review][Patch] `parallel_extraction` is undeclared on the `FeatureExtractor` port [src/csi_bench/core/ports.py:44] — the runner reads it via `getattr(..., True)` but the port documents only `uses_context`; add a matching "Optional." comment so the next torch extractor knows to set it.
- [x] [Review][Defer] Fork after torch/MPS init in the same process [src/csi_bench/runner/run.py:591] — deferred: already recorded 2026-11-10 (spec-6-5 review) for LWM; WavesFM opts itself out but a later forked config/extractor in the same sweep (7.3 mixes classical + wavesfm under `--device mps`) still forks after Metal init. Settle with such a sweep on the Mac (`--device mps --workers 4`).
- [x] [Review][Defer] Weights cache is relative to the working directory [src/csi_bench/adapters/extractors/wavesfm/adapter.py:31] — deferred: pre-existing pattern from the LWM adapter (`WEIGHTS_CACHE = ".cache/weights"`); running `csi-bench` from another directory re-downloads the checkpoint there (tests `chdir(ROOT)` around it).

**Rejected**
- `false` — Checkpoint with `head.*` keys breaks the strict load: the pinned checkpoint has none (the strict-load test asserts missing == `head.*` only).
- `false` — Non-dict `torch.load` result: `weights_only=True` on the pinned file; unreachable.
- `false` — Opt-out runner test lacks a positive control: the adjacent `test_parallel_extraction_matches_single_process` uses the identical setup and asserts the parallel path runs.
- `false` — Vendored files missing from the diff: a scoping choice of this review; the meta-buffer and vendor-bytes tests cover them.
- `low` — HF download errors escape as non-`ExtractorError`: mirrors LWM; adds a try/except for a loud failure that is already clear.
- `low` — float32 overflow for amplitudes > ~1e19 (std or cast): unreachable for CSI amplitudes.
- `low` — Near-constant threshold (`std <= 1e-5·|mean|`) widens "constant" and zeros silently: real CSI never has relative spread < 1e-5 except dead windows; documented as Surprise 1; fix would edit the frozen spec.
- `low` — `batch_size` is `affects_result=False` though batches differ ≤ 1e-5: mandated by the spec.
- `low` — `cuda` vs `cuda:0` device compare re-runs `.to()` each call: no-op move, mirrors LWM.
- `low` — AC1 smoke evidence lives only in Implementation Notes: not a code defect; runs are recorded.
- `low` — AC2 tested by composition (runner test + class attribute pin): together they cover the behaviour.
- `low` — Fixed `atol` in the contract: CLS/patch outputs are post-LayerNorm, O(1).
- `low` — Weight file sha256 not checked: HF verifies LFS content on download; revision pinned; mirrors LWM.
- `low` — No golden-value regression test: project-wide gap (run_id omits library versions), not specific to this change.
- `low` — Weight-dependent tests have no network/skip marker: mirrors `test_lwm.py`; one-off download.
- `low` — Weights reloaded per extractor instance: one load per run, seconds.
- `low` — SOURCE.md does not name the private model methods the adapter calls: a vendor refresh is caught by the vendor-bytes and feature tests.
- `low` — Docstring's "as in upstream's preprocessing" has no reference: the spec's Code Map names `preprocessing/preprocess_csi_sensing.py`.
- `low` — Docstring says features never depend on the batch: true up to the 1e-5 matmul noise the spec accepts.

## Implementation Notes

- Implemented directly in the main session (no subagent). Files: `src/csi_bench/adapters/extractors/wavesfm/{__init__.py, adapter.py, _vendor/*}`, `src/csi_bench/runner/run.py` (one condition), `tests/contracts/extractor.py` (`atol`), `tests/test_run.py` (opt-out test), `tests/test_wavesfm.py` (48 tests). Weights cached under `.cache/weights/models--ahmedaboulfo--wavesfm/`.
- Load path: meta build → remap → pretraining-only keys must match `PRETRAINING_ONLY_KEYS`/`_PREFIXES` exactly, any other stray or missing non-head key raises `ExtractorError` → `vis_pos_embed` equality checked → head replaced by `nn.Identity` → `load_state_dict(strict=True, assign=True)`. Checkpoint loads with `weights_only=True`.
- Surprise 1: bicubic resize of a constant image leaves ~1e-7 float noise that the z-score blew up to ±1; a (near-)constant image (`std <= 1e-5·|mean|`) now maps to zeros.
- Surprise 2: `encoded[:, 0].cpu().numpy()` is a view that pinned each batch's whole `(64, 197, 256)` encoder output (~80 KB per window; +4–5 GiB on a Padova run). Rows are now copied; regression test added. LWM has the same pattern — logged in deferred-work (out of scope here).
- Smoke runs (scratchpad results root, not `runs/`), `workers=4`, all `done`, extraction `path=slices` (in-process): `tor_vergata` r1 w40/40 ant2 (MPS, 1.3 s extraction); `padova` bedroom w50/50 ant4 (28,422 windows: MPS 33 s, CPU 191 s; peak 21.0 GiB vs 20.6 GiB for `amplitude_stats` — the ~20 GiB is the Padova load itself); `csi_bench_hp` E01 w122/122 ant2 (MPS 17 s).
- Verification: full suite 719 passed, 1 skipped; the one failure (`test_notebooks_import_only_results_api`) is the untracked `notebooks/02_under_the_hood.ipynb` importing `csi_bench.core`, not this change. `ruff check/format src tests` clean; import-linter 6/6 kept; `ty` has 12 pre-existing diagnostics in untouched code, none in this change.

## Spec Change Log

## Review Triage Log

## Design Notes

The checkpoint is the full MAE pretraining checkpoint (encoder + decoder + IQ branch). Building `vit_multi_small(modality="vision")` and dropping an exact, test-pinned set of pretraining-only keys keeps the "no unexpected keys" guarantee meaningful: any other stray key fails. The head is replaced by `nn.Identity` after loading so no meta tensor survives.

## Verification

**Commands:**
- `uv run pytest tests/test_wavesfm.py tests/test_lwm.py tests/test_discovery.py tests/test_layering.py` -- pass
- `uv run pytest` -- full suite passes
- `uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run lint-imports` -- clean
