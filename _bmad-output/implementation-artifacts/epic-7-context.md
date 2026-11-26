# Epic 7 Context: Other pretrained models

<!-- Compiled from planning artifacts. Edit freely. Regenerate with compile-epic-context if planning docs change. -->

## Goal

Add WavesFM and Mantis-8M as frozen, per-window feature extractors so they appear as rows in the same comparison table as classical ML and frozen LWM, scored on identical splits, windows, heads and metrics on every verified dataset (`tor_vergata`, Padova, CSI-Bench). Each model is exactly one new extractor adapter; nothing else in the pipeline changes. WavesFM is LWM's direct peer (the only other wireless foundation model with public weights and a built-in WiFi activity task, pretrained partly on real data), which tests whether real-data pretraining helps across rooms. Mantis-8M is a general time-series foundation model. The ImageNet extractor is deferred.

## Stories

- Story 7.1: WavesFM extractor
- Story 7.2: Mantis-8M extractor
- Story 7.3: Frozen-model sweep

## Requirements & Constraints

- Every method gets identical splits, windows and metrics; extractors read only their window's packets and compute no statistics across windows.
- Frozen extractors run in `eval()` under `torch.inference_mode()`; a contract test proves parameter checksums are unchanged after extraction.
- After extraction, features must be finite with no constant dimension (runner raises `ExtractorError` otherwise); adapters must pass the NaN/constant checks on smoke data.
- Extractors work in batches and never hold all inputs at once (11 GB RAM budget). Device comes from the runner (`cpu` default, `mps`/`cuda` via `--device`); adapters never choose it.
- Weights revisions are recorded in provenance and enter the cache key / `run_id`.
- Code quality: ruff and ty pass (`_vendor/` excluded); every port has a contract test that each of its adapters runs.
- Acceptance signal for 7.1/7.2: strict-load and checksum tests pass, and one smoke run per dataset works.

## Technical Decisions

- **Granularity:** both are `per_window` extractors returning a `FeatureMatrix` with unique, family-prefixed `feature_names`; their configs set `pooler: null`. Each declares `requires` (phase / antenna count) and `min_window_len`.
- **Input:** time × subcarrier amplitude windows. Model-specific formatting (WavesFM 224×224 resize, Mantis channel layout) stays inside the extractor, never in shared preprocessing.
- **Registration:** `@register("extractor", "<name>")` with registry names `wavesfm` and `mantis`; pydantic `Params` plus integer `VERSION` (bump when output can change); `batch_size`/`device`-like params are `affects_result=False`.
- **Third-party code (WavesFM):** vendored into `adapters/extractors/wavesfm/_vendor/` (`models_vit.py`, `pos_embed.py`) from GitHub `AhmedTarek62/wavesfm` @ `0279d3b11afd7691f2565a8361a5d0d60b3ae363`; `_vendor/SOURCE.md` records URL, full sha, every local edit and constructor args. Only this adapter imports it. The `_vendor` hash enters `run_id`.
- **Weights:** fetched with `huggingface_hub` at pinned full shas into `.cache/weights/`, loaded with `map_location="cpu"`. WavesFM: HF `ahmedaboulfo/wavesfm` @ `6a63011e7cbc4ea05ec664d02643e7330c9cc503` (`wavesfm-v1p0.pth`), key remap `vis_patch_embed.0.*` → `vis_patch_embed.*` done explicitly in the adapter; strict-load test allows only missing head keys and no unexpected keys. Mantis: HF `paris-noah/Mantis-8M` @ `bc7d5ab40c02133386a28e2c127f35c17c86901d` via the `mantis-tsfm` package.
- **Pinned stack:** timm 1.0.30 exactly (WavesFM imports private `timm.models._manipulate`); mantis-tsfm 1.1.0; pandas 3.0.6 override because mantis-tsfm caps pandas.
- **Packaged model (Mantis):** `mantis-tsfm` is an ordinary dependency imported only in `adapters/extractors/mantis.py` (single module, no `_vendor/`), with the weights revision pinned.
- **Imports:** adapters import only `core` and their own `_vendor/`; enforced by import-linter.
- **Selection:** `feature_selection` defaults to `null` for pretrained embeddings.

## Cross-Story Dependencies

- Builds on Epic 5's frozen-extractor patterns (LWM adapter, vendoring, strict-load and checksum tests) and Epic 6's dataset loaders and committed plans.
- 7.3 needs both 7.1 and 7.2: `experiments/full_comparison.yaml` covers classical, paper reference, LWM, WavesFM and Mantis on `tor_vergata` (time_block + both room_holdout), Padova (room_holdout) and each public dataset (time_block), run with `--device mps`.
- Epic 8 (LWM fine-tune, CUDA server) runs in parallel with 7.3 on another machine.
