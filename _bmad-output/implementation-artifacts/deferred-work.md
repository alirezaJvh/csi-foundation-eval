## Deferred from: code review of spec-1-2-load-the-own-recordings-as-labelled-recordings (2026-10-07)

- `TorVergata.Params.root` default (`data/csi_proc_python/saved_csi`) is relative to CWD; running outside the repo root fails with "dataset root not found". Spec mandates the default; revisit path resolution with the CLI/config stories.

## Deferred from: code review of spec-1-4-inspect-the-dataset-with-csi-bench-describe (2026-10-08)

- Repo-wide `ruff check` / `ruff format --check` fail (181 errors, all under untracked `.agents/skills/**`), so story 1.4's AC3 verification command does not pass in this workspace. Environmental/pre-existing, not caused by the change — fix by excluding the BMad skills tree from the ruff config.

## Deferred from: code review of spec-2-1-run-one-classical-experiment-end-to-end (2026-10-08)

- Rerun semantics: rerunning an existing `run_id` overwrites a `done` run's status/metrics, leaves stale `seeds/<n>/`, has no lock, and `KeyboardInterrupt` leaves `status=running`. Belongs to AD-14 (story 2.7, skip-done / `--force`).
- `_validate_extractors` (`min_window_len`, `n_antennas`) branches have no test; unreachable until a second extractor is added.

## Deferred from: code review of spec-2-3-full-classifier-family-with-seeds (2026-10-08)

- Resume after a mid-run failure redoes every seed: `_completed_seeds` requires `status == "done"` and `metrics.json` is written only after the whole seed loop, so predictions already written for finished seeds are discarded. AD-14 resumability/`--force` belongs to story 2.7.
- `started_at`/`duration_seconds` on an add-a-seed resume reflect only the resume invocation (`started_at` re-stamped, duration measures the missing-seed loop). Run-timing semantics on re-execution belong to story 2.7.
- Reducing `config.seeds` leaves stale seed metrics: `run_id` excludes seeds, so `[0, 1, 2] → [0]` finds no missing seed and returns without pruning `metrics.json`/`seeds/`. Rerun/prune semantics belong to story 2.7.

## Deferred from: code review of spec-2-4-runner-owned-feature-cache (2026-10-08)

- Dataset params are unreachable and absent from run id / cache key: `ExperimentConfig.dataset` is a bare `str` with no params field, so `TorVergata.Params(root=...)` cannot be set from config, and `resolved_body`/`feature_cache_key` record only the dataset name + `VERSION` (`config/experiment.py:69`). Pre-existing design from story 2.1; not caused by the cache change.

- source_spec: `_bmad-output/implementation-artifacts/spec-2-5-paper-beamforming-feature-family.md`
  summary: `_extract` writes a matrix to the feature cache before the finite/duplicate-name checks run.
  evidence: a non-finite matrix is cached and served on later runs (the checks re-run on a hit, so the run still fails, but the bad entry stays); pre-existing from story 2.4.
- source_spec: `_bmad-output/implementation-artifacts/spec-2-5-paper-beamforming-feature-family.md`
  summary: `validate_registry` tests `fit_scope` on raw params of any step instead of validated `Params`.
  evidence: a step whose default `fit_scope` is `whole_recording` would bypass the reference-role rule; pre-existing, no such step exists yet.
- source_spec: `_bmad-output/implementation-artifacts/spec-2-5-paper-beamforming-feature-family.md`
  summary: `paper_beamforming` builds a `(windows, 40, size, subcarriers)` complex128 array per method with no chunking.
  evidence: fine at window_len 56 (tens of MB); would grow with much longer windows or many subcarriers (unverified).

## Deferred from: code review of spec-2-5-paper-beamforming-feature-family (2026-10-08)

- `requires` metadata (`phase`) is declared by extractors but never enforced: `Recording` has no phase notion and `_validate_extractors` reads only `n_antennas`. Pre-existing pattern; enforce or drop the key.
- `validate_registry` (`config/experiment.py:137`) dereferences `cls.min_window_len` and `feature_cache_key` treats an unknown `granularity` as per-packet, so a future extractor that omits or mistypes the attribute fails with `AttributeError` / silently changes cache-key behavior. Pre-existing extension-point gap.
- `train_view` (`core/preprocess.py:17`) rewrites `csi` but leaves `meta.n_packets` describing the untrimmed recording, so a step that consults `meta` sees a length contradicting `csi.shape[1]`. Pre-existing (story 2.2); no step reads it yet.
- Preprocessing step-name uniqueness is not validated, though extractor-name uniqueness is (`config/experiment.py:85`); duplicate steps are accepted silently and change the run id. Pre-existing (story 2.2).
- `compute_run_id` now resolves the committed split via `find_split` (`config/experiment.py:168`), so it depends on the CWD-relative `splits/` directory and is no longer a pure function of the config. Pre-existing design.
- `seeds` accepts values outside numpy's `0..2**32-1` range; the failure surfaces in `_seed_everything` at execution (run marked failed) instead of at config validation. Pre-existing (story 2.3).
- No test runs an explicit `split:` hash through `find_split`'s success branch. Pre-existing test gap.
- Presets `ant4`, `ant4_rescale` and `paper_norm` (`config/presets.py:7`) are never exercised; a wrong ids/steps value would ship with no CI signal. Pre-existing (story 2.2).
- The run-id body (`resolved_body`) and cache-key body (`feature_cache_key`) are hand-built twice and treat `window_len`/`stride` differently; the divergence is intentional today but the duplication can drift. Maintainability.
- `NpzFeatureCache` has no on-disk schema/version stamp, so a future layout change would serve entries written by an old implementation rather than treating them as a miss. Pre-existing (story 2.4).

## Deferred from: code review of spec-2-5-paper-beamforming-feature-family (2026-10-09)

- A failed add-seed rerun writes `status.json = failed` while `metrics.json` keeps the earlier seeds; `_completed_seeds` requires `done`, so the next run recomputes every seed. Pre-existing (story 2.3).
- Resumed runs rewrite `provenance.json`, `started_at` and `duration_seconds` for the incremental pass only; reused seeds lose their commit/env record. Pre-existing (story 2.3).
- No test compares a resumed seed with the same seed from an all-seeds run, so `_seed_everything` placement is unpinned; only observable with global-RNG heads (mlp).
- No run-directory lock: two processes with the same `run_id` can race on metrics/predictions. Pre-existing (story 2.3).
- `_setup_runtime` sets `torch.use_deterministic_algorithms`/default device process-globally and never restores them.
- Feature cache key omits a dataset content hash and uses unsorted `rooms`. Pre-existing (story 2.4).
- Compare `paper_beamforming` against the real `data/csi_proc_python/processing.py` once on a sample recording (oracle is a hand transcription with documented deviations).

## Deferred from: code review of spec-2-8-comparison-report-and-notebook-results-api (2026-10-10)

- Sweep `--force`/dirty-rerun tests (`tests/test_sweep.py:87-121`) only assert the `force` kwarg; spy on `run_module._extract` to prove seeds are recomputed. Story 2.7.
- Sweep robustness (story 2.7): duplicate `run_id`s in one sweep run twice; `_sweep_action` can raise outside the per-run try; a still-dirty finished run is skipped even if the edits changed; `--force` leaves stale seed artifacts.
- Notebook `01_classical_overview.ipynb` is never executed by a test; add a test applying its pandas expressions to the `runs` fixture index.

## Deferred from: Story 2.9 measurements (2026-10-10)

- source_spec: `_bmad-output/implementation-artifacts/spec-2-9-faster-feature-extraction-and-head-training.md`
  summary: Compute `paper_beamforming` inner-window metrics once per packet and reuse them across overlapping windows (Story 2.10, via the block-aware `extract_blocks` path). Sharing across window lengths needs a runner-owned cache entry and stays deferred until extraction is still a bottleneck after 2.10.
  evidence: Multi-core extraction gave no speed-up (956 s vs 989 s); see `proposal-2-10-reuse-inner-windows.md`.

## Deferred from: code review of spec-2-9-faster-feature-extraction-and-head-training (2026-10-10)

- knn "more than one core" AC is only checked via `joblib.effective_n_jobs(None)` inside `fit` (`tests/test_run.py:931`), not by observing actual parallel work; `KNeighborsClassifier` may run its tree algorithms serially. Settle by checking the estimator's chosen algorithm/dispatch or measuring CPU time.
- No wall-clock speed-up from multi-worker extraction (spec Implementation Notes: 956 s vs 989 s); already acknowledged and tracked for the proposed Story 2.10.
- Default extraction workers to 1: 4 workers gave no speed-up (956 s vs 989 s) and cost fork overhead and ~5 min test time. Keep head jobs at `min(4, cpus)`. Decide during the Story 2.9 code review, since it changes that story's AC.
- Time each stage (load, preprocess, extract, head fit) on a few sweep cells; `svm` on 40–60k rows may dominate once extraction is fast. First AC of Story 2.10.
- The "memory-bandwidth bound" diagnosis of the extractor comes from microbenchmarks only; Story 2.10's timing step should re-check it.

## Deferred from: code review of spec-2-11-share-paper-beamforming-per-position-metrics-across-the-sweep.md (2026-10-10)

- No automated regression guard for equality against a pre-change cached matrix (AC-2's "matrix cached by the old path" clause): the bit-for-bit check against the pre-change matrix (key `e7a4d911...`, L=20 r1) is recorded in the spec's Implementation Notes but was manual; an automated guard requires committing a stored fixture of pre-change output the suite cannot regenerate.
- BLAS/OpenMP thread pools are unbounded in forked extraction workers (only torch threads are capped); consistent with the measured lack of parallel-extraction speed-up (956 s vs 989 s) — belongs to Story 2.9's performance diagnosis.
- `svm` `KERNEL_CACHE_MB = 500` per fitted instance: 4 parallel head workers could hold ~2 GB of libsvm cache; measured peak RSS (1.76 GB) is within the ~4 GB budget, so only the "kept modest" comment wording is off — belongs to Story 2.9.

## Deferred from: code review of spec-2-10-compute-paper-beamforming-inner-metrics-once-per-packet.md (2026-10-10)

- knn/random_forest "use more than one core" AC is verified only via `joblib.effective_n_jobs(None)` — the test observes the ambient joblib config, not actual parallel work dispatched by the estimator; already tracked from spec-2-9's review.

## Deferred from: correct-course for Story 2.11 (2026-10-10)

- source_spec: none
  summary: Run several sweep processes at once (claim lock per run, lock per feature-cache key, safe index updates).
  evidence: out of scope for Story 2.11; estimated 2-3x on the head stage; do after 2.11 so workers do not duplicate extraction.
- source_spec: none
  summary: Rewrite the `paper_beamforming` maths to compute each packet's amplitude and pair distances once, keeping the sum order so results stay identical.
  evidence: out of scope for Story 2.11; only if extraction is still a bottleneck after sharing.

## Deferred from: code review of spec-3-2-reproduce-the-paper-and-measure-leakage.md (2026-10-11)

- source_spec: spec-3-2-reproduce-the-paper-and-measure-leakage.md
  summary: Test order dependence through shared registry state — `test_config_validation_rejects_comparison_on_window_plan` and `test_missing_plan_passes_validation` fail with `unknown dataset 'tor_vergata'; registered: none` when other modules run first.
  evidence: pre-existing; reproduced with the 3.2 changes stashed; full suite in default order passes.

## Deferred from: Epic 3 results discussion (2026-10-11)

- source_spec: spec-3-2-reproduce-the-paper-and-measure-leakage.md
  summary: Cross-room evaluation — train on r1 and test on r2, and the reverse, for the classical baseline and every foundation-model extractor (now Epics 5 and 7).
  evidence: honest time-block results already reach 98.74 / 99.85 / 98.49 (r1 / r2 / mixed), leaving ~1–1.5 points of headroom; within-room comparison cannot separate methods. Cross-room is the known weak spot of CSI models and where pretrained embeddings could show a gain. Needs a room-level splitter or a train-rooms / test-rooms config field; plan it via correct-course before the pretrained-model comparison sweeps (now Epics 5 and 7).
  planned: Epic 4, Stories 4.2 and 4.4 (cross-room), per sprint-change-proposal-2026-10-11.
- source_spec: spec-3-2-reproduce-the-paper-and-measure-leakage.md
  summary: Variance of the headline numbers — seeds only change head randomness (random_forest, mlp, logreg); svm and knn are deterministic, and the time-block split is fixed. Test-set variance (19 test blocks) needs per-recording or bootstrap confidence intervals, or several time-block plans.
  evidence: every reported std is ±0.00 (1 seed); differences under ~1–2 points between methods are not established.
  planned: Epic 4, Story 4.3 (confidence intervals), per sprint-change-proposal-2026-10-11.

## Deferred from: code review of spec-4-1-readable-run-layout-and-report-section-per-protocol.md (2026-10-11)

- The failure path of `migrate_runs` (exit 2 after a partial move, with an index refresh) has no test (`src/csi_bench/runner/migrate.py:775`). The migration is a one-off and reruns are idempotent, and the next `report` rebuilds the index anyway.
  resolved: 2026-10-11, in the same review (`test_failure_midway_lists_what_moved_and_refreshes_index`).

## Deferred from: code review of spec-4-2-room-holdout-splitter.md (2026-10-11)

- No CLI command or script regenerates the committed `room_holdout` plans (`splits/tor_vergata/1e8688472a1f.json`, `c4faaf799ad5.json`); they are built only by calling `write_split_plan(RoomHoldout(...).split(...))` from Python. This predates the story: `time_block` plans have no generator command either. A `csi-bench split` command would cover both.

## Deferred from: code review of spec-5-1-embed-every-packet-with-frozen-lwm-v1-1.md (2026-10-16)

- AC3 ("`ty` passes") is not met as written: `uv run ty check` still reports pre-existing errors in `runner/intervals.py`, `runner/run.py`, `tests/test_run.py` and `tests/test_sweep.py`. Every file Story 5.1 touches is clean.
- The `lwm` adapter declares `requires = {"n_antennas": "any"}`, but `_validate` rejects more than 4 antennas (`src/csi_bench/adapters/extractors/lwm/adapter.py:115`). The spec mandates this, and every current dataset has ≤4 antennas. An Epic 6 dataset with more antennas would pass config validation and fail at extraction. Revisit then: declare a bound the runner checks, or support `ceil(rows/4)*ceil(cols/4)` tokens.
- The vendored LWM code has no licence or attribution record in `_vendor/SOURCE.md` (unverified, would be medium). Settle it by checking the licence on the `wi-lab/lwm-v1.1` model card at sha `1b68512d…`, then recording it in `SOURCE.md` (which changes `VENDOR_HASH`).

## Deferred from: code review of spec-5-2-lwm-preprocessing-variants.md (2026-10-16)

- `phase_sanitize` takes `np.angle(0) == 0` for zero-magnitude bins, which can trigger spurious `np.unwrap` jumps and bias the shared per-packet slope (`src/csi_bench/adapters/preprocess/phase_sanitize.py:37`). Unverified, would be medium: `tor_vergata` has no zero subcarriers or packets. Before reusing the step on Epic 6 datasets, scan them for null/DC bins; if any exist, mask them out of the fit or weight it by `|h|²`.

## Deferred from: code review of spec-5-3-pool-and-score-lwm-in-the-comparison.md (2026-10-18)

- The row-count guard in `_pool_packets` (`src/csi_bench/runner/run.py:519`, `gave N rows for M packets`, on hits and misses) has no test. Deleting it, or limiting it to cache misses, would go unnoticed. Low risk: the packet key (source_sha256 + preprocessing + fitted hash) already fixes the packet count. Add a parametrised case (extractor returning n−1 rows, and a short cache entry) asserting `ExtractorError`.

## Deferred from: code review of spec-6-1-padova-80-mhz-loader.md (2026-10-28)

- AC2/AC3 of story 6.1 are not shown by a real run. No Padova run exists under `runs/`, so it is unverified that a run loads `splits/padova/b6010d87ce4d.json` without a splitter `DataError` and that `report` shows a `padova / time_block` section. Would be medium. Settle by running one cell of `experiments/padova_classical_baseline.yaml`, then `report`.

## Deferred from: code review of spec-4-5-honest-validation-score-for-selection.md (2026-11-02)

- Ties on the tuning score go to the first run in directory order (`src/csi_bench/runner/report.py` `_best`). Pre-existing rule; measure tied cells on the rescored store before choosing a tie-break. No rerun needed.
- `rescore-report` does not show each side's deciding score or a test-score delta, and has no leakage before/after (`src/csi_bench/runner/rescore.py` `_changed_cells`). Can be added after the rescore from the backup, with no rerun.
- `rescore-report` does not check `val` metrics or the score against the old `selection` score (`src/csi_bench/runner/rescore.py` `_test_differences`). Can be added after the rescore from the backup, with no rerun.
- Notebook `notebooks/01_classical_overview.ipynb`: saved output is stale, its test only matches source text, a stale index raises `KeyError`, and a part-way rescore plots nothing without a message. Re-execute after the rescore; `csi-bench report` clears the `KeyError`.

## Deferred from: the full rescore of spec-4-5-honest-validation-score-for-selection.md (2026-11-05)

- 234 `lwm` `mlp` and `logreg` runs did not reproduce their test metrics on rerun, and the cause is not confirmed (see the spec's Implementation Notes). Pin BLAS threads for head fits, save the worker count, thread count and chosen candidate in each run, and rerun a few mismatched runs at different worker counts to confirm. Worth settling before the Story 6.2 sweep, which fits heads the same way. `rescore-report` keeps exiting 1 on the real store until then.
- `provenance.runtime.deterministic` is `true` although only torch's threads are pinned (`src/csi_bench/runner/run.py`), so it overstates what is controlled.
- `csi-bench report` shows every Padova comparison cell as `-`: `_comparison` defaults its columns to `rs.ROOM_SETTINGS` (`r1`, `r2`, `mixed`), but Padova's rooms are `bedroom`, `laboratory` and `living_room` (`src/csi_bench/runner/report.py`). The per-method commands printed under the table are right. Padova results stayed readable only through the hosted page and `rescore-4-5.md`.
- `_bmad-output/reports/lwm-vs-classical.html` still shows the old selection, because the rescored report was published as a hosted page instead. Replace or remove it if the local file should stay current.

## Deferred from: code review of spec-6-2-padova-cross-room-baseline.md (2026-11-05)

- The Padova `time_block` `-` cells, logged above, now block Story 6.2's reading too: `report` gives no same-room number beside the cross-room columns (`src/csi_bench/runner/report.py:421`). Any comparison must also state that the `b6010d87ce4d` baseline trains on fractions 0.6/0.2/0.2, against 0.75/0.25 for the holdout plans.
- Repo-wide verification does not pass as Story 6.2's spec expects: `ruff check` has 3 errors in `notebooks/01_classical_overview.ipynb`, `ruff format --check` flags 1 file and `ty check` has 10 diagnostics, including the errors already logged for `tests/test_sweep.py:331`. The three test files this story changes pass `ruff`, and none of the `ty` diagnostics are in lines it touches.

## Deferred from: code review of spec-6-3-padova-sharp-comparable-run.md (2026-11-07)

- Unverified, would be medium: the parallel block-context pool (`_compute_contexts_parallel`, `src/csi_bench/runner/run.py`) has no memory-aware cap and no serial fallback if a forked child is OOM-killed (`BrokenProcessPool` aborts the run). The cold-cache `padova_sharp` sweep with `--workers > 1` settles it: check `max_child_peak_rss_mb` on the extraction log lines against the 11 GB machine. **Memory part settled (2026-11-07):** the cold gap-346 sweep at `--workers 8` peaked at 5232 MB per child; the `BrokenProcessPool` fallback stays open.
- source_spec: `_bmad-output/implementation-artifacts/spec-6-3-padova-sharp-comparable-run.md`
  summary: The leakage table reads only the plain `(dataset, "time_block")` section, so comparison runs on a non-default-gap `time_block` plan never feed it, and no test pins which plan the leakage side uses.
  evidence: `runner/report.py` leakage block uses `sections.get((dataset, "time_block"))` after `_section_key` moved gap-N rows; unreachable today (only tor_vergata has `random_window`, all its block plans are gap 64); settle with a test once a dataset has both a `random_window` plan and a non-default-gap block plan.

## Deferred from: code review of spec-6-5-device-option-and-parallel-safe-dataset-cache.md (2026-11-10)

- Unverified, would be medium: fork pools (`_extract_parallel`, block-context pool in `src/csi_bench/runner/run.py`) fork after LWM has initialized CUDA/MPS in the same process (a sweep running an LWM config on `--device mps|cuda`, then a forked `--workers > 1` config). The accelerator runtime's native threads are invisible to `_fork_is_safe`, and macOS Metal/ObjC is fork-unsafe. Settle with such a sweep on the Mac (`--device mps --workers 4`).

## Deferred from: implementation of spec-7-1-wavesfm-extractor.md (2026-11-26)

- source_spec: `_bmad-output/implementation-artifacts/spec-7-1-wavesfm-extractor.md`
  summary: The LWM adapter's per-batch rows (`output[:, 0]` / `.mean(...)` → `.cpu().numpy().astype(copy=False)` in `src/csi_bench/adapters/extractors/lwm/adapter.py`) are views on CPU that keep each batch's full `(batch, tokens, 128)` encoder output alive until `extract_packets` returns, so peak memory scales with the recording's packet count (~30 KB retained per packet instead of 512 B).
  evidence: Found while measuring Story 7.1: WavesFM had the same pattern and grew ~80 KB per window (fixed there with an explicit copy, +4–5 GiB on a Padova run). LWM was out of 7.1's scope; fixing it bumps nothing in output (copy only), so `VERSION` can stay. Settle by copying the rows and checking peak RSS on a long Padova recording.
- source_spec: `_bmad-output/implementation-artifacts/spec-7-1-wavesfm-extractor.md`
  summary: On macOS `ru_maxrss` is in bytes, so the runner's `peak_rss_mb` log fields (`_peak_rss_mb`, `src/csi_bench/runner/run.py`) are KiB there, 1024× too large.
  evidence: Story 7.1 smoke runs on the Mac logged `peak_rss_mb=21536016` for a ~20.5 GiB process; Linux (KiB) logs are correct.

## Deferred from: code review of spec-7-1-wavesfm-extractor.md (2026-11-26)

- Fork after torch/MPS init (already recorded 2026-11-10, spec-6-5 review): WavesFM opts out of forking (`parallel_extraction = False`), but a later forked config or extractor in the same process (Story 7.3's sweep mixes classical and `wavesfm` under `--device mps`) still forks after Metal init. Unverified, would be medium; settle with that sweep on the Mac (`--device mps --workers 4`).
- Weights cache is relative to the working directory: `WEIGHTS_CACHE = ".cache/weights"` in both `adapters/extractors/lwm/adapter.py` and `adapters/extractors/wavesfm/adapter.py` is passed to `hf_hub_download(cache_dir=...)`, so running `csi-bench` outside the repo root re-downloads the checkpoint into a new `.cache/` there (tests `chdir(ROOT)` to avoid it). Pre-existing pattern from LWM; tie it to the project root or `HF_HOME`.
- Vendored-code licenses (decided during this review): `wavesfm/_vendor/` now carries `LICENSE-MAE` (CC BY-NC 4.0, for `pos_embed.py`) and records licenses in SOURCE.md. Still open: (a) LWM's `_vendor/` records no license for its code; check upstream and give it the same treatment; (b) WavesFM's `models_vit.py` has no upstream license at the pinned commit, so a public copy of this repo redistributes unlicensed code. Settle by asking the WavesFM authors for a license, or by keeping the repo private until one exists.

## Deferred from: code review of spec-7-2-mantis-8m-extractor (2026-11-26)

- Weights cache `.cache/weights` is relative to the working directory in Mantis, LWM and WavesFM; a run from another directory re-downloads or fails offline, `hf_hub_download` errors surface raw mid-run (not as `ExtractorError`), and tests needing the network carry no marker.
- `epic-7-context.md`: the new "Packaged model (Mantis)" bullet contradicts the Imports rule ("adapters import only `core` and their own `_vendor/`"); reword the Imports rule to allow pinned packaged models. lint-imports passes, so only the doc wording is off.

## Deferred from: code review of spec-8-1-lwm-fine-tune-cross-room (2026-11-29)

- lwm_ft `batch_size` counts windows, so the transformer sees `batch_size × window_len` sequences per step (3,904 at CSI-Bench w122, default 32). `train_layers: all` may run out of memory on MPS or a rented GPU. Unverified (would be medium): run one `all` epoch of `csi_bench_hp_lwm_ft.yaml` on the target device before the paid sweep, and lower `batch_size` if needed.
- AC3 gates not literally clean (pre-existing): `ruff check` reports 356 errors in tracked `notebooks/`. `ty check` reports 12 diagnostics in `runner/intervals.py:22`, `tests/test_run.py:1138,1813,1817` and `tests/test_sweep.py:338`.
- `ARCHITECTURE-SPINE.md` AD-3 (line 98) still lists `batch_size` as `affects_result=False`, though trainers' `batch_size` affects `run_id`. AD-13's run-directory layout omits `seeds/<seed>/checkpoint.pt` and `provenance.trainer`.
- `epic-8-context.md` is stale: it still describes the 8.2 gate as active, lists the Padova/CSI-Bench YAMLs as 8.2 deliverables, says `batch_size` is `affects_result=False` and leaves the vendor-reach question open. The sprint keys `8-1-...-own-dataset` and `8-2-...-gated` no longer match the scope. Update before speccing 8.2.

## Deferred from: spec-8-2-lwm-fine-tune-runs-on-mac (2026-11-29)

- source_spec: `_bmad-output/implementation-artifacts/spec-8-2-lwm-fine-tune-runs-on-mac.md`
  summary: `epics.md` Story 8.1/8.2 headings, the 8.2 gate ACs and the "8.1 runs on a CUDA server" line (lines ~164, 1010, 1040-1056) still describe the old plan.
  evidence: 8.1 dropped the gate and shipped all three configs; 8.2 is now staged MPS runs. Editing `epics.md` invalidates the cached `epic-8-context.md`, so fix it together with a context regeneration.
- source_spec: `_bmad-output/implementation-artifacts/spec-8-2-lwm-fine-tune-runs-on-mac.md`
  summary: `lwm_ft` logs nothing per epoch, so a stalled multi-hour run looks the same as a healthy one in `run.log`.
  evidence: the runner logs one line after `fit` returns (`runner/run.py:1194`); the adapter has no logging. A per-epoch log line would be a code change.
