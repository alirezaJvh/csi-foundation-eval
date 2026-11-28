---
title: 'LWM fine-tune runs on the Mac (MPS), staged'
type: 'chore'
created: '2026-11-29'
status: 'done'
route: 'oneshot'
review_loop_iteration: 0
context:
  - '{project-root}/_bmad-output/implementation-artifacts/epic-8-context.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** 8.1 shipped the `lwm_ft` trainer and all three cross-room configs (tor_vergata, Padova, CSI-Bench E05) and dropped the 8.2 gate, so 8.2's written scope (gated Padova/CSI-Bench on a rented CUDA server) is obsolete. The epic-8 docs and sprint keys still describe the old plan, and nothing documents how to run the sweeps.

**Approach:** Run on the Mac (M5 Pro, MPS), staged. Measured 2026-11-29 (synthetic batches of 32 at the real shapes, real model): tor_vergata ≈5 h, Padova ≈12.5 h per target, CSI-Bench ≈28 h at the 20-epoch cap (both `train_layers`). `all` on CSI-Bench peaks at ≈10 GiB on MPS, so the deferred OOM risk does not apply here. Write a `docs/` runbook (Mac/MPS primary, CUDA optional), refresh the stale epic-8 docs and sprint keys, commit, then start the tor_vergata sweep on MPS in the background. The user reviews tor_vergata before Padova and CSI-Bench are launched.

**Decisions (human, 2026-11-29):**
- Rented CUDA is optional. MPS is the default runner.
- Staged: tor_vergata first. Padova and CSI-Bench are launched only after the user looks at tor_vergata.
- No train-once-for-both-Padova-targets optimisation (both targets share the bedroom train/val, so they train the same model twice; accepted cost).

</frozen-after-approval>

## Implementation Notes

- `docs/running-lwm-fine-tune.md`: commands (`caffeinate -i uv run csi-bench sweep <yaml> --device mps`, then `report --sweep`), measured timing table, order (tor_vergata → Padova → CSI-Bench), clean-tree requirement (dirty runs are excluded from `report` and rerun), resumability (`sweep` skips finished runs), runs are sequential in one sweep, no parallel frozen sweep on the same GPU, CUDA section (`uv sync --group cuda --no-group cpu`, `UV_NO_SYNC=1`, copy `data/` and `.cache/weights`, copy `runs/` back).
- `epic-8-context.md`: drop the gate, make 8.2 the runs, `batch_size` affects `run_id`, vendor reach settled (own `_vendor/` copy).
- `sprint-status.yaml`: keys renamed to `8-1-lwm-fine-tune-cross-room` and `8-2-lwm-fine-tune-runs-on-mac`.
- `ARCHITECTURE-SPINE.md` AD-3 (line 98): trainer `batch_size` affects results. AD-13: add `seeds/<seed>/checkpoint.pt` and `provenance.trainer`.
- Review patches: runbook says to keep the tree clean for the whole sweep, that `lwm_ft` logs nothing per epoch, how to background (`tmux`/`nohup`) and that a closed lid still sleeps, the 6-epoch floor and ≈58 h total, that the CSI-Bench comparison sweep is still unrun, and push-before-clone and clean server tree for CUDA. Spine line 450 now points to the runbook. The `tor_vergata_lwm_ft.yaml` header comment points to the runbook (comments do not enter `run_id`).

## Review Triage Log

- `sweep` does not rerun dirty runs — false: `_sweep_action` (`runner/run.py:1277`) returns `rerun` for a finished dirty run when the tree is now clean.
- Tree must stay clean for the whole sweep — medium: `collect_provenance` checks `git status --porcelain` at run end. Patched in the runbook.
- CSI-Bench comparison rows not run — medium: `runs/csi_bench_hp/` has only `time_block`. Patched (runbook step 3).
- Timing omits load, test pass and CIs — low: labelled in the runbook.
- No overall budget or early-stop floor — low: patched (≈58 h, ≥6 epochs).
- No per-epoch progress — medium: true, one log line after `fit`. Documented; adding logging is out of scope.
- Backgrounding and lid sleep not covered — medium: patched.
- Stale `epics.md` 8.1/8.2 text — low: deferred (edits a planning artifact and would invalidate the epic-context cache). Spine:450 patched.
- Resolved deferred items not closed — low, rejected: workflow forbids editing old deferred entries.
- Spec has no ACs or definition of done — rejected: oneshot route drops those sections by design; the tor_vergata go/no-go is the user's call.
- Stale `--device cuda` comment in `tor_vergata_lwm_ft.yaml` — low: patched.
- `epic-8-context` implies trainer has `threads`/`device` params — low: patched.
- CUDA section gaps (push first, clean server tree, other-device warning) — low: patched.
