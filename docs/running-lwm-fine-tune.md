# Running the LWM fine-tune sweeps

How to run the Epic 8 `lwm_ft` sweeps (LWM v1.1 fine-tuned end to end, cross-room only) and read
their results. The default machine is a Mac with Apple silicon (MPS). A rented CUDA server is
optional and only makes the runs faster.

## The three sweeps

| Config | Directions | Runs | Train / val windows |
|---|---|---|---|
| `experiments/tor_vergata_lwm_ft.yaml` | r1→r2, r2→r1 | 4 | 29k / 10k and 17k / 6k (w10, stride 1) |
| `experiments/padova_lwm_ft.yaml` | bedroom→living_room, bedroom→laboratory | 4 | 119k / 40k each (w10, stride 9) |
| `experiments/csi_bench_hp_lwm_ft.yaml` | E01–E04, E06, E27 → E05 | 2 | 83k / 27k (w122, stride 61) |

tor_vergata runs `train_layers: last_2` and `all`. Padova and CSI-Bench run `last_2` and `last_4`
(the last four of LWM's 12 layers), because `all` overfit the train room on tor_vergata.
Every direction, seed 0. The timings below were measured for `last_2` and `all`; `last_4` falls
between them.

## How long it takes on the Mac

Measured on an M5 Pro (48 GB) on 2026-11-29, using the real model and real window shapes with
synthetic CSI, batch 32. An epoch is one pass over train plus one val scoring pass.

| Config | Per epoch, `last_2` | Per epoch, `all` | Both variants at the 20-epoch cap |
|---|---|---|---|
| tor_vergata r1→r2 | 3 min | 6 min | ≈3 h |
| tor_vergata r2→r1 | 2 min | 3.5 min | ≈1.8 h |
| Padova, per target | 13 min | 25 min | ≈12.5 h |
| CSI-Bench E05 | 28 min | 56 min | ≈28 h |

20 epochs is the cap. Early stopping (patience 5) stops after at least 6 epochs, so a run takes
between about 30 % and 100 % of the figure above. Whole sweeps at the cap: tor_vergata ≈5 h,
Padova ≈25 h, CSI-Bench ≈28 h, ≈58 h in all. These figures cover only training and val scoring.
Loading and preprocessing the dataset, the final test pass, the checkpoint and the bootstrap
intervals add minutes per run.
Peak MPS memory is ≈4 GiB for `all` at w10 and ≈10 GiB for `all` on CSI-Bench (w122).

Both Padova targets train on the same bedroom train/val windows, so they train the same model
twice and differ only in the test room.

## Order

1. tor_vergata. Look at its rows in `report` before going on.
2. Padova.
3. CSI-Bench. `experiments/csi_bench_hp_lwm_ft.yaml` runs `lwm_ft` on the E05 plan
   `fac6f49a120e` (w122). The comparison with the CSI-Bench paper (Table 13,
   cross-environment) is two more sweeps (Story 8.3). Both follow the paper's protocol on
   plan `e860715541d5`, which also leaves out user U02, at 5 s windows (w610).
   `experiments/csi_bench_hp_cross_env.yaml` runs classical ML, frozen LWM, WavesFM and
   Mantis (31 runs). `experiments/csi_bench_hp_lwm_ft_paper.yaml` runs `lwm_ft` last_4 and
   last_2 (2 runs, up to 100 epochs, patience 10). Run each as its own sweep
   (`--device mps`), one after another, not at the same time. Their rows share one report
   column, `E01+E02+E03+E04+E06+E27→E05 -user_U02`, followed by the paper's Table 13 rows.
   Do not compare the w610 `lwm_ft` rows with the w122 one directly: window length and
   patience differ as well as U02.

## Running on the Mac

Start from a clean tree **and keep it clean until the sweep ends**. Each run checks
`git status --porcelain` (untracked files count) when it finishes. A run that finishes after
any edit to the checkout is marked dirty. `report` leaves dirty runs out, and the next `sweep`
on a clean tree trains them again from scratch. Git-ignored paths (`runs/`, `thesis/`, `.cache/`, `*.log`) are
safe to touch. To keep working on code meanwhile, use a separate `git worktree`.

```bash
git status --short          # must print nothing
caffeinate -i uv run csi-bench sweep experiments/tor_vergata_lwm_ft.yaml --device mps
uv run csi-bench report --sweep experiments/tor_vergata_lwm_ft.yaml
```

- `caffeinate -i` keeps the Mac from idle-sleeping while the sweep runs. It does not stop the
  sleep that closing the lid causes, so keep the lid open and the Mac plugged in.
- To let the sweep outlive the terminal, run it inside `tmux`, or with
  `nohup caffeinate -i uv run csi-bench sweep ... --device mps > sweep.log 2>&1 &`.
- A sweep runs its runs one after another and can be resumed: if it stops, run the same command
  again. Finished runs are skipped. A half-trained run starts again from epoch 1, because there is
  no mid-run checkpoint.
- Don't run another GPU sweep (for example the frozen-model sweep) at the same time. Both would
  slow down.
- Each run logs to `runs/<dataset>/room_holdout/<slug>--<run_id>/run.log`. Training logs
  nothing per epoch: after the `windows=` line, the log stays silent until the run ends, which
  can take hours. To check that the run is alive, watch GPU use in Activity Monitor (Window → GPU
  History). The run's
  `provenance.json` → `trainer.seeds.0` records the epochs run, the seconds per epoch, the total
  time and the device.
- `report` without `--sweep` shows the `lwm_ft[last_2]` and `lwm_ft[all]` rows beside the frozen
  LWM and classical rows of the same section.

## Running on a rented CUDA server (optional)

```bash
git clone <repo> && cd <repo>          # push the Mac's commit first (or use `git bundle`)
uv sync --group cuda --no-group cpu
export UV_NO_SYNC=1                    # a plain `uv run` would reinstall the CPU wheels
# copy data/ (and .cache/weights/ to skip the Hugging Face download) from the Mac
uv run csi-bench sweep experiments/padova_lwm_ft.yaml --device cuda
```

Keep the server checkout clean too, for the same reason as on the Mac. Then copy the new run
directories back into the Mac's `runs/` and run `report` there. `run_id` doesn't depend on the
device, so a run finished on CUDA is kept and not rerun on the Mac, though `sweep` warns that
it came from another device.
Metrics from different devices can differ slightly, and provenance records which device made
each run.

Run from the repository root. The weights cache `.cache/weights` is relative to the working
directory.
