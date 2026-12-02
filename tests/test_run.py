import json
import logging
import os
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from csi_bench.core import registry
from csi_bench.core import results_schema as rs
from csi_bench.core.splitplan import write_split_plan
from csi_bench.runner.cli import main
from csi_bench.runner.run import run

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data/csi_proc_python/saved_csi"
NAMES = [
    "r1_empty",
    "r1_sitting_1",
    "r1_standing_1",
    "r1_walking_1",
    "r2_empty_1",
    "r2_sit_1",
    "r2_standing_1",
    "r2_walk_1",
]
CONFIG = {
    "dataset": "tor_vergata",
    "selection": {"rooms": ["r1"]},
    "window_len": 40,
    "stride": 1,
    "extractors": [{"name": "amplitude_stats"}],
    "head": {"name": "logreg"},
    "seeds": [0],
    "role": "comparison",
}


@pytest.fixture(autouse=True)
def fresh_registry(monkeypatch):
    registry.reset()
    for name in [m for m in sys.modules if m.startswith("csi_bench.adapters")]:
        monkeypatch.delitem(sys.modules, name)
    yield
    registry.reset()


@pytest.fixture(autouse=True)
def single_worker(monkeypatch):
    """Spies on extractors need the in-process path; parallel tests pass workers explicitly."""
    monkeypatch.setenv("CSI_BENCH_WORKERS", "1")


def _make_project(tmp_path: Path, constant: bool = False, packets: int = 800) -> Path:
    data = tmp_path / "data/csi_proc_python/saved_csi"
    data.mkdir(parents=True)
    for i, name in enumerate(NAMES):
        if constant:
            csi = np.ones((4, packets, 3), dtype=np.complex64)
        else:
            rng = np.random.default_rng(i)
            real = 1 + rng.normal(0, 0.1, size=(4, packets, 3))
            imag = rng.normal(0, 0.1, size=(4, packets, 3))
            csi = (real + 1j * imag).astype(np.complex64)
        np.save(data / f"{name}.npy", csi)
    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.adapters.splitters.time_block import TimeBlock

    recs = TorVergata(TorVergata.Params(root=str(data))).load()
    plan = TimeBlock().split(recs, "tor_vergata")
    write_split_plan(plan, tmp_path / "splits")
    return tmp_path


def _config_file(tmp_path: Path, **changes) -> str:
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, **changes}, sort_keys=True), encoding="utf-8")
    return str(path)


def _run_dirs(tmp_path: Path) -> list[Path]:
    return rs.iter_run_dirs(tmp_path / "runs")


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / "status.json").read_text())


def test_happy_path_writes_all_artifacts(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path)]) == 0
    run_id = capsys.readouterr().out.strip()
    root = tmp_path / "runs"
    for path in (
        rs.config_path(run_id, root),
        rs.status_path(run_id, root),
        rs.metrics_path(run_id, root),
        rs.provenance_path(run_id, root),
        rs.log_path(run_id, root),
        rs.predictions_path(run_id, 0, root),
    ):
        assert path.is_file(), path
    assert _status(rs.run_dir(run_id, root))["status"] == "done"
    layout = root / "tor_vergata" / "time_block" / f"amplitude_stats-none-logreg-r1-w40--{run_id}"
    assert rs.run_dir(run_id, root) == layout
    assert _run_dirs(tmp_path) == [layout]

    predictions = pq.read_table(rs.predictions_path(run_id, 0, root))
    assert predictions.schema.equals(rs.PREDICTIONS_TABLE_SCHEMA)
    splits = {row["split"] for row in predictions.to_pylist()}
    assert splits == {"val", "test"}

    metrics = json.loads(rs.metrics_path(run_id, root).read_text())
    assert metrics["class_names"] == ["empty", "sitting", "standing", "walking"]
    for split in ("val", "test"):
        record = metrics["seeds"]["0"][split]
        assert 0.0 <= record["accuracy"] <= 1.0
        assert set(record["per_class"]) == set(metrics["class_names"])
        assert record["confusion_matrix"]

    provenance = json.loads(rs.provenance_path(run_id, root).read_text())
    assert provenance["split_hash"]
    assert "package_versions" in provenance
    assert provenance["extractors"] == [{"name": "amplitude_stats", "version": 1}]
    assert provenance["device"] == "cpu"
    assert set(provenance["git"]) == {"commit", "dirty", "diff"}
    assert isinstance(provenance["git"]["dirty"], bool)
    status = _status(rs.run_dir(run_id, root))
    assert status["started_at"] <= status["finished_at"]


def test_status_started_at_is_stable(tmp_path, monkeypatch):
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen: list[tuple[str, str]] = []
    original = run_module._write_status

    def spy(run_id, root, status, **extra):
        if "started_at" in extra:
            seen.append((status, extra["started_at"]))
        return original(run_id, root, status, **extra)

    monkeypatch.setattr(run_module, "_write_status", spy)
    assert run_module.run(_config_file(tmp_path), tmp_path / "runs") == 0
    started = [s for st, s in seen if st in ("pending", "running", "done")]
    assert started and len(set(started)) == 1


def test_rerun_saved_config_same_run_id(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path)]) == 0
    first = capsys.readouterr().out.strip()
    saved = rs.config_path(first, tmp_path / "runs")
    assert main(["run", str(saved)]) == 0
    second = capsys.readouterr().out.strip()
    assert first == second
    assert len(_run_dirs(tmp_path)) == 1


def test_bad_field_fails_before_loading(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, window_len="x")]) == 2
    assert "window_len" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_unknown_adapter_lists_names(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, head={"name": "nope"})]) == 2
    assert "logreg" in capsys.readouterr().err


def test_window_too_long_no_done_run(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, window_len=100)]) == 2
    assert "gap_packets" in capsys.readouterr().err
    assert all(_status(d)["status"] != "done" for d in _run_dirs(tmp_path))


def test_failure_mid_run_records_failed(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path, constant=True)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path)]) == 2
    dirs = _run_dirs(tmp_path)
    assert len(dirs) == 1
    status = _status(dirs[0])
    assert status["status"] == "failed"
    assert "trace" in status
    assert "started_at" in status


@pytest.mark.skipif(not REAL.is_dir(), reason="dataset not present")
def test_real_data_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    config = ROOT / "experiments/r1_amplitude_stats_logreg.yaml"
    assert run(config, tmp_path, tmp_path / "cache") == 0
    run_id = capsys.readouterr().out.strip()
    assert _status(rs.run_dir(run_id, tmp_path))["status"] == "done"
    metrics = json.loads(rs.metrics_path(run_id, tmp_path).read_text())
    assert set(metrics["seeds"]["0"]) == {"val", "test", "feature_names", rs.TUNING_SCORE}


def test_direction_names_excluded_segments(tmp_path, monkeypatch):
    """A plan with `exclude` gives the run folder a direction like `r1→r2 -user_U02`."""
    from csi_bench.config.experiment import ExperimentConfig
    from csi_bench.runner.run import _direction

    folder = tmp_path / "splits" / "tor_vergata"
    folder.mkdir(parents=True)
    for name, extra in (("full", {}), ("nou02", {"exclude": ["user_U02"]})):
        params = {"train_rooms": ["r1"], "test_rooms": ["r2"], **extra}
        plan = {"splitter": "room_holdout", "params": params}
        (folder / f"{name}.json").write_text(json.dumps(plan))
    monkeypatch.chdir(tmp_path)  # `_direction` reads plans from the cwd-relative `splits`
    rooms = {"selection": {"rooms": ["r1", "r2"]}}
    full = ExperimentConfig.model_validate({**CONFIG, **rooms, "split": "full"})
    nou02 = ExperimentConfig.model_validate({**CONFIG, **rooms, "split": "nou02"})
    assert _direction(full, "room_holdout") == "r1→r2"
    assert _direction(nou02, "room_holdout") == "r1→r2 -user_U02"


def test_provenance_git_state(monkeypatch):
    from csi_bench.config.experiment import ExperimentConfig
    from csi_bench.runner import run as run_module
    from csi_bench.runner.discover import discover

    discover()  # provenance names the config's extractors from the registry
    config = ExperimentConfig.model_validate(CONFIG)
    outputs = {
        ("status", "--porcelain"): " M file.py",
        ("rev-parse", "HEAD"): "abc123",
        ("diff", "HEAD"): "the diff",
    }
    monkeypatch.setattr(run_module, "_git", lambda args: outputs[tuple(args)])
    git = run_module.collect_provenance(config, "id", "split", 1.0, [])["git"]
    assert git == {"commit": "abc123", "dirty": True, "diff": "the diff"}

    outputs[("status", "--porcelain")] = ""
    git = run_module.collect_provenance(config, "id", "split", 1.0, [])["git"]
    assert git == {"commit": "abc123", "dirty": False, "diff": None}


def test_invalid_config_never_loads_data(tmp_path, monkeypatch, capsys):
    from csi_bench.adapters.datasets.tor_vergata import TorVergata

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        TorVergata, "load", lambda self: pytest.fail("data must not be loaded"), raising=True
    )
    for changes in (
        {"window_len": 0},
        {"dataset": "nope"},
        {"seeds": []},
        {"preprocessing": ["nope"]},
        {"preprocessing": [{"antennas": {"wrong": 1}}]},
    ):
        assert main(["run", _config_file(tmp_path, **changes)]) == 2
    assert _run_dirs(tmp_path) == []


def test_unknown_room_is_a_config_error(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, selection={"rooms": ["r9"]})]) == 2
    assert "selection.rooms" in capsys.readouterr().err


def test_preprocessing_chain_end_to_end(tmp_path, monkeypatch, capsys):
    from csi_bench.adapters.extractors.amplitude_stats import AmplitudeStats

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen = []
    original = AmplitudeStats.extract

    def spy(self, slices):
        seen.extend(s.shape[0] for s in slices)
        return original(self, slices)

    monkeypatch.setattr(AmplitudeStats, "extract", spy)
    config = _config_file(tmp_path, preprocessing=[{"antennas": [0, 1]}, {"global_rescale": {}}])
    assert main(["run", config]) == 0
    run_id = capsys.readouterr().out.strip()
    root = tmp_path / "runs"
    assert _status(rs.run_dir(run_id, root))["status"] == "done"
    assert set(seen) == {2}
    steps = json.loads(rs.provenance_path(run_id, root).read_text())["preprocessing"]
    assert [s["name"] for s in steps] == ["antennas", "global_rescale"]
    assert steps[0]["fitted"] == {"ids": [0, 1]}
    assert steps[1]["fitted"]["mean_amplitude"] > 0

    # the mean is the train-block mean of the two selected antennas in room r1
    plan_file = next((tmp_path / "splits/tor_vergata").glob("*.json"))
    plan = json.loads(plan_file.read_text())
    total = count = 0
    for name in NAMES:
        if not name.startswith("r1"):
            continue
        start, end = plan["blocks"][f"tor_vergata/{name}"]["train"]
        csi = np.load(tmp_path / "data/csi_proc_python/saved_csi" / f"{name}.npy")[:2, start:end]
        total += np.abs(csi).astype(np.float64).sum()
        count += csi.size
    assert steps[1]["fitted"]["mean_amplitude"] == pytest.approx(total / count, rel=1e-6)


def test_missing_antenna_is_config_error(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, preprocessing=[{"antennas": [0, 7]}])]) == 2
    assert "antennas" in capsys.readouterr().err


def _run_id(capsys) -> str:
    return capsys.readouterr().out.strip()


def test_multi_seed_run(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, seeds=[0, 1, 2])]) == 0
    run_id = _run_id(capsys)
    root = tmp_path / "runs"
    for seed in (0, 1, 2):
        assert rs.predictions_path(run_id, seed, root).is_file()
    metrics = json.loads(rs.metrics_path(run_id, root).read_text())
    assert set(metrics["seeds"]) == {"0", "1", "2"}
    assert len(metrics["mean_std"]["test"]["macro_f1"]) == 2
    _assert_intervals_cover_means(metrics)


def _assert_intervals_cover_means(metrics: dict) -> None:
    test = metrics["intervals"]["test"]
    assert set(metrics["intervals"]) == {"test"}
    assert test["unit"] == "recording" and test["n_resamples"] == 1000
    assert test["seed"] == 0 and test["level"] == 0.95
    assert set(test["single_recording_classes"]) <= set(metrics["class_names"])
    for score in ("accuracy", "macro_f1"):
        lo, hi = test[score]
        assert lo <= metrics["mean_std"]["test"][score][0] <= hi


def test_run_stores_test_intervals(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path)]) == 0
    run_id = _run_id(capsys)
    metrics = json.loads(rs.metrics_path(run_id, tmp_path / "runs").read_text())
    _assert_intervals_cover_means(metrics)
    assert set(metrics) == {"class_names", "seeds", "mean_std", "intervals"}


def test_runtime_provenance(tmp_path, monkeypatch, capsys):
    import torch

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path)]) == 0
    run_id = _run_id(capsys)
    runtime = json.loads(rs.provenance_path(run_id, tmp_path / "runs").read_text())["runtime"]
    assert runtime == {
        "device": "cpu",
        "torch_threads": 1,
        "deterministic": True,
        "torch_version": torch.__version__,
    }


def _spy_fits(monkeypatch):
    from csi_bench.adapters.heads.logreg import LogReg

    fitted: list[int] = []
    original = LogReg.fit

    def spy(self, *args):
        fitted.append(self.seed)
        return original(self, *args)

    monkeypatch.setattr(LogReg, "fit", spy)
    return fitted


def test_add_a_seed_runs_only_the_new_seed(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, seeds=[0, 1, 2])]) == 0
    run_id = _run_id(capsys)
    root = tmp_path / "runs"
    old = {s: rs.predictions_path(run_id, s, root).read_bytes() for s in (0, 1, 2)}
    old_mtime = {s: rs.predictions_path(run_id, s, root).stat().st_mtime_ns for s in (0, 1, 2)}
    before = json.loads(rs.metrics_path(run_id, root).read_text())

    fitted = _spy_fits(monkeypatch)
    assert main(["run", _config_file(tmp_path, seeds=[0, 1, 2, 3])]) == 0
    assert _run_id(capsys) == run_id
    assert fitted == [3]
    for s in (0, 1, 2):
        path = rs.predictions_path(run_id, s, root)
        assert path.read_bytes() == old[s]
        assert path.stat().st_mtime_ns == old_mtime[s]
    after = json.loads(rs.metrics_path(run_id, root).read_text())
    assert set(after["seeds"]) == {"0", "1", "2", "3"}
    for s in ("0", "1", "2"):
        assert after["seeds"][s] == before["seeds"][s]
    assert rs.predictions_path(run_id, 3, root).is_file()
    _assert_intervals_cover_means(after)  # computed over the resumed and the fresh seeds
    for split in rs.SPLIT_NAMES:
        for metric, (mean, std) in after["mean_std"][split].items():
            values = [after["seeds"][str(s)][split][metric] for s in range(4)]
            assert mean == pytest.approx(np.mean(values))
            assert std == pytest.approx(np.std(values))
    assert _status(rs.run_dir(run_id, root))["status"] == "done"


def test_metrics_hold_the_tuning_score_of_the_fitted_head(tmp_path, monkeypatch, capsys):
    from csi_bench.adapters.heads.logreg import LogReg

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    scored: dict[int, float] = {}
    original = LogReg.fit

    def spy(self, *args):
        original(self, *args)
        scored[self.seed] = self.val_score

    monkeypatch.setattr(LogReg, "fit", spy)
    assert main(["run", _config_file(tmp_path, seeds=[0, 1])]) == 0
    run_id = _run_id(capsys)
    metrics = json.loads(rs.metrics_path(run_id, tmp_path / "runs").read_text())
    for seed in (0, 1):
        assert metrics["seeds"][str(seed)][rs.TUNING_SCORE] == scored[seed]
    mean, std = metrics["mean_std"][rs.TUNING_VAL]["macro_f1"]
    assert mean == pytest.approx(np.mean(list(scored.values())))
    assert std == pytest.approx(np.std(list(scored.values())))
    assert set(metrics["mean_std"]["val"]) == {"accuracy", "macro_f1", "weighted_f1"}


def test_resume_carries_the_tuning_score(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, seeds=[0])]) == 0
    run_id = _run_id(capsys)
    path = rs.metrics_path(run_id, tmp_path / "runs")
    old = json.loads(path.read_text())["seeds"]["0"][rs.TUNING_SCORE]
    assert main(["run", _config_file(tmp_path, seeds=[0, 1])]) == 0
    after = json.loads(path.read_text())
    assert after["seeds"]["0"][rs.TUNING_SCORE] == old
    assert rs.TUNING_SCORE in after["seeds"]["1"]
    assert rs.TUNING_VAL in after["mean_std"]


def test_resume_on_an_old_seed_writes_no_tuning_mean(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, seeds=[0])]) == 0
    run_id = _run_id(capsys)
    path = rs.metrics_path(run_id, tmp_path / "runs")
    document = json.loads(path.read_text())
    del document["seeds"]["0"][rs.TUNING_SCORE]
    del document["mean_std"][rs.TUNING_VAL]
    path.write_text(json.dumps(document))
    assert main(["run", _config_file(tmp_path, seeds=[0, 1])]) == 0
    after = json.loads(path.read_text())
    assert rs.TUNING_SCORE not in after["seeds"]["0"]  # never backfilled
    assert rs.TUNING_SCORE in after["seeds"]["1"]
    assert rs.TUNING_VAL not in after["mean_std"]


def test_same_seeds_is_a_no_op(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = _config_file(tmp_path, seeds=[0, 1])
    assert main(["run", config]) == 0
    run_id = _run_id(capsys)
    metrics_file = rs.metrics_path(run_id, tmp_path / "runs")
    stamp = metrics_file.stat().st_mtime_ns
    fitted = _spy_fits(monkeypatch)
    assert main(["run", config]) == 0
    assert _run_id(capsys) == run_id
    assert fitted == []
    assert metrics_file.stat().st_mtime_ns == stamp


def test_deleted_seed_reruns(tmp_path, monkeypatch, capsys):
    import shutil

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = _config_file(tmp_path, seeds=[0, 1])
    assert main(["run", config]) == 0
    run_id = _run_id(capsys)
    root = tmp_path / "runs"
    shutil.rmtree(rs.predictions_path(run_id, 1, root).parent)
    fitted = _spy_fits(monkeypatch)
    assert main(["run", config]) == 0
    assert fitted == [1]
    assert rs.predictions_path(run_id, 1, root).is_file()


@pytest.mark.parametrize(
    "head",
    [
        {"name": "svm", "params": {"C_grid": [1.0]}},
        {"name": "knn", "params": {"k_grid": [3]}},
        {"name": "random_forest", "params": {"n_estimators_grid": [10], "max_depth_grid": [3]}},
        {"name": "mlp", "params": {"alpha_grid": [1e-3], "max_iter": 50}},
        {"name": "logreg"},
    ],
)
def test_each_head_end_to_end(tmp_path, monkeypatch, capsys, head):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, head=head)]) == 0
    run_id = _run_id(capsys)
    metrics = json.loads(rs.metrics_path(run_id, tmp_path / "runs").read_text())
    assert set(metrics["seeds"]["0"]) == {"val", "test", "feature_names", rs.TUNING_SCORE}


def test_bad_head_grid_is_config_error(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    head = {"name": "knn", "params": {"k_grid": []}}
    assert main(["run", _config_file(tmp_path, head=head)]) == 2
    assert "k_grid" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_run_without_a_split_plan_is_a_data_error(tmp_path, monkeypatch, capsys):
    import shutil

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    shutil.rmtree(tmp_path / "splits")
    assert main(["run", _config_file(tmp_path)]) == 2
    assert "no split plan" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_run_leaves_the_unknown_section_once_the_plan_resolves(tmp_path, monkeypatch, capsys):
    from csi_bench.core.errors import DataError
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)

    def unreadable(path):
        raise DataError(f"{path}: unreadable split plan")

    with monkeypatch.context() as m:
        m.setattr(run_module, "read_plan_splitter", unreadable)
        assert main(["run", _config_file(tmp_path)]) == 0
    run_id = capsys.readouterr().out.strip()
    root = tmp_path / "runs"
    assert rs.parse_run_dir(rs.run_dir(run_id, root), root)[1] == rs.UNKNOWN
    # a new seed resumes the run, which now moves into its splitter's section
    assert main(["run", _config_file(tmp_path, seeds=[0, 1])]) == 0
    (moved,) = _run_dirs(tmp_path)
    assert rs.parse_run_dir(moved, root)[1:] == ("time_block", run_id)
    assert (moved / "seeds" / "0" / "predictions.parquet").is_file()
    assert (moved / "seeds" / "1" / "predictions.parquet").is_file()
    assert not any((root / "tor_vergata" / rs.UNKNOWN).iterdir())  # emptied, left in place


def test_run_with_several_split_plans_is_a_data_error(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "splits/tor_vergata"
    plan = next(folder.glob("*.json"))
    (folder / "second.json").write_text(plan.read_text())
    assert main(["run", _config_file(tmp_path)]) == 2
    assert "several split plans" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_part_shorter_than_window_len_is_config_error(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path, packets=300)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path)]) == 2
    assert re.search(r"no val windows .* window_len", capsys.readouterr().err)


def _spy_extract(monkeypatch):
    from csi_bench.adapters.extractors.amplitude_stats import AmplitudeStats

    calls: list[int] = []
    original = AmplitudeStats.extract

    def spy(self, slices):
        calls.append(len(slices))
        return original(self, slices)

    monkeypatch.setattr(AmplitudeStats, "extract", spy)
    return calls


def _provenance_cache(run_id, root):
    return json.loads(rs.provenance_path(run_id, root).read_text())["feature_cache"]


def _metrics(run_id, root):
    return json.loads(rs.metrics_path(run_id, root).read_text())["seeds"]


def test_head_only_change_loads_features_from_cache(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = _spy_extract(monkeypatch)
    cache = tmp_path / "cache"
    root = tmp_path / "runs"
    assert run(_config_file(tmp_path), root, cache) == 0
    first = _run_id(capsys)
    assert len(calls) == 1
    entries = _provenance_cache(first, root)
    assert [(e["extractor"], e["hit"]) for e in entries] == [("amplitude_stats", False)]
    assert (cache / f"{entries[0]['key']}.npz").is_file()
    assert list(cache.glob("*.tmp")) == []

    head = {"name": "knn", "params": {"k_grid": [3]}}
    assert run(_config_file(tmp_path, head=head), root, cache) == 0
    second = _run_id(capsys)
    assert second != first
    assert len(calls) == 1
    entries2 = _provenance_cache(second, root)
    assert entries2[0]["hit"] is True
    assert entries2[0]["key"] == entries[0]["key"]


def test_cold_cache_gives_identical_metrics(tmp_path, monkeypatch, capsys):
    import shutil

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = _spy_extract(monkeypatch)
    cache = tmp_path / "cache"
    assert run(_config_file(tmp_path), tmp_path / "runs", cache) == 0
    run_id = _run_id(capsys)
    cached = _metrics(run_id, tmp_path / "runs")
    shutil.rmtree(tmp_path / "runs")
    assert run(_config_file(tmp_path), tmp_path / "runs", cache) == 0
    assert len(calls) == 1
    assert _metrics(run_id, tmp_path / "runs") == cached
    shutil.rmtree(tmp_path / "runs")
    shutil.rmtree(cache)
    assert run(_config_file(tmp_path), tmp_path / "runs", cache) == 0
    assert len(calls) == 2
    assert _metrics(run_id, tmp_path / "runs") == cached


def test_corrupt_cache_entry_is_recomputed_and_replaced(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = _spy_extract(monkeypatch)
    cache = tmp_path / "cache"
    assert run(_config_file(tmp_path), tmp_path / "runs", cache) == 0
    first = _run_id(capsys)
    cached = _metrics(first, tmp_path / "runs")
    (entry,) = cache.glob("*.npz")
    entry.write_bytes(entry.read_bytes()[:30])
    head = {"name": "knn", "params": {"k_grid": [3]}}
    assert run(_config_file(tmp_path, head=head), tmp_path / "runs", cache) == 0
    second = _run_id(capsys)
    assert len(calls) == 2
    assert _provenance_cache(second, tmp_path / "runs")[0]["hit"] is False
    assert run(_config_file(tmp_path), tmp_path / "runs" / "again", cache) == 0
    assert len(calls) == 2
    assert _metrics(first, tmp_path / "runs" / "again") == cached


def test_failed_cache_write_fails_the_run(tmp_path, monkeypatch, capsys):
    import os

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "cache"

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    assert run(_config_file(tmp_path), tmp_path / "runs", cache) == 2
    assert "disk full" in capsys.readouterr().err
    (directory,) = _run_dirs(tmp_path)
    assert _status(directory)["status"] == "failed"
    assert list(cache.iterdir()) == []


def test_two_families_are_concatenated_with_unique_names(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = _config_file(
        tmp_path,
        window_len=56,
        preprocessing=[{"antennas": [0, 1]}],
        extractors=[{"name": "amplitude_stats"}, {"name": "paper_beamforming"}],
    )
    assert main(["run", config]) == 0
    run_id = capsys.readouterr().out.strip()
    hits = _provenance_cache(run_id, tmp_path / "runs")
    assert [h["extractor"] for h in hits] == ["amplitude_stats", "paper_beamforming"]


def test_duplicate_feature_names_across_extractors_fail_the_run(tmp_path, monkeypatch, capsys):
    from csi_bench.adapters.extractors import amplitude_stats, paper_beamforming

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        paper_beamforming, "NAMES", amplitude_stats.NAMES[: len(paper_beamforming.NAMES)]
    )
    config = _config_file(
        tmp_path,
        window_len=56,
        preprocessing=[{"antennas": [0, 1]}],
        extractors=[{"name": "amplitude_stats"}, {"name": "paper_beamforming"}],
    )
    assert main(["run", config]) != 0
    assert "duplicate feature names" in capsys.readouterr().err


FAMILIES = {
    "window_len": 56,
    "preprocessing": [{"antennas": [0, 1]}],
    "extractors": [{"name": "amplitude_stats"}, {"name": "paper_beamforming"}],
}
ALL_NAMES = [
    "amplitude_stats.mean_power",
    "amplitude_stats.std",
    "amplitude_stats.flatness",
    "paper_beamforming.doppler_theta_var",
    "paper_beamforming.doppler_integral_mean",
    "paper_beamforming.distance_theta_var",
    "paper_beamforming.distance_mean",
    "paper_beamforming.flatness_theta_var",
    "paper_beamforming.flatness_mean",
]


def _spy_head_inputs(monkeypatch):
    from csi_bench.adapters.heads.logreg import LogReg

    seen: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
    original = LogReg.fit

    def spy(self, train, y_train, val, y_val):
        seen.append((train.feature_names, val.feature_names, ()))
        return original(self, train, y_train, val, y_val)

    monkeypatch.setattr(LogReg, "fit", spy)
    return seen


def test_manual_selection_feeds_exactly_the_chosen_columns(tmp_path, monkeypatch, capsys):
    from csi_bench.adapters.heads.logreg import LogReg

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    tests_seen: list[tuple[str, ...]] = []
    original_predict = LogReg.predict

    def spy_predict(self, features):
        tests_seen.append(features.feature_names)
        return original_predict(self, features)

    monkeypatch.setattr(LogReg, "predict", spy_predict)
    seen = _spy_head_inputs(monkeypatch)
    selection = {"manual": ["paper_beamforming", "amplitude_stats.mean_power"]}
    config = _config_file(tmp_path, seeds=[0, 1], feature_selection=selection, **FAMILIES)
    assert main(["run", config]) == 0
    run_id = _run_id(capsys)
    expected = [ALL_NAMES[0], *ALL_NAMES[3:]]
    assert [s[0] for s in seen] == [tuple(expected)] * 2
    assert [s[1] for s in seen] == [tuple(expected)] * 2
    assert set(tests_seen) == {tuple(expected)}
    seeds = _metrics(run_id, tmp_path / "runs")
    assert seeds["0"]["feature_names"] == expected
    assert seeds["1"]["feature_names"] == expected


def test_null_selection_uses_all_columns_and_records_them(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, **FAMILIES)]) == 0
    first = _run_id(capsys)
    assert _metrics(first, tmp_path / "runs")["0"]["feature_names"] == ALL_NAMES
    assert main(["run", _config_file(tmp_path, feature_selection=None, **FAMILIES)]) == 0
    assert _run_id(capsys) == first


def test_selection_changes_run_id(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path, **FAMILIES)]) == 0
    plain = _run_id(capsys)
    selection = {"manual": ["amplitude_stats"]}
    assert main(["run", _config_file(tmp_path, feature_selection=selection, **FAMILIES)]) == 0
    assert _run_id(capsys) != plain


def test_mrmr_picks_k_on_val_and_records_a_prefix(tmp_path, monkeypatch, capsys):
    from csi_bench.adapters.heads.logreg import LogReg
    from csi_bench.adapters.selectors.mrmr import Mrmr

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    rankings: list[tuple[str, ...]] = []
    original_fit = Mrmr.fit

    def spy_fit(self, *args):
        original_fit(self, *args)
        rankings.append(self.candidates[-1])

    monkeypatch.setattr(Mrmr, "fit", spy_fit)
    scores = iter([0.1, 0.9, 0.9])  # k=2 loses, k=3 wins, k=5 ties and loses
    original_head_fit = LogReg.fit

    def fake_score(self, *args):
        original_head_fit(self, *args)
        self.val_score = next(scores)

    monkeypatch.setattr(LogReg, "fit", fake_score)
    selection = {"mrmr": {"k": [2, 3, 5]}}
    assert main(["run", _config_file(tmp_path, feature_selection=selection, **FAMILIES)]) == 0
    run_id = _run_id(capsys)
    names = _metrics(run_id, tmp_path / "runs")["0"]["feature_names"]
    assert len(names) == 3
    assert tuple(names) == rankings[0][:3]
    assert set(names) <= set(ALL_NAMES)
    assert _metrics(run_id, tmp_path / "runs")["0"]["selection"] == {
        "chosen": 1,
        "candidates": [
            {"n_features": 2, "val_score": 0.1},
            {"n_features": 3, "val_score": 0.9},
            {"n_features": 5, "val_score": 0.9},
        ],
    }
    assert _metrics(run_id, tmp_path / "runs")["0"][rs.TUNING_SCORE] == 0.9


def test_mrmr_k_too_large_fails_before_any_seed(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    fitted = _spy_fits(monkeypatch)
    selection = {"mrmr": {"k": [2, 10]}}
    config = _config_file(tmp_path, feature_selection=selection, **FAMILIES)
    assert main(["run", config]) == 2
    assert "exceeds" in capsys.readouterr().err
    assert fitted == []


def test_unknown_manual_entry_fails_before_any_seed(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    fitted = _spy_fits(monkeypatch)
    config = _config_file(tmp_path, feature_selection={"manual": ["nope"]}, **FAMILIES)
    assert main(["run", config]) == 2
    err = capsys.readouterr().err
    assert "nope" in err and "amplitude_stats.std" in err
    assert fitted == []


def test_selector_sees_only_train_and_val_rows(tmp_path, monkeypatch, capsys):
    from pydantic import BaseModel, ConfigDict

    from csi_bench.adapters.selectors.manual import Manual

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    log: list[tuple[str, int]] = []
    seen_rows: set[bytes] = set()
    transformed: list[np.ndarray] = []

    class SpyParams(BaseModel):
        model_config = ConfigDict(extra="forbid")

    @registry.register("selector", "spy")
    class Spy:
        VERSION = 1
        Params = SpyParams

        def __init__(self, params):
            self._inner = Manual(Manual.Params(columns=["amplitude_stats"]))

        candidates = property(lambda self: self._inner.candidates)
        selected_names = property(lambda self: self._inner.selected_names)

        def validate(self, names):
            self._inner.validate(names)

        def fit(self, train, y_train, val, y_val):
            log.append(("fit", len(train.values) + len(val.values)))
            seen_rows.update(map(bytes, np.vstack([train.values, val.values])))
            self._inner.fit(train, y_train, val, y_val)

        def choose(self, index):
            self._inner.choose(index)

        def transform(self, matrix):
            log.append(("transform", len(matrix.values)))
            transformed.append(matrix.values)
            return self._inner.transform(matrix)

    config = _config_file(tmp_path, feature_selection={"name": "spy"}, **FAMILIES)
    assert main(["run", config]) == 0
    run_id = _run_id(capsys)
    rows = pq.read_table(rs.predictions_path(run_id, 0, tmp_path / "runs")).to_pylist()
    n_val = sum(r["split"] == "val" for r in rows)
    n_test = sum(r["split"] == "test" for r in rows)
    (fit_rows,) = [n for kind, n in log if kind == "fit"]
    n_train = fit_rows - n_val  # fit saw exactly train + val rows
    assert n_train > 0
    # test rows are only ever transformed, once, after the choice is made
    transforms = [n for kind, n in log if kind == "transform"]
    assert transforms == [n_train, n_val, n_val, n_test]
    # the rows handed to fit are exactly the train and val rows, never a test row
    assert {bytes(r) for m in transformed[:2] for r in m} == seen_rows
    assert not {bytes(r) for r in transformed[-1]} & seen_rows


def test_selector_only_change_hits_the_feature_cache(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = _spy_extract(monkeypatch)
    cache = tmp_path / "cache"
    first = _config_file(tmp_path, feature_selection={"manual": ["amplitude_stats"]}, **FAMILIES)
    assert run(first, tmp_path / "runs", cache) == 0
    assert len(calls) == 1
    second = _config_file(tmp_path, feature_selection={"mrmr": {"k": [2]}}, **FAMILIES)
    assert run(second, tmp_path / "runs", cache) == 0
    assert len(calls) == 1
    run_id = _run_id(capsys).splitlines()[-1]
    assert all(h["hit"] for h in _provenance_cache(run_id, tmp_path / "runs"))


def test_head_only_change_hits_the_feature_cache(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = _spy_extract(monkeypatch)
    cache = tmp_path / "cache"
    selection = {"manual": ["amplitude_stats"]}
    first = _config_file(tmp_path, feature_selection=selection, **FAMILIES)
    assert run(first, tmp_path / "runs", cache) == 0
    assert len(calls) == 1
    second = _config_file(
        tmp_path,
        feature_selection=selection,
        head={"name": "knn", "params": {}},
        **FAMILIES,
    )
    assert run(second, tmp_path / "runs", cache) == 0
    assert len(calls) == 1
    run_id = _run_id(capsys).splitlines()[-1]
    assert all(h["hit"] for h in _provenance_cache(run_id, tmp_path / "runs"))


def test_resume_keeps_feature_names(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    selection = {"manual": ["amplitude_stats.std"]}
    assert main(["run", _config_file(tmp_path, feature_selection=selection, **FAMILIES)]) == 0
    run_id = _run_id(capsys)
    config = _config_file(tmp_path, feature_selection=selection, seeds=[0, 1], **FAMILIES)
    assert main(["run", config]) == 0
    seeds = _metrics(run_id, tmp_path / "runs")
    assert seeds["0"]["feature_names"] == ["amplitude_stats.std"]
    assert seeds["1"]["feature_names"] == ["amplitude_stats.std"]
    assert seeds["0"]["selection"] == seeds["1"]["selection"]
    assert seeds["0"]["selection"]["chosen"] == 0


def _run_capture(tmp_path, monkeypatch, label, workers, **changes):
    """Run once into its own root/cache; return (feature matrix, metrics document)."""
    from csi_bench.runner import run as run_module

    captured = []
    original = run_module._extract

    def spy(*args, **kwargs):
        matrix = original(*args, **kwargs)
        captured.append(matrix)
        return matrix

    monkeypatch.setattr(run_module, "_extract", spy)
    root = tmp_path / f"runs_{label}"
    code = run(_config_file(tmp_path, **changes), root, tmp_path / f"cache_{label}", workers)
    assert code == 0
    (run_dir,) = rs.iter_run_dirs(root)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return captured[-1], metrics


def test_parallel_extraction_matches_single_process(tmp_path, monkeypatch):
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "_fork_is_safe", lambda log: True)
    calls: list[int] = []
    original_parallel = run_module._extract_parallel

    def spy_parallel(*args, **kwargs):
        calls.append(1)
        return original_parallel(*args, **kwargs)

    monkeypatch.setattr(run_module, "_extract_parallel", spy_parallel)
    changes = {"preprocessing": ["ant2"], "extractors": [{"name": "amplitude_stats"}]}
    one, m_one = _run_capture(tmp_path, monkeypatch, "one", 1, **changes)
    assert calls == []
    many, m_many = _run_capture(tmp_path, monkeypatch, "many", 3, **changes)
    assert calls == [1]
    assert one.feature_names == many.feature_names
    np.testing.assert_array_equal(one.values, many.values)
    assert m_one["seeds"] == m_many["seeds"]


def test_extractor_can_opt_out_of_parallel_extraction(tmp_path, monkeypatch):
    """`parallel_extraction = False` (torch extractors such as wavesfm) keeps it in-process."""
    from csi_bench.adapters.extractors.amplitude_stats import AmplitudeStats
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "_fork_is_safe", lambda log: True)
    monkeypatch.setattr(AmplitudeStats, "parallel_extraction", False, raising=False)
    calls: list[int] = []
    original_parallel = run_module._extract_parallel

    def spy_parallel(*args, **kwargs):
        calls.append(1)
        return original_parallel(*args, **kwargs)

    monkeypatch.setattr(run_module, "_extract_parallel", spy_parallel)
    changes = {"preprocessing": ["ant2"], "extractors": [{"name": "amplitude_stats"}]}
    _, metrics = _run_capture(tmp_path, monkeypatch, "in_process", 3, **changes)
    assert calls == []
    assert "seeds" in metrics


def test_loky_head_tuning_does_not_disable_parallel_extraction(tmp_path, monkeypatch):
    """A head-tuning run leaves loky housekeeping threads behind; the next run in the
    same process must still fork parallel extraction instead of falling back to slices."""
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls: list[int] = []
    original_parallel = run_module._extract_parallel

    def spy_parallel(*args, **kwargs):
        calls.append(1)
        return original_parallel(*args, **kwargs)

    monkeypatch.setattr(run_module, "_extract_parallel", spy_parallel)
    changes = {
        "preprocessing": ["ant2"],
        "extractors": [{"name": "amplitude_stats"}],
        "head": {
            "name": "random_forest",
            "params": {"n_estimators_grid": [10], "max_depth_grid": [None]},
        },
    }
    _run_capture(tmp_path, monkeypatch, "first", 3, **changes)
    assert calls == [1]
    _run_capture(tmp_path, monkeypatch, "second", 3, **changes)
    assert calls == [1, 1]


def test_fork_is_safe_ignores_loky_housekeeping_threads(tmp_path, monkeypatch, caplog):
    from csi_bench.runner import run as run_module

    started = threading.Event()
    released = threading.Event()

    def worker():
        started.set()
        released.wait(10)

    t = threading.Thread(target=worker, name="plain-thread")
    t.start()
    started.wait(10)
    log = logging.getLogger("test")
    try:
        assert not run_module._fork_is_safe(log)
    finally:
        released.set()
        t.join()

    # one live thread per allowlist entry, each matching only that entry (by class or name)
    class _ExecutorManagerThread(threading.Thread):
        pass

    class TMonitor(threading.Thread):
        pass

    released.clear()
    housekeeping = [
        cls(target=released.wait, args=(10,), name=name)
        for cls, name in (
            (_ExecutorManagerThread, "loky-manager"),
            (threading.Thread, "ExecutorManagerThread"),
            (threading.Thread, "QueueFeederThread"),
            (TMonitor, "monitor"),
            (threading.Thread, "tqdm_monitor"),
        )
    ]
    for thread in housekeeping:
        thread.start()
    caplog.clear()
    try:
        assert all(thread.is_alive() for thread in housekeeping)
        assert run_module._fork_is_safe(log)
        assert not caplog.records
    finally:
        released.set()
        for thread in housekeeping:
            thread.join(timeout=10)


def test_block_context_hits_and_misses_are_logged(tmp_path, monkeypatch, caplog):
    import types

    from csi_bench.adapters.extractors.paper_beamforming import PaperBeamforming
    from csi_bench.adapters.storage.context_cache import NpzContextCache
    from csi_bench.config.experiment import ExperimentConfig
    from csi_bench.runner import run as run_module
    from csi_bench.runner.discover import discover

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    discover()
    config = ExperimentConfig.model_validate(
        {**CONFIG, "preprocessing": ["ant2"], "extractors": [{"name": "paper_beamforming"}]}
    )
    caplog.set_level(logging.INFO)
    cache = NpzContextCache(tmp_path / "cache" / "context")
    log = logging.getLogger("test")
    bounds = {"r1_empty": {"train": (0, 100)}}
    by_id = {
        "r1_empty": types.SimpleNamespace(
            csi=np.zeros((2, 100, 3), dtype=np.complex64),
            meta=types.SimpleNamespace(source_sha256="sha"),
        )
    }
    helper = run_module._block_context_getter(
        config, (config.extractors or [])[0], [], PaperBeamforming(), by_id, bounds, cache, log
    )
    ctx = helper("r1_empty", "train")
    assert ctx is not None
    again = helper("r1_empty", "train")
    np.testing.assert_array_equal(again, ctx)
    assert caplog.text.count("block context paper_beamforming r1_empty:train computed") == 1
    assert caplog.text.count("block context paper_beamforming r1_empty:train cached") == 1


def test_chunk_bounds_contiguous_and_capped():
    from csi_bench.runner.run import _chunk_bounds

    for n_items, n_chunks in [(10, 3), (2, 8), (7, 7), (100, 4)]:
        bounds = _chunk_bounds(n_items, n_chunks)
        assert len(bounds) == min(n_items, n_chunks)
        assert bounds[0][0] == 0 and bounds[-1][1] == n_items
        assert all(a < b for a, b in bounds)
        assert all(x[1] == y[0] for x, y in zip(bounds, bounds[1:], strict=False))


def test_few_windows_uses_fewer_chunks_in_order(monkeypatch):
    import types

    from csi_bench.core.contracts import FeatureMatrix
    from csi_bench.runner import run as run_module

    class Echo:
        def extract(self, slices):
            return FeatureMatrix(
                values=np.array([[s[0, 0, 0].real] for s in slices], dtype=np.float32),
                feature_names=("f",),
            )

    windows = [types.SimpleNamespace(recording_id="a", start=i, end=i + 1) for i in range(3)]
    csi = np.arange(3, dtype=np.float32).reshape(1, 3, 1).astype(np.complex64)
    by_id = {"a": types.SimpleNamespace(csi=csi)}
    matrix = run_module._extract_parallel(Echo(), windows, by_id, 8)
    assert matrix.values[:, 0].tolist() == [0.0, 1.0, 2.0]


def test_extract_parallel_rejects_mismatched_feature_names():
    import types

    from csi_bench.core.contracts import FeatureMatrix
    from csi_bench.core.errors import ExtractorError
    from csi_bench.runner import run as run_module

    class VaryingNames:
        def extract(self, slices):
            return FeatureMatrix(
                values=np.zeros((len(slices), 1), dtype=np.float32),
                feature_names=(f"c{len(slices)}",),
            )

    windows = [types.SimpleNamespace(recording_id="a", start=i, end=i + 1) for i in range(3)]
    csi = np.arange(3, dtype=np.float32).reshape(1, 3, 1).astype(np.complex64)
    by_id = {"a": types.SimpleNamespace(csi=csi)}
    with pytest.raises(ExtractorError, match="different feature names"):
        run_module._extract_parallel(VaryingNames(), windows, by_id, 2)


def test_parallel_extraction_falls_back_when_threads_live(tmp_path, monkeypatch):
    import threading

    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls: list[int] = []
    original = run_module._extract_parallel

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_module, "_extract_parallel", spy)
    stop = threading.Event()
    worker = threading.Thread(target=stop.wait)
    worker.start()
    try:
        changes = {"preprocessing": ["ant2"], "extractors": [{"name": "amplitude_stats"}]}
        _, metrics = _run_capture(tmp_path, monkeypatch, "threaded", 3, **changes)
    finally:
        stop.set()
        worker.join()
    assert calls == []
    assert "seeds" in metrics


def test_uses_context_extractor_dispatches_to_block_path(tmp_path, monkeypatch):
    from csi_bench.adapters.extractors.paper_beamforming import PaperBeamforming
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    blocks: list[int] = []
    original_blocks = run_module._extract_blocks

    def spy_blocks(*args, **kwargs):
        blocks.append(1)
        return original_blocks(*args, **kwargs)

    def no_slices(self, slices):
        raise AssertionError("slice path used for a uses_context extractor")

    monkeypatch.setattr(run_module, "_extract_blocks", spy_blocks)
    monkeypatch.setattr(PaperBeamforming, "extract", no_slices)
    matrix = _run_capture(
        tmp_path,
        monkeypatch,
        "blocks",
        1,
        preprocessing=["ant2"],
        extractors=[{"name": "paper_beamforming"}],
    )[0]
    assert blocks == [1]
    assert matrix.values.shape[0] > 0


@pytest.mark.parametrize("head", ["random_forest", "knn"])
def test_head_metrics_equal_across_workers_and_see_jobs(tmp_path, monkeypatch, head):
    import joblib

    from csi_bench.adapters.heads.knn import Knn
    from csi_bench.adapters.heads.random_forest import RandomForest

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen: list[int] = []
    cls = {"random_forest": RandomForest, "knn": Knn}[head]
    original = cls.fit

    def spy(self, *args, **kwargs):
        seen.append(joblib.effective_n_jobs(None))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, "fit", spy)
    changes = {"head": {"name": head, "params": {}}}
    if head == "random_forest":
        changes["head"]["params"] = {"n_estimators_grid": [10], "max_depth_grid": [None]}
    _, one = _run_capture(tmp_path, monkeypatch, "one", 1, **changes)
    _, many = _run_capture(tmp_path, monkeypatch, "many", 3, **changes)
    assert one["seeds"] == many["seeds"]
    assert seen[0] == 1 and seen[-1] == 3


def test_resolve_workers_sources(monkeypatch):
    from csi_bench.core.errors import ConfigError
    from csi_bench.runner.run import resolve_workers

    monkeypatch.delenv("CSI_BENCH_WORKERS", raising=False)
    assert 1 <= resolve_workers(None) <= 4
    monkeypatch.setenv("CSI_BENCH_WORKERS", "2")
    assert resolve_workers(None) == 2
    assert resolve_workers("5") == 5
    monkeypatch.setenv("CSI_BENCH_WORKERS", "x")
    with pytest.raises(ConfigError, match="CSI_BENCH_WORKERS"):
        resolve_workers(None)
    with pytest.raises(ConfigError, match="--workers"):
        resolve_workers("0")


def test_bad_worker_count_rejected_before_any_run(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path), "--workers", "0"]) == 2
    assert "--workers" in capsys.readouterr().err
    monkeypatch.setenv("CSI_BENCH_WORKERS", "abc")
    assert main(["run", _config_file(tmp_path)]) == 2
    assert "CSI_BENCH_WORKERS" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_extract_blocks_called_per_block_in_window_order():
    import types

    from csi_bench.core.contracts import FeatureMatrix
    from csi_bench.runner import run as run_module

    calls: list[tuple[int, list[int], int]] = []

    class Ctx:
        uses_context = True

        def extract_blocks(self, block, offsets, window_len):
            calls.append((block.shape[1], list(offsets), window_len))
            return FeatureMatrix(
                values=np.array([[block[0, o, 0].real] for o in offsets], dtype=np.float32),
                feature_names=("f",),
            )

    def window(rec, split, start, length=2):
        return types.SimpleNamespace(recording_id=rec, split=split, start=start, end=start + length)

    # AD-4 order is (recording, start): train/val windows of one recording interleave by start
    windows = [
        window("a", "train", 0),
        window("a", "train", 1),
        window("a", "val", 10),
        window("b", "train", 0),
    ]
    csi = np.arange(20, dtype=np.float32).reshape(1, 20, 1).astype(np.complex64)
    by_id = {r: types.SimpleNamespace(csi=csi) for r in "ab"}
    matrix = run_module._extract_blocks(Ctx(), windows, by_id)
    assert matrix.values[:, 0].tolist() == [0.0, 1.0, 10.0, 0.0]
    assert calls == [(3, [0, 1], 2), (2, [0], 2), (2, [0], 2)]


def _shared_context_runs(tmp_path, monkeypatch, runs):
    """Run `(window_len, stride, rooms)` configs against one cache; return matrices and the
    number of `compute_context` calls after each run."""
    from csi_bench.adapters.extractors.paper_beamforming import PaperBeamforming
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    computed: list[int] = []
    original = PaperBeamforming.compute_context

    def spy(self, block):
        computed.append(1)
        return original(self, block)

    monkeypatch.setattr(PaperBeamforming, "compute_context", spy)
    captured: list = []
    extract = run_module._extract

    def capture(*args, **kwargs):
        captured.append(extract(*args, **kwargs))
        return captured[-1]

    monkeypatch.setattr(run_module, "_extract", capture)
    counts = []
    for i, (window_len, stride, rooms) in enumerate(runs):
        config = _config_file(
            tmp_path,
            window_len=window_len,
            stride=stride,
            selection={"rooms": rooms},
            preprocessing=["ant2"],
            extractors=[{"name": "paper_beamforming"}],
        )
        assert run(config, tmp_path / f"runs_{i}", tmp_path / "cache", 1) == 0
        counts.append(len(computed))
    return captured, counts


def test_block_arrays_shared_across_window_len_stride_and_rooms(tmp_path, monkeypatch):
    runs = [(20, 1, ["r1"]), (30, 3, ["r1"]), (25, 1, ["r2"]), (20, 2, ["r1", "r2"])]
    matrices, counts = _shared_context_runs(tmp_path, monkeypatch, runs)
    # r1 has 4 recordings x 3 blocks, r2 the same; later runs compute nothing new
    assert counts[0] > 0
    assert counts[1] == counts[0]
    assert counts[2] == 2 * counts[0]
    assert counts[3] == counts[2]
    assert len(list((tmp_path / "cache" / "context").glob("*.npz"))) == counts[3]


def test_shared_arrays_equal_slice_path_exactly(tmp_path, monkeypatch):
    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.adapters.extractors.paper_beamforming import PaperBeamforming
    from csi_bench.core.splitplan import find_split, load_split_plan
    from csi_bench.core.windows import build_windows

    runs = [(20, 1, ["r1"]), (30, 3, ["r1", "r2"])]
    matrices, _ = _shared_context_runs(tmp_path, monkeypatch, runs)
    data = tmp_path / "data/csi_proc_python/saved_csi"
    recs = TorVergata(TorVergata.Params(root=str(data))).load()
    plan = load_split_plan(find_split("tor_vergata", None, tmp_path / "splits"), recs)
    for (window_len, stride, rooms), matrix in zip(runs, matrices, strict=True):
        by_id = {r.recording_id: r for r in recs if r.room in rooms}
        windows = build_windows(plan, list(by_id.values()), rooms, window_len, stride)
        slices = [by_id[w.recording_id].csi[:2, w.start : w.end, :] for w in windows]
        expected = PaperBeamforming().extract(slices)
        np.testing.assert_array_equal(matrix.values, expected.values)


def test_context_cache_key_ignores_window_stride_rooms_but_not_fitted_state():
    from csi_bench.config.experiment import ExperimentConfig, context_cache_key
    from csi_bench.core.contracts import FeatureMatrix  # noqa: F401
    from csi_bench.runner.discover import discover

    discover()
    base = {**CONFIG, "preprocessing": ["ant2"], "extractors": [{"name": "paper_beamforming"}]}
    a = ExperimentConfig.model_validate(base)
    b = ExperimentConfig.model_validate(
        {**base, "window_len": 20, "stride": 5, "selection": {"rooms": ["r1", "r2"]}}
    )
    spec = (a.extractors or [])[0]
    args = ("r1_empty", "sha", (0, 100))
    assert context_cache_key(a, spec, [{"ids": [0, 1]}], *args) == context_cache_key(
        b, spec, [{"ids": [0, 1]}], *args
    )
    assert context_cache_key(a, spec, [{"ids": [0, 1]}], *args) != context_cache_key(
        a, spec, [{"ids": [0, 2]}], *args
    )
    assert context_cache_key(a, spec, [], *args) != context_cache_key(
        a, spec, [], "r1_empty", "sha", (0, 101)
    )


def test_corrupt_context_entry_is_recomputed(tmp_path):
    from csi_bench.adapters.storage.context_cache import NpzContextCache

    cache = NpzContextCache(tmp_path)
    assert cache.get("k") is None
    cache.put("k", np.arange(6.0).reshape(2, 3))
    np.testing.assert_array_equal(cache.get("k"), np.arange(6.0).reshape(2, 3))
    (tmp_path / "k.npz").write_bytes(b"junk")
    assert cache.get("k") is None


def test_random_window_reference_run_and_comparison_refused(tmp_path, monkeypatch, capsys):
    import shutil

    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.adapters.splitters.random_window import RandomWindow

    _make_project(tmp_path)
    shutil.rmtree(tmp_path / "splits")
    recs = TorVergata(
        TorVergata.Params(root=str(tmp_path / "data/csi_proc_python/saved_csi"))
    ).load()
    plan = RandomWindow().split(recs, "tor_vergata")
    write_split_plan(plan, tmp_path / "splits")
    monkeypatch.chdir(tmp_path)
    split = plan.split_hash
    assert main(["run", _config_file(tmp_path, role="reference", split=split)]) == 0
    run_id = capsys.readouterr().out.strip()
    prov = json.loads(rs.provenance_path(run_id, tmp_path / "runs").read_text())
    assert prov["split_hash"] == plan.split_hash
    assert main(["run", _config_file(tmp_path, role="comparison", split=split)]) != 0
    assert "role: reference" in capsys.readouterr().err


def test_run_refuses_comparison_on_window_plan_without_validation(tmp_path, monkeypatch, capsys):
    """The `run` gate holds on its own, even if config validation let the config through."""
    import shutil

    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.adapters.splitters.random_window import RandomWindow
    from csi_bench.config import experiment

    _make_project(tmp_path)
    shutil.rmtree(tmp_path / "splits")
    recs = TorVergata(
        TorVergata.Params(root=str(tmp_path / "data/csi_proc_python/saved_csi"))
    ).load()
    plan = RandomWindow().split(recs, "tor_vergata")
    write_split_plan(plan, tmp_path / "splits")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiment, "check_split_role", lambda unit, role: None)
    assert main(["run", _config_file(tmp_path, role="comparison", split=plan.split_hash)]) != 0
    assert "role: reference" in capsys.readouterr().err


# --- per-packet extractors and pooling (Story 5.3) -----------------------------------------


@pytest.fixture
def fake_packets():
    """A fast per_packet extractor that counts the packets it embeds."""
    from pydantic import BaseModel, ConfigDict

    from csi_bench.core.contracts import PacketFeatures

    calls: list[int] = []

    @registry.register("extractor", "fake_packets")
    class FakePackets:
        VERSION = 1
        granularity = "per_packet"
        requires: dict = {"phase": True, "n_antennas": "any"}
        min_window_len = 1

        class Params(BaseModel):
            model_config = ConfigDict(extra="forbid")

        def __init__(self, params=None) -> None:
            self.params = params

        def extract_packets(self, csi):
            calls.append(csi.shape[1])
            values = np.stack(
                [
                    np.abs(csi).mean(axis=(0, 2)),
                    csi.real.mean(axis=(0, 2)),
                    csi.imag.mean(axis=(0, 2)),
                ],
                axis=1,
            ).astype(np.float32)
            return PacketFeatures(
                values=values,
                feature_names=("fake.amp", "fake.re", "fake.im"),
                input_stats={"median_abs": float(np.median(np.abs(csi)))},
            )

    return calls


PACKET_CONFIG = {"extractors": [{"name": "fake_packets"}], "pooler": "mean_std", "window_len": 10}


def _provenance(run_id, root):
    return json.loads(rs.provenance_path(run_id, root).read_text())


def test_per_packet_run_pools_cached_embeddings(tmp_path, monkeypatch, capsys, fake_packets):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    cache, root = tmp_path / "cache", tmp_path / "runs"
    assert run(_config_file(tmp_path, **PACKET_CONFIG), root, cache) == 0
    first = _run_id(capsys)
    assert fake_packets == [800] * 4  # each selected (r1) recording embedded once, whole
    assert _metrics(first, root)["0"]["feature_names"] == [
        "fake.amp.mean",
        "fake.re.mean",
        "fake.im.mean",
        "fake.amp.std",
        "fake.re.std",
        "fake.im.std",
    ]
    provenance = _provenance(first, root)
    stats = provenance["extractor_input_stats"]["fake_packets"]
    assert sorted(stats) == [f"tor_vergata/{name}" for name in NAMES[:4]]
    assert all(set(s) == {"median_abs"} for s in stats.values())
    entries = provenance["feature_cache"]
    assert [(e["kind"], e["hit"]) for e in entries] == [("packets", False)] * 4
    assert all((cache / "packets" / f"{e['key']}.npz").is_file() for e in entries)

    # window length, pooler and head changes never re-embed, and stats still reach provenance
    for changes in (
        {"window_len": 40},
        {"pooler": "mean", "window_len": 1},
        {"head": {"name": "knn", "params": {"k_grid": [3]}}},
    ):
        assert run(_config_file(tmp_path, **{**PACKET_CONFIG, **changes}), root, cache) == 0
        again = _run_id(capsys)
        assert again != first
        provenance = _provenance(again, root)
        assert [e["hit"] for e in provenance["feature_cache"]] == [True] * 4
        assert provenance["extractor_input_stats"]["fake_packets"] == stats
    assert len(fake_packets) == 4


def test_pooled_rows_match_their_windows(tmp_path, fake_packets):
    # every row must pool its own window's packets, across recordings and split blocks
    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.adapters.splitters.time_block import TimeBlock
    from csi_bench.adapters.storage.packet_cache import NpzPacketCache
    from csi_bench.config.experiment import config_from_dict
    from csi_bench.core.windows import build_windows
    from csi_bench.runner import run as run_module
    from csi_bench.runner.discover import discover

    _make_project(tmp_path)
    discover()
    data = tmp_path / "data/csi_proc_python/saved_csi"
    recs = TorVergata(TorVergata.Params(root=str(data))).load()
    plan = TimeBlock().split(recs, "tor_vergata")
    windows = build_windows(plan, recs, ["r1"], window_len=10, stride=7)
    by_id = {rec.recording_id: rec for rec in recs}
    config = config_from_dict({**CONFIG, **PACKET_CONFIG})
    matrix = run_module._pool_packets(
        config,
        (config.extractors or [])[0],
        windows,
        by_id,
        [],
        NpzPacketCache(tmp_path / "packets"),
        logging.getLogger("test"),
        [],
        {},
    )
    extractor = registry.get("extractor", "fake_packets")()
    packets = {rid: extractor.extract_packets(rec.csi).values for rid, rec in by_id.items()}
    expected = []
    for w in windows:
        rows = packets[w.recording_id][w.start : w.start + 10].astype(np.float64)
        expected.append(np.concatenate([rows.mean(axis=0), rows.std(axis=0)]))
    assert len({w.recording_id for w in windows}) == 4
    np.testing.assert_allclose(matrix.values, np.array(expected), rtol=0, atol=1e-5)


def test_per_packet_cold_cache_gives_identical_metrics(tmp_path, monkeypatch, capsys, fake_packets):
    import shutil

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    cache, root = tmp_path / "cache", tmp_path / "runs"
    assert run(_config_file(tmp_path, **PACKET_CONFIG), root, cache) == 0
    run_id = _run_id(capsys)
    cold = _metrics(run_id, root)
    shutil.rmtree(root)
    assert run(_config_file(tmp_path, **PACKET_CONFIG), root, cache) == 0
    assert len(fake_packets) == 4
    assert _metrics(run_id, root) == cold


def test_rerun_saved_per_packet_config_same_run_id(tmp_path, monkeypatch, capsys, fake_packets):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "runs"
    assert run(_config_file(tmp_path, **PACKET_CONFIG), root, tmp_path / "cache") == 0
    run_id = _run_id(capsys)
    saved = yaml.safe_load(rs.config_path(run_id, root).read_text())
    assert saved["pooler"] == {"name": "mean_std", "params": {}}
    assert run(rs.config_path(run_id, root), root / "again", tmp_path / "cache") == 0
    assert _run_id(capsys) == run_id


@pytest.mark.skipif(
    not (ROOT / ".cache/weights/models--wi-lab--lwm-v1.1").is_dir(),
    reason="LWM weights not downloaded",
)
def test_real_lwm_end_to_end(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache/weights").symlink_to(
        ROOT / ".cache/weights"
    )  # reuse the downloaded weights
    config = {
        "preprocessing": ["ant2", "lwm_rescale"],
        "extractors": [{"name": "lwm", "params": {"embedding": "channel_mean"}}],
        "pooler": "mean_std",
        "window_len": 10,
    }
    root = tmp_path / "runs"
    assert run(_config_file(tmp_path, **config), root, tmp_path / "cache") == 0
    run_id = _run_id(capsys)
    assert _status(rs.run_dir(run_id, root))["status"] == "done"
    assert len(_metrics(run_id, root)["0"]["feature_names"]) == 256
    stats = _provenance(run_id, root)["extractor_input_stats"]["lwm"]
    assert len(stats) == 4
    assert all(0.1 <= s["median_abs"] <= 10 for s in stats.values())


def _context_files(cache_root: Path) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for path in sorted((cache_root / "context").glob("*.npz")):
        with np.load(path) as data:
            out[path.name] = {k: data[k] for k in data.files}
    return out


def _run_log(root: Path) -> str:
    (run_dir,) = rs.iter_run_dirs(root)
    return (run_dir / "run.log").read_text(encoding="utf-8")


def _spy_contexts_parallel(monkeypatch) -> list[int]:
    from csi_bench.runner import run as run_module

    calls: list[int] = []
    original = run_module._compute_contexts_parallel

    def spy(*args, **kwargs):
        calls.append(len(args[4]))
        return original(*args, **kwargs)

    monkeypatch.setattr(run_module, "_compute_contexts_parallel", spy)
    return calls


def test_parallel_block_contexts_match_serial_path(tmp_path, monkeypatch):
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "_fork_is_safe", lambda log: True)
    calls = _spy_contexts_parallel(monkeypatch)
    changes = {"preprocessing": ["ant2"], "extractors": [{"name": "paper_beamforming"}]}
    one, m_one = _run_capture(tmp_path, monkeypatch, "one", 1, **changes)
    assert calls == []
    serial_log = _run_log(tmp_path / "runs_one").count(" computed")
    many, m_many = _run_capture(tmp_path, monkeypatch, "many", 3, **changes)
    assert len(calls) == 1 and calls[0] >= 2
    # every block was computed in the pool phase and logged by the parent, then served
    # from the cache by the unchanged getter
    text = _run_log(tmp_path / "runs_many")
    assert text.count(" computed") == calls[0] == serial_log
    assert text.count(" cached") == calls[0]
    serial, parallel = (
        _context_files(tmp_path / "cache_one"),
        _context_files(tmp_path / "cache_many"),
    )
    assert serial.keys() == parallel.keys() and len(serial) == calls[0]
    for name, arrays in serial.items():
        assert arrays.keys() == parallel[name].keys()
        for k, v in arrays.items():
            assert v.dtype == parallel[name][k].dtype
            assert v.tobytes() == parallel[name][k].tobytes()
    assert one.feature_names == many.feature_names
    assert one.values.tobytes() == many.values.tobytes()
    assert m_one["seeds"] == m_many["seeds"]


def test_parallel_block_contexts_skip_cached_blocks(tmp_path, monkeypatch):
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "_fork_is_safe", lambda log: True)
    calls = _spy_contexts_parallel(monkeypatch)
    base = {"preprocessing": ["ant2"], "extractors": [{"name": "paper_beamforming"}]}
    cache = tmp_path / "cache"
    first = _config_file(tmp_path, selection={"rooms": ["r1"]}, **base)
    assert run(first, tmp_path / "runs_a", cache, 3) == 0
    r1_blocks = calls[-1]
    both = _config_file(tmp_path, selection={"rooms": ["r1", "r2"]}, window_len=30, **base)
    assert run(both, tmp_path / "runs_b", cache, 3) == 0
    # only r2's blocks are new; r1's are served from the cache
    assert len(calls) == 2 and calls[-1] == r1_blocks
    text = _run_log(tmp_path / "runs_b")
    assert text.count(" computed") == r1_blocks
    assert text.count(" cached") == 2 * r1_blocks
    assert len(list((cache / "context").glob("*.npz"))) == 2 * r1_blocks


@pytest.mark.parametrize("case", ["fork_unsafe", "one_worker", "one_missing"])
def test_parallel_block_contexts_fall_back_to_serial(tmp_path, monkeypatch, case):
    from csi_bench.adapters.extractors.paper_beamforming import PaperBeamforming
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_module, "_fork_is_safe", lambda log: case != "fork_unsafe")
    calls = _spy_contexts_parallel(monkeypatch)
    computed: list[int] = []
    original = PaperBeamforming.compute_context

    def spy(self, block):
        computed.append(1)
        return original(self, block)

    monkeypatch.setattr(PaperBeamforming, "compute_context", spy)
    base = {"preprocessing": ["ant2"], "extractors": [{"name": "paper_beamforming"}]}
    cache = tmp_path / "cache"
    workers = 1 if case == "one_worker" else 3
    config = _config_file(tmp_path, selection={"rooms": ["r1"]}, **base)
    if case == "one_missing":
        assert run(config, tmp_path / "runs_warm", cache, 1) == 0
        files = sorted((cache / "context").glob("*.npz"))
        files[0].unlink()
        computed.clear()
        config = _config_file(tmp_path, selection={"rooms": ["r1"]}, window_len=30, **base)
    assert run(config, tmp_path / "runs", cache, workers) == 0
    assert calls == []
    # serial path: every compute ran in this process, where the spy sees it
    expected = 1 if case == "one_missing" else len(list((cache / "context").glob("*.npz")))
    assert len(computed) == expected


def test_parallel_block_contexts_keep_finished_blocks_when_a_task_fails():
    from types import SimpleNamespace

    from csi_bench.core.errors import ExtractorError
    from csi_bench.runner import run as run_module

    class Failing:
        def compute_context(self, block):
            if block[0, 0, 0] == 2:
                raise ExtractorError("block 2 failed")
            return block[0, :, 0].copy()

    by_id = {
        f"r{i}": SimpleNamespace(csi=np.full((1, 4, 1), i, dtype=np.float32)) for i in range(4)
    }
    bounds = {rec_id: {"train": (0, 4)} for rec_id in by_id}
    missing = [(f"k{i}", f"r{i}", "train") for i in range(4)]
    stored: dict[str, np.ndarray] = {}
    cache = SimpleNamespace(put=stored.__setitem__)
    with pytest.raises(ExtractorError, match="block 2 failed"):
        run_module._compute_contexts_parallel(
            Failing(),
            SimpleNamespace(name="fake"),
            by_id,
            bounds,
            missing,
            2,
            cache,
            logging.getLogger("test"),
        )
    # the blocks before the failing one in key order were cached; nothing after it
    assert sorted(stored) == ["k0", "k1"]
    assert run_module._FORK_STATE is None


# --- device option (Story 6.5) -------------------------------------------------------------


@pytest.fixture
def fake_backends(monkeypatch):
    """Pretend mps and cuda exist and record the default device instead of setting it."""
    import torch

    devices: list[str] = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "set_default_device", devices.append)
    # set, then delete: an absent variable would record nothing for monkeypatch to restore
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    return devices


def test_resolve_device_sources(monkeypatch, fake_backends):
    from csi_bench.core.errors import ConfigError
    from csi_bench.runner.run import resolve_device

    monkeypatch.delenv("CSI_BENCH_DEVICE", raising=False)
    assert resolve_device(None) == "cpu"
    assert resolve_device("mps") == "mps"
    assert resolve_device("cuda") == "cuda"
    monkeypatch.setenv("CSI_BENCH_DEVICE", " ")
    assert resolve_device(None) == "cpu"
    monkeypatch.setenv("CSI_BENCH_DEVICE", "mps")
    assert resolve_device(None) == "mps"
    assert resolve_device("cpu") == "cpu"  # the flag wins over the environment
    monkeypatch.setenv("CSI_BENCH_DEVICE", "tpu")
    with pytest.raises(ConfigError, match="CSI_BENCH_DEVICE"):
        resolve_device(None)
    with pytest.raises(ConfigError, match="--device"):
        resolve_device("gpu")


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_unavailable_backend_is_a_config_error(monkeypatch, device):
    import torch

    from csi_bench.core.errors import ConfigError
    from csi_bench.runner.run import resolve_device

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ConfigError, match=f"{device} is not available"):
        resolve_device(device)


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "CONFIG"],
        ["sweep", "CONFIG"],
        ["rescore-runs", "--runs", "RUNS", "--backup", "BACKUP"],
    ],
)
@pytest.mark.parametrize("device", ["gpu", "cuda"])
def test_bad_device_exits_2_before_any_run(tmp_path, monkeypatch, capsys, argv, device):
    import torch

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    replace = {
        "CONFIG": _config_file(tmp_path),
        "RUNS": str(tmp_path / "runs"),
        "BACKUP": str(tmp_path / "backup"),
    }
    assert main([replace.get(a, a) for a in argv] + ["--device", device]) == 2
    assert "--device" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []
    assert not (tmp_path / "backup").exists()


def test_device_env_is_read_by_the_cli(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CSI_BENCH_DEVICE", "gpu")
    assert main(["run", _config_file(tmp_path)]) == 2
    assert "CSI_BENCH_DEVICE" in capsys.readouterr().err
    assert main(["run", _config_file(tmp_path), "--device", "cpu"]) == 0


def test_device_is_runtime_only(tmp_path, monkeypatch, capsys, fake_packets, fake_backends):
    """cpu then mps: equal run_id, separate packet cache entries, each provenance names its
    device."""
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "cache"
    config = _config_file(tmp_path, **PACKET_CONFIG)
    assert run(config, tmp_path / "runs_cpu", cache) == 0
    on_cpu = _run_id(capsys)
    assert run(config, tmp_path / "runs_mps", cache, device="mps") == 0
    on_mps = _run_id(capsys)
    assert on_cpu == on_mps
    assert fake_backends == ["cpu", "mps"]
    assert len(fake_packets) == 8  # mps re-embeds: no cpu entry is reused
    cpu_prov = _provenance(on_cpu, tmp_path / "runs_cpu")
    mps_prov = _provenance(on_mps, tmp_path / "runs_mps")
    assert (cpu_prov["device"], cpu_prov["runtime"]["device"]) == ("cpu", "cpu")
    assert (mps_prov["device"], mps_prov["runtime"]["device"]) == ("mps", "mps")
    cpu_keys = {e["key"] for e in cpu_prov["feature_cache"]}
    mps_keys = {e["key"] for e in mps_prov["feature_cache"]}
    assert len(cpu_keys) == len(mps_keys) == 4 and not cpu_keys & mps_keys
    assert all(not e["hit"] for e in mps_prov["feature_cache"])
    assert len(list((cache / "packets").glob("*.npz"))) == 8
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_cuda_sets_the_cublas_workspace(tmp_path, monkeypatch, capsys, fake_backends):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["run", _config_file(tmp_path), "--device", "cuda"]) == 0
    run_id = _run_id(capsys)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert fake_backends == ["cuda"]
    assert _provenance(run_id, tmp_path / "runs")["runtime"]["device"] == "cuda"


def test_finished_run_on_another_device_is_kept_with_a_warning(
    tmp_path, monkeypatch, capsys, fake_backends
):
    """Existing runs are never rerun for a new device: run and sweep skip and warn."""
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    config = _config_file(tmp_path)
    assert main(["run", config]) == 0
    run_id = _run_id(capsys)
    before = _provenance(run_id, tmp_path / "runs")
    assert main(["run", config]) == 0  # same device: silent
    assert "warning" not in capsys.readouterr().err
    assert main(["run", config, "--device", "mps"]) == 0
    err = capsys.readouterr().err
    assert f"warning: {run_id}: finished on cpu, not mps" in err
    assert main(["sweep", config, "--device", "mps"]) == 0
    captured = capsys.readouterr()
    assert f"{run_id} skipped" in captured.out
    assert "finished on cpu, not mps" in captured.err
    assert _provenance(run_id, tmp_path / "runs") == before
    assert fake_backends == ["cpu"]


def test_sweep_passes_the_device(tmp_path, monkeypatch, fake_backends):
    from csi_bench.runner import run as run_module

    seen: list[str] = []

    def fake_execute(*args, device="cpu", **kwargs):
        seen.append(device)

    monkeypatch.setattr(run_module, "_execute", fake_execute)
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run_module.run_sweep(_config_file(tmp_path), device="mps") == 0
    assert seen == ["mps"]


def test_report_sweep_lists_the_runs_the_sweep_wrote(tmp_path, monkeypatch, capsys, fake_backends):
    """`report --sweep` filters on the same run ids `run_sweep` writes."""
    from csi_bench.runner import run as run_module

    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "runs"
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text(
        yaml.safe_dump({**CONFIG, "sweep": {"window_len": [30, 40]}}), encoding="utf-8"
    )
    assert run_module.run_sweep(sweep, root=root, cache_root=tmp_path / "cache") == 0
    written = {d.name.rsplit("--", 1)[1] for d in rs.iter_run_dirs(root)}
    assert len(written) == 2
    assert run(_config_file(tmp_path, window_len=20), root, tmp_path / "cache") == 0
    outside = _run_id(capsys)
    assert outside not in written
    code = main(
        ["report", "--runs", str(root), "--sweep", str(sweep), "--all-variants", "--include-dirty"]
    )
    out = capsys.readouterr().out
    assert code == 0
    for run_id in written:
        assert run_id in out
    assert outside not in out


def _close(a, b, atol=1e-9):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_close, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= atol
    return a == b


def test_saved_config_reruns_in_a_fresh_store(tmp_path, monkeypatch, capsys):
    """A report's `csi-bench run runs/…/config.yaml` line reproduces the row from scratch."""
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    first_root, second_root = tmp_path / "runs_a", tmp_path / "runs_b"
    assert run(_config_file(tmp_path), first_root, tmp_path / "cache_a") == 0
    first = _run_id(capsys)
    saved = rs.config_path(first, first_root)
    assert run(saved, second_root, tmp_path / "cache_b") == 0
    assert _run_id(capsys) == first
    assert _close(_metrics(first, first_root), _metrics(first, second_root))


# --- trainers (Story 8.1, AD-19) -----------------------------------------------------------


def _holdout_project(tmp_path: Path) -> str:
    """The tiny tor_vergata project plus a room_holdout plan r1→r2; returns its hash."""
    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.adapters.splitters.room_holdout import RoomHoldout

    _make_project(tmp_path)
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache/weights").symlink_to(ROOT / ".cache/weights")  # reuse the weights
    data = tmp_path / "data/csi_proc_python/saved_csi"
    recs = TorVergata(TorVergata.Params(root=str(data))).load()
    plan = RoomHoldout(RoomHoldout.Params(train_rooms=["r1"], test_rooms=["r2"])).split(
        recs, "tor_vergata"
    )
    write_split_plan(plan, tmp_path / "splits")
    return plan.split_hash


TRAINER_CONFIG = {
    "selection": {"rooms": ["r1", "r2"]},
    "preprocessing": ["ant2", "lwm_rescale_phase"],
    "window_len": 4,
    "stride": 40,
    "trainer": {
        "name": "lwm_ft",
        "params": {"train_layers": "last_2", "max_epochs": 1, "batch_size": 16},
    },
}


def _trainer_config_file(tmp_path: Path, split: str, **changes) -> str:
    body = {k: v for k, v in CONFIG.items() if k not in ("extractors", "head")}
    path = tmp_path / "trainer.yaml"
    path.write_text(
        yaml.safe_dump({**body, **TRAINER_CONFIG, "split": split, **changes}), encoding="utf-8"
    )
    return str(path)


@pytest.mark.skipif(
    not (ROOT / ".cache/weights/models--wi-lab--lwm-v1.1").is_dir(),
    reason="LWM weights not downloaded",
)
def test_lwm_ft_smoke_run_writes_metrics_checkpoint_and_report_row(tmp_path, monkeypatch, capsys):
    import hashlib

    split = _holdout_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "runs"
    assert run(_trainer_config_file(tmp_path, split), root, tmp_path / "cache") == 0
    run_id = _run_id(capsys)
    directory = rs.run_dir(run_id, root)
    assert directory.parent == root / "tor_vergata" / "room_holdout"
    assert directory.name == f"lwm_ft_last_2-none-mlp-r1_to_r2-w4--{run_id}"
    assert _status(directory)["status"] == "done"

    seed = _metrics(run_id, root)["0"]
    assert 0.0 <= seed[rs.TUNING_SCORE] <= 1.0
    assert seed["feature_names"] == []
    for split_name in ("val", "test"):
        assert 0.0 <= seed[split_name]["weighted_f1"] <= 1.0
    document = json.loads(rs.metrics_path(run_id, root).read_text())
    assert len(document["intervals"]["test"]["weighted_f1"]) == 2
    predictions = pq.read_table(rs.predictions_path(run_id, 0, root)).to_pylist()
    assert {row["split"] for row in predictions} == {"val", "test"}
    assert {
        row["recording_id"].split("/")[1][:2] for row in predictions if row["split"] == "test"
    } == {"r2"}

    provenance = _provenance(run_id, root)
    trainer = provenance["trainer"]
    assert trainer["name"] == "lwm_ft" and trainer["vendor_hash"] and trainer["weights_revision"]
    record = trainer["seeds"]["0"]
    checkpoint = rs.checkpoint_path(run_id, 0, root)
    assert checkpoint.is_file()
    assert record["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert record["epochs_run"] == 1 and len(record["epoch_seconds"]) == 1
    assert record["total_seconds"] > 0
    assert record["device"] == "cpu" and record["runner_device"] == "cpu"
    assert provenance["extractors"] == []

    saved = yaml.safe_load(rs.config_path(run_id, root).read_text())
    assert "extractors" not in saved and "head" not in saved
    assert run(rs.config_path(run_id, root), root / "again", tmp_path / "cache") == 0
    assert _run_id(capsys) == run_id  # the saved config reproduces the run id

    # resume: a new seed trains only that seed and keeps seed 0's trainer record
    assert run(_trainer_config_file(tmp_path, split, seeds=[0, 1]), root, tmp_path / "cache") == 0
    assert _run_id(capsys) == run_id
    resumed = _provenance(run_id, root)["trainer"]["seeds"]
    assert set(resumed) == {"0", "1"}
    assert resumed["0"]["checkpoint_sha256"] == record["checkpoint_sha256"]
    assert rs.checkpoint_path(run_id, 1, root).is_file()
    document = json.loads(rs.metrics_path(run_id, root).read_text())
    seeds = document["seeds"]
    mean, _ = document["mean_std"][rs.TUNING_VAL]["macro_f1"]
    assert mean == pytest.approx((seeds["0"][rs.TUNING_SCORE] + seeds["1"][rs.TUNING_SCORE]) / 2)

    # a frozen LWM run on the same plan lands in the same report column
    frozen = {
        **{k: v for k, v in TRAINER_CONFIG.items() if k != "trainer"},
        "extractors": [{"name": "lwm", "params": {"embedding": "cls"}}],
        "pooler": "mean_std",
        "head": {"name": "logreg"},
        "split": split,
    }
    assert run(_config_file(tmp_path, **frozen), root, tmp_path / "cache") == 0
    capsys.readouterr()
    assert main(["report", "--runs", str(root), "--include-dirty", "--all-variants"]) == 0
    out = capsys.readouterr().out
    section = out.split("tor_vergata / room_holdout", 1)[1]
    header = next(line for line in section.splitlines() if line.startswith("method"))
    assert header.split() == ["method", "r1→r2"]
    rows = {line.split("  ")[0] for line in section.splitlines()}
    assert {"lwm_ft[last_2] | none | mlp", "lwm | none | logreg"} <= rows


def test_trainer_and_extractors_together_fail_before_loading(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _config_file(tmp_path, trainer={"name": "lwm_ft", "params": {"train_layers": "all"}})
    assert main(["run", path]) == 2
    assert "trainer: cannot be combined with extractors, head" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_old_metrics_without_weighted_f1_still_report(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "runs"
    assert run(_config_file(tmp_path), root, tmp_path / "cache") == 0
    run_id = _run_id(capsys)
    path = rs.metrics_path(run_id, root)
    document = json.loads(path.read_text())
    for record in document["seeds"].values():
        for split_name in ("val", "test"):
            del record[split_name]["weighted_f1"]
    for split_name in ("val", "test"):
        del document["mean_std"][split_name]["weighted_f1"]
    del document["intervals"]["test"]["weighted_f1"]
    path.write_text(json.dumps(document))

    old = rs.metrics_from_dict(document["seeds"]["0"]["test"])
    assert np.isnan(old.weighted_f1)
    assert main(["report", "--runs", str(root), "--include-dirty"]) == 0
    assert "amplitude_stats | none | logreg" in capsys.readouterr().out
    index = pq.read_table(rs.index_path(root)).to_pylist()
    assert len(index) == 1
    for column in ("test_weighted_f1_mean", "val_weighted_f1_std", "test_weighted_f1_lo"):
        assert np.isnan(index[0][column]), column

    # resuming the old run with a new seed keeps the old seed and writes null, not NaN
    assert run(_config_file(tmp_path, seeds=[0, 1]), root, tmp_path / "cache") == 0
    text = rs.metrics_path(run_id, root).read_text()
    assert "NaN" not in text
    resumed = json.loads(text)
    assert resumed["seeds"]["0"]["test"]["weighted_f1"] is None
    assert resumed["mean_std"]["test"]["weighted_f1"] == [None, None]
    assert resumed["seeds"]["1"]["test"]["weighted_f1"] is not None


def test_trainer_never_receives_test_windows(tmp_path, monkeypatch, capsys):
    """A spy trainer sees exactly the train and val windows, none from the test room."""
    from pydantic import BaseModel, ConfigDict

    from csi_bench.core.windows import build_windows

    seen: dict[str, int] = {}

    class Fitted:
        val_score = 0.5
        provenance: dict = {}

        def predict(self, windows):
            return np.zeros(len(windows), dtype=np.int64)

        def save(self, path):
            Path(path).write_bytes(b"spy")

    @registry.register("trainer", "spy")
    class Spy:
        VERSION = 1
        min_window_len = 2

        class Params(BaseModel):
            model_config = ConfigDict(extra="forbid")

        def __init__(self, params=None) -> None:
            self.params = params

        def fit(self, train_windows, train_y, val_windows, val_y, seed):
            seen["train"], seen["val"] = len(train_windows), len(val_windows)
            return Fitted()

    split = _holdout_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _trainer_config_file(tmp_path, split, trainer={"name": "spy"})
    assert main(["run", path]) == 0
    run_id = _run_id(capsys)

    # count the windows of each part as the runner builds them
    from csi_bench.adapters.datasets.tor_vergata import TorVergata
    from csi_bench.core.splitplan import load_split_plan

    data = tmp_path / "data/csi_proc_python/saved_csi"
    recs = TorVergata(TorVergata.Params(root=str(data))).load()
    plan = load_split_plan(tmp_path / "splits/tor_vergata" / f"{split}.json", recs)
    windows = build_windows(plan, recs, ["r1", "r2"], 4, 40)
    counts = {p: sum(w.split == p for w in windows) for p in ("train", "val", "test")}
    assert counts["test"] > 0
    assert seen == {"train": counts["train"], "val": counts["val"]}
    # every test window is from the held-out room r2, every train/val window from r1
    assert {w.recording_id.split("/")[1][:2] for w in windows if w.split == "test"} == {"r2"}
    assert {w.recording_id.split("/")[1][:2] for w in windows if w.split != "test"} == {"r1"}
    predictions = pq.read_table(rs.predictions_path(run_id, 0, tmp_path / "runs")).to_pylist()
    assert sum(row["split"] == "test" for row in predictions) == counts["test"]
