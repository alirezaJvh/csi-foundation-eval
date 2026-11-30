import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from csi_bench.config.experiment import compute_run_id
from csi_bench.config.sweep import _set_path, expand_sweep
from csi_bench.core import results_schema as rs
from csi_bench.core.errors import ConfigError, DataError
from csi_bench.core.splitplan import (
    check_split_rooms,
    find_split,
    read_plan_params,
    read_plan_splitter,
)
from csi_bench.runner import run as run_module
from csi_bench.runner.cli import main
from csi_bench.runner.discover import discover
from csi_bench.runner.report import _room_column
from tests.test_run import (  # noqa: F401 - fixture re-export
    CONFIG,
    ROOT,
    _make_project,
    _run_dirs,
    _status,
    fresh_registry,
)


def _write(tmp_path: Path, sweep: object, **changes) -> str:
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, **changes, "sweep": sweep}, sort_keys=False))
    return str(path)


def _expand(project: Path, sweep: object, monkeypatch, **changes):
    monkeypatch.chdir(project)
    discover()
    return expand_sweep({**CONFIG, **changes, "sweep": sweep}, "test")


def test_expansion_count_and_order(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    out = _expand(project, {"window_len": [10, 30], "head.name": ["svm", "knn"]}, monkeypatch)
    assert [(o["window_len"], o["head.name"]) for o, _ in out] == [
        (10, "svm"),
        (10, "knn"),
        (30, "svm"),
        (30, "knn"),
    ]
    assert out[1][1].head.name == "knn" and out[2][1].window_len == 30


def test_duplicates_collapse(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    out = _expand(project, {"window_len": [30, 30]}, monkeypatch)
    assert len(out) == 1


@pytest.mark.parametrize(
    "sweep",
    [
        {"seeds": [[0], [1]]},
        {"seeds.0": [1, 2]},
        {"window_len": []},
        [1, 2],
        {"window_len": 5},
        {"extractors.1.name": ["x"]},
        {"extractors.5.name": ["x"]},
    ],
)
def test_bad_sweep_rejected(tmp_path, monkeypatch, sweep):
    project = _make_project(tmp_path)
    with pytest.raises(ConfigError):
        _expand(project, sweep, monkeypatch)


def test_missing_base_field(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    monkeypatch.chdir(project)
    discover()
    base = {k: v for k, v in CONFIG.items() if k != "head"}
    with pytest.raises(ConfigError):
        expand_sweep({**base, "sweep": {"window_len": [30]}}, "test")


def test_invalid_combo_names_overrides_and_runs_nothing(tmp_path, monkeypatch, capsys):
    project = _make_project(tmp_path)
    monkeypatch.chdir(project)
    path = _write(tmp_path, {"window_len": [40, 30], "head.name": ["logreg", "nope"]})
    assert main(["sweep", path]) == 2
    assert "nope" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_resume_skips_done_and_force_reruns(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [30, 40]})
    assert main(["sweep", path]) == 0
    assert len(_run_dirs(tmp_path)) == 2
    calls = []
    original = run_module._execute
    monkeypatch.setattr(
        run_module, "_execute", lambda *a, **k: (calls.append(k.get("force")), original(*a, **k))
    )
    assert main(["sweep", path]) == 0
    assert calls == []
    assert main(["sweep", path, "--force"]) == 0
    assert calls == [True, True]


def test_dirty_rerun_rules(tmp_path, monkeypatch):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [40]})
    monkeypatch.setattr(run_module, "_git", lambda args: " M x" if args[0] == "status" else "h")
    assert main(["sweep", path]) == 0
    calls = []
    original = run_module._execute
    monkeypatch.setattr(
        run_module, "_execute", lambda *a, **k: (calls.append(1), original(*a, **k))
    )
    assert main(["sweep", path]) == 0  # still dirty: skipped
    assert calls == []
    monkeypatch.setattr(run_module, "_git", lambda args: "" if args[0] == "status" else "h")
    assert main(["sweep", path]) == 0  # clean now: rerun
    assert calls == [1]
    assert main(["sweep", path]) == 0  # recorded clean: skipped
    assert calls == [1]


def test_failure_continues_and_exits_1(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [30, 40]})
    original = run_module._extract

    def flaky(config, *a, **k):
        if config.window_len == 30:
            raise RuntimeError("boom")
        return original(config, *a, **k)

    monkeypatch.setattr(run_module, "_extract", flaky)
    assert main(["sweep", path]) == 1
    out = capsys.readouterr().out
    assert "failed" in out and "1 of 2" in out
    statuses = sorted(_status(d)["status"] for d in _run_dirs(tmp_path))
    assert statuses == ["done", "failed"]
    failed = next(d for d in _run_dirs(tmp_path) if _status(d)["status"] == "failed")
    assert "boom" in _status(failed)["trace"]


def test_example_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/classical_baseline.yaml").read_text())
    out = expand_sweep(raw, "classical_baseline")
    assert len(out) == 4 * 3 * 2 * 3 * 3


def test_set_path_list_index_and_missing_mapping():
    raw = {"extractors": [{"name": "a"}]}
    _set_path(raw, "extractors.0.name", "b")
    assert raw == {"extractors": [{"name": "b"}]}
    with pytest.raises(ConfigError, match="valid index"):
        _set_path(raw, "extractors.1.name", "x")
    _set_path(raw, "head.params.C", 2.0)
    assert raw["head"] == {"params": {"C": 2.0}}


def test_list_index_override_lands_on_extractors(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    out = _expand(project, {"extractors.0.name": ["paper_beamforming"]}, monkeypatch)
    assert len(out) == 1
    assert out[0][1].extractors[0].name == "paper_beamforming"


def test_missing_mapping_created_sweeping_head_params(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    out = _expand(project, {"head.params.max_iter": [2000]}, monkeypatch)
    assert len(out) == 1
    assert out[0][1].head.params["max_iter"] == 2000


def test_git_unavailable_skips_dirty_done_runs(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [40]})
    monkeypatch.setattr(run_module, "_git", lambda args: " M x" if args[0] == "status" else "h")
    assert main(["sweep", path]) == 0
    calls = []
    original = run_module._execute
    monkeypatch.setattr(
        run_module, "_execute", lambda *a, **k: (calls.append(1), original(*a, **k))
    )
    monkeypatch.setattr(run_module, "_git", lambda args: None)
    assert main(["sweep", path]) == 0
    assert calls == []
    out = capsys.readouterr().out
    assert "skipped" in out and "1 skipped" in out


def test_running_status_is_rerun_on_resume(tmp_path, monkeypatch):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [40]})
    assert main(["sweep", path]) == 0
    (run_dir,) = _run_dirs(tmp_path)
    status = run_dir / "status.json"
    status.write_text(status.read_text().replace('"done"', '"running"'))
    calls = []
    original = run_module._execute
    monkeypatch.setattr(
        run_module, "_execute", lambda *a, **k: (calls.append(1), original(*a, **k))
    )
    assert main(["sweep", path]) == 0
    assert calls == [1]
    assert _status(run_dir)["status"] == "done"


def test_sweep_forwards_workers(tmp_path, monkeypatch):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [40]})
    seen: list[int | None] = []
    monkeypatch.setattr(run_module, "_execute", lambda *a, **k: seen.append(k.get("workers")))
    assert main(["sweep", path, "--workers", "3"]) == 0
    assert seen == [3]


def test_sweep_bad_worker_count_rejected_before_any_run(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [40]})
    assert main(["sweep", path, "--workers", "0"]) == 2
    assert "--workers" in capsys.readouterr().err
    monkeypatch.setenv("CSI_BENCH_WORKERS", "abc")
    assert main(["sweep", path]) == 2
    assert "CSI_BENCH_WORKERS" in capsys.readouterr().err
    assert _run_dirs(tmp_path) == []


def test_paired_axes_apply_fields_together(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    sweep = {
        "@a": [{"window_len": 10, "head.name": "svm"}, {"window_len": 30, "head.name": "knn"}],
        "@b": [{"stride": 1}, {"stride": 2}],
    }
    out = _expand(project, sweep, monkeypatch)
    got = [(c.window_len, c.head.name, c.stride) for _, c in out]
    assert got == [(10, "svm", 1), (10, "svm", 2), (30, "knn", 1), (30, "knn", 2)]
    assert out[0][0]["@a"] == {"window_len": 10, "head.name": "svm"}


@pytest.mark.parametrize(
    "sweep",
    [
        {"@": [{"window_len": 10}]},
        {"@a": []},
        {"@a": {"window_len": 10}},
        {"@a": [5]},
        {"@a": [{}]},
        {"@a": [{"seeds": [1]}]},
        {"@a": [{"seeds.0": 1}]},
        {"@a": [{"window_len": 10.5}]},
        {"@a": [{"head": {"name": "svm"}, "head.name": "knn"}]},
        {"window_len": [10], "@a": [{"window_len": 20}]},
        {"@a": [{"window_len": 10}], "@b": [{"stride": 1}, {"window_len": 20}]},
        {"head": [{"name": "svm"}], "@a": [{"head.params.c": 1}]},
    ],
)
def test_bad_paired_axis_rejected(tmp_path, monkeypatch, sweep):
    project = _make_project(tmp_path)
    with pytest.raises(ConfigError):
        _expand(project, sweep, monkeypatch)


def test_invalid_paired_combo_is_rejected_with_overrides(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    sweep = {"@a": [{"window_len": 10}, {"role": "nonsense", "window_len": 20}]}
    with pytest.raises(ConfigError, match="nonsense"):
        _expand(project, sweep, monkeypatch)


def test_find_split_ignores_window_plans_unless_named(tmp_path):
    from csi_bench.core.errors import DataError
    from csi_bench.core.splitplan import find_split

    folder = tmp_path / "ds"
    folder.mkdir()
    (folder / "aaa.json").write_text('{"unit": "window"}')
    with pytest.raises(DataError, match="no block split plan"):
        find_split("ds", None, tmp_path)
    (folder / "bbb.json").write_text("{}")
    assert find_split("ds", None, tmp_path).stem == "bbb"
    assert find_split("ds", "aaa", tmp_path).stem == "aaa"
    (folder / "ccc.json").write_text('{"unit": "block"}')
    with pytest.raises(DataError, match="several split plans"):
        find_split("ds", None, tmp_path)


def test_resume_in_place_after_seed_added(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["sweep", _write(tmp_path, {"window_len": [40]})]) == 0
    (first,) = _run_dirs(tmp_path)
    # seeds are not part of the run id: adding one resumes the same directory
    assert main(["sweep", _write(tmp_path, {"window_len": [40]}, seeds=[0, 1])]) == 0
    assert _run_dirs(tmp_path) == [first]
    assert (first / "seeds" / "1" / "predictions.parquet").is_file()


def test_run_with_several_dirs_fails_and_sweep_continues(tmp_path, monkeypatch, capsys):
    _make_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path, {"window_len": [30, 40]})
    assert main(["sweep", path]) == 0
    first, second = _run_dirs(tmp_path)
    run_id = rs.parse_run_dir(first, tmp_path / "runs")[2]
    rs.new_run_dir(tmp_path / "runs", "tor_vergata", "random_window", "copy", run_id).mkdir(
        parents=True
    )
    capsys.readouterr()
    assert main(["sweep", path]) == 1
    cap = capsys.readouterr()
    assert f"{run_id} failed" in cap.out and "several directories" in cap.err
    assert f"{rs.parse_run_dir(second, tmp_path / 'runs')[2]} skipped" in cap.out


def test_list_sweep_is_union_in_item_order(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    sweep = [{"window_len": [10, 30]}, {"head.name": ["knn"], "window_len": [30]}]
    out = _expand(project, sweep, monkeypatch)
    got = [(c.window_len, c.head.name) for _, c in out]
    assert got == [(10, CONFIG["head"]["name"]), (30, CONFIG["head"]["name"]), (30, "knn")]


def test_list_sweep_dedups_across_items(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    sweep = [{"window_len": [10, 30]}, {"window_len": [30, 40]}]
    out = _expand(project, sweep, monkeypatch)
    assert [c.window_len for _, c in out] == [10, 30, 40]


def test_mapping_sweep_matches_single_item_list(tmp_path, monkeypatch):
    project = _make_project(tmp_path)
    sweep = {"window_len": [10, 30], "head.name": ["svm", "knn"]}
    as_map = _expand(project, sweep, monkeypatch)
    as_list = _expand(project, [sweep], monkeypatch)
    assert [compute_run_id(c) for _, c in as_map] == [compute_run_id(c) for _, c in as_list]


@pytest.mark.parametrize(
    ("sweep", "match"),
    [
        ([{"window_len": [10]}, 5], r"sweep\.1"),
        ([], "sweep must be"),
        ([{"window_len": [10]}, {"window_len": []}], r"sweep\.1\.window_len"),
        ([{"extractors.5.name": ["x"]}], r"sweep\.0\.extractors\.5: "),
        (
            [{"window_len": [10]}, {"window_len": [10], "@a": [{"window_len": 20}]}],
            r"sweep\.1\.@a: window_len is also set by sweep\.1\.window_len",
        ),
        ([{"@a": [{"window_len": 10}, {}]}], r"sweep\.0\.@a\.1: expected a non-empty mapping"),
        ([{"window_len": [10]}, {"seeds": [[1]]}], r"sweep\.1\.seeds: seeds cannot be swept"),
        ([{"window..len": [10]}], r"sweep\.0\.window\.\.len: malformed dotted path"),
    ],
)
def test_bad_list_sweep_names_item(tmp_path, monkeypatch, sweep, match):
    project = _make_project(tmp_path)
    with pytest.raises(ConfigError, match=match):
        _expand(project, sweep, monkeypatch)


@pytest.mark.parametrize(
    ("sweep", "match"),
    [
        ({"window_len": []}, r"test: sweep\.window_len: expected a non-empty"),
        (
            {"window_len": [10], "@a": [{"window_len": 20}]},
            r"test: sweep\.@a: window_len is also set by sweep\.window_len",
        ),
        ({"seeds": [[1]]}, r"test: sweep\.seeds: seeds cannot be swept"),
    ],
)
def test_mapping_sweep_error_text_unchanged(tmp_path, monkeypatch, sweep, match):
    project = _make_project(tmp_path)
    with pytest.raises(ConfigError, match=match):
        _expand(project, sweep, monkeypatch)


def test_cross_room_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/classical_cross_room.yaml").read_text())
    baseline = yaml.safe_load((ROOT / "experiments/classical_baseline.yaml").read_text())
    grid = {k: v for k, v in raw["sweep"][0].items() if k != "split"}
    assert grid == {k: v for k, v in baseline["sweep"].items() if k != "selection.rooms"}
    configs = [c for _, c in expand_sweep(raw, "classical_cross_room")]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 146
    by_split = {s: [c for c in configs if c.split == s] for s in ("1e8688472a1f", "c4faaf799ad5")}
    assert [len(v) for v in by_split.values()] == [73, 73]
    for c in configs:
        assert c.selection.rooms == ["r1", "r2"]
        assert (c.role, c.seeds) == ("comparison", [0])
        assert [(s.name, s.params) for s in c.preprocessing] == [("antennas", {"ids": [0, 1]})]
    paper = [c for c in configs if c.window_len == 56]
    assert len(paper) == 2
    for c in paper:
        assert [e.name for e in c.extractors or []] == ["paper_beamforming"]
        assert (c.head and c.head.name, c.stride, c.feature_selection) == ("random_forest", 1, None)
    assert {c.window_len for c in configs if c.window_len != 56} == {20, 30, 40, 50}


def test_padova_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/padova_classical_baseline.yaml").read_text())
    baseline = yaml.safe_load((ROOT / "experiments/classical_baseline.yaml").read_text())
    rooms = "selection.rooms"
    assert {k: v for k, v in raw["sweep"].items() if k != rooms} == {
        k: v for k, v in baseline["sweep"].items() if k != rooms
    }
    configs = [c for _, c in expand_sweep(raw, "padova_classical_baseline")]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 216
    for c in configs:
        assert (c.dataset, c.split, c.stride) == ("padova", "b6010d87ce4d", 9)
    assert sorted({tuple(c.selection.rooms) for c in configs}) == [
        ("bedroom",),
        ("laboratory",),
        ("living_room",),
    ]


def test_csi_bench_hp_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/csi_bench_hp_classical_baseline.yaml").read_text())
    baseline = yaml.safe_load((ROOT / "experiments/classical_baseline.yaml").read_text())
    rooms = "selection.rooms"
    assert {k: v for k, v in raw["sweep"].items() if k != rooms} == {
        k: v for k, v in baseline["sweep"].items() if k != rooms
    }
    configs = [c for _, c in expand_sweep(raw, "csi_bench_hp_classical_baseline")]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 576
    split = "a17121b9b216"
    plan = find_split("csi_bench_hp", split)
    assert plan.is_file() and read_plan_splitter(plan) == "time_block"
    assert read_plan_params(plan) == {"fractions": [0.6, 0.2, 0.2], "gap_packets": 64}
    with pytest.raises(DataError, match=f"{split}, d6b97e4f25b3"):
        find_split("csi_bench_hp")  # two block plans (gap 64, gap 610): no implicit split
    for c in configs:
        assert (c.dataset, c.split, c.stride) == ("csi_bench_hp", split, 6)
        assert (c.role, c.seeds) == ("comparison", [0])
        assert [(s.name, s.params) for s in c.preprocessing] == [("antennas", {"ids": [0, 1]})]
    all_rooms = ["E01", "E02", "E03", "E04", "E05", "E06", "E27"]
    room_sets = Counter(tuple(c.selection.rooms) for c in configs)
    assert room_sets == {**{(r,): 72 for r in all_rooms}, tuple(all_rooms): 72}


def test_padova_cross_room_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/padova_cross_room.yaml").read_text())
    baseline = yaml.safe_load((ROOT / "experiments/padova_classical_baseline.yaml").read_text())
    assert {k: v for k, v in raw["sweep"].items() if k != "@direction"} == {
        k: v for k, v in baseline["sweep"].items() if k != "selection.rooms"
    }
    configs = [c for _, c in expand_sweep(raw, "padova_cross_room")]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 144
    rooms = {"725a12be6b83": "living_room", "99d235eb2f0e": "laboratory"}
    for split, test_room in rooms.items():
        plan = find_split("padova", split)
        params = read_plan_params(plan)
        assert plan.is_file()
        assert (params["train_rooms"], params["test_rooms"]) == (["bedroom"], [test_room])
        cells = [c for c in configs if c.split == split]
        assert len(cells) == 72
        for c in cells:
            assert c.selection.rooms == ["bedroom", test_room]
            assert (c.dataset, c.stride, c.role, c.seeds) == ("padova", 9, "comparison", [0])
            assert [(s.name, s.params) for s in c.preprocessing] == [("antennas", {"ids": [0, 1]})]
            check_split_rooms("room_holdout", params, c.selection.rooms, c.role)
            column = _room_column(c.model_dump(mode="json"), "padova", "room_holdout", "splits")
            assert column == f"bedroom→{test_room}"
        with pytest.raises(ConfigError, match="must equal"):
            check_split_rooms("room_holdout", params, ["bedroom"], "comparison")
    with pytest.raises(DataError, match="5cfd50d7d8ae, b6010d87ce4d"):
        find_split("padova")  # room_holdout plans never count, but two block plans do


def _long_window_sweep(name: str, baseline: str, split: str, gap: int) -> list:
    """Expand a long-window sweep and check what the two long-window files share."""
    raw = yaml.safe_load((ROOT / f"experiments/{name}.yaml").read_text())
    short = yaml.safe_load((ROOT / f"experiments/{baseline}.yaml").read_text())
    assert {k: v for k, v in raw["sweep"].items() if k != "@window"} == {
        k: v for k, v in short["sweep"].items() if k != "window_len"
    }
    plan = find_split(raw["dataset"], split)
    assert read_plan_splitter(plan) == "time_block"
    assert read_plan_params(plan) == {"fractions": [0.6, 0.2, 0.2], "gap_packets": gap}
    configs = [c for _, c in expand_sweep(raw, name)]
    assert len({compute_run_id(c) for c in configs}) == len(configs)
    for c in configs:
        assert (c.dataset, c.split, c.stride) == (raw["dataset"], split, c.window_len // 2)
        assert c.window_len <= gap  # the gap is never shorter than the window
        assert (c.role, c.seeds, c.pooler) == ("comparison", [0], None)
        assert [(s.name, s.params) for s in c.preprocessing] == [("antennas", {"ids": [0, 1]})]
    return configs


def test_padova_long_windows_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _long_window_sweep(
        "padova_long_windows", "padova_classical_baseline", "5cfd50d7d8ae", 865
    )
    assert len(configs) == 216
    assert Counter(c.window_len for c in configs) == {173: 54, 346: 54, 519: 54, 865: 54}
    assert Counter(tuple(c.selection.rooms) for c in configs) == {
        ("bedroom",): 72,
        ("living_room",): 72,
        ("laboratory",): 72,
    }


def test_csi_bench_hp_long_windows_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _long_window_sweep(
        "csi_bench_hp_long_windows", "csi_bench_hp_classical_baseline", "d6b97e4f25b3", 610
    )
    assert Counter(c.window_len for c in configs) == {122: 144, 244: 144, 366: 144, 610: 144}
    # Pins the run ids to the 576 runs made on the Mac at commit 05237c4, which this file and
    # plan d6b97e4f25b3 were rebuilt from: sha256 of the sorted run ids, newline-joined.
    ids = "\n".join(sorted(compute_run_id(c) for c in configs))
    digest = hashlib.sha256(ids.encode()).hexdigest()
    assert digest == "ff83cfc37101804750f955d5b6165523a7f133e30daa848f82594d2bddc9a7fc"


def test_padova_sharp_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/padova_sharp.yaml").read_text())
    baseline = yaml.safe_load((ROOT / "experiments/padova_classical_baseline.yaml").read_text())
    s1_grid = {k: v for k, v in raw["sweep"][2].items() if k != "@dataset"}
    assert s1_grid == {k: v for k, v in baseline["sweep"].items() if k != "selection.rooms"}
    configs = [c for _, c in expand_sweep(raw, "padova_sharp")]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 216
    gap64, gap346, s1 = "62b4f776f13e", "7640fb8ad320", "4359a19e3c7d"
    groups = {
        (d, p): [c for c in configs if (c.dataset, c.split) == (d, p)]
        for d, p in (("padova_sharp", gap64), ("padova_sharp", gap346), ("padova_s1", s1))
    }
    assert [len(v) for v in groups.values()] == [96, 48, 72]
    assert sum(len(v) for v in groups.values()) == len(configs)
    with pytest.raises(DataError, match=f"{gap64}, {gap346}"):
        find_split("padova_sharp")  # two block plans: no implicit split
    assert find_split("padova_s1").stem == s1
    gaps = {gap64: 64, gap346: 346, s1: 64}
    for (dataset, split), group in groups.items():
        plan = find_split(dataset, split)
        assert read_plan_splitter(plan) == "time_block"
        params = read_plan_params(plan)
        assert params["gap_packets"] == gaps[split]
        assert params["fractions"] == [0.6, 0.2, 0.2]
        for c in group:
            assert (c.stride, c.role, c.seeds) == (9, "comparison", [0])
            assert c.selection.rooms == ["bedroom"]
    assert {c.window_len for c in groups["padova_sharp", gap64]} == {20, 30, 40, 50}
    assert {c.window_len for c in groups["padova_sharp", gap346]} == {50, 346}
    assert {c.window_len for c in groups["padova_s1", s1]} == {20, 30, 40, 50}
    for c in configs:
        ids = [s.params["ids"] for s in c.preprocessing if s.name == "antennas"]
        names = [e.name for e in c.extractors or []]
        if ids == [[0, 1, 2, 3]]:
            assert c.dataset == "padova_sharp" and names == ["amplitude_stats"]
        else:
            assert ids == [[0, 1]] and len(c.preprocessing) == 1
    assert sum(len(c.preprocessing[0].params["ids"]) == 4 for c in configs) == 36


def test_lwm_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    raw = yaml.safe_load((ROOT / "experiments/lwm.yaml").read_text())
    configs = [c for _, c in expand_sweep(raw, "lwm")]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 4500
    by_split = {
        s: sum(c.split == s for c in configs)
        for s in ("e31e1b7dd9b4", "1e8688472a1f", "c4faaf799ad5")
    }
    assert by_split == {"e31e1b7dd9b4": 2700, "1e8688472a1f": 900, "c4faaf799ad5": 900}
    # cheap heads first: every logreg run precedes every svm run
    heads = [c.head and c.head.name for c in configs]
    assert heads[:900] == ["logreg"] * 900 and heads[-900:] == ["svm"] * 900
    assert {(c.pooler.name if c.pooler else None, c.window_len) for c in configs} == {
        *(("mean", w) for w in (1, 10, 30, 40, 50)),
        *(("mean_std", w) for w in (10, 30, 40, 50)),
    }
    assert {tuple(s.name for s in c.preprocessing) for c in configs} == {
        ("antennas", "global_rescale"),
        ("antennas", "per_packet_power"),
        ("antennas", "global_rescale", "phase_sanitize"),
        ("antennas", "per_packet_power", "phase_sanitize"),
        ("antennas", "global_rescale", "amplitude_only"),
    }
    assert {(c.extractors or [])[0].params["embedding"] for c in configs} == {"cls", "channel_mean"}
    assert all(c.feature_selection is None and c.role == "comparison" for c in configs)


def _cells(configs) -> set:
    """The (dataset, split, window_len, stride, rooms) cells a sweep covers."""
    return {(c.dataset, c.split, c.window_len, c.stride, tuple(c.selection.rooms)) for c in configs}


def _expand_file(name: str) -> list:
    raw = yaml.safe_load((ROOT / f"experiments/{name}.yaml").read_text())
    return [c for _, c in expand_sweep(raw, name)]


def _lwm_reduced_sweep(name: str, n_runs: int, antennas: list) -> list:
    """Expand a Story 6.7 LWM sweep and check the shared reduced grid."""
    configs = _expand_file(name)
    assert len({compute_run_id(c) for c in configs}) == len(configs) == n_runs
    # cheap heads first: all logreg runs, then mlp, then svm
    third = n_runs // 3
    heads = [c.head.name for c in configs]
    assert heads == ["logreg"] * third + ["mlp"] * third + ["svm"] * third
    assert {
        tuple((s.name, tuple(s.params.get("ids", ()))) for s in c.preprocessing) for c in configs
    } == {
        (("antennas", tuple(ids)), ("global_rescale", ()), (last, ()))
        for ids in antennas
        for last in ("phase_sanitize", "amplitude_only")
    }
    for c in configs:
        assert [(e.name, e.params) for e in c.extractors] == [("lwm", {"embedding": "cls"})]
        assert c.pooler is not None and c.pooler.name == "mean_std"
        assert (c.feature_selection, c.role, c.seeds) == (None, "comparison", [0])
    return configs


def test_padova_lwm_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _lwm_reduced_sweep("padova_lwm", 180, [[0, 1], [0, 1, 2, 3]])
    assert Counter(c.split for c in configs) == {
        "b6010d87ce4d": 108,
        "725a12be6b83": 36,
        "99d235eb2f0e": 36,
    }
    assert {c.window_len for c in configs} == {10, 30, 50}
    classical = _cells(_expand_file("padova_classical_baseline"))
    classical |= _cells(_expand_file("padova_cross_room"))
    # w30 and w50 are classical cells; w10 is LWM-only (classical starts at 20) but keeps the
    # same dataset, plan, stride and room column
    shared = {cell for cell in classical if cell[2] in (30, 50)}
    w10 = {(d, s, 10, st, r) for d, s, w, st, r in shared if w == 30}
    assert _cells(configs) == shared | w10
    for c in configs:
        params = read_plan_params(find_split("padova", c.split))
        if "test_rooms" in params:
            check_split_rooms("room_holdout", params, c.selection.rooms, c.role)
            assert c.window_len < params["gap_packets"]


def test_padova_lwm_long_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _lwm_reduced_sweep("padova_lwm_long", 144, [[0, 1], [0, 1, 2, 3]])
    assert Counter(c.window_len for c in configs) == {173: 36, 346: 36, 519: 36, 865: 36}
    assert _cells(configs) == _cells(_expand_file("padova_long_windows"))


def test_padova_sharp_lwm_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _lwm_reduced_sweep("padova_sharp_lwm", 24, [[0, 1], [0, 1, 2, 3]])
    gap346 = "7640fb8ad320"
    classical = {cell for cell in _cells(_expand_file("padova_sharp")) if cell[1] == gap346}
    assert _cells(configs) == classical
    assert {c.window_len for c in configs} == {50, 346}


def test_csi_bench_hp_lwm_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _lwm_reduced_sweep("csi_bench_hp_lwm", 192, [[0, 1]])  # 2 receive chains: no ant4
    assert Counter(c.window_len for c in configs) == {122: 48, 244: 48, 366: 48, 610: 48}
    assert _cells(configs) == _cells(_expand_file("csi_bench_hp_long_windows"))


def test_story_6_7_lwm_sweeps_are_540_distinct_runs(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    names = ("padova_lwm", "padova_lwm_long", "padova_sharp_lwm", "csi_bench_hp_lwm")
    ids = [compute_run_id(c) for name in names for c in _expand_file(name)]
    assert len(set(ids)) == len(ids) == 540


def test_csi_bench_hp_parallel_parts_match_the_sweep(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    full = yaml.safe_load((ROOT / "experiments/csi_bench_hp_classical_baseline.yaml").read_text())
    expected = {compute_run_id(c) for _, c in expand_sweep(full, "csi_bench_hp_classical_baseline")}
    parts = sorted((ROOT / "experiments/csi_bench_hp_parallel").glob("*.yaml"))
    assert len(parts) == 8
    ids: list[str] = []
    for path in parts:
        raw = yaml.safe_load(path.read_text())
        ids += [compute_run_id(c) for _, c in expand_sweep(raw, path.stem)]
    assert len(ids) == len(set(ids)) == 576
    assert set(ids) == expected


# --- LWM fine-tune, cross-room only (Story 8.1) ---------------------------------------------

LWM_FT = {
    "tor_vergata_lwm_ft": (("1e8688472a1f", ["r1", "r2"]), ("c4faaf799ad5", ["r1", "r2"])),
    "padova_lwm_ft": (
        ("725a12be6b83", ["bedroom", "living_room"]),
        ("99d235eb2f0e", ["bedroom", "laboratory"]),
    ),
    "csi_bench_hp_lwm_ft": (("fac6f49a120e", ["E01", "E02", "E03", "E04", "E05", "E06", "E27"]),),
}


@pytest.mark.parametrize("name", sorted(LWM_FT))
def test_lwm_ft_sweeps_are_room_holdout_only(monkeypatch, name):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _expand_file(name)
    directions = LWM_FT[name]
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 2 * len(directions)
    assert {(c.split, tuple(c.selection.rooms)) for c in configs} == {
        (split, tuple(rooms)) for split, rooms in directions
    }
    for c in configs:
        path = find_split(c.dataset, c.split)
        assert read_plan_splitter(path) == "room_holdout"
        params = read_plan_params(path)
        check_split_rooms("room_holdout", params, c.selection.rooms, c.role)
        assert c.window_len < params["gap_packets"]
        assert c.trainer is not None and c.trainer.name == "lwm_ft"
        assert (c.extractors, c.head, c.pooler, c.feature_selection) == (None, None, None, None)
        assert [s.name for s in c.preprocessing] == [
            "antennas",
            "global_rescale",
            "phase_sanitize",
        ]
        assert c.preprocessing[0].params == {"ids": [0, 1]}  # ant2
        assert (c.role, c.seeds) == ("comparison", [0])
    second = "all" if name == "tor_vergata_lwm_ft" else "last_4"  # `all` overfit on tor_vergata
    assert Counter(c.trainer.params["train_layers"] for c in configs if c.trainer) == {
        "last_2": len(directions),
        second: len(directions),
    }
    windows = {(c.window_len, c.stride) for c in configs}
    assert (
        windows
        == {
            "tor_vergata_lwm_ft": {(10, 1)},
            "padova_lwm_ft": {(10, 9)},
            "csi_bench_hp_lwm_ft": {(122, 61)},
        }[name]
    )


def test_csi_bench_hp_cross_env_sweep_expands(monkeypatch):
    monkeypatch.chdir(ROOT)
    discover()
    configs = _expand_file("csi_bench_hp_cross_env")
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 3 + 18 + 10
    rooms = ["E01", "E02", "E03", "E04", "E05", "E06", "E27"]
    assert _cells(configs) == {("csi_bench_hp", "e860715541d5", 610, 305, tuple(rooms))}
    frozen = [c for c in configs if c.extractors and c.extractors[0].name == "lwm"]
    assert sorted(c.head.name for c in frozen if c.head) == ["logreg", "mlp", "svm"]
    for c in frozen:
        assert c.pooler is not None and c.pooler.name == "mean_std"
        assert c.extractors and c.extractors[0].params == {"embedding": "cls"}
        assert [s.name for s in c.preprocessing] == ["antennas", "global_rescale", "phase_sanitize"]
    fm_names = {"wavesfm", "mantis"}
    fm = [c for c in configs if c.extractors and c.extractors[0].name in fm_names]
    assert sorted(
        (c.extractors[0].name, json.dumps(c.extractors[0].params, sort_keys=True), c.head.name)
        for c in fm
        if c.extractors and c.head
    ) == sorted(
        [
            ("wavesfm", json.dumps({"embedding": e}), head)
            for e in ("cls", "patch_mean")
            for head in ("logreg", "mlp", "svm")
        ]
        + [
            ("mantis", json.dumps({"channel_adapter": a, "embedding": "cls"}), head)
            for a in ("rand", "mean")
            for head in ("logreg", "mlp")
        ]
    )
    for c in fm:
        assert [s.name for s in c.preprocessing] == ["antennas"]
        assert c.pooler is None and c.feature_selection is None and c.trainer is None
    classical = [c for c in configs if c not in frozen and c not in fm]
    assert {
        (
            tuple(e.name for e in c.extractors or []),
            c.feature_selection and c.feature_selection.name,
            c.head and c.head.name,
        )
        for c in classical
    } == {
        (extractors, selector, head)
        for extractors in (
            ("amplitude_stats",),
            ("paper_beamforming",),
            ("amplitude_stats", "paper_beamforming"),
        )
        for selector in (None, "mrmr")
        for head in ("svm", "knn", "random_forest")
    }
    assert all([s.name for s in c.preprocessing] == ["antennas"] for c in classical)
    assert all(c.pooler is None and c.trainer is None for c in classical)
    assert not any(c.trainer for c in configs)  # no fine-tuned LWM in this comparison
    # the lwm_ft runs keep the U02-inclusive plan, so they sit in another report column
    assert {c.split for c in _expand_file("csi_bench_hp_lwm_ft")} == {"fac6f49a120e"}


def test_csi_bench_hp_lwm_ft_paper_sweep_expands(monkeypatch):
    """Fine-tuned LWM on the paper's cross-env protocol, in the cross-env comparison column."""
    monkeypatch.chdir(ROOT)
    discover()
    configs = _expand_file("csi_bench_hp_lwm_ft_paper")
    assert len({compute_run_id(c) for c in configs}) == len(configs) == 2
    rooms = ["E01", "E02", "E03", "E04", "E05", "E06", "E27"]
    assert _cells(configs) == {("csi_bench_hp", "e860715541d5", 610, 305, tuple(rooms))}
    assert _cells(configs) == _cells(_expand_file("csi_bench_hp_cross_env"))
    # last_4 runs first
    assert [c.trainer.params["train_layers"] for c in configs if c.trainer] == ["last_4", "last_2"]
    for c in configs:
        path = find_split(c.dataset, c.split)
        params = read_plan_params(path)
        check_split_rooms("room_holdout", params, c.selection.rooms, c.role)
        assert c.window_len <= params["gap_packets"]
        assert c.trainer is not None and c.trainer.name == "lwm_ft"
        assert {k: c.trainer.params[k] for k in ("max_epochs", "patience")} == {
            "max_epochs": 100,
            "patience": 10,
        }
        assert (c.extractors, c.head, c.pooler, c.feature_selection) == (None, None, None, None)
        assert [s.name for s in c.preprocessing] == ["antennas", "global_rescale", "phase_sanitize"]
        assert c.preprocessing[0].params == {"ids": [0, 1]}  # ant2
        assert (c.role, c.seeds) == ("comparison", [0])
