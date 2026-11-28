"""`experiments/full_comparison.yaml`: counts match its header, copied items keep their run ids."""

import re
import sys
from pathlib import Path

import pytest
import yaml

from csi_bench.config.experiment import compute_run_id
from csi_bench.config.sweep import expand_sweep
from csi_bench.core import registry
from csi_bench.core.splitplan import find_split
from csi_bench.runner.discover import discover

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "experiments/full_comparison.yaml"

# item index -> committed source file (and the source's own item index for a list-form sweep)
SOURCES: dict[int, tuple[str, int | None]] = {
    0: ("classical_baseline.yaml", None),
    1: ("classical_cross_room.yaml", 0),
    2: ("classical_cross_room.yaml", 1),
    3: ("paper_reproduction.yaml", None),
    4: ("lwm.yaml", None),
    5: ("padova_cross_room.yaml", None),
    6: ("padova_classical_baseline.yaml", None),
    7: ("padova_long_windows.yaml", None),
    8: ("padova_lwm.yaml", None),
    9: ("padova_lwm_long.yaml", None),
    10: ("csi_bench_hp_long_windows.yaml", None),
    11: ("csi_bench_hp_lwm.yaml", None),
}
CLASSICAL_GRIDS = (0, 1, 5, 6, 7, 10)
FOUNDATION = (12, 13, 14, 15, 16, 17, 18)
FOUNDATION_EXTRACTORS = {"wavesfm", "mantis"}


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load(FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def registered():
    """A fresh registry for this module: other tests reset it and drop the adapter modules."""
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)
        registry.reset()
        for name in [m for m in sys.modules if m.startswith("csi_bench.adapters")]:
            mp.delitem(sys.modules, name)
        discover()
        yield
    registry.reset()


@pytest.fixture(scope="module")
def items(raw, registered):
    """Per item: its expanded configs, against the file's shared base."""
    base = {k: v for k, v in raw.items() if k != "sweep"}
    return [
        [config for _, config in expand_sweep({**base, "sweep": item}, f"item {i}")]
        for i, item in enumerate(raw["sweep"])
    ]


@pytest.fixture(autouse=True)
def at_root(registered, monkeypatch):
    monkeypatch.chdir(ROOT)


def _header() -> str:
    return "\n".join(
        line for line in FILE.read_text(encoding="utf-8").splitlines() if line.startswith("#")
    )


def _ids(configs) -> list[str]:
    return [compute_run_id(c) for c in configs]


def test_expands_and_counts_match_header(raw, items):
    header = _header()
    stated = {
        int(m.group(1)): int(m.group(2))
        for m in re.finditer(r"^#\s+item\s+(\d+):.*?(\d+)\s*$", header, re.M)
    }
    assert stated == {i: len(configs) for i, configs in enumerate(items)}
    total = len(expand_sweep(raw, str(FILE)))
    assert total == sum(stated.values())  # no run id is shared between items
    assert f"Total {total} runs" in header
    existing = sum(len(items[i]) for i in SOURCES)
    new = sum(len(items[i]) for i in FOUNDATION)
    assert f"existing runs: {existing}" in header
    assert f"new runs: {new}" in header
    assert set(SOURCES) | set(FOUNDATION) == set(range(len(items)))


@pytest.mark.parametrize("index", sorted(SOURCES))
def test_copied_items_keep_the_source_run_ids(items, index):
    name, sub = SOURCES[index]
    source = yaml.safe_load((ROOT / "experiments" / name).read_text(encoding="utf-8"))
    if sub is not None:
        source = {**source, "sweep": source["sweep"][sub]}
    expected = set(_ids(config for _, config in expand_sweep(source, name)))
    ids = _ids(items[index])
    assert len(ids) == len(expected)
    assert set(ids) <= expected


def _cell(config) -> tuple:
    return (
        config.dataset,
        find_split(config.dataset, config.split).stem,
        tuple(config.selection.rooms),
        config.window_len,
        config.stride,
    )


def test_foundation_models_use_the_classical_cells(items):
    classical = {_cell(c) for i in CLASSICAL_GRIDS for c in items[i]}
    foundation = {_cell(c) for i in FOUNDATION for c in items[i]}
    assert foundation == classical


def _antennas(config) -> int:
    (step,) = [s for s in config.preprocessing if s.name == "antennas"]
    return len(step.params["ids"])


def test_foundation_items_are_frozen_amplitude_runs(items):
    variants = set()
    for i in FOUNDATION:
        for c in items[i]:
            (spec,) = c.extractors
            assert spec.name in FOUNDATION_EXTRACTORS
            assert c.pooler is None and c.feature_selection is None
            assert c.seeds == [0] and c.role == "comparison"
            assert [s.name for s in c.preprocessing] == ["antennas"]  # no LWM rescale
            assert c.head.name in {"logreg", "mlp", "svm"}
            if 14 <= i <= 17:  # Mantis svm dropped there (over an hour per run); item 18 adds it
                # back for Padova cross-room only
                assert not (spec.name == "mantis" and c.head.name == "svm")
            if c.dataset == "csi_bench_hp":
                assert _antennas(c) == 2
            variants.add((spec.name, tuple(sorted(spec.params.items())), _antennas(c)))
    assert {v[:2] for v in variants} == {
        ("wavesfm", (("embedding", "cls"),)),
        ("wavesfm", (("embedding", "patch_mean"),)),
        ("mantis", (("channel_adapter", "rand"), ("embedding", "cls"))),
        ("mantis", (("channel_adapter", "mean"), ("embedding", "cls"))),
    }
    assert {v[2] for v in variants} == {2, 4}


def test_every_config_meets_extractor_requirements(items):
    for configs in items:
        for c in configs:
            for spec in c.extractors:
                cls = registry.get("extractor", spec.name)
                assert c.window_len >= getattr(cls, "min_window_len", 1)
                wanted = (getattr(cls, "requires", {}) or {}).get("n_antennas", "any")
                if isinstance(wanted, int):
                    assert _antennas(c) == wanted, (spec.name, c)
            if c.pooler is not None:
                pooler = registry.get("pooler", c.pooler.name)
                assert c.window_len >= getattr(pooler, "min_window_len", 1)
