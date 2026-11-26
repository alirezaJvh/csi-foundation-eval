"""Helpers for notebooks/02_under_the_hood.ipynb: rebuild a finished run's feature matrix.

Replays the runner's own steps (load -> split plan -> preprocessing -> windows -> extract)
with the runner's caches, so features are read from .cache/features, not recomputed.
Read-only with respect to runs/.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from csi_bench.runner.discover import discover
from csi_bench.adapters.storage.context_cache import NpzContextCache
from csi_bench.adapters.storage.feature_cache import NpzFeatureCache
from csi_bench.adapters.storage.packet_cache import NpzPacketCache
from csi_bench.config.experiment import load_config, packet_cache_key
from csi_bench.core import registry
from csi_bench.core.preprocess import run_chain
from csi_bench.core.splitplan import find_split, load_split_plan
from csi_bench.core.windows import build_windows
from csi_bench.runner import run as runner

discover()
CACHE = Path(".cache/features")
_REC_CACHE: dict[str, list] = {}


@dataclass
class Features:
    X: np.ndarray
    names: tuple[str, ...]
    meta: pd.DataFrame  # one row per window: recording_id, room, label, cls, split, start
    classes: tuple[str, ...]
    by_id: dict
    config: object = None
    fitted: object = None
    device: str = "cpu"


def recordings(dataset: str):
    if dataset not in _REC_CACHE:
        cls = registry.get("dataset", dataset)
        _REC_CACHE[dataset] = cls(cls.Params()).load()
    return _REC_CACHE[dataset]


def run_device(run_dir: Path) -> str:
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    m = re.search(r"device=(\w+)", log)
    return m.group(1) if m else "cpu"


def load_features(run_dir: str | Path, keep_recordings: bool = False, workers: int = 1) -> Features:
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    recs = recordings(config.dataset)
    plan = load_split_plan(find_split(config.dataset, config.split), recs)
    cls = registry.get("dataset", config.dataset)
    rooms = set(config.selection.rooms)
    selected = [r for r in recs if r.room in rooms]
    steps = []
    for spec in config.preprocessing:
        step_cls = registry.get("preprocess", spec.name)
        steps.append(step_cls(step_cls.Params(**spec.params)))
    selected, fitted = run_chain(steps, selected, plan.blocks)
    by_id = {r.recording_id: r for r in selected}
    windows = build_windows(plan, selected, config.selection.rooms, config.window_len, config.stride)
    log = logging.getLogger("nb")
    matrix = runner._extract(
        config, windows, by_id, NpzFeatureCache(CACHE), plan.split_hash, fitted, log, [], workers,
        NpzContextCache(CACHE / "context"), plan.blocks, NpzPacketCache(CACHE / "packets"),
        {}, run_device(run_dir),
    )
    classes = tuple(cls.classes)
    meta = pd.DataFrame(
        {
            "recording_id": [w.recording_id for w in windows],
            "room": [by_id[w.recording_id].room for w in windows],
            "label": [by_id[w.recording_id].label for w in windows],
            "split": [w.split for w in windows],
            "start": [w.start for w in windows],
        }
    )
    meta["cls"] = [classes[i] for i in meta.label]
    return Features(matrix.values, matrix.feature_names, meta, classes,
                    by_id if keep_recordings else {}, config, fitted, run_device(run_dir))


def packet_embeddings(f: Features) -> dict[str, np.ndarray]:
    """Per-packet LWM embeddings (n_packets, 128) of every recording in an LWM run, from the cache."""
    spec = f.config.extractors[0]
    cache = NpzPacketCache(CACHE / "packets")
    out = {}
    for rid in f.meta.recording_id.unique():
        rec = f.by_id[rid]
        key = packet_cache_key(f.config, spec, f.fitted, rid, rec.meta.source_sha256, f.device)
        hit = cache.get(key)
        if hit is None:
            raise KeyError(f"no cached LWM embeddings for {rid}")
        out[rid] = hit.values
    return out
