"""Reusable Trainer port contract; every trainer's test calls it (AD-19)."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from csi_bench.core.ports import Trainer


def check_trainer(
    trainer: Trainer,
    train: Sequence[np.ndarray],
    y_train: np.ndarray,
    val: Sequence[np.ndarray],
    y_val: np.ndarray,
    test: Sequence[np.ndarray],
    checkpoint: Path,
    seed: int = 0,
) -> None:
    """Fit on train/val, predict test once, report a val score, provenance and a checkpoint."""
    model = trainer.fit(train, y_train, val, y_val, seed)
    assert 0.0 <= model.val_score <= 1.0
    predicted = model.predict(test)
    assert predicted.shape == (len(test),)
    assert set(np.unique(predicted)) <= set(np.unique(np.concatenate([y_train, y_val])))
    json.dumps(model.provenance)  # JSON-able
    for key in ("epochs_run", "epoch_seconds", "total_seconds", "device"):
        assert key in model.provenance, key
    model.save(str(checkpoint))
    assert checkpoint.is_file() and checkpoint.stat().st_size > 0
