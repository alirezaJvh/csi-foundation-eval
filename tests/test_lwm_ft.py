"""LWM fine-tune trainer (Story 8.1, AD-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from csi_bench.adapters.trainers.lwm_ft import adapter as ft
from csi_bench.adapters.trainers.lwm_ft.adapter import LwmFt, load_backbone, pool_mean_std, tokens
from csi_bench.config.experiment import compute_run_id, config_from_dict, resolved_body
from csi_bench.core import registry
from csi_bench.core.contracts import PacketFeatures
from csi_bench.core.errors import ConfigError
from csi_bench.runner.discover import discover
from tests.contracts.trainer import check_trainer

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / ".cache/weights/models--wi-lab--lwm-v1.1"
needs_weights = pytest.mark.skipif(not WEIGHTS.is_dir(), reason="LWM weights not downloaded")
SPLIT = "1e8688472a1f"  # tor_vergata room_holdout r1→r2
BASE = {
    "dataset": "tor_vergata",
    "split": SPLIT,
    "selection": {"rooms": ["r1", "r2"]},
    "preprocessing": ["ant2", "lwm_rescale_phase"],
    "window_len": 10,
    "stride": 1,
    "trainer": {"name": "lwm_ft", "params": {"train_layers": "last_2"}},
    "role": "comparison",
}


@pytest.fixture
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)  # the weights cache is relative to the working directory


@pytest.fixture
def discovered(monkeypatch):
    registry.reset()
    for name in [m for m in sys.modules if m.startswith("csi_bench.adapters")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.chdir(ROOT)
    discover()
    yield
    registry.reset()


def _windows(n: int, label: int, seed: int, window_len: int = 4) -> list[np.ndarray]:
    """Order-1 complex windows `(2, window_len, 8)`; the label shifts the real part."""
    rng = np.random.default_rng(seed)
    shape = (n, 2, window_len, 8)
    csi = rng.standard_normal(shape) + 1j * rng.standard_normal(shape) + 2.0 * label
    return list(csi.astype(np.complex64))


def _data(window_len: int = 4):
    train = _windows(8, 0, 0, window_len) + _windows(8, 1, 1, window_len)
    val = _windows(4, 0, 2, window_len) + _windows(4, 1, 3, window_len)
    test = _windows(4, 0, 4, window_len) + _windows(4, 1, 5, window_len)
    labels = np.repeat([0, 1], [8, 8])
    val_labels = np.repeat([0, 1], [4, 4])
    return train, labels, val, val_labels, test


def _trainer(**params) -> LwmFt:
    return LwmFt(LwmFt.Params.model_validate({"train_layers": "last_2", "batch_size": 8, **params}))


# --- vendored code -------------------------------------------------------------------------


def test_vendor_is_a_byte_identical_copy_of_the_lwm_extractor_vendor():
    from csi_bench.adapters.extractors.lwm import adapter as frozen

    assert ft.VENDOR_FILES == frozen.VENDOR_FILES
    for name in ft.VENDOR_FILES:
        assert (ft.VENDOR_DIR / name).read_bytes() == (frozen.VENDOR_DIR / name).read_bytes()
    assert LwmFt.VENDOR_HASH == frozen.LWM.VENDOR_HASH
    assert LwmFt.WEIGHTS_REVISION == frozen.LWM.WEIGHTS_REVISION


# --- tokenisation and pooling ----------------------------------------------------------------


def test_tokens_are_the_packets_of_each_window_in_order():
    from csi_bench.adapters.trainers.lwm_ft._vendor.patch_maker import patch_maker

    windows = _windows(3, 0, 0, window_len=5)
    out = tokens(windows)
    assert out.shape == (15, 1 + 2, 32)  # 8 subcarriers -> 2 patches, plus CLS
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[:, 0], np.full((15, 32), ft.CLS_VALUE, np.float32))
    packets = np.concatenate([w.transpose(1, 0, 2) for w in windows])  # (15, antennas, subc)
    np.testing.assert_array_equal(out[:, 1:], patch_maker(packets[:, None], 4, 4))


def test_pooling_matches_the_mean_std_pooler():
    from csi_bench.adapters.poolers.mean_std import MeanStd

    rng = np.random.default_rng(0)
    rows = rng.standard_normal((3 * 7, 5)).astype(np.float32)
    pooled = pool_mean_std(torch.from_numpy(rows), 3).numpy()
    packets = PacketFeatures(values=rows, feature_names=tuple("abcde"), input_stats={})
    expected = MeanStd().pool(packets, [0, 7, 14], 7).values
    np.testing.assert_allclose(pooled, expected, rtol=1e-5, atol=1e-5)


# --- training --------------------------------------------------------------------------------


@needs_weights
def test_trainer_contract(at_root, tmp_path):
    train, y, val, y_val, test = _data()
    torch.manual_seed(0)
    check_trainer(_trainer(max_epochs=2), train, y, val, y_val, test, tmp_path / "ckpt.pt")


@needs_weights
def test_last_2_trains_only_the_last_two_layers_and_the_head(at_root):
    train, y, val, y_val, _ = _data()
    torch.manual_seed(0)
    model = _trainer(max_epochs=2, patience=5).fit(train, y, val, y_val, seed=0)
    pretrained = load_backbone().state_dict()
    backbone = model.net.backbone
    trainable = {n for n, p in backbone.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("layers.10.", "layers.11.")) for n in trainable)
    assert {n.split(".")[1] for n in trainable} == {"10", "11"}
    assert all(p.requires_grad for p in model.net.head.parameters())
    changed = set()
    for name, value in backbone.state_dict().items():
        if name in trainable:
            if not torch.equal(value.cpu(), pretrained[name]):
                changed.add(name)
        else:
            assert torch.equal(value.cpu(), pretrained[name]), name  # bit-identical
    assert changed  # the trained layers did move
    assert model.provenance["train_layers"] == "last_2"
    assert model.provenance["weight_decay"] == ft.WEIGHT_DECAY == 0.01
    assert model.provenance["trainable_params"] == sum(
        p.numel() for p in model.net.parameters() if p.requires_grad
    )


def test_all_trains_the_embedding_and_every_layer_but_not_the_pretraining_head():
    from csi_bench.adapters.trainers.lwm_ft._vendor.lwm_model import lwm

    backbone = lwm()
    assert ft.set_trainable(backbone, "all") == 0
    frozen = {n for n, p in backbone.named_parameters() if not p.requires_grad}
    assert frozen == {
        n for n, _ in backbone.named_parameters() if n.startswith(ft.PRETRAINING_HEAD)
    }
    assert ft.set_trainable(backbone, "last_2") == 10
    trainable = {n for n, p in backbone.named_parameters() if p.requires_grad}
    assert {n.split(".")[1] for n in trainable} == {"10", "11"}
    assert ft.set_trainable(backbone, "last_4") == 8
    trainable = {n for n, p in backbone.named_parameters() if p.requires_grad}
    assert {n.split(".")[1] for n in trainable} == {"8", "9", "10", "11"}


@needs_weights
def test_early_stopping_restores_the_best_val_epoch(at_root, monkeypatch):
    train, y, val, y_val, _ = _data()
    scores = iter([0.2, 0.5, 0.4, 0.3, 0.9])  # best at epoch 2; patience 2 stops after epoch 4
    monkeypatch.setattr(ft, "_macro_f1", lambda *args: next(scores))
    snapshots: list[dict] = []
    original = ft._snapshot

    def spy(net):
        state = original(net)
        snapshots.append(state)
        return state

    monkeypatch.setattr(ft, "_snapshot", spy)
    torch.manual_seed(0)
    model = _trainer(max_epochs=10, patience=2).fit(train, y, val, y_val, seed=0)
    assert model.provenance["epochs_run"] == 4
    assert model.provenance["best_epoch"] == 2
    assert model.provenance["val_macro_f1_per_epoch"] == [0.2, 0.5, 0.4, 0.3]
    assert len(model.provenance["epoch_seconds"]) == 4
    assert model.val_score == 0.5
    assert len(snapshots) == 3  # initial, epoch 1, epoch 2
    for name, value in model.net.state_dict().items():
        assert torch.equal(value, snapshots[-1][name]), name


@needs_weights
def test_same_seed_same_predictions(at_root):
    train, y, val, y_val, test = _data()
    runs = []
    for _ in range(2):
        torch.manual_seed(0)  # the runner seeds the global RNG (dropout) per seed
        runs.append(_trainer(max_epochs=2).fit(train, y, val, y_val, seed=3).predict(test))
    np.testing.assert_array_equal(runs[0], runs[1])


@needs_weights
def test_labels_are_mapped_back_to_the_callers_classes(at_root):
    train, y, val, y_val, test = _data()
    torch.manual_seed(0)
    model = _trainer(max_epochs=1).fit(train, y + 3, val, y_val + 3, seed=0)
    assert set(np.unique(model.predict(test))) <= {3, 4}


def test_bad_windows_raise():
    from csi_bench.core.errors import DataError

    train, y, val, y_val, _ = _data()
    with pytest.raises(DataError, match="complex"):
        _trainer().fit([w.real for w in train], y, val, y_val, seed=0)
    with pytest.raises(DataError, match="antennas"):
        _trainer().fit([np.zeros((5, 4, 8), np.complex64)] * 16, y, val, y_val, seed=0)
    with pytest.raises(DataError, match="labels"):
        _trainer().fit(train, y[:3], val, y_val, seed=0)


# --- config ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {"extractors": [{"name": "amplitude_stats"}]},
        {"head": {"name": "logreg"}},
        {"pooler": "mean_std"},
        {"feature_selection": {"manual": ["x"]}},
    ],
)
def test_trainer_with_extractor_path_fields_is_rejected(discovered, extra):
    with pytest.raises(ConfigError, match="trainer: cannot be combined"):
        config_from_dict({**BASE, **extra})


def test_neither_trainer_nor_extractors_and_head_is_rejected(discovered):
    body = {k: v for k, v in BASE.items() if k != "trainer"}
    with pytest.raises(ConfigError, match="required unless a trainer is set"):
        config_from_dict(body)
    with pytest.raises(ConfigError, match="head: required"):
        config_from_dict({**body, "extractors": [{"name": "amplitude_stats"}]})


def test_trainer_params_are_validated_before_any_stage(discovered):
    with pytest.raises(ConfigError, match="trainer.params"):
        config_from_dict({**BASE, "trainer": {"name": "lwm_ft", "params": {"train_layers": "x"}}})
    with pytest.raises(ConfigError, match="trainer.params"):
        config_from_dict({**BASE, "trainer": {"name": "lwm_ft", "params": {}}})
    with pytest.raises(ConfigError, match="unknown trainer"):
        config_from_dict({**BASE, "trainer": {"name": "nope"}})
    with pytest.raises(ConfigError, match="min_window_len"):
        config_from_dict({**BASE, "window_len": 1})


def test_train_layers_and_batch_size_change_run_id(discovered):
    def run_id(**params) -> str:
        trainer = {"name": "lwm_ft", "params": {"train_layers": "last_2", **params}}
        return compute_run_id(config_from_dict({**BASE, "trainer": trainer}))

    base = run_id()
    assert run_id(batch_size=64) != base  # BatchNorm statistics and steps per epoch
    assert run_id(train_layers="all") != base
    assert run_id(max_epochs=5) != base


def test_resolved_body_names_the_trainer_and_its_vendored_code(discovered):
    body = resolved_body(config_from_dict(BASE))
    for name in ("extractors", "head", "pooler", "feature_selection"):
        assert name not in body
    entry = body["trainer"]
    assert entry["name"] == "lwm_ft" and entry["version"] == LwmFt.VERSION
    assert entry["vendor_hash"] == LwmFt.VENDOR_HASH
    assert entry["weights_revision"] == LwmFt.WEIGHTS_REVISION
    assert entry["params"]["batch_size"] == 32
    assert entry["params"]["train_layers"] == "last_2"


def test_extractor_configs_keep_their_body_without_a_trainer_key(discovered):
    body = {k: v for k, v in BASE.items() if k != "trainer"}
    config = config_from_dict(
        {
            **body,
            "split": None,
            "selection": {"rooms": ["r1"]},
            "extractors": [{"name": "amplitude_stats"}],
            "head": {"name": "logreg"},
            "preprocessing": ["ant2"],
            "window_len": 40,
        }
    )
    assert "trainer" not in resolved_body(config)


def test_batches_never_end_with_a_single_row():
    assert ft.batch_bounds(17, 8) == [(0, 8), (8, 17)]  # batch norm needs two rows
    assert ft.batch_bounds(16, 8) == [(0, 8), (8, 16)]
    assert ft.batch_bounds(18, 8) == [(0, 8), (8, 16), (16, 18)]
    assert ft.batch_bounds(5, 32) == [(0, 5)]


def test_head_standardises_its_input():
    head = ft._make_head(256, 16, 3, torch.Generator().manual_seed(0))
    assert isinstance(next(iter(head.children())), torch.nn.BatchNorm1d)


def test_last_2_keeps_the_frozen_part_deterministic_in_train_mode():
    from csi_bench.adapters.trainers.lwm_ft._vendor.lwm_model import lwm

    torch.manual_seed(0)
    backbone = lwm()
    n_frozen = ft.set_trainable(backbone, "last_2")
    net = ft._Net(backbone, ft._make_head(256, 8, 2, torch.Generator().manual_seed(0)), n_frozen)
    net.train()
    assert net.head.training and backbone.layers[-1].training
    assert not backbone.embedding.training
    assert not any(layer.training for layer in backbone.layers[:n_frozen])
    batch = torch.from_numpy(tokens(_windows(2, 0, 0)))
    outputs = []
    for _ in range(2):
        out = backbone.embedding(batch)
        for layer in backbone.layers[:n_frozen]:
            out, _ = layer(out)
        outputs.append(out)
    assert torch.equal(outputs[0], outputs[1])


def test_batch_size_needs_two_rows():
    with pytest.raises(ValueError):
        LwmFt.Params(train_layers="last_2", batch_size=1)


def test_val_macro_f1_counts_only_the_classes_present_like_the_head_search():
    """A train-only class missing from val adds no zero (`core/head_search.py` scores the same)."""
    y = np.array([0, 0, 1, 1])
    assert ft._macro_f1(y, y) == 1.0


def _accelerators() -> list[str]:
    found = []
    if torch.backends.mps.is_available():
        found.append("mps")
    if torch.cuda.is_available():
        found.append("cuda")
    return found


@needs_weights
@pytest.mark.parametrize(
    "device",
    _accelerators()
    or [pytest.param("gpu", marks=pytest.mark.skip(reason="no mps or cuda device"))],
)
def test_training_follows_the_runners_default_device(at_root, monkeypatch, device):
    """Under the runner's device and determinism flags, as `_setup_runtime` sets them."""
    if device == "cuda":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    train, y, val, y_val, test = _data()
    previous = torch.get_default_device()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_default_device(device)
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(0)
        model = _trainer(max_epochs=1).fit(train, y, val, y_val, seed=0)
        predictions = model.predict(test)
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_default_device(previous)
    assert next(model.net.parameters()).device.type == device
    assert model.provenance["device"].startswith(device)
    assert set(np.unique(predictions)) <= {0, 1}
