"""Frozen Mantis-8M per-window extractor (Story 7.2)."""

import copy
import hashlib
import importlib.metadata
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mantis.architecture import MantisV1
from safetensors.torch import load_file, save_file

from csi_bench.adapters.extractors import mantis as mantis_adapter
from csi_bench.adapters.extractors.mantis import (
    SCALE_BUFFERS,
    Mantis,
    build_model,
    load_model,
    window_series,
)
from csi_bench.config.experiment import compute_run_id, config_from_dict, resolved_body
from csi_bench.core import registry
from csi_bench.core.errors import ConfigError, ExtractorError
from csi_bench.runner import run as run_module
from csi_bench.runner.discover import discover
from tests.contracts.extractor import check_feature_extractor

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_SHA = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
CHECKPOINT = (
    ROOT
    / ".cache/weights/models--paris-noah--Mantis-8M/snapshots"
    / WEIGHTS_SHA
    / "model.safetensors"
)
ATOL = 1e-5  # batched matmul is not bit-exact against one window


@pytest.fixture(scope="module")
def model():
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)  # the weights cache is relative to the working directory
        return load_model()


@pytest.fixture
def make(model):
    """Extractor that reuses the module's loaded model (loading is covered separately)."""

    def build(**params) -> Mantis:
        extractor = Mantis(Mantis.Params(**params))
        extractor._model = model
        return extractor

    return build


@pytest.fixture
def discovered(monkeypatch):
    registry.reset()
    for name in [m for m in sys.modules if m.startswith("csi_bench.adapters")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.chdir(ROOT)
    discover()
    yield
    registry.reset()


def _windows(n: int = 4, n_antennas: int = 4, n_packets: int = 30, n_sc: int = 58):
    rng = np.random.default_rng(0)
    shape = (n, n_antennas, n_packets, n_sc)
    csi = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    return list(csi)


def _checksum(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


# --- weights and strict load ---------------------------------------------------------------


def test_mantis_tsfm_stays_pinned():
    assert importlib.metadata.version("mantis-tsfm") == "1.1.0"


def test_weights_are_cached_at_the_pinned_revision(model):
    assert Mantis.WEIGHTS_REVISION == WEIGHTS_SHA
    assert CHECKPOINT.is_file()


def test_checkpoint_misses_only_the_scale_buffers(model):
    renamed = {k.replace("vit_unit.", "transf_unit.", 1) for k in load_file(str(CHECKPOINT))}
    expected = set(build_model().state_dict())
    assert expected - renamed == SCALE_BUFFERS
    assert renamed - expected == set()


def test_loaded_weights_equal_upstream_from_pretrained(model, monkeypatch):
    monkeypatch.chdir(ROOT)
    upstream = MantisV1(device="cpu").from_pretrained(
        "paris-noah/Mantis-8M", revision=WEIGHTS_SHA, cache_dir=".cache/weights"
    )
    ours, theirs = model.state_dict(), upstream.state_dict()
    assert set(ours) == set(theirs)
    assert all(torch.equal(ours[k], theirs[k]) for k in ours)


def _write(tmp_path, state) -> Path:
    path = tmp_path / "model.safetensors"
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))
    return path


@pytest.mark.usefixtures("model")  # downloads CHECKPOINT when the cache is empty
def test_unknown_checkpoint_key_fails_the_load(tmp_path):
    state = load_file(str(CHECKPOINT))
    state["vit_unit.extra"] = torch.zeros(1)
    with pytest.raises(ExtractorError, match=r"unexpected \['transf_unit.extra'\]"):
        load_model(_write(tmp_path, state))


@pytest.mark.usefixtures("model")
def test_missing_encoder_key_fails_the_load(tmp_path):
    state = load_file(str(CHECKPOINT))
    del state["vit_unit.cls_token"]
    with pytest.raises(ExtractorError, match=r"missing \['transf_unit.cls_token'\]"):
        load_model(_write(tmp_path, state))


@pytest.mark.usefixtures("model")
def test_checkpoint_carrying_scale_buffers_fails_the_load(tmp_path):
    state = load_file(str(CHECKPOINT))
    state["tokgen_unit.scalar_encoders.0.scales"] = torch.ones(9)
    with pytest.raises(ExtractorError, match="scale buffers present"):
        load_model(_write(tmp_path, state))


# --- contract and features -----------------------------------------------------------------


@pytest.mark.parametrize("n_antennas", [4, 2, 1])
@pytest.mark.parametrize("embedding", ["cls", "mean"])
@pytest.mark.parametrize(("adapter", "channels"), [("rand", 8), ("mean", 1), ("none", 58)])
def test_window_contract(make, n_antennas, embedding, adapter, channels):
    extractor = make(embedding=embedding, channel_adapter=adapter, batch_size=5)
    windows = _windows(n_antennas=n_antennas)
    check_feature_extractor(extractor, windows, atol=ATOL)
    out = extractor.extract(windows)
    assert out.values.shape == (4, channels * 256)
    assert out.feature_names == tuple(
        f"mantis.{embedding}.c{c}.{i}" for c in range(channels) for i in range(256)
    )
    assert np.isfinite(out.values).all()
    assert (np.ptp(out.values, axis=0) > 0).all(), "constant column"


def test_default_is_rand_with_eight_channels():
    params = Mantis.Params()
    assert (params.embedding, params.channel_adapter, params.n_channels) == ("cls", "rand", 8)


@pytest.mark.parametrize("shape", [(2, 10, 234), (2, 865, 242), (2, 122, 58), (4, 2, 30)])
def test_any_window_and_subcarrier_count_becomes_one_feature_row(make, shape):
    rng = np.random.default_rng(1)
    window = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    assert make().extract([window]).values.shape == (1, 8 * 256)


def test_n_channels_sets_the_width(make):
    assert make(n_channels=3).extract(_windows(n=2)).values.shape == (2, 3 * 256)


def test_mean_embedding_differs_from_cls(make):
    windows = _windows()
    assert not np.allclose(
        make(embedding="cls").extract(windows).values,
        make(embedding="mean").extract(windows).values,
    )


def test_batch_size_does_not_change_the_result(make):
    windows = _windows(n=5)
    big = make(batch_size=256).extract(windows).values
    small = make(batch_size=3).extract(windows).values
    np.testing.assert_allclose(big, small, rtol=0, atol=ATOL)
    assert "batch_size" not in registry.affecting_params(Mantis.Params(batch_size=2))


def _amplitude(window: np.ndarray) -> np.ndarray:
    return np.abs(window).astype(np.float32).mean(axis=0).T  # (subcarriers, packets)


def _resized(series: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(series, dtype=np.float32))[None]
    return F.interpolate(tensor, size=512, mode="linear", align_corners=False)[0]


def test_none_series_are_antenna_mean_subcarriers_resized_to_512():
    window = _windows(n=1, n_antennas=3, n_packets=12, n_sc=30)[0]
    series = window_series(window, "none", 8)
    assert series.shape == (30, 512) and series.dtype == torch.float32
    torch.testing.assert_close(series, _resized(_amplitude(window)), rtol=0, atol=1e-6)


def test_mean_series_averages_the_subcarriers():
    window = _windows(n=1, n_packets=12)[0]
    expected = _resized(_amplitude(window).mean(axis=0, keepdims=True))
    torch.testing.assert_close(window_series(window, "mean", 8), expected, rtol=0, atol=1e-6)


def test_rand_projection_is_fixed_and_data_independent():
    window = _windows(n=1, n_packets=12)[0]
    first = window_series(window, "rand", 4)
    assert first.shape == (4, 512)
    torch.testing.assert_close(window_series(window, "rand", 4), first, rtol=0, atol=0)
    # linear in the amplitude: a projection fitted on other data would not be
    doubled = window_series(window * 2, "rand", 4)
    torch.testing.assert_close(doubled, 2 * first, rtol=1e-5, atol=1e-5)


def test_constant_window_gives_finite_features(make):
    window = np.full((2, 20, 58), 3 + 4j, dtype=np.complex64)
    for adapter in ("rand", "mean", "none"):
        assert np.isfinite(make(channel_adapter=adapter).extract([window]).values).all()


def test_features_follow_the_model(make, model):
    windows = _windows(n=2, n_antennas=2)
    series = torch.cat([window_series(w, "mean", 8) for w in windows])[:, None]
    upstream = copy.deepcopy(model)  # the shared model's output_token stays untouched
    for embedding, token in (("cls", "cls_token"), ("mean", "mean_token")):
        upstream.output_token = token
        with torch.inference_mode():
            expected = upstream(series).numpy()
        got = make(embedding=embedding, channel_adapter="mean").extract(windows).values
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_channels_are_concatenated_in_order(make):
    windows = _windows(n=2)
    together = make(channel_adapter="rand", n_channels=4).extract(windows).values
    series = torch.stack([window_series(w, "rand", 4) for w in windows])  # (2, 4, 512)
    extractor = make()
    with torch.inference_mode():
        per_channel = [extractor._embed(extractor._get_model(), series[:, [c]]) for c in range(4)]
    np.testing.assert_allclose(together, np.concatenate(per_channel, axis=1), rtol=0, atol=ATOL)


def test_batch_rows_do_not_pin_the_model_output(make, model):
    series = torch.zeros(3, 1, 512)
    with torch.inference_mode():
        rows = make()._embed(model, series)
    assert rows.shape == (3, 256)
    assert rows.flags.owndata and rows.base is None


# --- frozen, device, no global state -------------------------------------------------------


def test_extraction_leaves_the_model_frozen(make, model):
    before = _checksum(model)
    make().extract(_windows())
    make(embedding="mean", channel_adapter="none").extract(_windows(n_antennas=2))
    assert _checksum(model) == before
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())


def test_global_rngs_are_untouched(monkeypatch):
    monkeypatch.chdir(ROOT)
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    extractor = Mantis()  # lazy model load and projection fit included
    extractor.extract(_windows(n=2))
    assert extractor._model is not None
    after = np.random.get_state()
    assert np_state[0] == after[0] and np.array_equal(np_state[1], after[1])
    assert np_state[2:] == after[2:]
    assert torch.equal(torch_state, torch.get_rng_state())


def test_model_follows_the_default_device(make, model, monkeypatch):
    seen = []
    original = torch.nn.Module.to

    def spy(self, *args, **kwargs):
        seen.append(args[0] if args else kwargs.get("device"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", spy)
    extractor = make()
    values = extractor.extract(_windows(n=1)).values
    assert isinstance(values, np.ndarray) and values.dtype == np.float32
    assert extractor._model is model and seen == []


def test_model_moves_to_a_non_cpu_default_device(model, monkeypatch):
    """Without a GPU: `meta` stands in for mps/cuda, on copies of the shared model."""
    meta = torch.device("meta")
    monkeypatch.setattr(torch, "get_default_device", lambda: meta)
    monkeypatch.setattr(mantis_adapter, "load_model", lambda: copy.deepcopy(model))
    fresh = Mantis()
    assert next(fresh._get_model().parameters()).device == meta
    cached = Mantis()
    cached._model = copy.deepcopy(model)
    assert next(cached._get_model().parameters()).device == meta
    assert next(model.parameters()).device.type == "cpu"


def _accelerators() -> list[str]:
    found = []
    if torch.backends.mps.is_available():
        found.append("mps")
    if torch.cuda.is_available():
        found.append("cuda")
    return found


@pytest.mark.parametrize(
    "device",
    _accelerators()
    or [pytest.param("gpu", marks=pytest.mark.skip(reason="no mps or cuda device"))],
)
def test_gpu_matches_cpu(monkeypatch, device):
    monkeypatch.chdir(ROOT)
    if device == "cuda":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    windows = _windows(n=3)
    cpu = Mantis().extract(windows).values
    previous = torch.get_default_device()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_default_device(device)
    torch.use_deterministic_algorithms(True)
    try:
        extractor = Mantis()
        gpu = extractor.extract(windows).values
        assert extractor._model is not None
        assert next(extractor._model.parameters()).device.type == device
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_default_device(previous)
    assert gpu.dtype == np.float32
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-3)


def test_extraction_stays_in_process():
    assert Mantis.parallel_extraction is False


# --- bad input -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("windows", "params"),
    [
        ([], {}),
        (np.stack(_windows(n=2)), {}),  # an array, not a sequence of windows
        ([np.abs(_windows(n=1)[0])], {}),  # real
        ([[[[1 + 1j]]]], {}),  # not an array
        ([_windows(n=1)[0][0]], {}),  # 2-D
        ([_windows(n=1)[0][:, :0]], {}),  # no packets
        ([_windows(n=1)[0][:, :1]], {}),  # 1 packet < min_window_len
        ([_windows(n=1)[0][:, :, :0]], {}),  # no subcarriers
        ([_windows(n=1)[0][:0]], {}),  # no antennas
        ([np.full((2, 10, 58), complex(np.nan, 0), dtype=np.complex64)], {}),  # non-finite
        ([_windows(n=1)[0], np.full((2, 10, 58), np.inf, dtype=np.complex64)], {}),
        ([_windows(n=1, n_sc=6)[0]], {}),  # 6 subcarriers < 8 projected channels
        ([_windows(n=1)[0], _windows(n=1, n_sc=30)[0]], {"channel_adapter": "none"}),
    ],
    ids=[
        "empty",
        "array",
        "real",
        "list",
        "2d",
        "no_packets",
        "one_packet",
        "no_subcarriers",
        "no_antennas",
        "nan",
        "second_inf",
        "too_few_subcarriers",
        "mixed_channel_counts",
    ],
)
def test_bad_input_raises_before_model_load(windows, params):
    extractor = Mantis(Mantis.Params(**params))
    with pytest.raises(ExtractorError):
        extractor.extract(windows)
    assert extractor._model is None


# --- config --------------------------------------------------------------------------------


BASE = {
    "dataset": "tor_vergata",
    "selection": {"rooms": ["r1"]},
    "window_len": 40,
    "extractors": [{"name": "mantis"}],
    "head": {"name": "logreg"},
    "role": "comparison",
}


def test_mantis_is_discovered_as_a_per_window_extractor(discovered):
    cls: Any = registry.get("extractor", "mantis")
    assert cls.granularity == "per_window"
    assert cls.requires == {"phase": False, "n_antennas": "any"}
    assert cls.min_window_len == 2
    config = config_from_dict(BASE)
    assert config.pooler is None and config.feature_selection is None


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"pooler": "mean"}, r"^pooler: must be null"),
        ({"window_len": 1}, r"min_window_len 2 for mantis"),
        ({"extractors": [{"name": "mantis", "params": {"embedding": "x"}}]}, r"embedding"),
        ({"extractors": [{"name": "mantis", "params": {"channel_adapter": "pca"}}]}, r"channel"),
        ({"extractors": [{"name": "mantis", "params": {"n_channels": 0}}]}, r"n_channels"),
        (
            {
                "extractors": [
                    {"name": "mantis", "params": {"channel_adapter": "mean", "n_channels": 4}}
                ]
            },
            r"n_channels applies only to channel_adapter 'rand'",
        ),
        (
            {
                "extractors": [
                    {"name": "mantis", "params": {"channel_adapter": "none", "n_channels": 8}}
                ]
            },
            r"n_channels applies only to channel_adapter 'rand'",
        ),
    ],
    ids=["pooler", "w1", "bad_embedding", "pca", "zero_channels", "mean_n", "none_n"],
)
def test_config_errors(discovered, changes, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict({**BASE, **changes})


def test_run_id_body_carries_mantis_provenance(discovered):
    config = config_from_dict(BASE)
    (entry,) = resolved_body(config)["extractors"]
    assert entry["weights_revision"] == WEIGHTS_SHA
    assert "vendor_hash" not in entry
    assert entry["params"] == {"embedding": "cls", "channel_adapter": "rand", "n_channels": 8}

    def with_params(**params):
        return compute_run_id(
            config_from_dict({**BASE, "extractors": [{"name": "mantis", "params": params}]})
        )

    base = compute_run_id(config)
    assert with_params(embedding="mean") != base
    assert with_params(channel_adapter="none") != base
    assert with_params(n_channels=4) != base
    assert with_params(batch_size=8) == base


def test_provenance_records_the_weights_revision_and_package(discovered):
    provenance = run_module.collect_provenance(config_from_dict(BASE), "id", "split", 1.0, [])
    assert provenance["extractors"] == [
        {"name": "mantis", "version": Mantis.VERSION, "weights_revision": WEIGHTS_SHA}
    ]
    versions = provenance["package_versions"]
    assert versions["mantis-tsfm"] == "1.1.0"
    assert {"huggingface-hub", "safetensors"} <= set(versions)


def test_series_are_built_one_chunk_of_windows_at_a_time(make, monkeypatch):
    """Resized inputs are never held for the whole split: at most `batch_size` series."""
    extractor = make(batch_size=20)  # rand, 8 channels -> 2 windows per chunk
    built = []
    original = extractor._series

    def counting(window):
        built.append(1)
        return original(window)

    sizes = []
    embed = extractor._embed

    def recording(model, series):
        sizes.append(len(built))
        built.clear()
        return embed(model, series)

    monkeypatch.setattr(extractor, "_series", counting)
    monkeypatch.setattr(extractor, "_embed", recording)
    windows = _windows(n=5)
    out = extractor.extract(windows).values
    assert sizes == [2, 2, 1]
    expected = make(batch_size=256).extract(windows).values
    np.testing.assert_allclose(out, expected, rtol=0, atol=ATOL)
