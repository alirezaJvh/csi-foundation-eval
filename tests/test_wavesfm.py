"""Frozen WavesFM per-window extractor (Story 7.1)."""

import copy
import hashlib
import importlib.metadata
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from csi_bench.adapters.extractors.wavesfm import adapter as wavesfm_adapter
from csi_bench.adapters.extractors.wavesfm.adapter import (
    WavesFM,
    build_model,
    is_pretraining_only,
    load_model,
    remap_keys,
    window_image,
)
from csi_bench.config.experiment import compute_run_id, config_from_dict, resolved_body
from csi_bench.core import registry
from csi_bench.core.errors import ConfigError, ExtractorError
from csi_bench.runner import run as run_module
from csi_bench.runner.discover import discover
from tests.contracts.extractor import check_feature_extractor

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src/csi_bench/adapters/extractors/wavesfm/_vendor"
CODE_SHA = "0279d3b11afd7691f2565a8361a5d0d60b3ae363"
WEIGHTS_SHA = "6a63011e7cbc4ea05ec664d02643e7330c9cc503"
UPSTREAM_MODELS_VIT_SHA256 = "c364e3fde92162bf7d242f9dbd88995cd8e17845761ef714751131ece0266066"
MODELS_VIT_SHA256 = "b2c0bcd81c39f64df895e9e31f35c43968fd845cabb18534462a302fd70818b1"
POS_EMBED_SHA256 = "59220f8bbc48e959cdb4d8a1df3f1d6459190800b69e656d79049baa2baf3d74"
LICENSE_MAE_SHA256 = "ffe3b1e0b58c1f1250ce48f84d8c37328f9a1ff59bb77b63bc97480cf2778b64"
CHECKPOINT = (
    ROOT
    / ".cache/weights/models--ahmedaboulfo--wavesfm/snapshots"
    / WEIGHTS_SHA
    / "wavesfm-v1p0.pth"
)
# Top-level names of every checkpoint key the frozen vision encoder drops.
DROPPED_TOPS = {
    "decoder_blocks",
    "decoder_embed",
    "decoder_norm",
    "iq_ant_embed",
    "iq_dec_ant_embed",
    "iq_dec_time_pos_embed",
    "iq_decoder_pred",
    "iq_segment_embed",
    "iq_time_pos_embed",
    "mask_token",
    "vis_dec_pos_embed",
    "vis_decoder_pred",
    "vis_pos_embed",
}
ATOL = 1e-5  # batched matmul is not bit-exact against one window


@pytest.fixture(scope="module")
def model():
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)  # the weights cache is relative to the working directory
        return load_model()


@pytest.fixture
def make(model):
    """Extractor that reuses the module's loaded model (loading is covered separately)."""

    def build(**params) -> WavesFM:
        extractor = WavesFM(WavesFM.Params(**params))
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


def _windows(n: int = 4, n_antennas: int = 4, n_packets: int = 30, n_sc: int = 234):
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


def _checkpoint_state() -> dict:
    return torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]


# --- vendored code -------------------------------------------------------------------------


def test_vendor_folder_holds_the_pinned_files_with_one_edit():
    files = {p.name for p in VENDOR.iterdir() if p.name != "__pycache__"}
    assert files == {"__init__.py", "models_vit.py", "pos_embed.py", "SOURCE.md", "LICENSE-MAE"}
    # The license text cannot change features, so it stays out of the run_id's vendor hash.
    assert set(wavesfm_adapter.VENDOR_FILES) == files - {"LICENSE-MAE"}
    license_mae = (VENDOR / "LICENSE-MAE").read_bytes()
    assert hashlib.sha256(license_mae).hexdigest() == LICENSE_MAE_SHA256
    assert (VENDOR / "__init__.py").read_bytes() == b""
    models_vit = (VENDOR / "models_vit.py").read_bytes()
    assert hashlib.sha256(models_vit).hexdigest() == MODELS_VIT_SHA256
    pos_embed = (VENDOR / "pos_embed.py").read_bytes()
    assert hashlib.sha256(pos_embed).hexdigest() == POS_EMBED_SHA256
    upstream = models_vit.replace(b"from .pos_embed import", b"from pos_embed import")
    assert hashlib.sha256(upstream).hexdigest() == UPSTREAM_MODELS_VIT_SHA256

    source = (VENDOR / "SOURCE.md").read_text()
    assert CODE_SHA in source and "https://github.com/AhmedTarek62/wavesfm" in source
    assert WEIGHTS_SHA in source
    assert "`from pos_embed import ...` → `from .pos_embed import ...`" in source
    for sha in (
        UPSTREAM_MODELS_VIT_SHA256,
        MODELS_VIT_SHA256,
        POS_EMBED_SHA256,
        LICENSE_MAE_SHA256,
    ):
        assert sha in source
    assert "CC BY-NC 4.0" in source and "Apache-2.0" in source
    assert "vit_multi_small" in source
    for arg, value in [
        ("modality", '`"vision"`'),
        ("vis_img_size", "224"),
        ("vis_patch", "16"),
        ("vis_in_chans", "1"),
        ("use_conditional_ln", "True"),
        ("global_pool", '`"token"`'),
    ]:
        assert f"`{arg}` | {value}" in source, arg


def test_vendor_hash_and_revision_are_exposed():
    assert WavesFM.WEIGHTS_REVISION == WEIGHTS_SHA
    assert WavesFM.VENDOR_HASH == wavesfm_adapter.vendor_hash()
    assert len(WavesFM.VENDOR_HASH) == 64


def test_vendor_hash_changes_with_file_bytes(tmp_path, monkeypatch):
    vendor = shutil.copytree(
        VENDOR, tmp_path / "_vendor", ignore=shutil.ignore_patterns("__pycache__")
    )
    monkeypatch.setattr(wavesfm_adapter, "VENDOR_DIR", vendor)
    assert wavesfm_adapter.vendor_hash() == WavesFM.VENDOR_HASH
    edited = vendor / "pos_embed.py"
    edited.write_bytes(edited.read_bytes() + b"\n")
    assert wavesfm_adapter.vendor_hash() != WavesFM.VENDOR_HASH


def test_timm_stays_pinned():
    assert importlib.metadata.version("timm") == "1.0.30"


# --- weights -------------------------------------------------------------------------------


def test_weights_are_cached_at_the_pinned_revision(model):
    assert CHECKPOINT.is_file()


def test_strict_load_drops_only_pretraining_keys_and_misses_only_the_head(model):
    state = remap_keys(_checkpoint_state())
    assert not any(k.startswith("vis_patch_embed.0.") for k in state)
    assert {"vis_patch_embed.proj.weight", "vis_patch_embed.proj.bias"} <= set(state)
    expected = set(build_model().state_dict())
    unexpected = set(state) - expected
    assert {k.split(".")[0] for k in unexpected} == DROPPED_TOPS
    assert wavesfm_adapter.PRETRAINING_ONLY_TOPS == DROPPED_TOPS
    assert all(is_pretraining_only(k) for k in unexpected)
    assert not any(is_pretraining_only(k) for k in expected)
    assert expected - set(state) == {"head.weight", "head.bias"}
    assert not any(p.is_meta for p in model.parameters())
    assert not any(b.is_meta for b in model.buffers())
    assert isinstance(model.head, torch.nn.Identity)
    loaded = model.state_dict()
    for key in expected - {"head.weight", "head.bias"}:
        assert torch.equal(loaded[key], state[key]), key


def test_checkpoint_pos_embed_equals_the_recomputed_buffer(model):
    state = _checkpoint_state()
    assert torch.equal(state["vis_pos_embed"], model.get_buffer("vis_pos_embed"))


def test_unknown_checkpoint_key_fails_the_load(tmp_path):
    state = _checkpoint_state()
    state["stray.weight"] = torch.zeros(1)
    path = tmp_path / "ckpt.pth"
    torch.save({"model": state}, path)
    with pytest.raises(ExtractorError, match=r"unexpected \['stray.weight'\]"):
        load_model(path)


def test_missing_encoder_key_fails_the_load(tmp_path):
    state = _checkpoint_state()
    del state["norm.weight"]
    path = tmp_path / "ckpt.pth"
    torch.save({"model": state}, path)
    with pytest.raises(ExtractorError, match=r"missing \['norm.weight'\]"):
        load_model(path)


@pytest.mark.parametrize("top", ["vis_pos_embed", "mask_token", "decoder_blocks"])
def test_missing_pretraining_key_fails_the_load(tmp_path, top):
    """The dropped set must be exactly the pinned pretraining state; `vis_pos_embed` included."""
    state = {k: v for k, v in _checkpoint_state().items() if k.split(".")[0] != top}
    path = tmp_path / "ckpt.pth"
    torch.save({"model": state}, path)
    with pytest.raises(ExtractorError, match=rf"missing pretraining-only keys \['{top}'\]"):
        load_model(path)


def test_stray_key_with_a_pretraining_like_prefix_fails_the_load(tmp_path):
    state = _checkpoint_state()
    state["iq_extra.weight"] = torch.zeros(1)
    path = tmp_path / "ckpt.pth"
    torch.save({"model": state}, path)
    with pytest.raises(ExtractorError, match=r"unexpected \['iq_extra.weight'\]"):
        load_model(path)


# --- contract and features -----------------------------------------------------------------


@pytest.mark.parametrize("n_antennas", [4, 2, 1])
@pytest.mark.parametrize("embedding", ["cls", "patch_mean"])
def test_window_contract(make, n_antennas, embedding):
    extractor = make(embedding=embedding, batch_size=3)
    windows = _windows(n_antennas=n_antennas)
    check_feature_extractor(extractor, windows, atol=ATOL)
    out = extractor.extract(windows)
    assert out.values.shape == (4, 256)
    assert out.feature_names == tuple(f"wavesfm.{embedding}.{i}" for i in range(256))
    assert np.isfinite(out.values).all()
    assert (np.ptp(out.values, axis=0) > 0).all(), "constant column"


@pytest.mark.parametrize("shape", [(2, 10, 234), (2, 865, 234), (2, 122, 58), (4, 2, 30)])
def test_any_window_and_subcarrier_count_becomes_one_feature_row(make, shape):
    rng = np.random.default_rng(1)
    window = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    assert make().extract([window]).values.shape == (1, 256)


def test_patch_mean_differs_from_cls(make):
    windows = _windows()
    cls = make(embedding="cls").extract(windows).values
    mean = make(embedding="patch_mean").extract(windows).values
    assert not np.allclose(cls, mean)


def test_batch_size_does_not_change_the_result(make):
    windows = _windows(n=5)
    big = make(batch_size=64).extract(windows).values
    small = make(batch_size=2).extract(windows).values
    np.testing.assert_allclose(big, small, rtol=0, atol=ATOL)
    assert "batch_size" not in registry.affecting_params(WavesFM.Params(batch_size=2))


def test_image_is_mean_amplitude_subcarriers_by_time_resized_and_z_scored():
    rng = np.random.default_rng(2)
    shape = (2, 12, 30)
    window = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    image = window_image(window)
    assert image.shape == (1, 224, 224) and image.dtype == torch.float32
    amplitude = np.abs(window).mean(axis=0).T  # (30 subcarriers, 12 packets)
    resized = F.interpolate(
        torch.from_numpy(amplitude.astype(np.float32))[None, None],
        size=(224, 224),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )[0]
    expected = (resized - resized.mean()) / resized.std(correction=0)
    torch.testing.assert_close(image, expected, rtol=0, atol=1e-6)
    assert abs(float(image.mean())) < 1e-5
    assert abs(float(image.std(correction=0)) - 1) < 1e-5


def test_amplitude_scale_does_not_change_the_features(make):
    windows = _windows(n=2)
    base = make().extract(windows).values
    scaled = make().extract([w * 1e6 for w in windows]).values
    np.testing.assert_allclose(base, scaled, rtol=0, atol=1e-4)


def test_constant_window_gives_finite_features(make):
    window = np.full((2, 20, 234), 3 + 4j, dtype=np.complex64)
    assert (window_image(window) == 0).all()
    out = make().extract([window])
    assert np.isfinite(out.values).all()


def test_features_follow_the_encoder(make, model):
    windows = _windows(n=2, n_antennas=2)
    images = torch.stack([window_image(w) for w in windows])
    with torch.inference_mode():
        tokens, mask = model._tokens_from_vision(images)
        encoded, _ = model.forward_features(tokens, mask)
    np.testing.assert_allclose(
        make(embedding="cls").extract(windows).values, encoded[:, 0].numpy(), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        make(embedding="patch_mean").extract(windows).values,
        encoded[:, 1:].mean(dim=1).numpy(),
        rtol=0,
        atol=1e-6,
    )


def test_batch_rows_do_not_pin_the_encoder_output(make, model):
    """Each batch's rows own their memory; a view would keep `(batch, 197, 256)` alive."""
    images = torch.stack([window_image(w) for w in _windows(n=3)])
    with torch.inference_mode():
        rows = make()._embed(model, images)
    assert rows.shape == (3, 256)
    assert rows.flags.owndata and rows.base is None


# --- frozen, device, no global state -------------------------------------------------------


def test_extraction_leaves_the_model_frozen(make, model):
    before = _checksum(model)
    make().extract(_windows())
    make(embedding="patch_mean").extract(_windows(n_antennas=2))
    assert _checksum(model) == before
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())


def test_global_rngs_are_untouched(monkeypatch):
    monkeypatch.chdir(ROOT)
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    extractor = WavesFM()  # lazy model load included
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
    monkeypatch.setattr(wavesfm_adapter, "load_model", lambda: copy.deepcopy(model))
    fresh = WavesFM()
    assert next(fresh._get_model().parameters()).device == meta
    cached = WavesFM()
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
    cpu = WavesFM().extract(windows).values
    previous = torch.get_default_device()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_default_device(device)
    torch.use_deterministic_algorithms(True)
    try:
        extractor = WavesFM()
        gpu = extractor.extract(windows).values
        assert extractor._model is not None
        assert next(extractor._model.parameters()).device.type == device
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_default_device(previous)
    assert gpu.dtype == np.float32
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-3)


def test_extraction_stays_in_process():
    assert WavesFM.parallel_extraction is False


# --- bad input -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "windows",
    [
        [],
        np.stack(_windows(n=2)),  # an array, not a sequence of windows
        [np.abs(_windows(n=1)[0])],  # real
        [[[[1 + 1j]]]],  # not an array
        [_windows(n=1)[0][0]],  # 2-D
        [_windows(n=1)[0][:, :0]],  # no packets
        [_windows(n=1)[0][:, :1]],  # 1 packet < min_window_len
        [_windows(n=1)[0][:, :, :0]],  # no subcarriers
        [_windows(n=1)[0][:0]],  # no antennas
        [np.full((2, 10, 234), complex(np.nan, 0), dtype=np.complex64)],  # non-finite
        [_windows(n=1)[0], np.full((2, 10, 234), np.inf, dtype=np.complex64)],  # later window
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
    ],
)
def test_bad_input_raises_before_model_load(windows):
    extractor = WavesFM()
    with pytest.raises(ExtractorError):
        extractor.extract(windows)
    assert extractor._model is None


# --- config --------------------------------------------------------------------------------


BASE = {
    "dataset": "tor_vergata",
    "selection": {"rooms": ["r1"]},
    "window_len": 40,
    "extractors": [{"name": "wavesfm"}],
    "head": {"name": "logreg"},
    "role": "comparison",
}


def test_wavesfm_is_discovered_as_a_per_window_extractor(discovered):
    cls: Any = registry.get("extractor", "wavesfm")
    assert cls.granularity == "per_window"
    assert cls.requires == {"phase": False, "n_antennas": "any"}
    assert cls.min_window_len == 2
    config = config_from_dict(BASE)
    assert config.pooler is None and config.feature_selection is None


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"pooler": "mean"}, r"^pooler: must be null"),
        ({"window_len": 1}, r"min_window_len 2 for wavesfm"),
        ({"extractors": [{"name": "wavesfm", "params": {"embedding": "x"}}]}, r"embedding"),
    ],
    ids=["pooler", "w1", "bad_embedding"],
)
def test_config_errors(discovered, changes, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict({**BASE, **changes})


def test_run_id_body_carries_wavesfm_provenance(discovered):
    config = config_from_dict(BASE)
    (entry,) = resolved_body(config)["extractors"]
    assert entry["vendor_hash"] == WavesFM.VENDOR_HASH
    assert entry["weights_revision"] == WEIGHTS_SHA
    assert entry["params"] == {"embedding": "cls"}
    patch_mean = {
        **BASE,
        "extractors": [{"name": "wavesfm", "params": {"embedding": "patch_mean"}}],
    }
    assert compute_run_id(config_from_dict(patch_mean)) != compute_run_id(config)
    small = {**BASE, "extractors": [{"name": "wavesfm", "params": {"batch_size": 8}}]}
    assert compute_run_id(config_from_dict(small)) == compute_run_id(config)


def test_provenance_records_the_vendor_hash_weights_revision_and_package(discovered):
    provenance = run_module.collect_provenance(config_from_dict(BASE), "id", "split", 1.0, [])
    assert provenance["extractors"] == [
        {
            "name": "wavesfm",
            "version": WavesFM.VERSION,
            "vendor_hash": WavesFM.VENDOR_HASH,
            "weights_revision": WEIGHTS_SHA,
        }
    ]
    assert provenance["package_versions"]["timm"] == "1.0.30"
