"""Frozen WavesFM per-window features (Story 7.1).

Each window `(antennas, packets, subcarriers)` becomes one image: amplitude averaged over the
antennas (the pretrained patch embed takes one channel), laid out subcarriers x time as in
upstream's CSI-sensing preprocessing, resized to 224x224 (bicubic, antialiased) and z-scored per
window. The frozen ViT encoder's CLS output, or the mean of its patch outputs, is the feature
vector. Every step is per window, so a window's features never depend on its batch.
The model runs on the runner's default torch device; features come back as CPU float32.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict, Field

from csi_bench.adapters.extractors.wavesfm._vendor.models_vit import vit_multi_small
from csi_bench.core.contracts import FeatureMatrix
from csi_bench.core.errors import ExtractorError
from csi_bench.core.registry import register

VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
VENDOR_FILES = ("SOURCE.md", "__init__.py", "models_vit.py", "pos_embed.py")
REPO_ID = "ahmedaboulfo/wavesfm"
WEIGHTS_FILE = "wavesfm-v1p0.pth"
WEIGHTS_CACHE = ".cache/weights"
REVISION = "6a63011e7cbc4ea05ec664d02643e7330c9cc503"
IMG_SIZE = 224
PATCH = 16
D_MODEL = 256
MIN_WINDOW_LEN = 2
CONSTANT_RTOL = 1e-5
MODEL_ARGS: dict[str, Any] = {
    "modality": "vision",
    "num_outputs": 1,
    "global_pool": "token",
    "vis_img_size": IMG_SIZE,
    "vis_patch": PATCH,
    "iq_segment_len": 16,
    "use_conditional_ln": True,
}
# Top-level names of the masked-autoencoder pretraining state the frozen vision encoder does
# not use: the decoder, the IQ branch, and `vis_pos_embed` (recomputed by the model as a
# non-persistent buffer). The checkpoint must carry exactly these, no more and no fewer.
PRETRAINING_ONLY_TOPS = frozenset(
    {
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
)


def vendor_hash() -> str:
    """sha256 over the vendored files (name and bytes, in a fixed order)."""
    digest = hashlib.sha256()
    for name in VENDOR_FILES:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((VENDOR_DIR / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def remap_keys(state: dict[str, Any]) -> dict[str, Any]:
    """Map the checkpoint's `vis_patch_embed.0.*` to the model's `vis_patch_embed.*`."""
    old = "vis_patch_embed.0."
    return {
        ("vis_patch_embed." + k.removeprefix(old)) if k.startswith(old) else k: v
        for k, v in state.items()
    }


def is_pretraining_only(key: str) -> bool:
    return key.split(".")[0] in PRETRAINING_ONLY_TOPS


def build_model() -> torch.nn.Module:
    """`vit_multi_small` with the SOURCE.md arguments, on the meta device (no RNG draws)."""
    with torch.device("meta"):
        return vit_multi_small(**MODEL_ARGS)


def load_model(weights_path: str | Path | None = None) -> torch.nn.Module:
    """Load the pinned checkpoint strictly (only `head.*` missing), frozen and in eval mode."""
    if weights_path is None:
        weights_path = hf_hub_download(
            REPO_ID, WEIGHTS_FILE, revision=REVISION, cache_dir=WEIGHTS_CACHE
        )
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = remap_keys(checkpoint["model"] if "model" in checkpoint else checkpoint)
    model = build_model()
    expected = set(model.state_dict())
    unexpected = sorted(k for k in state if k not in expected and not is_pretraining_only(k))
    missing = sorted(k for k in expected - set(state) if not k.startswith("head."))
    if unexpected or missing:
        raise ExtractorError(f"wavesfm checkpoint: unexpected {unexpected}, missing {missing}")
    dropped = {k.split(".")[0] for k in state if k not in expected}
    if dropped != PRETRAINING_ONLY_TOPS:
        absent = sorted(PRETRAINING_ONLY_TOPS - dropped)
        raise ExtractorError(f"wavesfm checkpoint: missing pretraining-only keys {absent}")
    if not torch.equal(state["vis_pos_embed"], model.get_buffer("vis_pos_embed")):
        raise ExtractorError("wavesfm checkpoint: vis_pos_embed differs from the model's")
    kept = {k: v for k, v in state.items() if k in expected}
    model.head = torch.nn.Identity()
    model.load_state_dict(kept, strict=True, assign=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def window_image(window: np.ndarray) -> torch.Tensor:
    """complex `(antennas, packets, subcarriers)` -> float32 `(1, 224, 224)`, z-scored."""
    amplitude = np.abs(window).astype(np.float32).mean(axis=0).T  # (subcarriers, packets)
    image = torch.from_numpy(np.ascontiguousarray(amplitude))[None, None]  # CPU, any device
    image = F.interpolate(
        image, size=(IMG_SIZE, IMG_SIZE), mode="bicubic", antialias=True, align_corners=False
    )[0]
    mean, std = image.mean(), image.std(correction=0)
    # Resizing a constant image leaves float32 rounding noise (~1e-7 relative); z-scoring it
    # would blow that up, so a (near-)constant window maps to zeros.
    if std <= CONSTANT_RTOL * mean.abs() or std == 0:
        return torch.zeros_like(image)
    return (image - mean) / std


def _validate(windows: Any) -> list[np.ndarray]:
    if isinstance(windows, np.ndarray) or not isinstance(windows, Sequence) or not windows:
        raise ExtractorError("wavesfm expects a non-empty sequence of windows")
    checked = []
    for i, csi in enumerate(windows):
        if not isinstance(csi, np.ndarray):
            raise ExtractorError(f"wavesfm window {i}: expects a numpy array")
        if csi.ndim != 3:
            raise ExtractorError(
                f"wavesfm window {i}: expects (antennas, packets, subcarriers), got {csi.shape}"
            )
        if not np.iscomplexobj(csi):
            raise ExtractorError(f"wavesfm window {i}: expects complex CSI, got {csi.dtype}")
        n_antennas, n_packets, n_subcarriers = csi.shape
        if n_antennas == 0 or n_subcarriers == 0:
            raise ExtractorError(f"wavesfm window {i}: empty shape {csi.shape}")
        if n_packets < MIN_WINDOW_LEN:
            raise ExtractorError(
                f"wavesfm window {i}: {n_packets} packets < min_window_len {MIN_WINDOW_LEN}"
            )
        if not np.isfinite(csi).all():
            raise ExtractorError(f"wavesfm window {i}: non-finite CSI")
        checked.append(csi)
    return checked


@register("extractor", "wavesfm")
class WavesFM:
    VERSION = 1
    granularity = "per_window"
    requires = {"phase": False, "n_antennas": "any"}
    min_window_len = MIN_WINDOW_LEN
    # A torch model must not be forked into worker processes (unsafe after torch/MPS init,
    # and each child would reload the weights): the runner extracts in-process.
    parallel_extraction = False
    VENDOR_HASH = vendor_hash()
    WEIGHTS_REVISION = REVISION

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")

        embedding: Literal["cls", "patch_mean"] = "cls"
        batch_size: int = Field(default=64, ge=1, json_schema_extra={"affects_result": False})

    def __init__(self, params: "WavesFM.Params | None" = None) -> None:
        self.params = params or self.Params()
        self._model: torch.nn.Module | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"wavesfm.{self.params.embedding}.{i}" for i in range(D_MODEL))

    def _get_model(self) -> torch.nn.Module:
        """The frozen model on the runner's device (`torch.get_default_device()`)."""
        device = torch.get_default_device()
        if self._model is None:
            self._model = load_model().to(device)
        elif next(self._model.parameters()).device != device:
            self._model = self._model.to(device)
        return self._model

    def _embed(self, model: Any, images: torch.Tensor) -> np.ndarray:
        device = next(model.parameters()).device
        tokens, mask = model._tokens_from_vision(images.to(device))
        encoded, _ = model.forward_features(tokens, mask)
        if self.params.embedding == "cls":
            pooled = encoded[:, 0]
        else:
            pooled = encoded[:, 1:].mean(dim=1)
        # Copy: on CPU, `pooled` is a view that would keep the whole batch's encoder output
        # `(batch, 197, 256)` alive for as long as the returned rows live.
        return np.array(pooled.cpu().numpy(), dtype=np.float32, copy=True)

    def extract(self, window_slices: Sequence[np.ndarray]) -> FeatureMatrix:
        windows = _validate(window_slices)
        model = self._get_model()
        size = self.params.batch_size
        rows = []
        with torch.inference_mode():
            for start in range(0, len(windows), size):
                images = torch.stack([window_image(w) for w in windows[start : start + size]])
                rows.append(self._embed(model, images))
        values = np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float32)
        if not np.isfinite(values).all():
            raise ExtractorError("wavesfm produced non-finite features")
        return FeatureMatrix(values=values, feature_names=self.feature_names)
