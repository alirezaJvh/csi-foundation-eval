"""Frozen Mantis-8M per-window features (Story 7.2).

Each window `(antennas, packets, subcarriers)` becomes a few univariate series: amplitude
averaged over the antennas, one series per subcarrier, then reduced to fewer channels by
`channel_adapter` (`none` keeps every subcarrier, `mean` averages them into one series, `rand`
is Mantis's own sparse random projection with a fixed seed, which depends only on the
subcarrier count). Each series is resized to Mantis's 512 steps and embedded on its own, as
upstream `MantisTrainer.transform` does; the per-channel embeddings are concatenated in channel
order. Mantis z-scores every series itself and encodes its mean and std, so no extra
normalization is applied. Every step is per window, so a window's features never depend on its
batch. The model runs on the runner's default torch device; features come back as CPU float32.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from mantis.adapters import MultichannelProjector
from mantis.architecture import MantisV1
from pydantic import BaseModel, ConfigDict, Field, model_validator
from safetensors.torch import load_file

from csi_bench.core.contracts import FeatureMatrix
from csi_bench.core.errors import ExtractorError
from csi_bench.core.registry import register

REPO_ID = "paris-noah/Mantis-8M"
WEIGHTS_FILE = "model.safetensors"
WEIGHTS_CACHE = ".cache/weights"
REVISION = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
SEQ_LEN = 512
D_MODEL = 256
MIN_WINDOW_LEN = 2
PROJECTION_SEED = 0
# The repository's config.json at REVISION.
MODEL_ARGS: dict[str, Any] = {
    "seq_len": SEQ_LEN,
    "hidden_dim": D_MODEL,
    "num_patches": 32,
    "scalar_scales": None,
    "hidden_dim_scalar_enc": 32,
    "epsilon_scalar_enc": 1.1,
    "transf_depth": 6,
    "transf_num_heads": 8,
    "transf_mlp_dim": 512,
    "transf_dim_head": 128,
    "transf_dropout": 0.1,
    "pre_training": False,
}
# Non-learned buffers the checkpoint does not carry; the constructor fills them with the
# default scalar scales [1e-4, ..., 1e4].
SCALE_BUFFERS = frozenset(
    {"tokgen_unit.scalar_encoders.0.scales", "tokgen_unit.scalar_encoders.1.scales"}
)
DEFAULT_SCALES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)
_TOKENS = {"cls": "cls_token", "mean": "mean_token"}


def build_model() -> MantisV1:
    """MantisV1 with the repository's arguments, on the meta device (no RNG draws)."""
    with torch.device("meta"):
        return MantisV1(device="meta", **MODEL_ARGS)


def load_model(weights_path: str | Path | None = None) -> MantisV1:
    """Load the pinned checkpoint strictly (only the scale buffers missing), frozen, eval."""
    if weights_path is None:
        weights_path = hf_hub_download(
            REPO_ID, WEIGHTS_FILE, revision=REVISION, cache_dir=WEIGHTS_CACHE
        )
    # The checkpoint uses the legacy `vit_unit.*` names. MantisV1's load hook would rename
    # them too; renaming here first lets the key sets below be compared exactly.
    state = {
        ("transf_unit." + k.removeprefix("vit_unit.")) if k.startswith("vit_unit.") else k: v
        for k, v in load_file(str(weights_path), device="cpu").items()
    }
    model = build_model()
    expected = set(model.state_dict())
    unexpected = sorted(set(state) - expected)
    missing = sorted(expected - set(state) - SCALE_BUFFERS)
    present_scales = sorted(SCALE_BUFFERS & set(state))
    if unexpected or missing or present_scales:
        raise ExtractorError(
            f"mantis checkpoint: unexpected {unexpected}, missing {missing}, "
            f"scale buffers present {present_scales}"
        )
    for key in SCALE_BUFFERS:
        state[key] = torch.tensor(DEFAULT_SCALES)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.to("cpu")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _projector(n_subcarriers: int, n_channels: int) -> MultichannelProjector:
    projector = MultichannelProjector(new_num_channels=n_channels, base_projector="rand")
    projector.base_projector_.set_params(random_state=PROJECTION_SEED)
    projector.fit(np.zeros((1, n_subcarriers, 1), dtype=np.float32))
    return projector


def window_series(
    window: np.ndarray,
    channel_adapter: str,
    n_channels: int,
    projector: MultichannelProjector | None = None,
) -> torch.Tensor:
    """complex `(antennas, packets, subcarriers)` -> float32 `(channels, 512)` on CPU."""
    series = np.abs(window).astype(np.float32).mean(axis=0).T  # (subcarriers, packets)
    if channel_adapter == "mean":
        series = series.mean(axis=0, keepdims=True)
    elif channel_adapter == "rand":
        if projector is None:
            projector = _projector(series.shape[0], n_channels)
        series = projector.transform(series[None])[0]
    tensor = torch.from_numpy(np.ascontiguousarray(series, dtype=np.float32))[None]
    return F.interpolate(tensor, size=SEQ_LEN, mode="linear", align_corners=False)[0]


def _validate(windows: Any, channel_adapter: str, n_channels: int) -> list[np.ndarray]:
    if isinstance(windows, np.ndarray) or not isinstance(windows, Sequence) or not windows:
        raise ExtractorError("mantis expects a non-empty sequence of windows")
    checked = []
    for i, csi in enumerate(windows):
        if not isinstance(csi, np.ndarray):
            raise ExtractorError(f"mantis window {i}: expects a numpy array")
        if csi.ndim != 3:
            raise ExtractorError(
                f"mantis window {i}: expects (antennas, packets, subcarriers), got {csi.shape}"
            )
        if not np.iscomplexobj(csi):
            raise ExtractorError(f"mantis window {i}: expects complex CSI, got {csi.dtype}")
        n_antennas, n_packets, n_subcarriers = csi.shape
        if n_antennas == 0 or n_subcarriers == 0:
            raise ExtractorError(f"mantis window {i}: empty shape {csi.shape}")
        if n_packets < MIN_WINDOW_LEN:
            raise ExtractorError(
                f"mantis window {i}: {n_packets} packets < min_window_len {MIN_WINDOW_LEN}"
            )
        if channel_adapter == "rand" and n_channels > n_subcarriers:
            raise ExtractorError(
                f"mantis window {i}: n_channels {n_channels} > {n_subcarriers} subcarriers"
            )
        if not np.isfinite(csi).all():
            raise ExtractorError(f"mantis window {i}: non-finite CSI")
        checked.append(csi)
    return checked


@register("extractor", "mantis")
class Mantis:
    VERSION = 1
    granularity = "per_window"
    requires = {"phase": False, "n_antennas": "any"}
    min_window_len = MIN_WINDOW_LEN
    # A torch model must not be forked into worker processes (unsafe after torch/MPS init,
    # and each child would reload the weights): the runner extracts in-process.
    parallel_extraction = False
    WEIGHTS_REVISION = REVISION

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")

        embedding: Literal["cls", "mean"] = "cls"
        channel_adapter: Literal["none", "mean", "rand"] = "rand"
        n_channels: int = Field(default=8, ge=1)
        # Univariate series per forward pass (a window gives one series per channel).
        batch_size: int = Field(default=256, ge=1, json_schema_extra={"affects_result": False})

        @model_validator(mode="after")
        def _n_channels_only_for_rand(self) -> "Mantis.Params":
            # n_channels enters the run_id; set where it is ignored, it would split ids of
            # identical extractions.
            if "n_channels" in self.model_fields_set and self.channel_adapter != "rand":
                raise ValueError(
                    f"n_channels applies only to channel_adapter 'rand', "
                    f"not {self.channel_adapter!r}"
                )
            return self

    def __init__(self, params: "Mantis.Params | None" = None) -> None:
        self.params = params or self.Params()
        self._model: MantisV1 | None = None
        self._projectors: dict[int, MultichannelProjector] = {}

    def _get_model(self) -> MantisV1:
        """The frozen model on the runner's device (`torch.get_default_device()`)."""
        device = torch.get_default_device()
        if self._model is None:
            self._model = load_model().to(device)
        elif next(self._model.parameters()).device != device:
            self._model = self._model.to(device)
        return self._model

    def _series(self, window: np.ndarray) -> torch.Tensor:
        p = self.params
        projector = None
        if p.channel_adapter == "rand":
            n_subcarriers = window.shape[2]
            if n_subcarriers not in self._projectors:
                self._projectors[n_subcarriers] = _projector(n_subcarriers, p.n_channels)
            projector = self._projectors[n_subcarriers]
        return window_series(window, p.channel_adapter, p.n_channels, projector)

    def _n_series(self, window: np.ndarray) -> int:
        adapter = self.params.channel_adapter
        if adapter == "none":
            return window.shape[2]
        return 1 if adapter == "mean" else self.params.n_channels

    def _embed(self, model: MantisV1, series: torch.Tensor) -> np.ndarray:
        """`(n, 1, 512)` series -> `(n, 256)` float32 rows that own their memory."""
        device = next(model.parameters()).device
        tokens = model.tokgen_unit(series.to(device))
        pooled = model.transf_unit(tokens, output_token=_TOKENS[self.params.embedding])
        return np.array(pooled.cpu().numpy(), dtype=np.float32, copy=True)

    def extract(self, window_slices: Sequence[np.ndarray]) -> FeatureMatrix:
        p = self.params
        windows = _validate(window_slices, p.channel_adapter, p.n_channels)
        n_channels = self._n_series(windows[0])
        if any(self._n_series(w) != n_channels for w in windows):
            raise ExtractorError("mantis windows give different channel counts")
        model = self._get_model()
        # Series are built one chunk of windows at a time, so the resized inputs of the whole
        # split are never held at once.
        per_chunk = max(1, p.batch_size // n_channels)
        rows = []
        with torch.inference_mode():
            for start in range(0, len(windows), per_chunk):
                chunk = windows[start : start + per_chunk]
                flat = torch.cat([self._series(w) for w in chunk])[:, None]  # window-major
                for first in range(0, len(flat), p.batch_size):
                    rows.append(self._embed(model, flat[first : first + p.batch_size]))
        values = np.concatenate(rows, axis=0).reshape(len(windows), n_channels * D_MODEL)
        values = np.ascontiguousarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ExtractorError("mantis produced non-finite features")
        names = tuple(
            f"mantis.{p.embedding}.c{c}.{i}" for c in range(n_channels) for i in range(D_MODEL)
        )
        return FeatureMatrix(values=values, feature_names=names)
