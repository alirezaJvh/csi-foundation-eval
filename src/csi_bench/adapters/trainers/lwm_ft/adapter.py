"""LWM v1.1 fine-tuned end to end with an MLP head (Story 8.1, AD-19).

Per window `(antennas, packets, subcarriers)`: each packet is tokenised as in the frozen `lwm`
extractor (4x4 complex patches by the vendored numpy `patch_maker`, CLS token prepended), the
backbone's CLS outputs of the window's packets are pooled to `[mean | std]` (std with ddof=0,
as the `mean_std` pooler) and an MLP head `256 -> hidden -> classes` classifies them. The head
standardises its input with a `BatchNorm1d` first, as the sklearn heads scale theirs: the pooled
LWM features vary across windows by about 1e-4 around offsets of about 0.05, which an unscaled
MLP cannot separate.

`train_layers: last_2` (or `last_4`) trains the last two (four) encoder layers and the head (the
embedding and the other layers stay frozen and run without gradients); `all` trains the
embedding, every encoder layer and the head. The pretraining head (`linear`, `norm`, `decoder`)
is never used. AdamW (backbone and head learning rates apart), at most `max_epochs` epochs,
early stopping on val macro-F1 with `patience`; the best-val epoch's weights are restored.

This adapter keeps its own byte-identical copy of the `lwm` extractor's `_vendor/` (adapters
never import each other), so `VENDOR_HASH` is the same. Device: the runner's default torch
device. Seeds: the runner seeds the global RNGs (dropout); `seed` drives the shuffling and the
head initialisation through this adapter's own `torch.Generator`.
"""

import hashlib
import math
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat
from sklearn.metrics import f1_score
from torch import nn

from csi_bench.adapters.trainers.lwm_ft._vendor.lwm_model import lwm
from csi_bench.adapters.trainers.lwm_ft._vendor.patch_maker import patch_maker
from csi_bench.core.errors import DataError
from csi_bench.core.registry import register

VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
VENDOR_FILES = ("SOURCE.md", "__init__.py", "lwm_model.py", "patch_maker.py")
REPO_ID = "wi-lab/lwm-v1.1"
WEIGHTS_FILE = "models/model.pth"
WEIGHTS_CACHE = ".cache/weights"
REVISION = "1b68512dbe97de56841301206eacb780fcd76011"
PATCH_ROWS = PATCH_COLS = 4
ELEMENT_LENGTH = PATCH_ROWS * PATCH_COLS * 2  # 32: real and imaginary parts
D_MODEL = 128
MAX_LEN = 513  # positional table size, CLS included
MAX_ANTENNAS = PATCH_ROWS
CLS_VALUE = 0.2  # upstream `tokenizer`: '[CLS]': 0.2 * np.ones(patch_size)
TRAINED_LAST = {"last_2": 2, "last_4": 4}  # encoder layers trained per `train_layers`
HEAD_DROPOUT = 0.1  # as the backbone's own dropout
VAR_FLOOR = 1e-12  # keeps the std's gradient finite when a window's CLS rows are equal
PRETRAINING_HEAD = ("linear.", "norm.", "decoder.", "decoder_bias")
WEIGHT_DECAY = 0.01  # AdamW's default, stated explicitly


def vendor_hash() -> str:
    """sha256 over the vendored files (name and bytes, in a fixed order)."""
    digest = hashlib.sha256()
    for name in VENDOR_FILES:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((VENDOR_DIR / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def strip_module_prefix(state: dict[str, Any]) -> dict[str, Any]:
    """Drop the `module.` prefix that `nn.DataParallel` adds to checkpoint keys."""
    return {k.removeprefix("module."): v for k, v in state.items()}


def load_backbone(weights_path: str | Path | None = None) -> nn.Module:
    """`lwm()` with its defaults and the pinned weights, loaded strictly, on the CPU.

    Built on the meta device and assigned from the checkpoint, so construction never draws from
    the global torch RNG. Unlike the frozen extractor it is left trainable (no `eval()`).
    """
    if weights_path is None:
        weights_path = hf_hub_download(
            REPO_ID, WEIGHTS_FILE, revision=REVISION, cache_dir=WEIGHTS_CACHE
        )
    state = torch.load(weights_path, map_location="cpu")
    with torch.device("meta"):
        model = lwm()
    model.load_state_dict(strip_module_prefix(state), strict=True, assign=True)
    return model


def _validate(windows: Sequence[np.ndarray], labels: np.ndarray, part: str) -> None:
    if len(windows) == 0:
        raise DataError(f"lwm_ft: no {part} windows")
    if len(windows) != len(labels):
        raise DataError(f"lwm_ft: {len(windows)} {part} windows for {len(labels)} labels")
    shape = windows[0].shape
    if len(shape) != 3:
        raise DataError(f"lwm_ft expects (antennas, packets, subcarriers), got {shape}")
    n_antennas, _, n_subcarriers = shape
    if not 1 <= n_antennas <= MAX_ANTENNAS:
        raise DataError(f"lwm_ft takes 1-{MAX_ANTENNAS} antennas, got {n_antennas}")
    if not 1 <= -(-n_subcarriers // PATCH_COLS) <= MAX_LEN - 1:
        raise DataError(f"lwm_ft: {n_subcarriers} subcarriers give too many patches")
    for w in windows:
        if w.shape != shape:
            raise DataError(f"lwm_ft: {part} windows differ in shape ({w.shape}, {shape})")
        if not np.iscomplexobj(w):
            raise DataError(f"lwm_ft expects complex CSI, got dtype {w.dtype}")
        if not np.isfinite(w).all():
            raise DataError("lwm_ft received non-finite CSI")


def tokens(windows: Sequence[np.ndarray]) -> np.ndarray:
    """B windows `(antennas, W, subcarriers)` -> float32 tokens `(B·W, P+1, 32)`, window-major."""
    batch = np.stack([np.asarray(w, dtype=np.complex64) for w in windows])  # (B, A, W, S)
    n, n_antennas, window_len, n_subcarriers = batch.shape
    packets = batch.transpose(0, 2, 1, 3).reshape(n * window_len, n_antennas, n_subcarriers)
    patches = patch_maker(packets[:, None], PATCH_ROWS, PATCH_COLS)
    cls = np.full((len(patches), 1, ELEMENT_LENGTH), CLS_VALUE, dtype=np.float32)
    return np.concatenate([cls, patches.astype(np.float32, copy=False)], axis=1)


def pool_mean_std(cls: torch.Tensor, n_windows: int) -> torch.Tensor:
    """CLS rows `(B·W, D)` -> `(B, 2D)` `[mean | std(ddof=0)]` over each window's W packets."""
    rows = cls.reshape(n_windows, -1, cls.shape[-1])
    mean = rows.mean(dim=1)
    var = ((rows - mean[:, None]) ** 2).mean(dim=1)
    return torch.cat([mean, torch.sqrt(var.clamp_min(VAR_FLOOR))], dim=1)


class _Net(nn.Module):
    """Backbone -> CLS -> mean/std over the window -> MLP head."""

    backbone: nn.Module
    head: nn.Module

    def __init__(self, backbone: nn.Module, head: nn.Module, n_frozen: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.n_frozen = n_frozen  # leading encoder layers (and the embedding) kept frozen

    def train(self, mode: bool = True) -> "_Net":
        """Train mode, except the frozen embedding and layers stay in eval (no dropout)."""
        super().train(mode)
        if mode and self.n_frozen:
            backbone: Any = self.backbone
            backbone.embedding.eval()
            for layer in backbone.layers[: self.n_frozen]:
                layer.eval()
        return self

    def forward(self, token_batch: torch.Tensor, n_windows: int) -> torch.Tensor:
        backbone: Any = self.backbone
        frozen = torch.no_grad() if self.n_frozen else nullcontext()
        with frozen:
            out = backbone.embedding(token_batch)
            for layer in backbone.layers[: self.n_frozen]:
                out, _ = layer(out)
        for layer in backbone.layers[self.n_frozen :]:
            out, _ = layer(out)
        return self.head(pool_mean_std(out[:, 0], n_windows))


def _make_head(n_in: int, hidden: int, n_classes: int, generator: torch.Generator) -> nn.Module:
    """MLP head initialised from `generator` (PyTorch's default uniform bounds), on the CPU."""
    with torch.device("cpu"):
        head = nn.Sequential(
            nn.BatchNorm1d(n_in),
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(hidden, n_classes),
        )
    with torch.no_grad():
        for layer in head:
            if isinstance(layer, nn.Linear):
                bound = 1 / math.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
    return head


def set_trainable(backbone: nn.Module, train_layers: str) -> int:
    """Set `requires_grad` per `train_layers`; return how many leading layers stay frozen."""
    layers: Any = backbone.layers
    n_frozen = len(layers) - TRAINED_LAST[train_layers] if train_layers in TRAINED_LAST else 0
    for name, param in backbone.named_parameters():
        if name.startswith(PRETRAINING_HEAD):
            trainable = False
        elif name.startswith("layers."):
            trainable = int(name.split(".")[1]) >= n_frozen
        else:  # the embedding
            trainable = n_frozen == 0
        param.requires_grad_(trainable)
    return n_frozen


def batch_bounds(n: int, batch_size: int) -> list[tuple[int, int]]:
    """`[start, stop)` training batches; a last batch of one row joins the one before it
    (batch norm needs at least two rows in train mode)."""
    bounds = [(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] == 1:
        bounds[-2:] = [(bounds[-2][0], n)]
    return bounds


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Over the classes present, as the head search scores val (`core/head_search.py`)."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _snapshot(net: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def _predict_indices(net: nn.Module, windows: Sequence[np.ndarray], batch_size: int) -> np.ndarray:
    device = next(net.parameters()).device
    net.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            part = windows[start : start + batch_size]
            logits = net(torch.from_numpy(tokens(part)).to(device), len(part))
            out.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.int64)


class FineTuned:
    """The fitted model a `LwmFt.fit` returns (the `TrainedModel` port)."""

    def __init__(
        self,
        net: _Net,
        classes: np.ndarray,
        batch_size: int,
        val_score: float,
        provenance: dict,
    ) -> None:
        self.net = net
        self.classes = classes
        self.batch_size = batch_size
        self.val_score = val_score
        self.provenance = provenance

    def predict(self, windows: Sequence[np.ndarray]) -> np.ndarray:
        if len(windows) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        return self.classes[_predict_indices(self.net, windows, self.batch_size)]

    def save(self, path: str) -> None:
        state = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        torch.save({"state_dict": state, "classes": self.classes.tolist()}, path)


@register("trainer", "lwm_ft")
class LwmFt:
    VERSION = 1
    min_window_len = 2  # the std of one packet is always 0
    VENDOR_HASH = vendor_hash()
    WEIGHTS_REVISION = REVISION

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")

        train_layers: Literal["last_2", "last_4", "all"]
        max_epochs: int = Field(default=20, ge=1)
        patience: int = Field(default=5, ge=1)
        lr_backbone: PositiveFloat = 1e-4
        lr_head: PositiveFloat = 1e-3
        hidden: int = Field(default=256, ge=1)
        # affects results (BatchNorm statistics, steps per epoch); >= 2 for BatchNorm
        batch_size: int = Field(default=32, ge=2)

    def __init__(self, params: "LwmFt.Params") -> None:
        self.params = params

    def fit(
        self,
        train_windows: Sequence[np.ndarray],
        train_y: np.ndarray,
        val_windows: Sequence[np.ndarray],
        val_y: np.ndarray,
        seed: int,
    ) -> FineTuned:
        began = time.monotonic()
        p = self.params
        _validate(train_windows, train_y, "train")
        _validate(val_windows, val_y, "val")
        if len(train_windows) < 2:
            raise DataError("lwm_ft needs at least 2 train windows (batch norm)")
        classes = np.unique(np.concatenate([np.asarray(train_y), np.asarray(val_y)]))
        y_train = np.searchsorted(classes, train_y).astype(np.int64)
        y_val = np.searchsorted(classes, val_y).astype(np.int64)
        device = torch.get_default_device()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        backbone = load_backbone()
        n_frozen = set_trainable(backbone, p.train_layers)
        head = _make_head(2 * D_MODEL, p.hidden, len(classes), generator)
        net = _Net(backbone, head, n_frozen).to(device)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [q for q in backbone.parameters() if q.requires_grad],
                    "lr": p.lr_backbone,
                },
                {"params": list(head.parameters()), "lr": p.lr_head},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        targets = torch.from_numpy(y_train).to(device)

        best_score, best_epoch, stale = -1.0, 0, 0
        best_state = _snapshot(net)
        history: list[float] = []
        epoch_seconds: list[float] = []
        for epoch in range(1, p.max_epochs + 1):
            started = time.monotonic()
            net.train()  # `_Net.train` keeps the frozen part in eval
            order = torch.randperm(len(train_windows), generator=generator, device="cpu")
            for start, stop in batch_bounds(len(order), p.batch_size):
                rows = order[start:stop].tolist()
                batch = torch.from_numpy(tokens([train_windows[i] for i in rows])).to(device)
                loss = F.cross_entropy(net(batch, len(rows)), targets[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            score = _macro_f1(y_val, _predict_indices(net, val_windows, p.batch_size))
            history.append(score)
            epoch_seconds.append(time.monotonic() - started)
            if score > best_score:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = _snapshot(net)
            else:
                stale += 1
                if stale >= p.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        provenance = {
            "train_layers": p.train_layers,
            "trainable_params": sum(q.numel() for q in net.parameters() if q.requires_grad),
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "val_macro_f1_per_epoch": history,
            "epoch_seconds": epoch_seconds,
            "total_seconds": time.monotonic() - began,
            "device": str(device),
            "batch_size": p.batch_size,
            "weight_decay": WEIGHT_DECAY,
            "n_train_windows": len(train_windows),
            "n_val_windows": len(val_windows),
        }
        return FineTuned(net, classes, p.batch_size, best_score, provenance)
