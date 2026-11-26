# Vendored WavesFM model code

- Repository: https://github.com/AhmedTarek62/wavesfm
- Commit (full sha): `0279d3b11afd7691f2565a8361a5d0d60b3ae363`
- Weights: https://huggingface.co/ahmedaboulfo/wavesfm, file `wavesfm-v1p0.pth` at revision
  `6a63011e7cbc4ea05ec664d02643e7330c9cc503`, fetched at run time by the adapter with
  `huggingface_hub` into `.cache/weights/` (not vendored).

## Files

| File | Upstream source | Local edits |
|------|-----------------|-------------|
| `models_vit.py` | `models_vit.py` (upstream sha256 `c364e3fde92162bf7d242f9dbd88995cd8e17845761ef714751131ece0266066`) | one line: `from pos_embed import ...` → `from .pos_embed import ...` (relative import inside this package). Local sha256 `b2c0bcd81c39f64df895e9e31f35c43968fd845cabb18534462a302fd70818b1` |
| `pos_embed.py` | `pos_embed.py` | none (byte-for-byte copy, sha256 `59220f8bbc48e959cdb4d8a1df3f1d6459190800b69e656d79049baa2baf3d74`) |
| `__init__.py` | — | new, empty |
| `SOURCE.md` | — | new, this file |
| `LICENSE-MAE` | `LICENSE` of https://github.com/facebookresearch/mae @ `efb2a8062c206524e35e47d04501ed4f544c0ae8` | none (byte-for-byte copy, sha256 `ffe3b1e0b58c1f1250ce48f84d8c37328f9a1ff59bb77b63bc97480cf2778b64`); not in `VENDOR_FILES`, so it does not enter `VENDOR_HASH` |

## Licenses

- `pos_embed.py` is Meta's MAE `util/pos_embed.py` (its header points to the MAE repository's
  LICENSE): **CC BY-NC 4.0**, text in `LICENSE-MAE`. Non-commercial use only.
- `models_vit.py`: the WavesFM repository has **no license file** at the pinned commit and its
  README states none (checked 2026-11-26), so no license is granted for this code.
- Weights `wavesfm-v1p0.pth`: **Apache-2.0** per the Hugging Face model card at the pinned
  revision. Not vendored (downloaded at run time).

`models_vit.py` imports the private `timm.models._manipulate`, so timm is pinned exactly
(`timm==1.0.30`). Nothing else from the repository (training, data, LoRA, hub helpers) is
vendored; the adapter never calls upstream `hub.from_pretrained`.

## Constructor arguments

The adapter builds `vit_multi_small(...)` (embed_dim 256, depth 8, 8 heads, mlp_ratio 4) with:

| Argument | Value |
|----------|-------|
| `modality` | `"vision"` |
| `num_outputs` | 1 (the head is replaced by `nn.Identity` after loading; never used) |
| `global_pool` | `"token"` |
| `vis_img_size` | 224 |
| `vis_patch` | 16 |
| `vis_in_chans` | 1 (pretrained; no channel adapter) |
| `iq_segment_len` | 16 (required by `vit_multi_small`; the IQ branch is not built for `vision`) |
| `use_conditional_ln` | True (`mod_ln_scale.vision` / `mod_ln_bias.vision` applied) |

## Checkpoint loading

`wavesfm-v1p0.pth` holds the full masked-autoencoder pretraining state under `"model"`. The
adapter remaps `vis_patch_embed.0.*` → `vis_patch_embed.*` and drops the pretraining-only keys
(MAE decoder: `decoder_*`, `mask_token`, `vis_dec_pos_embed`, `vis_decoder_pred.*`; IQ branch:
`iq_*`; and `vis_pos_embed`, which the model recomputes as a non-persistent buffer and which
equals the checkpoint copy exactly). The remaining keys load with only `head.*` missing.
