# D2 — Foundation / pretrained models for Wi-Fi sensing — Round 1 digest

Accessed: 2026-11-25 (all sources). Evidence = only pages fetched this run. "Abstract-only" marks claims taken from an arXiv abstract page rather than full text.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Confidence | Class |
|---|---|---|---|---|---|---|
| C1 | WavesFM: ViT MAE encoder (12 blocks, dim 512, ~38M params), 224x224 input, 16x16 patches, mask 0.75; pretrained only on real data (~4,648 samples: 3,332 RF spectrograms + 840 WiFi CSI + 476 5G CSI). | https://arxiv.org/html/2504.14100 | arXiv preprint (states "submitted to IEEE") | 2025-04-18 | high | model-fact |
| C2 | WavesFM WiFi HAR (EfficientFi CSI, 6 classes, 114 subcarriers x 3 antennas): Table III mean per-class accuracy — ViT-WiFi pretrain 96.16±0.60 (20 epochs to converge), ViT-All (fully frozen backbone, head only) 95.67±1.93, ViT-RFS 89.29±5.00, ViT-5G 79.33±5.86, **from-scratch ViT-SL 98.32±0.92 (best)**. Split protocol not stated; no cross-environment result. Pretraining mainly buys ~5x faster convergence, not accuracy. | https://arxiv.org/html/2504.14100 | arXiv preprint | 2025-04-18 | high | benchmark-result |
| C3 | WavesFM: LoRA comparison reported only for RF signal classification (Figs 8–9), not for HAR; paper notes domain-irrelevant pretraining can cause negative transfer (cf. ViT-5G 79.3%). No code/weights link in paper. | https://arxiv.org/html/2504.14100 | arXiv preprint | 2025 | high | model-fact |
| C4 | arXiv 2602.11200 is titled "AmbientFM: A Foundation Model for Ambient Sensing" in v2 (earlier listing title "AM-FM: A Foundation Model for Ambient Intelligence Through WiFi"); abstract page says "Accepted at NeurIPS 2026". Pretrained on 9.2M unlabeled real CSI samples, 439 days, 20 device types/33 devices, 8 chipset families, 11 homes (~20 TB). | https://arxiv.org/html/2602.11200v2 | arXiv (claims NeurIPS 2026 acceptance) | v1 2026-02-04, v2 2026-10-25 | high | model-fact |
| C5 | AmbientFM: Transformer 6 layers, dim 256 + adaptive frequency aggregation; Small 2M / Base 5M / Large 12M; input CSI amplitude 500x112 (5 s @100 Hz); objectives contrastive + masked reconstruction + ACF prediction. | https://arxiv.org/html/2602.11200v2 | arXiv / NeurIPS 2026 | 2026 | high | model-fact |
| C6 | AmbientFM HAR (CSI-Bench) Table 2 AUROC: bottleneck adaptation (frozen encoder + adapters, 2.37M trainable) 0.923; temporal probe (frozen + 1-layer LSTM) 0.915; supervised from scratch same arch 0.527. Base 0.923 vs Small 0.840. No LoRA / full fine-tune reported. | https://arxiv.org/html/2602.11200v2 | arXiv / NeurIPS 2026 | 2026 | high | benchmark-result |
| C7 | AmbientFM cross-user/device/environment (CSI-Bench protocols, App. E.9): 20-shot HAR AUROC 0.704–0.808 (appendix not fully read; per-split numbers unverified). | https://arxiv.org/html/2602.11200v2 | arXiv / NeurIPS 2026 | 2026 | medium | benchmark-result |
| C8 | AmbientFM checkpoints available only on request/approval; pretraining corpus not releasable; project page https://ai-sensing.github.io/ambient-fm/. Does not compare to LWM or WavesFM. | https://arxiv.org/html/2602.11200v2 | arXiv | 2026 | high | model-fact |
| C9 | CSI-JEPA: JEPA ViT encoder (6 blocks, dim 256), pretrained on ~151K unlabeled CSI windows from CSI-Bench training splits; amplitude 1x232x500; channel-variation-aware block masking; encoder frozen + linear/MLP heads. | https://arxiv.org/html/2605.14171v2 | arXiv preprint (no venue) | v1 2026-05-13, v2 2026-11-04 | high | model-fact |
| C10 | CSI-JEPA cross-dataset to MM-Fi with frozen encoder (Table 5): Bow-vs-Jump MLP head 56.67→79.58 (+22.92 pp); Motion Intensity linear 50.10→70.59. Table 6: CSI-Bench HAR MLP-head acc 79.74 (channel-aware masking) vs 76.35 (temporal-spectral). Outperforms a CSI-MAE baseline on most tasks (figure only). No LWM/WavesFM comparison; no code link seen. | https://arxiv.org/html/2605.14171v2 | arXiv preprint | 2026 | high | benchmark-result |
| C11 | "Scale What Counts, Mask What Matters" (UNSW): MAE-ViT-S (~15M) pretrained on 1,320,892 real CSI samples from 14 public datasets, amplitude only, 600x90 input, mask 80%. | https://arxiv.org/html/2511.18792 | arXiv preprint | 2025-11-24 | high | model-fact |
| C12 | Same paper, Table 2 in-domain acc (supervised / linear probe / full FT): WiMANS 47.8/28.3/42.5; XRF55 76.4/70.9/77.6; Widar3.0 91.5/83.2/91.5; GaitID 96.2/95.2/98.6. Pretraining does not beat supervised in-domain. | https://arxiv.org/html/2511.18792 | arXiv preprint | 2025 | high | benchmark-result |
| C13 | Same paper, Table 3 cross-environment acc (supervised → FT; LP): WiMANS 37.7→47.3 (LP 21.0); XRF55 6.8→19.8 (LP 13.2); Widar3.0 33.5→41.2 (LP 29.3); GaitID 50.4→66.1 (LP 51.1). Cross-subject gains +6.3 to +12.8. **Frozen linear probing is weak cross-domain; full fine-tuning required.** Cross-env harder than cross-subject. | https://arxiv.org/html/2511.18792 | arXiv preprint | 2025 | high | benchmark-result |
| C14 | Same paper: cross-domain accuracy scales log-linearly with pretraining data; model size saturates before ViT-Base (+0.4/+0.9 pts) → data diversity is the bottleneck; cross-band (5→2.4 GHz) cross-env gain ≈ 0 (17.4→17.7); authors attribute residual gap to environment variation and discarded phase. "Zero-shot" in title is actually fine-tuning on target training set. LWM only cited, not compared. | https://arxiv.org/html/2511.18792 | arXiv preprint | 2025 | high | method |
| C15 | arXiv 2607.09727 is titled "The Universal Language of CSI: Unifying Wireless Sensing Across Devices and Environments" (Chen, Ou, Zhu), code at github.com/cjychenjiayi/WiLLM; adapters → shared self-supervised Transformer; claims generalization to new environments but abstract gives no numbers. | https://arxiv.org/abs/2607.09727 | arXiv preprint | 2026-06-30 | medium (abstract-only) | model-fact |
| C16 | WirelessGPT: ~80M-param Transformer (79.6M backbone), pretrained by masked-patch reconstruction on **simulated** channels (Traciverse/Sionna 300 GB, SionnaRT, DeepMIMO). HAR on NTU-Fi HAR (800/200/200): frozen representation + ResCNN 98.1% vs raw-data ResCNN 96.5% (Table V); 210.39G→1.42 GFLOPs. No cross-environment test; no code/weights link. | https://arxiv.org/html/2502.06877 | arXiv preprint | 2025-02-08 | high | benchmark-result |
| C17 | LWM v1: ~600K-param Transformer (12 layers, dim 64), pretrained via masked channel modeling on ~1M **synthetic** DeepMIMO channels (32x32 complex, 15 scenarios); evaluated only on beam prediction and LoS/NLoS — **no sensing/HAR/WiFi CSI evaluation**. Frozen LoS/NLoS: +0.31 F1 over raw at 6 samples; fine-tuning last 3 layers → F1≈1.0. Weights on HuggingFace (wi-lab). Part accepted at IEEE ICMLCN 2025. | https://arxiv.org/html/2411.08872v2 | arXiv; partly IEEE ICMLCN 2025 | 2025-04-07 (v2) | high | model-fact |
| C18 | LVM4CSI: frozen ImageNet CNNs (ConvNeXt, ResNet50, VGG19, MobileNetV3) on CSI-amplitude images (224x224), only a dense head trained; HAR (Yousefi 2017 Intel-5300, 7 classes, 3,977/996 split) Table II: ConvNeXt-XLarge 95.8%, ConvNeXt-Tiny 94.0%, ResNet50 93.0% vs scratch ResNet50 94.0%, Recurrent ConFormer 96.2%. No cross-domain test; no code. ViT not tested. | https://arxiv.org/html/2507.05121v1 | arXiv preprint | 2025-07-07 | high | benchmark-result |
| C19 | Search snippets suggest no paper benchmarks MOMENT/Mantis/Chronos on WiFi CSI HAR (absence not verified). | WebSearch results | — | — | low | method |

## 2. Model table

| Model | Params | Pretraining data | Input | WiFi HAR protocol | Frozen / FT / LoRA | In-domain | Cross-domain | Weights public |
|---|---|---|---|---|---|---|---|---|
| WavesFM (2504.14100) | ~38M enc (ViT) | ~4.6K real samples (RF spectrograms, WiFi CSI, 5G CSI) | 224x224 image-like grid | EfficientFi/NTU-Fi-like 6-class CSI; split not stated | frozen (ViT-All) and fine-tuned; LoRA only for RF classif. | 96.16 (pretrained) / 95.67 (frozen) vs 98.32 scratch (Tab III) | not reported | not stated in paper |
| AmbientFM / AM-FM (2602.11200) | 2M/5M/12M | 9.2M real unlabeled CSI, 11 homes, 33 devices | CSI amplitude 500x112 | CSI-Bench HAR | frozen + temporal probe; frozen + bottleneck adapters | AUROC 0.923 (BA), 0.915 (TP) vs 0.527 scratch (Tab 2) | 20-shot cross-user/device/env HAR AUROC 0.704–0.808 (App. E.9) | on request only |
| CSI-JEPA (2605.14171) | ~6-block ViT dim 256 (count not stated) | ~151K CSI-Bench windows (real) | amplitude 232x500 | CSI-Bench HAR (6 cl.) | frozen + linear/MLP head | HAR 79.74 acc (MLP, Tab 6) | MM-Fi cross-dataset frozen: +15.7 to +22.9 pp (Tab 5) | not seen |
| MAE-ViT (2511.18792) | 3M–304M (default 15M) | 1.32M real samples, 14 datasets | amplitude 600x90 | WiMANS, XRF55, Widar3.0, GaitID; cross-subject/env | LP and full FT | see C12 (Tab 2) | cross-env FT 47.3/19.8/41.2/66.1 (Tab 3) | not seen |
| Universal Language of CSI ("WiLLM", 2607.09727) | not stated | heterogeneous real CSI datasets | adapters → shared tokens | not stated (abstract) | not stated | not stated | claims strong new-env generalization | code GitHub; weights not stated |
| WirelessGPT (2502.06877) | ~80M | simulated (Sionna/DeepMIMO, 300 GB) | channel patches | NTU-Fi HAR 800/200/200 | frozen rep + ResCNN | 98.1% vs 96.5% raw (Tab V) | not reported | not linked |
| LWM v1 (2411.08872) | ~600K | ~1M synthetic DeepMIMO channels | 32x32 complex → 128 patches | none (no HAR eval) | frozen emb; FT last 3 layers | n/a | n/a | yes, HF wi-lab |
| LVM4CSI (2507.05121) | ConvNeXt etc., frozen | ImageNet | CSI amplitude as 224x224 RGB | Yousefi 2017, 7 classes | frozen + dense head | 95.8% ConvNeXt-XL (Tab II) | not reported | no code |

## 3. Paper list

1. Aboulfotouh, Mohammed, Abou-Zeid. "6G WavesFM: A Foundation Model for Sensing, Communication, and Localization." arXiv 2025. Preprint. https://arxiv.org/abs/2504.14100 — code/weights: not stated.
2. Zhu, Hu, Jayaweera, Gao, Wang, Zhang, Wang, Wu, Liu. "AmbientFM: A Foundation Model for Ambient Sensing" (earlier "AM-FM ..."). arXiv 2026; states accepted at NeurIPS 2026 (proceedings not verified). https://arxiv.org/abs/2602.11200 — weights on request.
3. Luo, Li, Liu. "CSI-JEPA: Towards Foundation Representations for Ubiquitous Wi-Fi Sensing with Minimal Supervision." arXiv 2026. Preprint. https://arxiv.org/abs/2605.14171 — code not seen.
4. Jiang, Yan, Wang, Chou, Hu. "Scale What Counts, Mask What Matters: Evaluating Foundation Models for Zero-Shot Cross-Domain Wi-Fi Sensing." arXiv 2025. Preprint. https://arxiv.org/abs/2511.18792 — code not seen.
5. Chen, Ou, Zhu. "The Universal Language of CSI: Unifying Wireless Sensing Across Devices and Environments." arXiv 2026. Preprint. https://arxiv.org/abs/2607.09727 — code https://github.com/cjychenjiayi/WiLLM.
6. Yang, Zhang, Zheng, Shi, Jing, Huang, Li. "WirelessGPT: A Generative Pre-trained Multi-task Learning Framework for Wireless Communication." arXiv 2025. Preprint. https://arxiv.org/abs/2502.06877 — none linked.
7. Alikhani, Charan, Alkhateeb. "Large Wireless Model (LWM): A Foundation Model for Wireless Channels." arXiv 2024/2025; part in IEEE ICMLCN 2025 (peer-reviewed portion). https://arxiv.org/abs/2411.08872 — weights https://huggingface.co/wi-lab/lwm.
8. Guo, Jiang, Wen, Jin, Zhang. "LVM4CSI: Enabling Direct Application of Pre-Trained Large Vision Models for Wireless Channel Tasks." arXiv 2025. Preprint. https://arxiv.org/abs/2507.05121 — no code.

## 4. Leads not chased (Round 1)
- LWM-Temporal (arXiv 2603.10024), "Synergizing Wireless FMs and LLMs" multi-task ExtLWM (arXiv 2610.34285), FSU poster using LWM (cre.fsu.edu) — possible LWM-for-sensing uses.
- Xu & Wang SSL-for-CSI-HAR systematic study (ar5iv 2308.02412); CIG-MAE (2512.04723); ContraWiMAE (2505.09160); WiFi-JEPA (2607.11064); CM-MAE (2608.15972).
- AmbientFM Appendix E.2/E.9 (per-split cross-domain numbers) unread.
- MantisV2/Mantis+ report (claims HAR zero-shot SOTA, non-WiFi).

## 5. Looked for, not found (Round 1)
- Any LWM paper evaluating WiFi CSI HAR (original LWM has none).
- WavesFM cross-environment HAR, HAR split protocol, public weights.
- Time-series FMs (Mantis/MOMENT/Chronos) on WiFi CSI — not found in search.
