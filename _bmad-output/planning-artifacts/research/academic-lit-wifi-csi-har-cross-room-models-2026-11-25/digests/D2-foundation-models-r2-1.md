# D2 — Foundation / pretrained models for Wi-Fi sensing — Round 2 digest

Accessed: 2026-11-25. Builds on r1 (D2-foundation-models-r1-1.md). Evidence = pages fetched this run only.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Confidence | Class |
|---|---|---|---|---|---|---|
| R1 | AmbientFM HAR vs task-specific reference (App. E.2, Table 8): accuracy 0.800 (frozen encoder + bottleneck adapters) vs CSI-Bench reference 0.754. | https://arxiv.org/html/2602.11200v2 | arXiv; states accepted NeurIPS 2026 | 2026-10-25 (v2) | high | benchmark-result |
| R2 | AmbientFM HAR under CSI-Bench cross-domain protocols (Table 15, Acc/AUROC): **cross-environment 0-shot 0.425/0.537, 1-shot 0.399/0.584, 5-shot 0.400/0.615, 10-shot 0.430/0.654, 20-shot 0.492/0.704**; cross-device 20-shot 0.575/0.808; cross-user 20-shot 0.550/0.753. Compare in-domain acc 0.800 → large cross-room drop even for a 9.2M-sample real-CSI FM. Adaptation method for E.9 not stated; paper gives no explanation of degradation; 1-shot sometimes below 0-shot. | https://arxiv.org/html/2602.11200v2 | arXiv / NeurIPS 2026 | 2026 | high | benchmark-result |
| R3 | Xu, Wang, Zhu, Zheng SSL systematic study: benchmarks SwAV, SimCLR, MoCo, Rel-Pos, MAE with Causal-Net/ResNet/ViT on UT-HAR, SignFi, Widar (room/receiver/user splits). Table 5 linear eval: SwAV 87.50 UT-HAR; MAE 88.77 SignFi, 69.24 Widar_R2 vs supervised 98.03/97.65/86.33. MAE best under linear eval across user/room/receiver shift (Fig. 4a: >29% margin in one room-transfer setting). Under fine-tuning, ResNet contrastive methods match/exceed supervised; ViT methods gain less. With 10% labels SSL does not consistently beat supervised. | https://ar5iv.labs.arxiv.org/html/2308.02412 | arXiv preprint (venue not seen) | 2023 | high | benchmark-result |
| R4 | "Universal Language of CSI" (repo name WiLLM): GPT-2-style Transformer trained from scratch on 10 CSI datasets, 259,774 samples (RFNet, SignFi, CSLOS, XRF55, NTU-HumanID, NTU-HAR, Widar3.0 + 5 in-house). Table II acc pretrain/finetune: NTU-HAR 88.64/94.32, XRF55 88.07/90.59, Widar3 70.34/71.18; average 91.06 vs best baseline GRU 80.81. No frozen-probe, no LoRA, no explicit cross-environment split; no FM baselines (LWM only cited). Weights not stated. | https://arxiv.org/html/2607.09727v1 | arXiv preprint | 2026-06-30 | high | benchmark-result |
| R5 | Wi-Chat: LLMs (GPT-4o, GPT-4o-mini, Mistral, Gemma2) zero-shot on own CSI dataset (4 classes, 3 rooms, 275/118 split). Table 2/3: GPT-4o zero-shot text 0.62, 4-shot ICL 0.77, GPT-4o-mini vision+CoT 0.90 vs supervised CNN 0.98. No cross-environment evaluation. | https://arxiv.org/html/2502.12421v1 | arXiv preprint (cs.CL) | 2025-02 | high | benchmark-result |
| R6 | LWM-Spectro (Kim, Alikhani, Alkhateeb): MoE transformer on 9.2M I/Q spectrograms for modulation/signal recognition; weights wi-lab/lwm-spectro on HF. Not a CSI/HAR model (from search snippets; full text not read). | https://arxiv.org/html/2601.08780 | arXiv preprint | 2026-01 | medium | model-fact |
| R7 | LWM v1.1 weights exist on HuggingFace (huggingface.co/wi-lab/lwm-v1.1). LWM-Temporal (arXiv 2603.10024) extends LWM to spatio-temporal ray-traced channel sequences. | https://huggingface.co/wi-lab/lwm-v1.1/tree/main ; https://arxiv.org/html/2603.10024 | HF / arXiv | 2025–2026 | medium (search listing) | model-fact |
| R8 | ExtLWM (Zhang et al., accepted IEEE JSTSP) builds on LWM architecture for movable-antenna CSI extrapolation — not sensing/HAR. | https://arxiv.org/abs/2610.34285 | arXiv; accepted IEEE JSTSP | 2026-10-25 | high | model-fact |
| R9 | **No paper found applying LWM (any version) to WiFi CSI sensing/HAR**, frozen or fine-tuned (two targeted searches + LWM paper + ExtLWM checked). LWM's pretraining is synthetic DeepMIMO 32x32 outdoor channels (r1 C17) — a structural mismatch with indoor WiFi CSI time series. (Absence claim; medium.) | searches this run | — | — | medium | method |
| R10 | Mantis: time-series classification FM, ICML 2026 (PMLR 306), pretrained exclusively on synthetic data via contrastive SSL; abstract does not list WiFi/CSI datasets. No paper found applying Mantis/MOMENT/Chronos to WiFi CSI HAR. | https://arxiv.org/abs/2502.15637 | ICML 2026 (peer-reviewed) | v2 2026-06-29 | high (model facts) / low (absence) | model-fact |
| R11 | WavesFM v1.0 code/weights reportedly at github.com/AhmedTarek62/wavesfm and HF ahmedaboulfo/wavesfm (wavesfm-v1p0.pth) — seen only on a third-party mirror of the model card; not verified on official hosts. | https://zm-w8o.pages.dev/ahmedaboulfo/wavesfm | mirror of HF card | n/a | low | model-fact |
| R12 | Wi-Fi generalizability survey: multipath changes from minor furniture moves make WiFi sensing very sensitive to environment shift; coarse distribution matching loses effectiveness at large domain gaps (snippet only). | https://arxiv.org/html/2503.08008v3 | arXiv preprint | 2025 | low | method |

Cross-cutting evidence on "pretrained wireless models degrade cross-environment":
- MAE-ViT (2511.18792, r1 C13): cross-env FT accuracy far below in-domain (Widar 91.5 in-domain → 41.2 cross-env; XRF55 77.6 → 19.8); frozen linear probe worst; cross-band cross-env gain ≈ 0. Authors blame environment variation and amplitude-only input; data diversity (not model size) is the bottleneck. (Note: one search snippet paraphrased the opposite — "model capacity is the bottleneck"; the full text fetched states gains saturate before ViT-Base, so the data-bottleneck reading is used.)
- AmbientFM (R2): HAR acc 0.800 in-domain vs 0.425 (0-shot) / 0.492 (20-shot) cross-environment.
- WavesFM (r1 C2): pretraining did not beat from-scratch even in-domain; domain-irrelevant pretraining (5G) caused negative transfer (79.3 vs 98.3).

## 2. Model table (new in Round 2; see r1 for others)

| Model | Params | Pretraining data | Input | WiFi HAR protocol | Frozen / FT / LoRA | In-domain | Cross-domain | Weights public |
|---|---|---|---|---|---|---|---|---|
| AmbientFM (update) | 5M base | 9.2M real CSI | amp 500x112 | CSI-Bench HAR | frozen+adapters | Acc 0.800 (Tab 8), AUROC 0.923 | cross-env Acc 0.425 (0-shot) → 0.492 (20-shot) (Tab 15) | on request |
| SSL study (Xu et al.) MAE/SimCLR/MoCo/SwAV | ResNet/ViT (not stated) | in-dataset unlabeled CSI | CSI amp | UT-HAR, SignFi, Widar room/user/receiver splits | linear eval + FT | Tab 5 (see R3) | MAE best linear cross-room (Fig 4) | code not seen |
| Universal Language of CSI ("WiLLM") | not stated | 259,774 real samples, 10 datasets | conv tokens, seq ≤1024 | NTU-HAR, XRF55, Widar3 (multi-dataset) | pretrain vs full FT | NTU-HAR 94.32, Widar3 71.18 (Tab II) | not reported numerically | code GitHub; weights not stated |
| Wi-Chat (LLM) | GPT-4o etc. | none (LLM) | amplitude text / plots | own 4-class, 3 rooms | zero-shot / ICL | 0.62–0.90 (Tab 2/3) | not reported | API models |
| LWM-Spectro | not read | 9.2M I/Q spectrograms | spectrogram | none | n/a | n/a | n/a | HF wi-lab/lwm-spectro |
| Mantis | not stated on abstract | synthetic | univariate/multivariate TS | none on WiFi found | — | — | — | not verified |

## 3. Paper list (Round 2 additions)

1. Xu, Wang, Zhu, Zheng. "Self-Supervised Learning for WiFi CSI-Based Human Activity Recognition: A Systematic Study." arXiv 2308.02412, 2023. Preprint (peer-reviewed venue not verified). https://arxiv.org/abs/2308.02412 — code not seen.
2. Zhang, Ren, Zhang, Shen, Yuan. "Wi-Chat: Large Language Model Powered Wi-Fi Sensing." arXiv 2502.12421, 2025. Preprint. https://arxiv.org/abs/2502.12421
3. Kim, Alikhani, Alkhateeb. "LWM-Spectro: A Foundation Model for Wireless Baseband Signal Spectrograms." arXiv 2601.08780, 2026. Preprint. https://arxiv.org/abs/2601.08780 — weights HF wi-lab/lwm-spectro.
4. Alikhani, Malhotra, Hamidi-Rad, Alkhateeb. "LWM-Temporal: Sparse Spatio-Temporal Attention for Wireless Channel Representation Learning." arXiv 2603.10024, 2026. Preprint. https://arxiv.org/abs/2603.10024 (not read in full).
5. Zhang, Liu, Liu, Wu, Shi, Wang. "Synergizing Wireless Foundation Models and LLMs: A Multi-Task Framework for MA Systems." arXiv 2610.34285; accepted IEEE JSTSP (peer-reviewed, per arXiv comment). https://arxiv.org/abs/2610.34285
6. Feofanov et al. "Mantis: Lightweight Foundation Model for Time Series Classification." ICML 2026, PMLR 306 (peer-reviewed). https://arxiv.org/abs/2502.15637
7. Survey: "A Survey on Wi-Fi Sensing Generalizability: Taxonomy, Techniques, Datasets, and Future Research Prospects." arXiv 2503.08008. Preprint. https://arxiv.org/abs/2503.08008 (snippet only).
(Plus r1's 8 papers: WavesFM, AmbientFM/AM-FM, CSI-JEPA, Scale-What-Counts, Universal Language of CSI/WiLLM, WirelessGPT, LWM, LVM4CSI.)

## 4. Leads not chased
- CIG-MAE (arXiv 2512.04723; SignFi 98.49%), ContraWiMAE (2505.09160), WiFi-JEPA (2607.11064), CM-MAE (2608.15972).
- "Talk is Not Always Cheap" text-prompt sensing (2504.14621; +3.9% XRF55); Sun et al. "Uncertainty Aware and Scalable Wi-Fi CSI Sensing With LLMs" (IEEE IoT-J 2026, listing only).
- FSU poster (LLaVA on Widar3.0 CSI heatmaps) — PDF not parseable.
- Surveys: wireless FM surveys 2608.14694, 2609.04707; multi-modal FM 2602.04016; WiFo-M2 2601.09179; GenAI wireless sensing 2509.15258.
- MantisV2/Mantis+ report (claims HAR zero-shot SOTA on non-WiFi); DeepSenseMoE (MOMENT for wearable HAR).
- Official verification of WavesFM HF/GitHub release.

## 5. Looked for, could not find
- Any LWM / LWM-v1.1 application to WiFi CSI HAR or sensing (frozen or fine-tuned).
- Any Mantis / MOMENT / Chronos evaluation on WiFi CSI HAR.
- ImageNet **ViT** (as opposed to CNN) frozen-transfer on CSI HAR with cross-room evaluation (LVM4CSI uses CNNs only; WavesFM ViT is wireless-pretrained).
- Head-to-head comparison of WavesFM vs LWM vs AmbientFM on the same cross-room HAR protocol — none exists among papers read.
- WavesFM HAR split protocol and cross-environment numbers.
