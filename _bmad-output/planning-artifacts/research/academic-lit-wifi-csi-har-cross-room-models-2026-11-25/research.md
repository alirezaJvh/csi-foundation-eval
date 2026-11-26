---
title: 'academic-lit research: Deep learning and foundation models for Wi-Fi CSI HAR, cross-room generalisation'
type: 'academic-lit'
topic: 'Deep learning and foundation models for Wi-Fi CSI HAR, cross-room generalisation'
decision: 'Which model to add next for cross-room HAR (WavesFM / Mantis / ImageNet ViT vs fine-tuned LWM); comparison table for the results chapter; reference list for the thesis introduction'
source: 'native run (web search, 5 parallel assistants, 2 rounds each)'
status: complete
preset: 'custom-wide (5 subagents, 12 sources/round, depth 2)'
validation: 'normal'
claims: 'verified 7 · unverified 7 · disputed 1 · overturned 0 (recon_kit tally)'
created: '2026-11-25'
updated: '2026-11-25'
---

# academic-lit research: Deep learning and foundation models for Wi-Fi CSI HAR, cross-room generalisation

**Decision this research serves:** which model to add next for cross-room HAR (WavesFM, Mantis, an ImageNet ViT, or a fine-tuned LWM); a comparison table for the results chapter; the reference list for the thesis introduction.

## Executive summary

**What the evidence says to do:** cross-room failure is not specific to LWM. Every deep model and foundation model with a published cross-room number loses 30 to 50 points when the room changes. The papers that close the gap all *adapt* the model (fine-tuning, adapters, or domain generalisation over several source rooms). None of them adds another frozen encoder. So the most informative next experiments are **LWM with adapters or partial fine-tuning** and **a supervised-from-scratch model on the same honest cross-room split**. Frozen WavesFM, Mantis and ImageNet rows are still worth adding for completeness, but the literature predicts they will fail across rooms in the same way.

Findings behind this answer:

1. **The cross-room drop is universal.**
   - CSI-Bench's own deep baselines fall from 88% (Transformer, in-distribution) to 52–59% accuracy in an unseen environment [1].
   - AmbientFM, pretrained on 9.2M real CSI samples, falls from 0.80 to 0.43–0.49 [3].
   - A masked-autoencoder ViT pretrained on 14 CSI datasets reaches only 41.2% across environments on Widar3.0, against 91.5% in-domain [2].
2. **Frozen encoders with a linear probe are the weakest setting across domains,** often below a supervised baseline [2][20]. Adapters on a frozen backbone recover almost all of full fine-tuning [21][3]. Pretraining on data far from the target hurts: WavesFM pretrained on 5G data reaches 79% vs 98% from scratch [4].
3. **No paper applies LWM to Wi-Fi sensing.**
   - LWM is pretrained on synthetic DeepMIMO channels and evaluated only on beam prediction and LoS/NLoS [5]; its follow-ups do the same [58][59][60][61].
   - Your study would be the first, and the mismatch in pretraining data is the likely cause of its failure across rooms.
4. **Classical baselines under honest splits are missing from the benchmarks.**
   - SenseFi and CSI-Bench test only deep models, and SenseFi uses random 8:2 splits [33][1].
   - Leakage from overlapping windows has been measured outside CSI [40][41] but never in CSI.
   - Your classical-vs-LWM comparison with time-block and room hold-out splits therefore fills a real gap.

**Biggest caveat:** most foundation-model evidence comes from 2025–2026 **preprints** with one source each (7 of 15 tracked claims are single-source and unverified, 1 is disputed). The CSI-Bench numbers are the most solid.

## 1. Results on the three thesis datasets (D1)

### 1a. Tor Vergata (De Sanctis et al., PIMRC 2025)

| Paper | Model | Split | Within-room | Cross-room |
|---|---|---|---|---|
| De Sanctis et al. 2025 [13] | Random Forest on beamforming features (public code [14]), not deep learning | not reported | not retrieved | not retrieved |

No accuracy numbers could be retrieved: IEEE Xplore returned no content, and the HF card and README give none. No third-party reuse was found [13]. **Your thesis would be the first deep-learning or foundation-model evaluation of this data.**

### 1b. Padova 80 MHz / SHARP data

The papers below use different class subsets (5, 7, 8 or 9 classes), so their numbers are not directly comparable.

| Paper | Model | Input | Classes | Split | Cross-room result | Source |
|---|---|---|---|---|---|---|
| SHARP (Meneghello et al., TMC 2022) [11] | Inception-style NN | Doppler from cleaned phase | 7 | train S1 → new env / person / day | 95.99–99.79% acc (Table 3) | peer-reviewed |
| Replication: Exposing the CSI (PerCom 2023) [12] | SHARP | Doppler | 12 (own data) | rooms of different size | "slightly better than random"; room differences offered as one possible explanation | peer-reviewed, **disputes** [11] |
| IBIS (2026) [10] | Inception-BiLSTM + SVM | Doppler, 4-antenna vote | 5 | S1 → S7 | 95.40 acc / 95.21 F1; SHARP-style baseline 88.16 (Table VI) | preprint |
| same [10] | IBIS vs Inception | Doppler | 8 | S1 → S7 | 70.25 vs 38.38 acc (Fig. 6) | preprint |
| UniCSI (2026) [9] | padded ViT, full fine-tune | amplitude | 8 | cross-env | **75.71 macro-F1** (Table 3) | preprint |
| same [9] | UniCSI foundation model, full fine-tune | amplitude | 8 | cross-env | 71.06 macro-F1 | preprint |
| same [9] | from scratch | amplitude | 8 | cross-env | 58.50 macro-F1 | preprint |
| SRV-NN (2026) [16] | Transformer encoder | raw CSI | 9 | not stated (leakage risk unknown) | 0.93 acc (in-domain only) | preprint |

The SHARP result is **disputed**. Its own paper reports more than 95% in new rooms [11], but an independent re-test was near chance when room size differed [12]. The dataset descriptor is [15].

### 1c. CSI-Bench HAR (5 classes, amplitude)

| Model | In-distribution acc / F1 | Cross-device | Cross-env | Cross-user | Table |
|---|---|---|---|---|---|
| Transformer (multi-task) | 88.06 / 86.00 | 61.82 / 57.80 | 54.92 / 47.17 | 54.72 / 46.67 | 4, 5, 13 [1] |
| Transformer (task-specific) | 75.40 / 75.49 | — | — | — | 4 [1] |
| ViT | n/r | 66.33 / 63.65 | **58.87 / 51.86** | 59.00 / 51.48 | 13 [1] |
| ResNet18 | n/r | 66.21 / 63.57 | 57.98 / 50.90 | 59.24 / 52.07 | 13 [1] |
| PatchTST | n/r | 61.61 / 58.05 | 56.85 / 49.55 | 56.44 / 49.25 | 13 [1] |
| TimeSformer-1D | n/r | 60.24 / 55.70 | 54.65 / 46.63 | 54.95 / 45.74 | 13 [1] |
| LSTM | n/r | 60.57 / 57.04 | 53.65 / 46.22 | 53.33 / 45.70 | 13 [1] |
| MLP | n/r | 56.33 / 50.79 | 52.15 / 43.45 | 52.06 / 42.05 | 13 [1] |
| AmbientFM (frozen + adapters) | 0.800 acc | 0.575 (20-shot) | 0.425 (0-shot) → 0.492 (20-shot) | 0.550 (20-shot) | 8, 15 [3] |
| CSI-JEPA (frozen + MLP head) | 79.74 / 80.60 | n/r | n/r | n/r | 6 [8] |
| UniCSI / padded ViT | 90.67 / 91.16 macro-F1, **random split** | n/r | n/r | n/r | 3 [9] |

n/r = not reported. CSI-Bench's held-out environment is E05 [1]. The independent PIMRC 2026 study of domain generalisation and test-time adaptation on CSI-Bench exists [62], but its text could not be read. CSI-JEPA lists HAR as 6 classes while CSI-Bench says 5; this is unresolved [8].

## 2. Foundation and pretrained models for Wi-Fi sensing (D2)

| Model | Pretraining data | Wi-Fi HAR protocol | Frozen / FT | In-domain | Cross-domain | Weights |
|---|---|---|---|---|---|---|
| LWM v1/v1.1 [5] | ~1M **synthetic** DeepMIMO channels | none (beam prediction, LoS/NLoS only) | frozen; FT of the last layers | — | — | public (HF) |
| WavesFM [4] | ~4.6K real samples (840 Wi-Fi CSI) | 6-class CSI, split not stated | frozen backbone: Wi-Fi-pretrained 96.16, all-modality 95.67, 5G 79.33; **scratch 98.32** | Table III | not reported | not stated in paper |
| AmbientFM / AM-FM [3] | 9.2M real CSI, 11 homes, 33 devices | CSI-Bench HAR | frozen + adapters / temporal probe | acc 0.800 (setting not labelled in-domain in the paper); AUROC 0.923 vs 0.527 scratch | cross-env 0.425 → 0.492 | on request |
| MAE-ViT ("Scale What Counts") [2] | 1.32M real CSI, 14 datasets | leave-one-env/subject-out | linear probe vs full FT | Widar 91.5 | Widar 41.2 (sup 33.5, LP 29.3), XRF55 19.8 (6.8); LP worst; data-vs-size finding from Widar3.0 only | not seen |
| CSI-JEPA [8] | ~151K CSI-Bench windows | CSI-Bench HAR; MM-Fi transfer | frozen + linear / MLP | 79.74 | MM-Fi +15.7 to +22.9 pp | not seen |
| UniCSI [9] | 425.6 h, 25 public datasets | SHARP cross-env; CSI-Bench (random) | full FT | 90.67 (random split) | 71.06 (< padded ViT 75.71) | not seen |
| Universal Language of CSI / WiLLM [17] | 260K samples, 10 datasets | NTU-HAR, XRF55, Widar3 | pretrain → full FT | NTU-HAR 94.32 | not reported | code only |
| WirelessGPT [6] | **simulated** (Sionna, DeepMIMO) | NTU-Fi HAR | frozen + ResCNN | 98.1 vs 96.5 raw | not reported | not linked |
| LVM4CSI [7] | ImageNet (frozen CNNs) | Yousefi 7-class | frozen + dense head | 95.8 (ConvNeXt-XL) | not reported | no code |
| Wi-Chat [18] | LLM (GPT-4o etc.) | own 4-class, 3 rooms | zero-shot / in-context | 0.62–0.90 vs CNN 0.98 | not reported | API |
| Mantis [19] | synthetic time series | **no Wi-Fi evaluation found** | — | — | — | public |

- **Pretraining source matters.** Real-CSI pretraining helps across domains only modestly, and helps more with more data than with a bigger model [2]. Pretraining on another domain can transfer negatively [4]. Simulated pretraining helped in-domain only [6].
- **No head-to-head exists.** No paper compares WavesFM, LWM and AmbientFM on the same cross-room protocol, and none evaluates Mantis, MOMENT or Chronos on Wi-Fi CSI [19].
- **The SSL benchmark** [20] finds masked autoencoders give the most robust linear-probe features under room and user shift. Even so, linear probes stay well below supervised training in-domain (Widar_R2 69.2 vs 86.3).
- **LWM family, none on Wi-Fi sensing:** LWM-Spectro (I/Q spectrograms) [58], LWM-Temporal [59], ExtLWM (CSI extrapolation) [60], and an embedding benchmark limited to LoS/NLoS, beam and power tasks [61]. WirelessSenseLLM needs synchronised video and fine-tunes a 7B LLM [68].

## 3. Why cross-room fails, and what fixes it (D3)

**Mechanism.**
- Room layout, walls, furniture and device placement reshape multipath, so the room is entangled with activity in the CSI [43].
- Accuracy can depend on bandwidth in opposite directions in a small cluttered room and a large hall [12].
- WiTTA-Bench describes a hierarchy of shifts: the environment changes the multipath statistics, the subject changes the temporal-spectral geometry, and the hardware reshapes the whole feature manifold [27].

| Method | Family | Held-out domain | Cross-domain result | Target labels | Source |
|---|---|---|---|---|---|
| Widar3.0 (BVP) | environment-independent feature | env / location / orientation | 82.6–92.4% (in-domain 92.7) | 0 | [24], abstract only |
| SHARP Doppler | environment-independent feature | new env | 95.99–99.79%, **disputed** by [12] | 0 | [11][12] |
| AirFi | domain generalisation (MMD + adversarial AE) | leave-one-room-out | 87–93% vs plain CNN 29–46% | 0 (10-shot: 92–96%) | [22] |
| DGSense | domain generalisation (VAE + episodic) | leave-one-room-out | 81.7% vs ~20% without DG | 0 | [23] |
| EI | adversarial domain adaptation | env + subject | numbers not extracted | unlabelled target | [25] |
| CrossSense | transfer + mixture of experts | cross-site | ~20% → >80–90% | few | [26] |
| M-FUDA | unsupervised domain adaptation | user + env | micro-F1 76% | unlabelled | [63], low confidence |
| AutoFi | geometric SSL + few-shot | new site | n/e | few-shot | [29] |
| RF-Net | meta-learning | new env | n/e | 1 per class | [30] |
| OneFi | one-shot (unseen gestures, not rooms) | unseen gesture | 84.2–98.8% | 1–7 | [31] |
| CAPC | SSL (CPC + Barlow Twins) | unseen dataset / env | +24.7 pp vs supervised | few | [32] |
| SSL + adapters | frozen backbone + PEFT | ambiguous | LP 61.3 → adapters 98.84 (98.01 with augmentation) → full FT 99.67, from slightly different ablation setups | 1–15 shots / full | [21] |
| DATTA, WiTTA-Bench | test-time adaptation | unseen domains | numbers not retrieved | 0 (unlabelled stream) | [28][27] |

(n/e = not extracted.) **Gap:** no paper compares a frozen foundation model with adapters against domain generalisation or test-time adaptation on the same unseen-room split.

## 4. Classical ML vs deep learning, and evaluation leakage (D4)

| Paper | Classical | Deep learning | Split | Result | Source |
|---|---|---|---|---|---|
| SenseFi | none | 11 DL models | random 8:2 (UT-HAR windows overlap) | NTU-Fi HAR: MLP 99.69 ≥ ViT 93.75 | [33] |
| CSI-Bench | none | 7 DL models | in-dist + cross-user/env/device | 88 → 55 cross-env | [1] |
| WiMANS | ST-RF | 7 DL | random 80/20 per environment | activity RF 57 vs DL ≤65 | [38] |
| Yousefi et al. | RF (+HMM) | LSTM | not stated | RF 0.49–0.88 vs LSTM 0.81–0.97 per class | [39] |
| LiteHAR | RF, HMM; random kernels + ridge | LSTM, ABLSTM | 10-fold | RF 0.65, LiteHAR 0.93, ABLSTM 0.97 | [37] |
| OpenCSI | RF | MLP 64-64 | train one room, test another | **RF F1 0.978 vs MLP 0.675** | [36] |
| Varga 2024a | — | ImgFi CNN etc. | random vs subject-disjoint | 99 → 22–47 F1 | [34] |
| Varga 2024b | — | CNN/LSTM | original vs subject-disjoint | 86–94 → 55–66 | [35] |
| Dehghani (IMU, not CSI) | DT, kNN, NB | — | k-fold vs subject; overlapping windows | ~16% inflation | [40] |
| Tello (non-CSI) | RF | GNN | random vs grouped | RF 92.9 → 60.1 | [41] |

- **Leakage hits both arms.** Leakage inflates classical models as much as deep ones [41]. Across 17 fields, leakage was found in at least 294 papers [42].
- **Window leakage is unmeasured in CSI.** No source retrieved measures overlapping-window or same-session leakage on CSI. SenseFi only mentions that UT-HAR windows repeat data [33].

## 5. Canon and surveys for the introduction (D5)

- **Surveys:**
  - CSI sensing: Ma et al., ACM CSUR 2019, 492 citations on Semantic Scholar [44].
  - Generalizability: Wang et al., IEEE COMST 2026 [43]. It names large-scale pretraining as the future direction.
  - Deep learning for Wi-Fi sensing: Ahmad et al., OJ-COMS 2024 [45]; Yue et al. [64].
  - SSL for Wi-Fi: [46]. Ten years of commodity Wi-Fi sensing: [69].
  - Activity recognition with CSI: Yousefi et al., IEEE Commun. Mag. 2017, which is also the origin of UT-HAR [39].
- **Standard:** IEEE Std 802.11bf-2025, approved 28 May 2025 and published 26 Sep 2025 [47]; overview [48].
- **Seminal systems:** E-eyes [49], CARM [50], WiFall [53], Widar3.0 [24], SHARP [11], EI [25], CrossSense [26].
- **Tools:** Intel 5300 CSI tool [51], Nexmon CSI [52].
- **Datasets:** SignFi [54], MM-Fi [55], WiMANS [38], CSI-Bench [1], the Padova 80 MHz dataset [15], Tor Vergata [13].
- **Wireless foundation models:** LWM [5], wireless large-AI-model surveys [56][57][65], channel foundation models [66], generative AI meets wireless sensing [67].

## Cross-dimension insights

1. **The thesis result matches the field.** LWM's collapse across rooms mirrors CSI-Bench's supervised models (D1), AmbientFM and the MAE-ViT (D2), and the explanation that rooms entangle multipath (D3). That makes "the room dominates the representation" a defensible thesis claim, backed by [1][2][3][43].
2. **What helps cross-room** (D2 + D3) is real-CSI pretraining data diversity, adapting the model, or training over several source rooms. Another frozen encoder does not. LWM has none of these: synthetic outdoor data, frozen, one packet at a time.
3. **Classical ML is under-tested, not beaten** (D1 + D4). The benchmarks with cross-room splits have no classical rows. The one paper that has both shows RF transferring better than an MLP [36]. Your classical baseline is a contribution, not a formality.
4. **Plain supervised ViTs are strong competitors** (D1 + D2). On SHARP data a padded ViT beat the UniCSI foundation model across environments [9]. In WavesFM, training from scratch beat the pretrained model [4]. This supports keeping an ImageNet or from-scratch ViT row (Story 7.3).

## Recommendations

1. **Add an adaptation row for LWM** (adapters, LoRA or fine-tuning its last layers) before, or alongside, the frozen Epic 7 models. *Confidence: medium.* It rests on [2][3][21], which are preprints with a single source each. It requires a `bmad-correct-course` scope change, because the spec currently forbids fine-tuning.
2. **Keep Epic 7 (WavesFM, Mantis, ImageNet ViT) as frozen rows,** but expect them to fail across rooms too. Report them as evidence that the failure is general rather than as candidate fixes. *Confidence: medium* [2][4][9].
3. **Use these external numbers in the comparison table, always with their split type:**
   - CSI-Bench Table 13, cross-env (ViT 58.87 / 51.86 F1) [1], which is directly comparable to your CSI-Bench leave-one-room-out macro-F1;
   - Padova: UniCSI cross-env macro-F1 [9] and IBIS S1→S7 [10];
   - SHARP's own result [11], shown alongside the dispute [12].

   *Confidence: high* for [1]; medium for the rest.
4. **Frame the introduction around three gaps:**
   - no LWM sensing evaluation [5];
   - no classical baselines in the cross-room benchmarks [1][33];
   - unmeasured window leakage in CSI [33][40][41].

   *Confidence: medium.* These are absence claims from a bounded search.
5. **Optional cheap baseline:** a domain-generalisation method such as AirFi [22] or DGSense [23] fits CSI-Bench (7 rooms) and Padova (3 rooms). It is a weak fit for Tor Vergata (2 rooms).

## Open questions

| Question | What it would take |
|---|---|
| SHARP's own per-scenario tables, and which class subset matches your Padova loader | read the TMC PDF locally (WebFetch could not decode it) |
| CSI-Bench construction of the in-distribution split (random or by session) | read §5.2 of [1] |
| WiTTA-Bench and DATTA cross-env numbers | the full CVPR 2026 / WACV 2026 papers [27][28] |
| Contents of the PIMRC 2026 domain-generalisation / test-time-adaptation study on CSI-Bench | IEEE Xplore access [62] |
| Whether WavesFM weights are officially public | check the official HF and GitHub pages (seen only on a mirror) |
| Citation counts for the canon | Google Scholar by hand (Semantic Scholar rate-limited) |
| Venues of several preprints (SenseFi in Patterns, AirFi in TMC, CSI-Bench at NeurIPS) | check the publisher pages before final citation |

## Source appendix

| # | Supports | Publisher | Pub date | Accessed | Confidence |
|---|---|---|---|---|---|
| [1] | CSI-Bench baselines, cross-domain drop | [Zhu et al., NeurIPS 2025 D&B, arXiv 2505.21866](https://arxiv.org/html/2505.21866v2) | 2025-05 | 2026-11-25 | high |
| [2] | MAE-ViT cross-domain, linear probe weakest, data > size | [Jiang et al., arXiv 2511.18792](https://arxiv.org/html/2511.18792) | 2025-11 | 2026-11-25 | medium |
| [3] | AmbientFM in-domain vs cross-env | [Zhu et al., arXiv 2602.11200 (NeurIPS 2026 stated)](https://arxiv.org/html/2602.11200v2) | 2026-10 | 2026-11-25 | medium |
| [4] | WavesFM HAR, scratch beats pretrained | [Aboulfotouh et al., arXiv 2504.14100](https://arxiv.org/html/2504.14100) | 2025-04 | 2026-11-25 | medium |
| [5] | LWM pretraining and tasks | [Alikhani, Charan, Alkhateeb, arXiv 2411.08872](https://arxiv.org/html/2411.08872v2) | 2025-04 | 2026-11-25 | high |
| [6] | WirelessGPT HAR, simulated pretraining | [Yang et al., arXiv 2502.06877](https://arxiv.org/html/2502.06877) | 2025-02 | 2026-11-25 | medium |
| [7] | LVM4CSI frozen ImageNet CNNs | [Guo et al., arXiv 2507.05121](https://arxiv.org/html/2507.05121v1) | 2025-07 | 2026-11-25 | medium |
| [8] | CSI-JEPA frozen probe, MM-Fi transfer | [Luo, Li, Liu, arXiv 2605.14171](https://arxiv.org/html/2605.14171v2) | 2026-05 | 2026-11-25 | medium |
| [9] | UniCSI vs padded ViT on SHARP cross-env | [Eckhoff et al., arXiv 2610.09559](https://arxiv.org/html/2610.09559) | 2026-10 | 2026-11-25 | medium |
| [10] | IBIS S1→S7 on SHARP data | [Fernandes et al., arXiv 2510.24936](https://arxiv.org/html/2510.24936) | 2026 | 2026-11-25 | medium |
| [11] | SHARP method and results | [Meneghello et al., IEEE TMC 2022, arXiv 2103.09924](https://ar5iv.arxiv.org/html/2103.09924) | 2022 | 2026-11-25 | low (disputed) |
| [12] | SHARP fails in different-size rooms | [Cominelli, Gringoli, Restuccia, IEEE PerCom 2023, arXiv 2302.00992](https://ar5iv.labs.arxiv.org/html/2302.00992) | 2023-02 | 2026-11-25 | high |
| [13] | Tor Vergata dataset, no published numbers | [De Sanctis et al., IEEE PIMRC 2025 (HF dataset card)](https://huggingface.co/datasets/aselya9185/wifi-csi-human-activities) | 2025 | 2026-11-25 | high |
| [14] | Tor Vergata public code uses RF | [GitHub har-wifi-csi](https://github.com/aselya9185/har-wifi-csi) | 2025 | 2026-11-25 | medium |
| [15] | Padova 80 MHz dataset descriptor | [Meneghello et al., IEEE ComMag 2023, arXiv 2305.03170](https://arxiv.org/abs/2305.03170) | 2023 | 2026-11-25 | medium |
| [16] | SRV-NN on SHARP data | [Yin et al., arXiv 2605.08308](https://arxiv.org/html/2605.08308) | 2026-05 | 2026-11-25 | medium |
| [17] | Universal Language of CSI (WiLLM) | [Chen, Ou, Zhu, arXiv 2607.09727](https://arxiv.org/html/2607.09727v1) | 2026-06 | 2026-11-25 | medium |
| [18] | Wi-Chat LLM sensing | [Zhang et al., arXiv 2502.12421](https://arxiv.org/html/2502.12421v1) | 2025-02 | 2026-11-25 | medium |
| [19] | Mantis, no Wi-Fi evaluation | [Feofanov et al., ICML 2026, arXiv 2502.15637](https://arxiv.org/abs/2502.15637) | 2026-06 | 2026-11-25 | medium |
| [20] | SSL systematic study for CSI HAR | [Xu et al., arXiv 2308.02412](https://ar5iv.labs.arxiv.org/html/2308.02412) | 2023-08 | 2026-11-25 | medium |
| [21] | Adapters on a frozen SSL backbone | [Custance et al., arXiv 2601.02203](https://arxiv.org/html/2601.02203v1) | 2026-01 | 2026-11-25 | medium |
| [22] | AirFi domain generalisation | [Wang et al., arXiv 2209.10285](https://ar5iv.labs.arxiv.org/html/2209.10285) | 2022-09 | 2026-11-25 | medium |
| [23] | DGSense domain generalisation | [Zhou et al., arXiv 2502.08155](https://arxiv.org/html/2502.08155v1) | 2025-02 | 2026-11-25 | medium |
| [24] | Widar3.0 BVP | [Zheng et al., ACM MobiSys 2019](https://doi.org/10.1145/3307334.3326081) | 2019 | 2026-11-25 | medium |
| [25] | EI adversarial DA | [Jiang et al., ACM MobiCom 2018](https://doi.org/10.1145/3241539.3241548) | 2018 | 2026-11-25 | medium |
| [26] | CrossSense | [Zhang et al., ACM MobiCom 2018](https://doi.org/10.1145/3241539.3241570) | 2018 | 2026-11-25 | medium |
| [27] | WiTTA-Bench test-time adaptation, shift hierarchy | [Li et al., CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/37157) | 2026 | 2026-11-25 | medium |
| [28] | DATTA | [Strohmayer, Kampel, WACV 2026, arXiv 2411.13284](https://arxiv.org/abs/2411.13284) | 2024-11 | 2026-11-25 | medium |
| [29] | AutoFi | [Yang et al., IEEE IoT-J 2023, arXiv 2205.01629](https://arxiv.org/abs/2205.01629) | 2023 | 2026-11-25 | medium |
| [30] | RF-Net | [Ding et al., ACM SenSys 2020, arXiv 2111.04566](https://arxiv.org/abs/2111.04566) | 2020 | 2026-11-25 | medium |
| [31] | OneFi | [Xiao et al., ACM SenSys 2021](https://ruixiao24.github.io/files/rui_onefi.pdf) | 2021 | 2026-11-25 | medium |
| [32] | CAPC | [Barahimi et al., arXiv 2410.01825](https://arxiv.org/abs/2410.01825) | 2024-09 | 2026-11-25 | medium |
| [33] | SenseFi DL-only, random split | [Yang et al., Patterns 2023, arXiv 2207.07859](https://arxiv.org/html/2207.07859v3) | 2023-02 | 2026-11-25 | high |
| [34] | Subject leakage in CSI HAR | [Varga, Sensors 24(10):3159](https://doi.org/10.3390/s24103159) | 2024-05 | 2026-11-25 | high |
| [35] | Subject-disjoint re-split of a CSI benchmark | [Varga, Sensors 24(24):8201](https://doi.org/10.3390/s24248201) | 2024-12 | 2026-11-25 | high |
| [36] | RF transfers across rooms, MLP does not | [Khamaisi, Sigg, Rodrigues, arXiv 2607.26665](https://arxiv.org/html/2607.26665) | 2026-08 | 2026-11-25 | medium |
| [37] | LiteHAR vs RF / LSTM | [Salehinejad, Valaee, ICASSP 2022, arXiv 2201.09310](https://ar5iv.labs.arxiv.org/html/2201.09310) | 2022-01 | 2026-11-25 | medium |
| [38] | WiMANS RF vs DL | [Huang et al., ECCV 2024, arXiv 2402.09430](https://arxiv.org/html/2402.09430) | 2024-03 | 2026-11-25 | high |
| [39] | Yousefi survey, UT-HAR, RF vs LSTM | [Yousefi et al., IEEE ComMag 2017, DOI 10.1109/MCOM.2017.1700082](https://arxiv.org/abs/1708.07129) | 2017 | 2026-11-25 | medium |
| [40] | Overlapping-window inflation (IMU) | [Dehghani et al., arXiv 1904.02666](https://ar5iv.labs.arxiv.org/html/1904.02666) | 2019 | 2026-11-25 | high |
| [41] | Random vs grouped split inflation | [Tello et al., arXiv 2310.11950](https://ar5iv.labs.arxiv.org/html/2310.11950) | 2023-10 | 2026-11-25 | high |
| [42] | Leakage in ≥294 papers | [Kapoor, Narayanan, Patterns 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856) | 2023 | 2026-11-25 | medium |
| [43] | Generalizability survey, multipath mechanism | [Wang et al., IEEE COMST 2026, arXiv 2503.08008](https://arxiv.org/abs/2503.08008) | 2026-03 | 2026-11-25 | high |
| [44] | Canonical CSI sensing survey | [Ma, Zhou, Wang, ACM CSUR 2019](https://doi.org/10.1145/3310194) | 2019 | 2026-11-25 | high |
| [45] | DL Wi-Fi sensing survey | [Ahmad et al., IEEE OJ-COMS 2024](https://doi.org/10.1109/OJCOMS.2024.3411529) | 2024 | 2026-11-25 | high |
| [46] | SSL for Wi-Fi sensing survey | [Radwan et al., arXiv 2506.12052](https://arxiv.org/abs/2506.12052) | 2025 | 2026-11-25 | medium |
| [47] | IEEE 802.11bf-2025 status | [IEEE SA via ANSI webstore](https://webstore.ansi.org/standards/ieee/ieee80211bf2025) | 2025-09 | 2026-11-25 | high |
| [48] | 802.11bf overview | [Du et al., arXiv 2207.04859](https://arxiv.org/abs/2207.04859) | 2022 | 2026-11-25 | medium |
| [49] | E-eyes | [Wang et al., ACM MobiCom 2014](https://doi.org/10.1145/2639108.2639143) | 2014 | 2026-11-25 | high |
| [50] | CARM | [Wang et al., MobiCom 2015 / IEEE JSAC 2017](https://ieeexplore.ieee.org/document/7875148) | 2015 | 2026-11-25 | medium |
| [51] | Intel 5300 CSI tool | [Halperin et al., ACM SIGCOMM CCR 2011](https://doi.org/10.1145/1925861.1925870) | 2011 | 2026-11-25 | high |
| [52] | Nexmon CSI | [Gringoli et al., WiNTECH 2019](https://doi.org/10.1145/3349623.3355477) | 2019 | 2026-11-25 | medium |
| [53] | WiFall | [Wang, Wu, Ni, IEEE TMC 2017 (dblp)](https://dblp.org/rec/journals/tmc/WangWN17) | 2017 | 2026-11-25 | high |
| [54] | SignFi dataset | [Ma et al., IMWUT 2018](https://doi.org/10.1145/3191755) | 2018 | 2026-11-25 | high |
| [55] | MM-Fi dataset | [Yang et al., NeurIPS 2023 D&B, arXiv 2305.10345](https://arxiv.org/abs/2305.10345) | 2023 | 2026-11-25 | medium |
| [56] | Large AI models for communications survey | [Jiang et al., arXiv 2505.03556](https://arxiv.org/abs/2505.03556) | 2025-05 | 2026-11-25 | medium |
| [57] | Wireless large AI model survey | [Zhu et al., arXiv 2504.14653](https://arxiv.org/abs/2504.14653) | 2025 | 2026-11-25 | medium |
| [58] | LWM-Spectro, not CSI | [Kim et al., arXiv 2601.08780](https://arxiv.org/abs/2601.08780) | 2026-01 | 2026-11-25 | medium |
| [59] | LWM-Temporal | [Alikhani et al., arXiv 2603.10024](https://arxiv.org/abs/2603.10024) | 2026 | 2026-11-25 | medium |
| [60] | ExtLWM, CSI extrapolation | [Zhang et al., IEEE JSTSP (accepted), arXiv 2610.34285](https://arxiv.org/abs/2610.34285) | 2026-10 | 2026-11-25 | high |
| [61] | Wireless FM embedding benchmark, no sensing | [Batista et al., arXiv 2605.02009](https://arxiv.org/abs/2605.02009) | 2026-05 | 2026-11-25 | medium |
| [62] | DG / TTA study on CSI-Bench (existence only) | [IEEE PIMRC 2026](https://doi.org/10.1109/PIMRC69400.2026.11711434) | 2026 | 2026-11-25 | low |
| [63] | M-FUDA unsupervised DA | [PMC11945895](https://pmc.ncbi.nlm.nih.gov/articles/PMC11945895/) | 2025 | 2026-11-25 | low |
| [64] | DL CSI human sensing survey | [Yue et al., CMC 86(1)](https://www.techscience.com/cmc/v86n1/64495/html) | 2025 | 2026-11-25 | medium |
| [65] | Wireless foundation models for 6G survey | [arXiv 2608.14694](https://arxiv.org/abs/2608.14694) | 2026 | 2026-11-25 | low |
| [66] | Channel foundation models | [arXiv 2507.13637](https://arxiv.org/abs/2507.13637) | 2025 | 2026-11-25 | low |
| [67] | Generative AI meets wireless sensing | [arXiv 2509.15258](https://arxiv.org/abs/2509.15258) | 2025 | 2026-11-25 | low |
| [68] | WirelessSenseLLM | [arXiv 2605.14070](https://arxiv.org/html/2605.14070) | 2026-05 | 2026-11-25 | medium |
| [69] | Commodity Wi-Fi sensing in 10 years | [arXiv 2111.07038](https://arxiv.org/abs/2111.07038) | 2021 | 2026-11-25 | low |

## Staleness map

Computed with `recon_kit.py staleness` (windows: benchmark-result and model-fact 6 months, evaluation-pitfall and dataset-fact 12 months; ML freshness bar from the academic-lit pack). 12 of 15 tracked claims are past their window, measured from the paper's publication date. The earliest is SHARP [11] (re-check due 2022-12-01).

| Claim | Class | Published | Re-check by | Stale |
|---|---|---|---|---|
| [11] SHARP >95% in new env (disputed) | benchmark-result | 2022-06 | 2022-12-01 | yes |
| [22] AirFi 87–93% unseen room | benchmark-result | 2022-09 | 2023-03-01 | yes |
| [33] SenseFi DL-only, random split | evaluation-pitfall | 2023-02 | 2024-02-01 | yes |
| [41] No CSI window-leakage quantification | evaluation-pitfall | 2023-10 | 2024-10-01 | yes |
| [34] Subject leakage in CSI HAR | evaluation-pitfall | 2024-05 | 2025-05-01 | yes |
| [23] DGSense 81.7% unseen room | benchmark-result | 2025-02 | 2025-08-01 | yes |
| [4] WavesFM: scratch beats pretrained | benchmark-result | 2025-04 | 2025-10-01 | yes |
| [5] No LWM Wi-Fi HAR paper | model-fact | 2025-04 | 2025-10-01 | yes |
| [1] CSI-Bench HAR cross-env 52–59% | benchmark-result | 2025-05 | 2025-11-01 | yes |
| [2] MAE-ViT linear probe weakest | benchmark-result | 2025-11 | 2026-05-01 | yes |
| [21] Adapters near full FT | benchmark-result | 2026-01 | 2026-07-01 | yes |
| [13] Tor Vergata: no published numbers | dataset-fact | 2025-11 | 2026-11-01 | yes |
| [36] RF beats MLP cross-room | benchmark-result | 2026-08 | 2027-02-01 | no |
| [3] AmbientFM cross-env 0.43–0.49 | benchmark-result | 2026-10 | 2027-04-01 | no |
| [9] Padded ViT beats UniCSI on SHARP | benchmark-result | 2026-10 | 2027-04-01 | no |

**How to read it:** a paper's own table does not change, so "stale" here means a newer result may have overtaken it. That matters most for the **absence claims** [5], [13], [33] and [41], which were searched on 2026-11-25. Re-run them (with Refresh) before submitting the thesis, and in any case by **2027-05**. The field publishes Wi-Fi foundation-model papers monthly.
