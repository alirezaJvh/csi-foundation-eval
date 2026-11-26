# D1 — Per-dataset published results (Round 2)

Accessed for all sources: 2026-11-25. Builds on D1-per-dataset-r1-1.md. "not reported" = not in the fetched text; "not retrieved" = source exists but its tables were not readable this run.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Conf. | Class |
|---|---|---|---|---|---|---|
| R2-1 | UniCSI (Eckhoff, Kang, Chen, Chuai; Huawei Noah's Ark) is a JEPA-pretrained, carrier-frequency- and bandwidth-agnostic Wi-Fi CSI foundation model; amplitude-only input; pretraining corpus 425.6 h / 391,277 measurements from public datasets; CSI-Bench contributes all subsets **except HAR** to pretraining. | https://arxiv.org/html/2610.09559 | arXiv preprint | 2026-10 | high | method |
| R2-2 | UniCSI Table 3 (fine-tuning, macro-F1) on **SHARP, cross-env, 8 classes**: scratch 58.50%, full-FT padded ViT **75.71%**, full-FT UniCSI 71.06%. So on SHARP the foundation model is **beaten by a padded ViT**. | same | arXiv preprint | 2026-10 | high | benchmark-result |
| R2-3 | UniCSI Table 3 on **CSI-Bench (2.4 GHz), random split, multi-task**: scratch 80.19%, padded ViT 91.16%, UniCSI 90.67% macro-F1. Random split → leakage-prone; no cross-domain CSI-Bench number reported. | same | arXiv preprint | 2026-10 | high | benchmark-result |
| R2-4 | UniCSI multi-task supervised (Fig. 2 text): SHARP UniCSI 62.6% vs padded ViT 65.2% macro-F1; 8-dataset average UniCSI 71.6% vs padded ViT 62.4%. | same | arXiv preprint | 2026-10 | medium (from text, figure values) | benchmark-result |
| R2-5 | IBIS (Fernandes, Del Monego, Chang, Munaretto, Fontes, Campos) uses SHARP data: Doppler from phase CFR, 4 antennas with majority vote; **cross-scenario: train S1, val/test S7** (80 MHz); 5-class (empty, sitting, walking, running, jumping) IBIS 95.40% acc / 95.21% F1 vs SHARP-style Inception 88.16% / 88.26% (Table VI); 8-class IBIS 70.25% vs Inception 38.38% (Fig. 6). Paper internally inconsistent on split ratio (60/20/20 vs 80/10/10) and gain percentages. | https://arxiv.org/html/2510.24936 | arXiv preprint v3 (prelim. versions at Wireless Days 2025, EuCNC 2026) | 2026 | medium | benchmark-result |
| R2-6 | IBIS Table I quotes SHARP's original result as 88.12% (Inception, phase CFR) while its introduction says "up to 95%" — a competitor-table figure, not verified in SHARP itself. | same | same | 2026 | low | benchmark-result |
| R2-7 | CSI-JEPA (arXiv 2605.14171) pretrains a ViT-style JEPA encoder (6 blocks, d=256) on ~151K unlabeled windows from CSI-Bench training splits; HAR listed as **6 classes** (vs. "five-class" in CSI-Bench paper — contradiction); HAR split type not stated. Channel-aware mask + MLP head: 79.74 Acc / 80.60 F1 (Table 6); backbone ablation ViT 76.35/77.43, CNN 54.09/55.38, CNN+ViT 77.18/77.82 (Table 7). No code/weights mentioned. | https://arxiv.org/html/2605.14171 | arXiv preprint | 2026-05 | medium | benchmark-result |
| R2-8 | MORIC (arXiv 2506.12997) and DoRF (arXiv 2507.12132) cite SHARP but **do not use** the Padova 80 MHz data (own datasets; DoRF uses UTHAMO, 4 gestures, LOSO: DoRF 54.8% vs MORIC 51.5%, Table 1). Excluded from table (b). | https://arxiv.org/abs/2506.12997 ; https://arxiv.org/html/2507.12132 | arXiv preprints | 2025 | high | dataset-fact |
| R2-9 | "An Empirical Study of Domain Generalization and Test-Time Adaptation on CSI-Bench" exists per Semantic Scholar (IEEE PIMRC 2026, DOI 10.1109/PIMRC69400.2026.11711434) but its text was not found by web search. | Semantic Scholar API | IEEE PIMRC 2026 | 2026 | medium (existence only) | dataset-fact |
| R2-10 | IEEE Xplore page for the Tor Vergata paper (doc 11274992) returned empty content; no accuracy for this dataset could be retrieved from any source. | https://ieeexplore.ieee.org/document/11274992/ | IEEE | 2025 | high (absence) | dataset-fact |

## 2. Results tables (consolidated R1 + R2)

### (a) Tor Vergata (De Sanctis et al., PIMRC 2025)
| Paper | Model | Input | #cls | Split | Within | Cross | Table |
|---|---|---|---|---|---|---|---|
| De Sanctis et al. 2025 | Random Forest (GitHub README) — not DL | beamforming features + CSI | 4 | not reported ("cross-environment", 2 rooms per README) | not retrieved | not retrieved | not retrieved |
No third-party reuse found (dataset is new; Semantic Scholar search was rate-limited).

### (b) Padova 80 MHz / SHARP data
| Paper | Model | Input | #cls | Split | Within | Cross | Table |
|---|---|---|---|---|---|---|---|
| Meneghello et al. 2022 (SHARP, TMC) | Inception-style NN (per IBIS) | Doppler (phase CFR) | 7 (abstract) | cross-person/day/env | not retrieved | ">95%" worst-case avg (abstract only) | not retrieved |
| Fernandes et al. 2026 (IBIS, preprint) | Inception-BiLSTM + SVM ensemble | Doppler (phase CFR), 4-antenna vote | 5 | cross-scenario S1→S7 | not reported | 95.40 Acc / 95.21 F1 | VI |
| same | SHARP-style Inception (re-implemented baseline) | Doppler | 5 | S1→S7 | not reported | 88.16 / 88.26 | VI |
| same | IBIS / Inception | Doppler | 8 | S1→S7 | not reported | 70.25 / 38.38 (Acc only) | Fig. 6 |
| Eckhoff et al. 2026 (UniCSI, preprint) | UniCSI FM (full FT) | amplitude | 8 | cross-env | not reported | 71.06 macro-F1 | 3 |
| same | Padded ViT (full FT) | amplitude | 8 | cross-env | not reported | 75.71 macro-F1 | 3 |
| same | From scratch | amplitude | 8 | cross-env | not reported | 58.50 macro-F1 | 3 |
| Yin et al. 2026 (SRV-NN, preprint) | Transformer encoder + SRV classifier | raw CSI | 9 | not reported (**leakage risk unknown**) | 0.93 acc (avg over sampling rates) | not reported | IV |
Note: class counts differ across reusers (5/7/8/9) — each paper uses a different subset of the SHARP activities; numbers are not directly comparable.

### (c) CSI-Bench HAR
| Paper | Model | Input | #cls | Split | Within Acc/F1 | Cross Acc/F1 | Table |
|---|---|---|---|---|---|---|---|
| Zhu et al. 2025 (CSI-Bench) | Transformer single-task / multi-task | amplitude | 5 | in-dist (construction not confirmed) | 75.40/75.49 ; 88.06/86.00 | — | 4 |
| same | ViT | amplitude | 5 | cross-dev / cross-env / cross-user | not retrieved | 66.33/63.65 ; 58.87/51.86 ; 59.00/51.48 | 13 |
| same | ResNet18 | amplitude | 5 | same | not retrieved | 66.21/63.57 ; 57.98/50.90 ; 59.24/52.07 | 13 |
| same | PatchTST | amplitude | 5 | same | not retrieved | 61.61/58.05 ; 56.85/49.55 ; 56.44/49.25 | 13 |
| same | Transformer | amplitude | 5 | same | — | 61.82/57.80 ; 54.92/47.17 ; 54.72/46.67 | 5, 13 |
| same | TimeSformer-1D | amplitude | 5 | same | not retrieved | 60.24/55.70 ; 54.65/46.63 ; 54.95/45.74 | 13 |
| same | LSTM | amplitude | 5 | same | not retrieved | 60.57/57.04 ; 53.65/46.22 ; 53.33/45.70 | 13 |
| same | MLP | amplitude | 5 | same | not retrieved | 56.33/50.79 ; 52.15/43.45 ; 52.06/42.05 | 13 |
| CSI-JEPA 2026 (preprint) | JEPA ViT, frozen + MLP head | amplitude | 6 (sic) | HAR test split, type not stated | 79.74/80.60 | not reported | 6 |
| UniCSI 2026 (preprint) | UniCSI / padded ViT / scratch | amplitude | multi-task (all CSI-Bench subsets) | **random — leakage-prone** | 90.67 / 91.16 / 80.19 macro-F1 | not reported | 3 |

## 3. Paper list (new in R2; R1 list still applies)
6. Eckhoff D., Kang H., Chen Z., Chuai J., "UniCSI: Towards a Universal Wi-Fi CSI Encoder for Ubiquitous Human Sensing," arXiv 2610.09559, 2026. Preprint. Code/weights: not mentioned.
7. Fernandes A.M., Del Monego H.I., Chang B.S., Munaretto A., Fontes H., Campos R., "IBIS: A Hybrid Inception-BiLSTM and SVM Ensemble for Robust Doppler-based Human Activity Recognition," arXiv 2510.24936 (v3, 2026). Preprint (earlier versions: Wireless Days 2025, DOI 10.1109/WD67713.2025.11302741; EuCNC/6G Summit 2026). Code: "will be made available" — not public.
8. "CSI-JEPA: Towards Foundation Representations for Ubiquitous Sensing with Minimal Supervision," arXiv 2605.14171, 2026. Preprint. Authors not captured. Code/weights: not mentioned.
9. Hasanzadeh N., Valaee S., "MORIC: CSI Delay-Doppler Decomposition for Robust Wi-Fi-based HAR," arXiv 2506.12997 (S2 lists TPAMI). Does not use target datasets.
10. Hasanzadeh N., Valaee S., "DoRF: Doppler Radiance Fields for Robust HAR Using Wi-Fi," arXiv 2507.12132 (S2 lists CAMSAP 2025). Does not use target datasets.
11. "An Empirical Study of Domain Generalization and Test-Time Adaptation on CSI-Bench," IEEE PIMRC 2026, DOI 10.1109/PIMRC69400.2026.11711434. Peer-reviewed; content not read.

## 4. Leads not chased
- SHARP per-scenario tables (S1–S7, cross-person/day/env): read the TMC PDF locally (needs a PDF text extractor; WebFetch could not decode). Also the 80 MHz dataset ComMag paper (arXiv 2305.03170).
- PIMRC 2026 CSI-Bench DG/TTA study (IEEE Xplore); "Towards Generalizable Wireless Sensing Models via Pre-training on Multi-Source Datasets" (SenSys 2026, 10.1145/3774906.3802759); AmbientFM (2602.11200); FSTC-Encoder (2608.08439); CSI-Agent (2609.31990); OctoSense (2610.12405).
- SHARP-data reusers not read: Trajectory-Guided Tokenization (2610.06288); DoRF++ (2608.08381); XAI2CSI (2608.31034); EuCNC hybrid (2602.06983); ASOC 2026 Doppler-guided contrastive (10.1016/j.asoc.2026.116674); Multi-Radio Audit (10.65091/icicset.v3i1.78); "Time matters" (10.1016/j.iot.2025.101634); SIGCOMM 2026 "Mind the Generalization Gap" (10.1145/3789240.3828835 — web search failed to surface text); Sensors 2026 "Deep-Learning-Based Baseline Evaluation of Public WiFi CSI Datasets" (10.3390/s26123821 — MDPI returned 403).
- CSI-Bench HAR in-distribution per-model table and Section 5.2 split construction (arXiv HTML 2505.21866v2, mid-document).

## 5. Looked for, not found
- Any accuracy number for the Tor Vergata dataset (HF card, GitHub README, IEEE Xplore all empty of numbers); any paper reusing it.
- SHARP's own per-scenario numbers from the paper itself (only abstract ">95%" verified).
- Split construction for CSI-Bench in-distribution and for CSI-JEPA HAR; class-count discrepancy (5 vs 6) unresolved.
- Public code/weights for UniCSI, CSI-JEPA, IBIS, SRV-NN: none seen.
