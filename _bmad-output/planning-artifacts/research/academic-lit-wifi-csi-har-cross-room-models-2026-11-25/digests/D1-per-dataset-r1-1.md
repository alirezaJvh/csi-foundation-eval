# D1 — Per-dataset published results (Round 1)

Accessed for all sources: 2026-11-25. Rule: numbers only from sources fetched this run; "not reported" = not found in the fetched text; "not retrieved" = source exists but its tables could not be read this run.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Conf. | Class |
|---|---|---|---|---|---|---|
| C1 | Tor Vergata dataset paper: M. De Sanctis, R. Fallani, T. Rossi, E. Cianca, M. Ruggieri, V. Poulkov, "WiFi Sensing Through Digital Receive Beamforming and CSI", IEEE PIMRC 2025, DOI 10.1109/PIMRC62392.2025.11274992; Asus RT-AC86U + Nexmon, 802.11ac VHT 80 MHz; classes empty / sitting / standing / walking; two indoor office environments. | https://huggingface.co/datasets/aselya9185/wifi-csi-human-activities | Hugging Face dataset card (points to IEEE PIMRC, peer-reviewed) | 2025 | high (metadata) | dataset-fact |
| C2 | The public code for the Tor Vergata dataset uses a **Random Forest** classifier on beamforming-derived features (optimal beam angle θ, CSI distance) after pilot interpolation / phase calibration; no CNN/LSTM is mentioned; the README says it was evaluated on "cross-environment activity recognition" in two offices but gives no numbers and no split protocol. | https://github.com/aselya9185/har-wifi-csi | GitHub (accompanies Tor Vergata MSc thesis by A. Ussenova) | 2025 | medium (README only) | method |
| C3 | Tor Vergata dataset on HF: 322 rows in a single "train" split, 4.12 GB, released "for research and educational purposes" (no SPDX license). | HF card above | Hugging Face | 2025 | high | dataset-fact |
| C4 | SHARP (Meneghello, Garlisi, Dal Fabbro, Tinnirello, Rossi), IEEE TMC 2022, DOI 10.1109/TMC.2022.3185681, arXiv 2103.09924: Doppler from cleaned CFR phase on 80 MHz; abstract claims average accuracy >95% in the worst case where person, day and/or environment differ from training; code stated public. | https://arxiv.org/abs/2103.09924 | IEEE TMC (peer-reviewed); arXiv v2 | 2022 | high (abstract) | benchmark-result |
| C5 | Search-engine snippet attributes to SHARP "average accuracy of 96% ... four activities (walking, running, jumping, sitting) in the most challenging scenario" and "at least 95.99%" in unknown environments. Not read in the paper's table this round — treat as unverified until R2. | WebSearch snippet (ResearchGate / arXiv) | — | — | low | benchmark-result |
| C6 | Padova 80 MHz dataset descriptor: "A CSI Dataset for Wireless Human Sensing on 80 MHz Wi-Fi Channels", IEEE Communications Magazine 2023, DOI 10.1109/MCOM.005.2200720, arXiv 2305.03170; >13 h of CSI, 23.6 GB (search snippet of IEEE DataPort). | https://ieee-dataport.org/documents/csi-dataset-wireless-human-sensing-80-mhz-wi-fi-channels ; Semantic Scholar API | IEEE ComMag (peer-reviewed) | 2023 | medium | dataset-fact |
| C7 | CSI-Bench (Zhu et al., NeurIPS 2025 D&B, arXiv 2505.21866): 26 environments, 35 users, 16 device types, >461 h; HAR is a 5-class task in the multi-task joint dataset (41.5k samples, 6 users, 6 environments, 11 devices, 70/15/15 split, Table 2); input amplitude-only CSI, 5-s segments. | https://arxiv.org/html/2505.21866v2 | NeurIPS 2025 D&B (peer-reviewed) | 2025 | high | dataset-fact |
| C8 | CSI-Bench HAR held-out domains: Cross-User = U02, Cross-Environment = E05, Cross-Device = Amazon Plug, Echo Spot (Appendix A.9). In-distribution split construction (random by sample vs. by session) was not found in the fetched text. | same | same | 2025 | medium | dataset-fact |
| C9 | CSI-Bench HAR, Transformer: task-specific 75.40±0.93 Acc / 75.49±0.73 F1; multi-task joint 88.06±0.76 / 86.00±2.05 (Table 4). | same | same | 2025 | high | benchmark-result |
| C10 | CSI-Bench HAR cross-domain (Table 13, 3 runs): best cross-env is ViT 58.87 Acc / 51.86 F1; best cross-device ViT 66.33 / 63.65; best cross-user ResNet18 59.24 / 52.07; all seven baselines fall to ~52–59% acc cross-env/cross-user from 75–88% in-distribution (Transformer). | same | same | 2025 | high | benchmark-result |
| C11 | CSI-Bench data on Kaggle; code at github.com/Jenny-Zhu/CSI-Bench-Real-WiFi-Sensing-Benchmark. | arXiv page via search | — | 2025 | medium | dataset-fact |
| C12 | SRV-NN (transformer encoder + sampling-rate-versatile classifier) reports avg accuracy 0.93 on the "SHARP" dataset (6,300 samples, 9 classes, 173 Hz, 80 MHz, AC86U/Nexmon), averaged over test sampling rates (Table IV); split protocol not visible in fetched text. | https://arxiv.org/html/2605.08308 | arXiv preprint (S2 lists IEEE TMC) | 2026-05 | medium | benchmark-result |
| C13 | Semantic Scholar lists 142 citations of SHARP, 41 of the 80 MHz dataset paper, 40 of CSI-Bench (lists in §4). | api.semanticscholar.org | Semantic Scholar | — | high | dataset-fact |

## 2. Results tables

### (a) Tor Vergata (De Sanctis et al., PIMRC 2025)
| Paper | Model | Input | #cls | Split | Within-domain | Cross-domain | Table |
|---|---|---|---|---|---|---|---|
| De Sanctis et al. 2025 (PIMRC) | Random Forest (per GitHub README) — **not deep learning** | Beamforming-derived features (θ, CSI distance) + CSI | 4 | not reported (README mentions "cross-environment", 2 rooms) | not retrieved | not retrieved | not retrieved (paper on IEEE Xplore not read) |
No reuse of this dataset by another paper found in Round 1.

### (b) Padova 80 MHz / SHARP
| Paper | Model | Input | #cls | Split | Within-domain | Cross-domain | Table |
|---|---|---|---|---|---|---|---|
| Meneghello et al. 2022 (SHARP, TMC) | NN (inception-style CNN — unverified) | Doppler from sanitized CFR phase | 7 in abstract (4 in snippet) | cross-person / cross-day / cross-environment | not retrieved | ">95%" worst-case avg (abstract) | not retrieved |
| Yin et al. 2026 (SRV-NN, arXiv 2605.08308) | Transformer encoder + SRV classifier; baselines CNN, BiLSTM, GRU, CNN-GRU | raw CSI amplitude matrices | 9 (their SHARP subset count) | not reported in fetched text — **possible random-sample split; leakage risk unknown** | 0.93 avg over sampling rates | not reported | IV |

### (c) CSI-Bench HAR (5 classes, amplitude-only, Transformer etc.)
| Model | In-dist Acc/F1 | Cross-Device Acc/F1 | Cross-Env Acc/F1 | Cross-User Acc/F1 | Table |
|---|---|---|---|---|---|
| Transformer (task-specific) | 75.40 / 75.49 | — | — | — | 4 |
| Transformer (multi-task) | 88.06 / 86.00 | 61.82 / 57.80 | 54.92 / 47.17 | 54.72 / 46.67 | 4, 5, 13 |
| LSTM | not retrieved | 60.57 / 57.04 | 53.65 / 46.22 | 53.33 / 45.70 | 13 |
| MLP | not retrieved | 56.33 / 50.79 | 52.15 / 43.45 | 52.06 / 42.05 | 13 |
| PatchTST | not retrieved | 61.61 / 58.05 | 56.85 / 49.55 | 56.44 / 49.25 | 13 |
| ResNet18 | not retrieved | 66.21 / 63.57 | 57.98 / 50.90 | 59.24 / 52.07 | 13 |
| TimeSformer-1D | not retrieved | 60.24 / 55.70 | 54.65 / 46.63 | 54.95 / 45.74 | 13 |
| ViT | not retrieved | 66.33 / 63.65 | 58.87 / 51.86 | 59.00 / 51.48 | 13 |
Note: in-distribution split construction not confirmed — if random-by-sample, in-distribution numbers are leakage-prone.

## 3. Paper list
1. De Sanctis M., Fallani R., Rossi T., Cianca E., Ruggieri M., Poulkov V., "WiFi Sensing Through Digital Receive Beamforming and CSI," IEEE PIMRC 2025. Peer-reviewed. DOI 10.1109/PIMRC62392.2025.11274992. Code: github.com/aselya9185/har-wifi-csi (RF, no weights); data: HF aselya9185/wifi-csi-human-activities.
2. Meneghello F., Garlisi D., Dal Fabbro N., Tinnirello I., Rossi M., "SHARP: Environment and Person Independent Activity Recognition with Commodity IEEE 802.11 Access Points," IEEE TMC 2022. Peer-reviewed. DOI 10.1109/TMC.2022.3185681; arXiv 2103.09924. Code: stated public (repo URL not seen this round).
3. Meneghello F. et al., "A CSI Dataset for Wireless Human Sensing on 80 MHz Wi-Fi Channels," IEEE Communications Magazine 2023. Peer-reviewed. DOI 10.1109/MCOM.005.2200720; arXiv 2305.03170. Data: IEEE DataPort.
4. Zhu G. et al., "CSI-Bench: A Large-Scale In-the-Wild Dataset for Multi-task WiFi Sensing," NeurIPS 2025 D&B. Peer-reviewed. arXiv 2505.21866; proceedings.neurips.cc. Code+data public (GitHub, Kaggle).
5. Yin G., Zhang J., Shen G., Cotton S.L., "Practical Wi-Fi-based Motion Recognition Under Variable Traffic Patterns," arXiv 2605.08308 (2026). Preprint (S2 lists IEEE TMC — unverified). Code: not seen.

## 4. Leads not chased (Round 1) — candidates from Semantic Scholar citation lists
SHARP / 80 MHz citers likely reporting on the Padova data: MORIC (arXiv 2506.12997, TPAMI); DoRF (2507.12132, CAMSAP 2025); DoRF antenna selection (2509.15129, ICASSP); DoRF++ (2608.08381); IBIS (2510.24936); UniCSI (2610.09559); Trajectory-Guided Tokenization of Complex CSI (2610.06288); XAI2CSI (2608.31034, WiMob 2026); Hybrid DL bandwidth-constrained (2602.06983, EuCNC 2026); Low-latency domain-adaptive HAR, Doppler-guided raw CSI contrastive (ASOC 2026, 10.1016/j.asoc.2026.116674); "Mind the Generalization Gap: Lessons from Reproducing Research on ML for Wireless Networks" (SIGCOMM 2026, 10.1145/3789240.3828835); "A Multi-Radio Audit of Subject-Dependent Performance in Recent Public WiFi CSI Datasets" (10.65091/icicset.v3i1.78); "Time matters" (IoT 2025, 10.1016/j.iot.2025.101634); Channel phase processing (2303.16873); Exposing the CSI (2302.00992); GenFi (ICC 2025); Layout Robust Zero Shot (ICASSP 2026); Prototype contrastive (Neurocomputing 2026).
CSI-Bench citers: "An Empirical Study of Domain Generalization and Test-Time Adaptation on CSI-Bench" (PIMRC 2026, 10.1109/PIMRC69400.2026.11711434); UniCSI (2610.09559); CSI-JEPA (2605.14171); AmbientFM (2602.11200); CSI-Agent (2609.31990); FSTC-Encoder (2608.08439); "Towards Generalizable Wireless Sensing Models via Pre-training on Multi-Source Datasets" (SenSys 2026); "Deep-Learning-Based Baseline Evaluation of Public WiFi CSI Datasets" (Sensors 2026, 10.3390/s26123821); OctoSense (2610.12405); CSI-TextBench (2610.34616).
Tor Vergata: no citing paper found; IEEE Xplore abstract not fetched.

## 5. Looked for, not found (Round 1)
- SHARP per-scenario table numbers: arXiv PDF fetched but text not extractable (compressed PDF; no local pdftotext). 
- Tor Vergata accuracies: not on HF card or GitHub README.
- CSI-Bench HAR in-distribution numbers per model (only Transformer in Table 4) and the in-distribution split construction.
