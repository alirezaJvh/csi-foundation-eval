# D4 — Classical ML vs Deep Learning & Evaluation Pitfalls — Round 2 (following leads)

Accessed: 2026-11-25. Sources: arXiv HTML/ar5iv pages read this run.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Accessed | Confidence | Class |
|---|---|---|---|---|---|---|---|
| R1 | LiteHAR (random untrained convolution kernels + ridge classifier, ROCKET-style) on the Yousefi CSI dataset with 10-fold CV, Table 1 averages: RF 0.65, HMM 0.73, SAE 0.86, LSTM 0.90, ABLSTM 0.97, LiteHAR 0.93 (6 classes) / 0.91 (7 classes). LiteHAR trains in 157.8 s vs 13,007 s for ABLSTM. RF trains in 6.09 s. | https://ar5iv.labs.arxiv.org/html/2201.09310 | arXiv preprint; arXiv comments say accepted at IEEE ICASSP 2022 | 2022-01-23 | 2026-11-25 | medium (fold composition random vs per-subject not stated) | benchmark-result / method |
| R2 | WiMANS (multi-user): each environment is split randomly 80/20. Table 2 at 5 GHz, ST-RF vs best DL: identity 89.4 vs 99.2 (Classroom), location 62.7 vs 83.1, activity 57.3 vs 64.2 (CLSTM). DL clearly wins on identity and location. On activity the gap is small (about 5–8 points) and every model is weak (≤65%). No cross-environment experiment is reported. | https://arxiv.org/html/2402.09430 | arXiv preprint v2 (ECCV acceptance NOT verified this run) | 2024-03-12 | 2026-11-25 | high | benchmark-result |
| R3 | CSI-Bench (26 environments, 35 users) has only DL baselines (MLP, LSTM, ResNet-18, Transformer, ViT, PatchTST, TimeSformer-1D). Multi-task Transformer HAR falls from 88.06% in-distribution (Table 4) to 61.82 cross-device, 54.92 cross-environment, and 54.72 cross-user (Table 5). | https://arxiv.org/html/2505.21866v2 | arXiv preprint (NeurIPS checklist present; venue not verified) | 2025 | 2026-11-25 | high | benchmark-result |
| R4 | Wearable-IMU HAR: k-fold CV inflates F1 by about 10% over subject CV, and by about 16% with overlapping windows. Overlapping windows help only under k-fold and give no gain under subject CV. Models: DT, kNN, NB, NCC. | https://ar5iv.labs.arxiv.org/html/1904.02666 | arXiv preprint (journal version not verified) | 2019 | 2026-11-25 | high | evaluation-pitfall |
| R5 | "Too Good To Be True": sliding windows plus random k-fold, and normalising before the split, inflate HAR results. Table II: MILAN RF balanced accuracy 92.91 (random) vs 60.06 (group-based); PAMAP2 GNN 90.90 vs 85.50; MHEALTH 97.61 vs 85.46. The reported drop is 5.4–33.6%. The authors recommend GroupKFold by subject or date and fitting normalisation on training data only. | https://ar5iv.labs.arxiv.org/html/2310.11950 | arXiv preprint | 2023-10 | 2026-11-25 | high | evaluation-pitfall |
| R6 | When a random split's results are corrected, the classical model also collapses: MILAN RF drops about 33 points. Leakage inflates classical ML as well as DL, so the thesis must apply honest splits to both arms. | https://ar5iv.labs.arxiv.org/html/2310.11950 | arXiv preprint | 2023-10 | 2026-11-25 | high | evaluation-pitfall |

## 2. Comparison table

| Paper | Task | Classical models | DL models | Split | Classical result | DL result | Conclusion |
|---|---|---|---|---|---|---|---|
| LiteHAR (Salehinejad & Valaee) | 6/7-activity HAR (Yousefi dataset) | RF, HMM; LiteHAR = random kernels + ridge | SAE, LSTM, ABLSTM | 10-fold CV, shuffled (subject grouping not stated) | RF 0.65; HMM 0.73; LiteHAR 0.93 (Table 1) | ABLSTM 0.97; LSTM 0.90 | Training-free features + linear classifier come within 4 points of the best DL at about 1/80 of the training time. Plain RF lags far behind. |
| WiMANS (Huang et al.) | Multi-user ID / location / activity | ST-RF | MLP, LSTM, CNN-1D/2D, CLSTM, ABLSTM, THAT | random 80/20 within each environment | activity 57.2–57.6 (Table 2, 5 GHz) | activity best 61.2–64.8 | DL wins. Activity gap is small. No honest cross-environment split. |
| CSI-Bench (Zhu et al.) | Multi-task HAR, ID, proximity | none | MLP, LSTM, ResNet-18, Transformer, ViT, PatchTST, TimeSformer-1D | in-distribution 70/15/15 + cross-user / environment / device | n/a | HAR 88.06 ID → 54.92 cross-environment (Tables 4–5) | Large OOD gap. Classical baselines missing (an opening for the thesis). |
| Dehghani et al. (IMU, not CSI) | 33 fitness activities | DT, kNN, NB, NCC | none | k-fold vs subject CV; overlapping vs non-overlapping | kNN best F1 ≈0.96 (k-fold) → ≈0.89 (subject CV) (Figs 7, 9) | n/a | Overlapping windows plus k-fold inflates results by about 16%. |
| Tello et al. (non-CSI HAR) | Smart-home and IMU HAR | RF (MILAN) | GNN (PAMAP2, MHEALTH) | random vs group-based | RF 92.91 → 60.06 bal. acc. (Table II) | GNN 97.61 → 85.46 (MHEALTH) | Inflation of 5.4–33.6%. Use grouped splits. |

## 3. Paper list

1. Salehinejad H., Valaee S. "LiteHAR: Lightweight Human Activity Recognition from WiFi Signals with Random Convolution Kernels." arXiv:2201.09310, 2022. The arXiv comment says accepted at IEEE ICASSP 2022 (peer-reviewed per that note; IEEE DOI not seen). Code: not seen.
2. Huang S., Li K., You D., Chen Y., Lin A., Liu S., Li X., McCann J.A. "WiMANS: A Benchmark Dataset for WiFi-based Multi-user Activity Sensing." arXiv:2402.09430v2, 2024. Preprint as seen; peer-reviewed venue unverified. Code: https://github.com/huangshk/WiMANS
3. Zhu G. (Jenny) et al. "CSI-Bench: A Large-Scale In-the-Wild Dataset for Multi-task WiFi Sensing." arXiv:2505.21866v2, 2025. Preprint. Code: https://github.com/Jenny-Zhu/CSI-Bench-Real-WiFi-Sensing-Benchmark ; data: https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench
4. Dehghani A., Glatard T., Shihab E. "Subject Cross Validation in Human Activity Recognition." arXiv:1904.02666, 2019. Preprint as seen. A PubMed entry (31752158) appeared in search for a related overlapping-window study and was not verified.
5. Tello A., Degeler V., Lazovik A. "Too Good To Be True: performance overestimation in (re)current practices for Human Activity Recognition." arXiv:2310.11950, 2023. Preprint.

## 4. Leads not chased

- Varga, Inventions 9(4):90, 2024, "Exposing Data Leakage in Wi-Fi CSI-Based HAR." MDPI returned 403. Europe PMC may have it.
- "A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for HAR Using Inertial Sensors," PMC6891351, Sensors 2019. In the snippet, a DT drops from 94.6% (subject-dependent) to 56.3% (subject-independent).
- arXiv:2609.09257, "Accountable and uncertainty-aware evaluation of sensor-based AI under distribution shift." The snippet gives the overlap formula (L−s)/L. Not verified.
- Alhussni FR3 sensing project page: per-capture windows leak under random splits. Grey literature.
- U. Ottawa thesis (classical 68% > DL 43%) and the UTFPR ESP32 RF cross-environment thesis (72.3–74.6%). Snippets only.
- Wi-Fi sensing generalizability survey, arXiv 2503.08008. It may catalogue split protocols.
- WiTTA-Bench (CVPR 2026 supplemental): test-time adaptation benchmark, possibly cross-environment.
- CSI-Bench Table 5 for the other DL models. Only Transformer numbers were read.

## 5. Looked for, not found

- A CSI paper that compares classical vs DL under leave-one-environment-out with the same features and protocol, other than OpenCSI (preprint, a single small MLP).
- A CSI-specific quantification of overlapping-window or temporal-autocorrelation leakage (same-session random window splits). The available evidence is from IMU and smart-home HAR (Dehghani; Tello) and on subject leakage in CSI (Varga). The window/session leakage effect in CSI is not quantified in any source retrieved this run.
- Evidence that Kapoor & Narayanan is cited by CSI sensing papers. Not checked this run.
- Journal DOIs for SenseFi (Patterns) and Kapoor & Narayanan (Patterns). Not seen; cite via arXiv/PMC.
