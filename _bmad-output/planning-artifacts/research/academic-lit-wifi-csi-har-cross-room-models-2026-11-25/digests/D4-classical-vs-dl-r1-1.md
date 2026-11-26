# D4 — Classical ML vs Deep Learning & Evaluation Pitfalls in Wi-Fi CSI HAR — Round 1

Accessed for all sources: 2026-11-25. Evidence is what was retrieved this run (abstract pages, arXiv HTML/ar5iv, Europe PMC full-text XML). Where a number could not be read in the original, it is marked as such.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Accessed | Confidence | Class |
|---|---|---|---|---|---|---|---|
| C1 | SenseFi benchmarks only deep models (MLP, CNN-5, ResNet-18/50/101, RNN, GRU, LSTM, BiLSTM, CNN+GRU, ViT). No classical ML baseline (SVM/RF/kNN) is benchmarked. | https://arxiv.org/html/2207.07859v3 | arXiv preprint (v3); abstract page says "Accepted by Patterns, Cell Press" | v3 2023-02-17 | 2026-11-25 | high | benchmark-result |
| C2 | SenseFi uses an 8:2 stratified train/test split on all four datasets (UT-HAR, Widar, NTU-Fi HAR, NTU-Fi Human-ID). It does not split by user, session, or environment. The paper notes that UT-HAR was segmented with a sliding window, which repeats data across samples. | https://arxiv.org/html/2207.07859v3 | same | same | 2026-11-25 | high | evaluation-pitfall |
| C3 | SenseFi Table III (accuracy %): UT-HAR is best with ResNet-18 at 98.11. NTU-Fi HAR is best with MLP and BiLSTM, both 99.69. On Widar, all models score 47–72. The paper's text gives Widar ResNet numbers (17.91/19.47/14.47) that conflict with the table (71.70/68.56/68.71). | https://arxiv.org/html/2207.07859v3 | same | same | 2026-11-25 | medium (internal inconsistency) | benchmark-result |
| C4 | On the NTU-Fi HAR dataset in SenseFi, a plain MLP (99.69%) matches the best recurrent model and beats ResNets and ViT (93.75%). Under this random split, model capacity does not decide the result. | https://arxiv.org/html/2207.07859v3 | same | same | 2026-11-25 | high | benchmark-result |
| C5 | ImgFi (IEEE Sensors J. 2023; recurrence-plot CNN) reported ~99.9% precision on WiAR. Varga retrained it: 99.0% with the original non-subject split, but only 23.4% precision / 22.0% F1 with a subject-based split. On Widar3.0 the numbers are 99.5% and 47.4% precision / 43.9% F1 (Tables 4–5). | Europe PMC full text PMC11124867; https://mdpi.com/1424-8220/24/10/3159 | MDPI Sensors 24(10):3159 (peer-reviewed) | 2024-05 | 2026-11-25 | high | evaluation-pitfall |
| C6 | Moshiri et al. CSI-HAR benchmark (3 volunteers, 7 activities). Under the original split, retrained models reproduce the published accuracy. Under a subject-disjoint split (2 people train, 1 test), Table 3 drops as follows: 2D-CNN 92.2→66.4, 1D-CNN 86.9→55.0, LSTM 89.3→61.8, BLSTM 93.6→62.2. | Europe PMC full text PMC11679234; https://www.mdpi.com/1424-8220/24/24/8201 | MDPI Sensors 24(24):8201 (peer-reviewed) | 2024-12 | 2026-11-25 | high | evaluation-pitfall |
| C7 | Yousefi et al.: on their 6-activity office dataset, Random Forest (100 trees, PCA+STFT features) gets per-class accuracy of 0.49–0.88 and LSTM on raw amplitude gets 0.81–0.97 (Table I). RF beat SVM, logistic regression, and decision tree, which are not reported. The split is not specified. | https://ar5iv.labs.arxiv.org/html/1708.07129 | arXiv preprint (IEEE Commun. Mag. venue NOT verified) | 2017-08 | 2026-11-25 | medium | benchmark-result |
| C8 | OpenCSI: binary occupancy on ESP32 mesh networks, trained in one room and tested zero-shot in another. On the same calibrated Z-score features, RF scores F1 0.978 on A→B and a 64-64 MLP scores 0.675. The authors say the transfer property holds for RF but not for deep classifiers on the same features. RF results are in Table II. One failing direction: C→B 0.524. | https://arxiv.org/html/2607.26665 | arXiv preprint v2 | v2 2026-08-04 | 2026-11-25 | medium (single small MLP, preprint) | benchmark-result |
| C9 | Kapoor & Narayanan found leakage in at least 294 papers across 17 fields. In their civil-war case study, once leakage is fixed, the ML models no longer beat old logistic regression. | https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856 ; https://arxiv.org/abs/2207.07048v1 ; https://reproducible.cs.princeton.edu/ | Patterns (Cell Press) 2023, peer-reviewed; arXiv 2022 | 2023 | 2026-11-25 | medium (from search snippets/abstract; full text not fetched) | evaluation-pitfall |

## 2. Comparison table

| Paper | Task | Classical models | DL models | Split | Classical result | DL result | Conclusion |
|---|---|---|---|---|---|---|---|
| SenseFi (Yang et al.) | HAR, gesture, gait ID (4 datasets) | none | MLP, CNN-5, ResNet18/50/101, RNN, GRU, LSTM, BiLSTM, CNN+GRU, ViT | random stratified 8:2 (UT-HAR sliding-window overlap) | n/a | UT-HAR 98.11 (ResNet-18); NTU-Fi HAR 99.69 (MLP/BiLSTM); Widar ≤71.7 (Table III) | DL benchmark only. Random splits. Within-platform transfer favours CNN-5 (96.35%, Table IV). |
| Yousefi et al. survey | 6-activity HAR, Intel 5300 | RF (+HMM; SVM/LR/DT tried) | LSTM | not stated | RF per-class 0.49–0.88 (Table I) | LSTM 0.81–0.97 | LSTM > HMM > RF on raw-vs-feature setup. Split unknown. |
| OpenCSI (Khamaisi, Sigg, Rodrigues) | Binary occupancy, ESP32 mesh, 3 rooms | RF (100 trees) on calibrated Z-score aggregates | 2-layer MLP 64-64 | train one room, zero-shot other room | A→B F1 0.978 (Table II) | MLP A→B F1 0.675 | Classical RF transfers across rooms. The MLP on the same features does not. |
| Varga 2024a (critique of ImgFi) | HAR on WiAR, Widar3.0 | none | ImgFi CNN, ShuffleNet, VGG19, ResNet18/50 | non-subject vs subject-based | n/a | WiAR P 99.0 → 23.4; Widar3.0 99.5 → 47.4 (Tables 4–5) | Near-perfect results come from leakage. |
| Varga 2024b (Moshiri benchmark) | 7-activity HAR, 3 subjects | none | 2D-CNN, 1D-CNN, LSTM, BLSTM | original vs subject-disjoint | n/a | e.g. 2D-CNN 92.2 → 66.4 (Table 3) | Subject-disjoint split cuts accuracy by about 25–32 points. |

## 3. Paper list

1. Yang J., Chen X., Wang D., Zou H., Lu C.X., Sun S., Xie L. "SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing." arXiv:2207.07859 (DOI 10.48550/arXiv.2207.07859). The arXiv page says it was accepted by Patterns (Cell Press), so it is peer-reviewed per that note; I did not see the journal DOI. Code: https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark
2. Varga D. "Critical Analysis of Data Leakage in WiFi CSI-Based Human Action Recognition Using CNNs." Sensors 24(10):3159, 2024. DOI 10.3390/s24103159. Peer-reviewed. No code. It critiques Zhang & Jiao, ImgFi, IEEE Sensors J. 2023, DOI 10.1109/JSEN.2023.3296445.
3. Varga D. "Mitigating Data Leakage in a WiFi CSI Benchmark for Human Action Recognition." Sensors 24(24):8201, 2024. DOI 10.3390/s24248201. Peer-reviewed. Rearranged data: https://github.com/elektrische-schafen/CSI-HAR-Database
4. Yousefi S., Narui H., Dayal S., Ermon S., Valaee S. "A Survey of Human Activity Recognition Using WiFi CSI." arXiv:1708.07129, 2017. Preprint; journal venue not verified this run. Dataset reused by LiteHAR.
5. Khamaisi K., Sigg S., Rodrigues B. "OpenCSI: Self-Calibration Layer for Heterogeneous Mesh Wireless Sensor Networks." arXiv:2607.26665v2, 2026. Preprint.
6. Kapoor S., Narayanan A. "Leakage and the reproducibility crisis in machine-learning-based science." Patterns, 2023 (peer-reviewed). PMC10499856; arXiv:2207.07048. I did not see the journal DOI this run. Site: https://reproducible.cs.princeton.edu/

## 4. Leads not chased (in R1; some chased in R2)

- Varga, "Exposing Data Leakage in Wi-Fi CSI-Based HAR," Inventions 9(4):90, 2024 (https://mdpi.com/2411-5134/9/4/90). MDPI returned 403.
- U. Ottawa thesis (ruor.uottawa.ca). The search snippet says classical ML 68%, DL 43%, transfer learning 39% on kitchen activity. Not fetched; snippet only.
- Brazilian ESP32 RF undergraduate thesis (nupet.daelt.ct.utfpr.edu.br). The search snippet gives 100% same-environment and 72.3–74.6% cross-environment. Not fetched; grey literature.
- Liu et al. 2020, arXiv 2002.05770: CNN presence detection with a "new environment" claim.
- AICS 2024 paper (ceur-ws Vol-3910 p78): LOSO vs hold-out vs k-fold for Wi-Fi HAR. The PDF could not be parsed.
- Wi-Fi sensing generalizability survey, arXiv 2503.08008.

## 5. Looked for, not found (R1)

- A peer-reviewed CSI benchmark that reports classical (RF/SVM/kNN) and DL results side by side under leave-one-environment-out. None found.
- CSI-specific papers that quantify leakage from overlapping windows (as opposed to subject leakage). SenseFi mentions sliding-window repetition in UT-HAR but does not quantify it.
