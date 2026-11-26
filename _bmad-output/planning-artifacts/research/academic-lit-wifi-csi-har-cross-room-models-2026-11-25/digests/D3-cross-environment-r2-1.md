# D3 — Cross-environment failure of Wi-Fi CSI HAR and fixes — Round 2 digest

Accessed: 2026-11-25. Round 2 followed leads from Round 1: Doppler features (SHARP) and independent replication of them, SSL benchmarks, DG frameworks, PEFT/adapters on a frozen backbone, test-time adaptation (TTA), and CrossSense.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Confidence | Class |
|---|---|---|---|---|---|---|
| R1 | SHARP extracts Doppler from phase-sanitised CFR, using the strongest path as reference, so it reflects moving scatterers and suppresses static ones. It is trained on 1 env, 1 person, 1 day (S1). It reports 99.79% on a new environment with the same person (S6) and 95.99% on new env + day + person (S7) (Table 3). | https://ar5iv.arxiv.org/html/2103.09924 | arXiv preprint 2103.09924; IEEE TMC 2022 per search result (peer-reviewed) | 2021 / 2022 | high (numbers); medium (venue) | method / benchmark-result |
| R2 | **Independent replication contradicts R1.** In "Exposing the CSI" (PerCom 2023), "SHARP failed to generalize to new environments… In the best cases, the system did only slightly better than a random choice" (Sec. V.C; chance is about 8% for 12 classes). The authors blame "macroscopic differences" between rooms (size, clutter), and note that SHARP's original rooms were of similar size. | https://ar5iv.labs.arxiv.org/html/2302.00992 | IEEE PerCom 2023 (accepted per arXiv comment; peer-reviewed) | 2023-02 | high | mechanism / benchmark-result |
| R3 | Mechanism: the best bandwidth depends on the room. In the small cluttered office accuracy fell as bandwidth increased, and the large hall showed the opposite trend. So the activity signature is entangled with room multipath (Fig. 12). | https://ar5iv.labs.arxiv.org/html/2302.00992 | IEEE PerCom 2023 | 2023 | high | mechanism |
| R4 | Mechanism (WiTTA-Bench): domain shifts form a "physics-induced hierarchy". Environment changes alter multipath statistics, subject changes alter temporal-spectral geometry, and hardware changes reshape the whole feature manifold. Online TTA handles mild drift. TTDA is needed for deeper (hardware) distortions but is hyperparameter-sensitive. It covers 20 TTA methods. | https://cvpr.thecvf.com/virtual/2026/poster/37157 | CVPR 2026 (peer-reviewed) | 2026 | medium (abstract only, no numbers seen) | mechanism / benchmark-result |
| R5 | DGSense (VAE virtual-sample generation plus episodic training): WiFi gesture, 4 rooms, leave-one-room-out, gives 81.7% on the new room vs 97.8% in-domain. Without DG it gets about 20% on the new room (Sec. IV-C, Fig. 7c). New user + new room: 80.6%. No target data is used. | https://arxiv.org/html/2502.08155v1 | arXiv preprint | 2025-02 | high | method / benchmark-result |
| R6 | SSL benchmark (Xu et al.): compares SwAV, SimCLR, MoCo, Rel-Pos and MAE on UT-HAR, SignFi and Widar. **MAE gives the most robust linear-eval features under user/room/receiver shift.** On room shift MAE beats other SSL by >29% in one linear-eval setting (Fig. 4a). Fine-tuning ResNet gains >17% over linear eval. In-domain linear eval stays below supervised (Widar_R2: MAE 69.2% vs supervised 86.3%, Table 5). | https://ar5iv.labs.arxiv.org/html/2308.02412 | arXiv preprint | 2023-08 | high | benchmark-result |
| R7 | SSL with a frozen backbone and adapters (Custance et al.): on WiAR, linear probe 61.3%, bottleneck adapters 98.84% (30K params), full fine-tune 99.67% (1.09M params) (Table II). Adapters recover nearly all of full-FT accuracy at about 3% of the parameters. The cross-room split is not clearly defined in the paper. | https://arxiv.org/html/2601.02203v1 | arXiv preprint | 2026-01 | medium (protocol ambiguity) | benchmark-result |
| R8 | CrossSense (MobiCom 2018): a roaming model synthesises target-site training samples, plus a mixture of experts. Cross-site accuracy rises from about 20% to over 80% (gait) and over 90% (gesture) (abstract). | https://eprints.lancs.ac.uk/id/eprint/126425 ; DOI 10.1145/3241539.3241570 | ACM MobiCom 2018 (peer-reviewed) | 2018 | medium (abstract via search) | method |
| R9 | DATTA combines domain-adversarial training, TTA and weight resetting for cross-domain WiFi HAR on unseen target domains. | https://arxiv.org/abs/2411.13284 | arXiv 2411.13284; WACV 2026 per CVF supplement listing (peer-reviewed) | 2024-11 / 2026 | medium (no numbers seen) | method |
| R10 | CAPC (CPC + Barlow Twins SSL, uplink/downlink CSI augmentation): when transferred to an unseen dataset with a different task and environment, it gains +24.7 points over supervised and +1.8 over other SSL (abstract only, no absolute numbers). | https://arxiv.org/abs/2410.01825 | arXiv preprint | 2024-09 | medium | method |
| R11 | UniCSI: a physics-informed RF tokenizer (fractional spectral position) plus a spectral aggregator, pretrained on 25 heterogeneous datasets. It claims better cross-domain transfer, but the abstract gives no numbers. | https://arxiv.org/abs/2610.09559 | arXiv preprint | 2026-10-07 | low (no numbers) | method |

## 2. Methods table

| Method | Family | Dataset | Held-out domain | In-domain acc | Cross-domain acc | Target labels needed | Code |
|---|---|---|---|---|---|---|---|
| SHARP | Env-independent feature (Doppler) | own: 3 rooms, 3 people | train S1; test new env/person/day | 99.59% (S1) | 95.99–99.79% (orig.); about chance level in independent replication (Exposing the CSI) | 0 | Dataset and code released (per authors; URL not captured) |
| DGSense | DG (VAE augmentation + episodic) | own: 4 rooms, 6 users | leave-one-room-out | 97.8% | 81.7% (no-DG about 20%) | 0 | not found |
| AirFi (R1) | DG | own 4 rooms / Widar3.0 | leave-one-room-out | – | about 87–93% / 93.6–95.2% | 0 (10-shot about 92–96%) | not stated |
| CrossSense | Transfer + MoE, synthetic target samples | own | cross-site | – | gait >80%, gesture >90% (from about 20%) | per abstract: little or no new target data (unverified detail) | unverified |
| SSL benchmark (MAE best) | SSL (linear eval / FT) | UT-HAR, SignFi, Widar | user / room / receiver | Widar_R2 LE 69.2% | figures only | linear head or FT on target | not found |
| SSL + adapters (Custance) | SSL + PEFT on frozen backbone | WiFlow (2 rooms), WiAR | ambiguous | – | WiAR: LP 61.3%, adapter 98.8%, FT 99.7% | 1–15 shots / full | not found |
| WiTTA-Bench (20 TTA methods) | Test-time adaptation | new paired multi-device + others | cross-env / subject / device | n/e | n/e | 0 (unlabelled target stream) | not found |
| DATTA | Adversarial + TTA | n/e | unseen domains | n/e | n/e | 0 (unlabelled) | n/e |
| CAPC | SSL (CPC + Barlow Twins) | n/e | unseen dataset/env | n/e | +24.7 points vs supervised | fewer labels (unspecified) | not found |
| UniCSI | Universal encoder (tokenizer) | 25 datasets | n/e | n/e | n/e | n/e | not found |

## 3. Paper list (new in R2)

1. Meneghello F., Garlisi D., Dal Fabbro N., Tinnirello I., Rossi M. "SHARP: Environment and Person Independent Activity Recognition with Commodity IEEE 802.11 Access Points." arXiv:2103.09924. Published in IEEE TMC 2022 per search result (peer-reviewed). *Co-author list beyond Meneghello is from prior knowledge, unverified.*
2. Cominelli M., Gringoli F., Restuccia F. "Exposing the CSI: A Systematic Investigation of CSI-based Wi-Fi Sensing Capabilities and Limitations." IEEE PerCom 2023. Peer-reviewed. arXiv:2302.00992.
3. Zhou R., Cheng Y., Li S., Zhang H., Liu C. "DGSense: A Domain Generalization Framework for Wireless Sensing." arXiv:2502.08155, 2025. Preprint.
4. Xu K., Wang J., Zhu H., Zheng D. "Evaluating Self-Supervised Learning for WiFi CSI-Based Human Activity Recognition" (title per prior knowledge; arXiv page seen). arXiv:2308.02412. Preprint (a later ACM TOSN version is an unverified belief).
5. Custance O., Khan S., Parkinson S., Sheng Q.Z. "Parameter-Efficient Domain Adaption for CSI Crowd-Counting via Self-Supervised Learning with Adapter Modules." arXiv:2601.02203, 2026. Preprint.
6. Zhang J., Tang Z., Li M., Fang D., Nurmi P., Wang Z. "CrossSense: Towards Cross-Site and Large-Scale WiFi Sensing." ACM MobiCom 2018, pp. 305–320. Peer-reviewed. DOI 10.1145/3241539.3241570. *Authors beyond Zhang from prior knowledge.*
7. Li B., Wang Q., Lu J., Zhang L., Liu Y., Zhu C., Cui W. "WiTTA-Bench: Benchmarking Test-Time Adaptation for WiFi Sensing." CVPR 2026. Peer-reviewed. https://cvpr.thecvf.com/virtual/2026/poster/37157
8. Strohmayer J., Kampel M. (authors per CVF supplement filename) "DATTA: Domain-Adversarial Test-Time Adaptation for Cross-Domain WiFi-Based Human Activity Recognition." arXiv:2411.13284; WACV 2026. Peer-reviewed.
9. Barahimi B., Tabassum H., Omer M., Waqar O. "Context-Aware Predictive Coding: A Representation Learning Framework for WiFi Sensing." arXiv:2410.01825, 2024. Preprint.
10. Eckhoff D., Kang H., Chen Z., Chuai J. "UniCSI: Towards a Universal Wi-Fi CSI Encoder for Ubiquitous Human Sensing." arXiv:2610.09559, 2026. Preprint.

Combined with R1: 20 papers in total (including the survey and M-FUDA).

## 4. Leads not chased

- WiTTA-Bench full paper PDF (openaccess.thecvf.com) for source-only vs TTA numbers on cross-env. **This is the highest-value next fetch for the thesis decision.**
- DATTA numbers (arXiv 2411.13284).
- UniCSI full text (cross-env protocol, frozen vs FT).
- SSL tutorial-survey arXiv 2506.12052 (quantitative SSL comparison).
- UniCrossFi (2310.06328), WiAnchor (2510.17816), DGAR (2503.17667), FM-Fi (2410.19766), Strohmayer & Kampel augmentation (2401.00964), IBIS (2510.24936; also reports SHARP reproduction difficulty).
- CARM, WiAdapt, WiGr originals, Widar3.0 TPAMI per-factor tables.

## 5. Looked for and could not find

- EI (MobiCom 2018) WiFi cross-env numbers: the PDF was binary and no local PDF extractor was available.
- Absolute cross-environment numbers for WiTTA-Bench, DATTA, CAPC and UniCSI (only abstracts were seen).
- Code links for DGSense, AirFi, 2511.18792 and UniCSI.
- A clean cross-room protocol in the adapter paper (2601.02203).
- A head-to-head comparison of frozen-FM + PEFT vs DG vs TTA on the same unseen-room split. No paper found does this, which is a possible gap for the thesis to fill.
