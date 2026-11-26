# D5 — Surveys & Canon — Round 2 (leads, verification)

Accessed for all entries: 2026-11-25. Builds on D5-surveys-canon-r1-1.md (entries there not repeated unless corrected).

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Confidence | Class |
|---|---|---|---|---|---|---|
| R2-C1 | Ma/Zhou/Wang ACM CSUR 2019 survey has 492 citations on Semantic Scholar (as of access date). Other S2 lookups hit HTTP 429; no further counts obtained | https://api.semanticscholar.org/graph/v1/paper/DOI:10.1145/3310194 | Semantic Scholar API | 2019 paper | High (count is S2 only; Google Scholar typically higher, not checked) | survey |
| R2-C2 | CORRECTION/RESOLUTION: Yousefi et al. survey DOI = 10.1109/MCOM.2017.1700082, IEEE Commun. Mag. 55(10):98–104, 2017. DOI 10.1109/MCOM.2017.1700081 is a DIFFERENT paper ("Human Behavior Recognition Using Wi-Fi CSI: Challenges and Opportunities", pp. 112–117). arXiv 1708.07129 v1 23 Aug 2017 carries the title "A Survey of Human Activity Recognition Using WiFi CSI" (no journal-ref on arXiv page) | https://arxiv.org/abs/1708.07129 ; https://www.bohrium.com/paper-details/a-survey-on-behavior-recognition-using-wifi-channel-state-information/813093193699557377-2442 ; https://unpaywall.org/10.1109%2FMCOM.2017.1700081 | IEEE Communications Magazine | 2017-10 | Medium-High (DOI from secondary listing, not IEEE Xplore directly) | survey + dataset (UT-HAR) |
| R2-C3 | Generalizability survey verified: authors Fei Wang, Tingting Zhang, Wei Xi, Han Ding, Ge Wang, Di Zhang, Yuanhao Cui, Fan Liu, Jinsong Han, Jie Xu, Tony Xiao Han; accepted IEEE COMST 2026; DOI 10.1109/COMST.2026.3670854; v4 10 Mar 2026 | https://arxiv.org/abs/2503.08008 | IEEE Communications Surveys & Tutorials | 2026 | High | survey |
| R2-C4 | IEEE Std 802.11bf-2025 ("Enhancements for Wireless LAN Sensing", Amendment 4) approved by IEEE SA Board 2025-05-28, published 2025-09-26; covers 1–7.125 GHz and >45 GHz; active standard | https://webstore.ansi.org/standards/ieee/ieee80211bf2025 ; https://grouper.ieee.org/groups/802/11/email/stds-802-11/msg09024.html | IEEE SA | 2025-09 | High | standard |
| R2-C5 | Jiang, Pan, Han et al. "A Comprehensive Survey of Large AI Models for Future Communications: Foundations, Applications and Challenges" — LLMs, LVMs, LMMs, world models in comms | https://arxiv.org/abs/2505.03556 | arXiv | 2025-05 | Medium | survey (LAM) |
| R2-C6 | WLAM survey title: "Wireless Large AI Model: Shaping the AI-Empowered Future of 6G and Beyond" (Zhu, Wang et al.), Sci China Inf Sci | https://arxiv.org/pdf/2504.14653 | arXiv; Sci China Inf Sci (per search, unverified on publisher) | 2025 | Medium | survey (LAM) |
| R2-C7 | Masked-autoencoder FM pretraining on 14 CSI datasets (~1.3M samples, 4 device types) improves zero-shot cross-domain accuracy 2.2–15.7% over supervised; data scale helps more than model size | https://arxiv.org/abs/2511.18792 | arXiv | 2025-11 | Medium (abstract-level) | foundation model |
| R2-C8 | AM-FM: WiFi foundation model for ambient intelligence (contrastive + masked reconstruction + physics-informed autocorrelation) | https://arxiv.org/html/2602.11200 | arXiv | 2026-02 | Medium | foundation model |
| R2-C9 | AmbientFM: pretrained on 9.2M unlabeled CSI samples, 439 days, 20 commercial device types (NeurIPS 2026 poster) | https://neurips.cc/virtual/2026/poster/152593 | NeurIPS 2026 | 2026 | Medium (poster page via snippet) | foundation model |
| R2-C10 | UniCSI: towards a universal Wi-Fi CSI encoder | https://arxiv.org/pdf/2610.09559 | arXiv | 2026-10 | Low-Medium (title only) | foundation model |
| R2-C11 | WiFall: Y. Wang, K. Wu, L. M. Ni, IEEE TMC 16(2):581–594, 2017; CSI-based fall detection; ~90% precision/15% FA (one-class SVM), ~94%/13% (RF). Conference version INFOCOM 2014 (Han, Wu, Wang, Ni) | https://dblp.org/rec/journals/tmc/WangWN17 | IEEE TMC; IEEE INFOCOM | 2017 / 2014 | High | seminal |
| R2-C12 | Ahmad, Ullah, Choi, "WiFi-Based Human Sensing With Deep Learning: Recent Advances, Challenges, and Opportunities", IEEE OJ-COMS 2024, DOI 10.1109/OJCOMS.2024.3411529 | https://doaj.org/article/e460dc359b3646d9b5553a60284f179b | IEEE Open Journal of the Communications Society | 2024 | High | survey (DL) |
| R2-C13 | Yue et al. "Deep Learning-Enhanced Human Sensing with Channel State Information: A Survey" (CMC journal) — detection/localization/recognition taxonomy | https://www.techscience.com/cmc/v86n1/64495/html | Computers, Materials & Continua 86(1) | ~2025-26 (year unverified) | Medium | survey (DL) |

Note on classical-ML relevance: WiFall (one-class SVM / RF), E-eyes (profile matching), and Yousefi 2017 (RF/HMM vs LSTM) are the canonical evidence that classical ML was the original CSI-HAR baseline — useful framing for the classical-vs-LWM comparison.

## 2. Paper list (new in R2; consolidated)

### Surveys
1. M. Ahmad, M. Ullah, D. Choi(?). "WiFi-Based Human Sensing With Deep Learning: Recent Advances, Challenges, and Opportunities." IEEE OJ-COMS, 2024. Peer-reviewed. DOI 10.1109/OJCOMS.2024.3411529. — Most recent peer-reviewed DL-for-WiFi-HAR survey found. (Author given names not verified.)
2. F. Wang et al. (11 authors). "A Survey on Wi-Fi Sensing Generalizability…" IEEE COMST 2026. Peer-reviewed. DOI 10.1109/COMST.2026.3670854; arXiv 2503.08008. — Key citation for the cross-room problem statement; names large-scale pretraining as future direction.
3. Yue et al. "Deep Learning-Enhanced Human Sensing with Channel State Information: A Survey." CMC 86(1). Peer-reviewed (Tech Science Press). URL above; DOI not seen.
4. S. Yousefi et al. IEEE Commun. Mag. 55(10):98–104, 2017, DOI 10.1109/MCOM.2017.1700082 (corrected).

### LAM / wireless FM surveys
5. F. Jiang, C. Pan, Z. Han, et al. "A Comprehensive Survey of Large AI Models for Future Communications: Foundations, Applications and Challenges." arXiv 2505.03556 (2025). Preprint.
6. F. Zhu, X. Wang, et al. "Wireless Large AI Model: Shaping the AI-Empowered Future of 6G and Beyond." arXiv 2504.14653; Sci China Inf Sci (unverified on publisher).

### Wi-Fi CSI foundation models (closest prior work to the thesis)
7. C. Jiang et al. "Scale What Counts, Mask What Matters: Evaluating Foundation Models for Zero-Shot Cross-Domain Wi-Fi Sensing." arXiv 2511.18792 (2025). Preprint. — Directly comparable to a frozen-FM-vs-baseline cross-domain evaluation.
8. "AM-FM: A Foundation Model for Ambient Intelligence Through WiFi." arXiv 2602.11200 (2026). Preprint.
9. "AmbientFM: A Foundation Model for Ambient Sensing." NeurIPS 2026 (poster page). Peer-reviewed (conference); paper link not retrieved.
10. "UniCSI: Towards a Universal Wi-Fi CSI Encoder for Ubiquitous Human Sensing." arXiv 2610.09559 (2026). Preprint. Cites WiSenseNet (ICASSP 2025) — unverified.

### Seminal systems
11. Y. Wang, K. Wu, L. M. Ni. "WiFall: Device-Free Fall Detection by Wireless Networks." IEEE TMC 16(2):581–594, 2017 (INFOCOM 2014 conference version by C. Han et al.). Peer-reviewed. dblp: https://dblp.org/rec/journals/tmc/WangWN17 (DOI not seen).

### Standards
12. IEEE Std 802.11bf-2025, "Enhancements for Wireless LAN Sensing" (Amendment 4 to IEEE 802.11-2024). Approved 28 May 2025, published 26 Sep 2025. https://webstore.ansi.org/standards/ieee/ieee80211bf2025

### Citation counts obtained
- Ma, Zhou, Wang (CSUR 2019): 492 (Semantic Scholar, 2026-11-25). All other counts: not obtained (S2 rate limit 429).

## 3. Leads not chased
- Citation counts for E-eyes, CARM, Widar3.0, Yousefi, SenseFi, LWM (retry Semantic Scholar API sequentially / Google Scholar).
- LWM follow-ups: LWM-Temporal; "Benchmarking Wireless Representations" arXiv 2605.02009 (may evaluate LWM embeddings — high relevance for D-other).
- Du et al. 802.11bf overview final venue (arXiv 2207.04859; likely IEEE Commun. Standards Mag. — unverified belief).
- WiDance, WiGest, Chen et al. 2023 cross-domain Wi-Fi sensing survey (cited inside the generalizability survey).
- SSL systematic study for CSI HAR (arXiv 2308.02412); CPC for WiFi sensing (arXiv 2410.01825).
- CARM MobiCom DOI (believed 10.1145/2789168.2790093 — unverified, not seen this run).
- Exact Patterns DOI for SenseFi (PubMed ID 36960448 seen; DOI not seen).

## 4. Looked for, could not find / confirm
- Semantic Scholar citation counts beyond one paper (HTTP 429).
- IEEE Xplore page for Yousefi DOI directly (resolved via secondary listings only).
- Publisher (Springer) page confirming WLAM in Sci China Inf Sci.
- Venue/authors of arXiv 2310.17661 (second 802.11bf overview) and 2608.14694 (FM-for-6G survey).
- Full text of AmbientFM paper.
