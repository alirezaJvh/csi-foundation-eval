# D5 — Surveys & Canon — Round 1 (broad)

Accessed for all entries: 2026-11-25. Evidence = web search result snippets / publisher or arXiv listings seen this run. Citation counts: not retrieved in R1 (see R2).

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Confidence | Class |
|---|---|---|---|---|---|---|
| C1 | Ma, Zhou, Wang survey reviews CSI signal processing, algorithms, applications; taxonomy detection / recognition / estimation; names robustness & generalization as key challenge | https://api.crossref.org/works/10.1145%2F3310194 ; https://gzhou.pages.wm.edu/wp-content/blogs.dir/5736/files/sites/13/2017/12/WiFiSenseSurvey_CSUR19.pdf | ACM Computing Surveys | 2019 | High | survey |
| C2 | LWM (arXiv 2411.08872) is a transformer pre-trained self-supervised on large-scale wireless channel datasets, yields task-agnostic channel embeddings; v1 13 Nov 2024, v2 7 Apr 2025; model on HF wi-lab/lwm | https://arxiv.org/abs/2411.08872 ; https://huggingface.co/wi-lab/lwm | arXiv preprint | 2024-11 (v2 2025-04) | High | foundation model |
| C3 | LWM embeddings outperform raw channels especially for complex tasks / limited labels (authors' claim) | https://arxiv.org/abs/2411.08872 | arXiv | 2024 | Medium (author claim) | foundation model |
| C4 | SenseFi = first open-source DL benchmark/library for WiFi sensing; uses UT-HAR, Widar, and newly collected NTU-Fi HAR and NTU-Fi HumanID; MLP/CNN/RNN/Transformer evaluated; published in Patterns | https://arxiv.org/abs/2207.07859v3 ; https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark ; https://www.pubmed.gov/36960448/ | Patterns (Cell Press); arXiv | 2022 preprint / 2023 journal | High (Patterns venue: medium, via PubMed listing) | survey/benchmark + dataset |
| C5 | IEEE 802.11bf TG formed Oct 2020; draft D0.1 Apr 2022; sensing in sub-7 GHz (2.4/5/6) + 60 GHz DMG | https://arxiv.org/abs/2207.04859 ; https://standards.ieee.org/beyond-standards/ieee-802-11bf-aims-to-enable-a-new-application-of-wlan-technology-wlan-sensing | arXiv (Du et al.); IEEE SA | 2022 | High | standard |
| C6 | Second 802.11bf overview exists (arXiv 2310.17661) | https://arxiv.org/pdf/2310.17661 | arXiv | 2023 | Medium (authors/venue not checked) | standard |
| C7 | Wang et al. "Survey on Wi-Fi Sensing Generalizability" reviews 200+ papers, obstacles = device heterogeneity, body diversity, environment diversity; accepted to IEEE COMST 2026 (per result) | https://arxiv.org/abs/2503.08008v4 | arXiv; IEEE COMST (acceptance stated in result — unverified on IEEE Xplore) | 2025 (v4) | High (content) / Medium (COMST) | survey |
| C8 | WLAM survey (Zhu, Wang et al.) on wireless large AI models, Sci China Inf Sci | https://arxiv.org/abs/2504.14653v1 | arXiv; Science China Information Sciences (per result) | 2025 | Medium | survey (FM) |
| C9 | "Foundation Models for Wireless Communications: From PHY Intelligence to Network Autonomy" taxonomy: adapted LLMs / wireless-native FMs / agentic FMs | https://arxiv.org/pdf/2606.06239 | arXiv | 2026-06 | Medium | survey (FM) |
| C10 | "A Comprehensive Survey of Wireless Foundation Models for AI-Native 6G Networks" | https://arxiv.org/pdf/2608.14694 | arXiv | 2026-08 | Low-Medium (not opened) | survey (FM) |
| C11 | Channel foundation models (CFM) review classifies SSL for channels into generative/discriminative/combined | https://arxiv.org/html/2507.13637v3 | arXiv | 2025 | Medium | survey (FM/SSL) |
| C12 | Radwan et al. tutorial-cum-survey on SSL for Wi-Fi sensing (contrastive vs non-contrastive, quantitative comparison) | https://arxiv.org/abs/2506.12052 | arXiv | 2025 | High | survey (SSL) |
| C13 | Intel 5300 CSI tool: Halperin, Hu, Sheth, Wetherall, ACM SIGCOMM CCR Jan 2011, DOI 10.1145/1925861.1925870 | https://unpaywall.org/10.1145%2F1925861.1925870 ; https://dhalperi.github.io/linux-80211n-csitool | ACM SIGCOMM CCR 41(1) | 2011 | High | seminal/tool |
| C14 | Nexmon CSI: Gringoli et al., "Free Your CSI", WiNTECH'19, pp. 21–28, DOI 10.1145/3349623.3355477; Broadcom/Cypress, up to 4x4 @80 MHz | https://api.crossref.org/works/10.1145%2F3349623.3355477 ; https://www.seemoo.tu-darmstadt.de/nexmon/ | ACM WiNTECH 2019 | 2019 | High | seminal/tool |
| C15 | E-eyes: Wang, Liu, Chen, Gruteser, Yang, Liu, MobiCom'14 pp. 617–628, DOI 10.1145/2639108.2639143 | https://www.winlab.rutgers.edu/~yychen/papers/ | ACM MobiCom 2014 | 2014 | High | seminal |
| C16 | CARM: Wang, Liu, Shahzad, Ling, Lu, MobiCom 2015; CSI-speed + CSI-activity models; >96% avg accuracy | https://old.sigmobile.org/mobicom/2015/papers/p65-wangA.pdf | ACM MobiCom 2015 | 2015 | High | seminal |
| C17 | Widar3.0: MobiSys'19 DOI 10.1145/3307334.3326081; TPAMI 44(11) 2022 DOI 10.1109/TPAMI.2021.3105387; BVP domain-independent feature; 92.7% in-domain, 82.6–92.4% cross-domain; dataset DOI 10.21227/7znf-qp86 | https://ct.cswu.me/papers/mobisys19_widar3_paper.pdf ; https://ieee-dataport.org/open-access/widar30-dataset-zero-effort-cross-domain-gesture-recognition-wi-fi | ACM MobiSys 2019; IEEE TPAMI | 2019 / 2022 | High | seminal + dataset |
| C18 | Yousefi, Narui, Dayal, Ermon, Valaee, "A Survey on Behavior Recognition Using WiFi CSI", IEEE Commun. Mag. 55(10), Oct 2017; arXiv 1708.07129; LSTM code + dataset on GitHub (= origin of "UT-HAR") | https://arxiv.org/pdf/1708.07129 ; https://unpaywall.org/10.1109%2FMCOM.2017.1700082 | IEEE Communications Magazine | 2017 | High (DOI suffix 1700081 vs 1700082 ambiguous → check R2) | survey + dataset |
| C19 | SignFi: Ma et al., IMWUT 2(1) art. 23, Mar 2018, DOI 10.1145/3191755; 276 sign gestures; CNN | https://www.cs.wm.edu/~yma/files/SignFi2018authorversion.pdf ; https://unpaywall.org/10.1145%2F3191755 | ACM IMWUT | 2018 | High | dataset/seminal |
| C20 | MM-Fi: Yang et al., NeurIPS 2023 D&B; 5 modalities incl. WiFi CSI, 27 actions, 40 subjects, 320k frames | https://arxiv.org/abs/2305.10345 ; https://papers.neurips.cc/paper_files/paper/2023/file/3baf7a39d07e9f4f1e258a412df94521-Paper-Datasets_and_Benchmarks.pdf | NeurIPS 2023 D&B | 2023 | High | dataset |
| C21 | WiMANS: Huang et al., ECCV 2024; 9.4 h dual-band CSI, 11,286 samples, 0–5 users | https://arxiv.org/abs/2402.09430 ; https://unpaywall.org/10.1007%2F978-3-031-72946-1_5 | ECCV 2024 (LNCS) | 2024 | High | dataset |
| C22 | CSI-Bench: Zhu et al., NeurIPS 2025 D&B; ~461 h, 26 environments, 35 users, 16 device types; reports generalization gaps | https://arxiv.org/abs/2505.21866v2 ; https://proceedings.neurips.cc/paper_files/paper/2025/hash/f7c68372b3d39e8d7a093eb2edaaad87-Abstract-Datasets_and_Benchmarks_Track.html | NeurIPS 2025 D&B | 2025 | High | dataset |
| C23 | SHARP: Meneghello et al., IEEE TMC 22(10):6160–6175, 2023, DOI 10.1109/TMC.2022.3185681; Doppler from CFR phase; train 1 person/1 room, >95% worst-case on others; dataset at UniPD | https://iris.unipa.it/handle/10447/567944 ; https://researchdata.cab.unipd.it/624 | IEEE TMC | 2023 | High | seminal + dataset |
| C24 | "A Survey of Commodity WiFi Sensing in 10 Years" exists as arXiv 2111.07038 | https://arxiv.org/pdf/2111.07038 | arXiv (venue unverified) | 2021 | Medium | survey |

## 2. Paper list (grouped)

### Surveys / reviews
1. Y. Ma, G. Zhou, S. Wang. "WiFi Sensing with Channel State Information: A Survey." ACM Computing Surveys 52(3), 2019. Peer-reviewed. DOI 10.1145/3310194. — The canonical general CSI-sensing survey; anchors the intro's definition/taxonomy and flags generalization as the open problem.
2. S. Yousefi, H. Narui, S. Dayal, S. Ermon, S. Valaee. "A Survey on Behavior Recognition Using WiFi Channel State Information." IEEE Communications Magazine 55(10), 2017. Peer-reviewed. arXiv 1708.07129; DOI 10.1109/MCOM.2017.1700082 (to confirm). — Origin of the UT-HAR dataset and the RF/HMM/LSTM baseline comparison.
3. J. Yang, X. Chen, H. Zou, et al. "SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing." Patterns, 2023 (arXiv 2207.07859). Peer-reviewed. — DL benchmark across UT-HAR/NTU-Fi/Widar; the de-facto DL baseline suite.
4. F. Wang et al. "A Survey on Wi-Fi Sensing Generalizability: Taxonomy, Techniques, Datasets, and Future Research Prospects." arXiv 2503.08008 (2025; COMST acceptance stated, unverified). — Directly frames the cross-room/cross-domain problem; mentions large-scale pretraining as future direction.
5. Radwan et al. "A Tutorial-cum-Survey on Self-Supervised Learning for Wi-Fi Sensing: Trends, Challenges, and Outlook." arXiv 2506.12052 (2025). Preprint. — SSL for CSI; bridge to frozen-encoder evaluation.
6. (Authors not checked) "A Survey of Commodity WiFi Sensing in 10 Years: Current Status, Challenges, and Opportunities." arXiv 2111.07038. Preprint/venue unverified.

### Standards
7. R. Du et al. "An Overview on IEEE 802.11bf: WLAN Sensing." arXiv 2207.04859 (venue to confirm in R2). — Standardization motivates practical Wi-Fi sensing.
8. "An Overview on IEEE 802.11bf: WLAN Sensing" variant / second overview, arXiv 2310.17661 (authors unverified).
9. IEEE SA Beyond Standards article on 802.11bf (grey literature).

### Seminal systems
10. Y. Wang, J. Liu, Y. Chen, M. Gruteser, J. Yang, H. Liu. "E-eyes: Device-free Location-oriented Activity Identification Using Fine-grained WiFi Signatures." MobiCom 2014, pp. 617–628. DOI 10.1145/2639108.2639143.
11. W. Wang, A. X. Liu, M. Shahzad, K. Ling, S. Lu. "Understanding and Modeling of WiFi Signal Based Human Activity Recognition" (CARM). MobiCom 2015. DOI not seen in R1 (PDF seen). Journal extension IEEE JSAC 2017 "Device-Free Human Activity Recognition Using Commercial WiFi Devices" (IEEE Xplore doc 7875148).
12. Y. Zhang, Y. Zheng, K. Qian, G. Zhang, Y. Liu, C. Wu, Z. Yang. "Widar3.0: Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi." MobiSys 2019 (DOI 10.1145/3307334.3326081); TPAMI 44(11) 2022 (DOI 10.1109/TPAMI.2021.3105387). — Canonical cross-domain result.
13. F. Meneghello, D. Garlisi, N. Dal Fabbro, I. Tinnirello, M. Rossi. "SHARP: Environment and Person Independent Activity Recognition with Commodity IEEE 802.11 Access Points." IEEE TMC 22(10), 2023. DOI 10.1109/TMC.2022.3185681.

### Tools
14. D. Halperin, W. Hu, A. Sheth, D. Wetherall. "Tool Release: Gathering 802.11n Traces with Channel State Information." ACM SIGCOMM CCR 41(1), 2011. DOI 10.1145/1925861.1925870.
15. F. Gringoli, M. Schulz, J. Link, M. Hollick. "Free Your CSI: A Channel State Information Extraction Platform for Modern Wi-Fi Chipsets." WiNTECH 2019, pp. 21–28. DOI 10.1145/3349623.3355477. (co-authors beyond Gringoli: from prior knowledge, unverified in R1).

### Datasets
16. UT-HAR — from Yousefi et al. 2017 (above).
17. NTU-Fi HAR / HumanID — from SenseFi (above).
18. Widar3.0 dataset, IEEE DataPort, DOI 10.21227/7znf-qp86.
19. Y. Ma, G. Zhou, S. Wang, H. Zhao, W. Jung. "SignFi: Sign Language Recognition Using WiFi." IMWUT 2(1) art. 23, 2018. DOI 10.1145/3191755.
20. J. Yang et al. "MM-Fi: Multi-Modal Non-Intrusive 4D Human Dataset for Versatile Wireless Sensing." NeurIPS 2023 D&B. arXiv 2305.10345.
21. S. Huang et al. "WiMANS: A Benchmark Dataset for WiFi-based Multi-user Activity Sensing." ECCV 2024. arXiv 2402.09430; DOI 10.1007/978-3-031-72946-1_5.
22. G. Zhu et al. "CSI-Bench: A Large-Scale In-the-Wild Dataset for Multi-task WiFi Sensing." NeurIPS 2025 D&B. arXiv 2505.21866.
23. SHARP / Padova CSI dataset — UniPD research data https://researchdata.cab.unipd.it/624.

### Foundation models / wireless FM surveys
24. S. Alikhani, G. Charan, A. Alkhateeb. "Large Wireless Model (LWM): A Foundation Model for Wireless Channels." arXiv 2411.08872 (2024, v2 2025). Preprint. — The frozen model under evaluation.
25. Zhu, Wang et al. "Wireless Large AI Model (WLAM)" survey. arXiv 2504.14653 (Sci China Inf Sci per result).
26. Dobre, Jin, Li (per result). "Foundation Models for Wireless Communications: From PHY Intelligence to Network Autonomy." arXiv 2606.06239 (2026).
27. "A Comprehensive Survey of Wireless Foundation Models for AI-Native 6G Networks." arXiv 2608.14694 (2026).
28. "Towards Channel Foundation Models (CFMs): Motivations, Methodologies and Opportunities." arXiv 2507.13637.
29. "Generative AI Meets Wireless Sensing: Towards Wireless Foundation Model." arXiv 2509.15258.
30. "Benchmarking Wireless Representations: High-Dimensional vs. Compressed Embeddings" arXiv 2605.02009 (LWM-related; seen in results only).
31. "Against the Monolithic Wireless World Model" arXiv 2605.16689 (position paper; seen in results only).

## 3. Leads not chased (R1)
- Verify Yousefi DOI suffix (1700081 vs 1700082).
- Du et al. 802.11bf final venue; 802.11bf publication status (approved 2025?).
- Citation counts (Semantic Scholar) for canon.
- LAM-for-6G surveys (e.g., large AI models in wireless; LLM-for-telecom surveys).
- WiFall, WiDance, WiFi-based DL survey (e.g., Ma/ Chen cross-domain survey 2023 cited by Wang et al.).
- Wi-Fi-specific foundation models (e.g., CSI-pretrained FMs) and LWM follow-ups (LWM-Temporal).
- SSL CSI HAR systematic study arXiv 2308.02412.

## 4. Looked for, not found (R1)
- No citation counts retrieved yet.
- CARM MobiCom DOI not displayed in snippets.
