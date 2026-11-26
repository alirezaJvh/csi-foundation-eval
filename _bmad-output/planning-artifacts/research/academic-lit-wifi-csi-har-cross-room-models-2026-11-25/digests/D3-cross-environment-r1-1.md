# D3 — Cross-environment failure of Wi-Fi CSI HAR and fixes — Round 1 digest

Accessed: 2026-11-25. Evidence was gathered with web search and page fetches. Numbers come from the source pages as fetched, and the source of each number is noted. Some numbers come only from search-result summaries of abstracts, and their confidence is lowered to match.

## 1. Claims

| # | Claim | Source URL | Publisher / venue | Pub date | Confidence | Class |
|---|---|---|---|---|---|---|
| C1 | MAE-style pretraining on about 1.32M CSI samples from 14 datasets improves cross-domain accuracy over a supervised baseline by +2.2 to +15.7 points (HAR, gesture, user ID). | https://arxiv.org/abs/2511.18792 | arXiv (preprint) | 2025-11-24 | high | benchmark-result |
| C2 | In the same paper, cross-environment is the hardest split. XRF55 HAR cross-env: supervised 6.8% vs pretrained-FT 19.8%. Widar3.0 HGR cross-env: 33.5% vs 41.2%. WiMANS cross-env: 37.7% vs 47.3%. GaitID cross-env: 50.4% vs 66.1% (Table 3). In-domain Widar3.0 is 91.5% for both (Table 2). | https://arxiv.org/html/2511.18792 | arXiv (preprint) | 2025-11-24 | high | benchmark-result |
| C3 | **A frozen encoder with a linear probe (LP) does much worse than fine-tuning.** Cross-domain LP falls below the *supervised* baseline in most settings (e.g. WiMANS cross-subject LP 24.4% vs supervised 39.4%). This matches the thesis symptom: a frozen pretrained model fails in an unseen room. | https://arxiv.org/html/2511.18792 | arXiv (preprint) | 2025-11-24 | high | benchmark-result |
| C4 | Cross-domain accuracy grows log-linearly with pretraining data. ViT-Base beats ViT-Small by only +0.4 to +0.9 points, so the paper concludes that data, not model size, is the bottleneck. The best masking ratio is 75–80%. | https://arxiv.org/html/2511.18792 | arXiv (preprint) | 2025-11-24 | high | mechanism |
| C5 | Cross-band pretraining (WiMANS 2.4 GHz target) helps cross-subject (17.8→40.2%) but leaves cross-env nearly flat (17.4→17.7%) (Table 5). | https://arxiv.org/html/2511.18792 | arXiv (preprint) | 2025-11-24 | high | benchmark-result |
| C6 | CSI-Bench (26 environments, 35 users, 16 device types). A Transformer multi-task model gets HAR 88.06% in-distribution (Table 4) vs 54.92% cross-environment (Table 5). Proximity drops from 86.4% to 29.7%. | https://arxiv.org/html/2505.21866v2 | arXiv (preprint; NeurIPS-style checklist, venue not confirmed) | 2025-05 (v2 2025-11-20) | high | benchmark-result |
| C7 | Mechanism (survey): Wi-Fi signals carry environment, presence and motion information entangled together. Room layout, wall materials, furniture and device positions reshape the multipath profile, which causes domain-specific variation. | https://arxiv.org/html/2503.08008v4 | IEEE Communications Surveys & Tutorials (accepted 2026; arXiv v4) | 2026-03-10 (v4) | high | mechanism |
| C8 | Widar3.0 uses a body-coordinate velocity profile (BVP), described as theoretically domain-independent. It reports 92.7% in-domain and 82.6–92.4% cross-domain accuracy (environment, location, orientation) without retraining. The dataset covers 75 domains and 258K instances. | https://ieee-dataport.org/open-access/widar30-dataset-zero-effort-cross-domain-gesture-recognition-wi-fi (abstract via search result); DOI 10.1145/3307334.3326081 | ACM MobiSys 2019 (peer-reviewed); TPAMI 2022 extension | 2019 | medium (abstract numbers seen only in a search summary; full PDF fetch failed) | method / benchmark-result |
| C9 | AirFi (domain generalisation: adversarial AE, MMD alignment across source rooms, feature augmentation). Leave-one-room-out over 4 own rooms gives about 87–93% on the unseen room with zero target data (Table 1). A plain CNN gets about 29–46% on the unseen room even though it reaches >90% in its training room. With 10 target shots, AirFi reaches about 92–96% (Table 3). Widar3.0 env split gives 93.6–95.2% (Table 4). | https://ar5iv.labs.arxiv.org/html/2209.10285 | arXiv (preprint; venue not stated on page) | 2022-09 | high | method / benchmark-result |
| C10 | Baselines for C9 on the unseen room: WiGr about 76–84%, WGRDTL about 69–77%, Wi-Multi about 69–77% (AirFi Table 1). | https://ar5iv.labs.arxiv.org/html/2209.10285 | arXiv (preprint) | 2022-09 | high | benchmark-result |
| C11 | EI (MobiCom 2018) is an adversarial framework that removes environment- and subject-specific information. It was tested on WiFi, ultrasound, mmWave and visible light. | https://dblp.org/rec/conf/mobicom/JiangMMYWYXSMKX18.html ; DOI 10.1145/3241539.3241548 | ACM MobiCom 2018 (peer-reviewed) | 2018 | medium (numbers not extracted; PDF fetch was binary only) | method |
| C12 | AutoFi uses geometric self-supervised learning (contrastive plus mutual information) on randomly captured, unlabelled CSI from the new site, then few-shot calibration. Code is in the Wi-Fi-CSI-Sensing-Benchmark repo. | https://arxiv.org/abs/2205.01629 ; https://oar.a-star.edu.sg/communities-collections/articles/19305 | IEEE IoT Journal 10(8):7416–7425, 2023 (peer-reviewed) | 2022 (arXiv) / 2023 | medium (from search summary) | method |
| C13 | OneFi uses virtual gesture generation and transductive fine-tuning for one-shot learning. Unseen-gesture accuracy is 84.2/94.2/95.8/98.8% with 1/3/5/7 shots. Code: github.com/ruixiao24/onefi. Note: this targets unseen *gestures*, not unseen rooms. | https://github.com/ruixiao24/onefi ; https://ruixiao24.github.io/files/rui_onefi.pdf | ACM SenSys 2021 (peer-reviewed) | 2021 | medium (search summary) | method |
| C14 | RF-Net uses metric-based meta-learning with a dual-path time/frequency base network. It targets new environments with **one labelled sample per activity**. Code: github.com/di0002ya/RFNet. | https://arxiv.org/abs/2111.04566 | ACM SenSys 2020 (peer-reviewed) | 2020 | medium (search summary) | method |
| C15 | M-FUDA (unsupervised DA) on three public CSI datasets: micro-F1 81% cross-user, 76% cross-user+environment, 73% cross-"atmospheric". | https://pmc.ncbi.nlm.nih.gov/articles/PMC11945895/ | journal (PMC; venue not verified) | 2025 | low (search summary only) | benchmark-result |

## 2. Methods table

| Method | Family | Dataset | Held-out domain | In-domain acc | Cross-domain acc | Target labels needed | Code |
|---|---|---|---|---|---|---|---|
| Widar3.0 (BVP) | Env-independent feature | Widar3.0 (75 domains) | env / location / orientation | 92.7% | 82.6–92.4% | 0 | Dataset and BVP code on IEEE DataPort |
| EI | Adversarial DA | own (WiFi + 3 other modalities) | env + subject | n/e | n/e | 0 (unlabelled target) | unverified |
| AirFi | Domain generalisation (MMD + adversarial AE) | own 4 rooms; Widar3.0 | leave-one-room-out | CNN >90% (train room) | about 87–93% (own); 93.6–95.2% (Widar) | 0 (optional 10-shot gives about 92–96%) | not stated |
| WiGr (as baseline) | Few-shot / relation net | AirFi data | leave-one-room-out | – | about 76–84% | 0 in this protocol | – |
| AutoFi | SSL (geometric contrastive) + few-shot | UT-HAR, Widar (simulated), own gait | new site | n/e | n/e | few-shot | Wi-Fi-CSI-Sensing-Benchmark (GitHub) |
| RF-Net | Meta-learning (metric) | own, 3 RF modalities | new environment | n/e | n/e | 1 per class | GitHub di0002ya/RFNet |
| OneFi | One-shot / transductive FT | own | unseen gestures | – | 84.2% (1-shot) to 98.8% (7-shot) | 1–7 per class | GitHub ruixiao24/onefi |
| MAE foundation model (Jiang et al. 2025) | SSL pretraining + FT | 14 datasets; targets WiMANS, XRF55, Widar3.0, GaitID | leave-one-domain-out (env / subject) | Widar 91.5% | Widar cross-env 41.2% (sup 33.5%); XRF55 19.8% (6.8%) | Full target-train FT (not truly zero-shot) | not found |
| CSI-Bench Transformer | Supervised benchmark | CSI-Bench (26 envs) | cross-env / user / device | HAR 88.1% | HAR 54.9% | 0 | GitHub Jenny-Zhu/CSI-Bench-Real-WiFi-Sensing-Benchmark |

n/e = not extracted this round.

## 3. Paper list

1. Zheng Y., Zhang Y., Qian K., Zhang G., Liu Y., Wu C., Yang Z. "Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi" (Widar3.0). ACM MobiSys 2019. Peer-reviewed. DOI 10.1145/3307334.3326081. TPAMI extension "Widar3.0: Zero-Effort Cross-Domain Gesture Recognition With Wi-Fi" (2022, peer-reviewed; PubMed record seen, DOI not captured). *Author list is from prior knowledge; only the title and venue were seen this run.*
2. Jiang W., Miao C., Ma F., Yao S., Wang Y., Yuan Y., Xue H., Song C., Ma X., Koutsonikolas D., Xu W., Su L. "Towards Environment Independent Device Free Human Activity Recognition." ACM MobiCom 2018, pp. 289–304. Peer-reviewed. DOI 10.1145/3241539.3241548. *Full author list inferred from the DBLP key; first authors confirmed.*
3. Wang D., Yang J., Cui W., Xie L., Sun S. "AirFi: Empowering WiFi-based Passive Human Gesture Recognition to Unseen Environment via Domain Generalization." arXiv:2209.10285. Preprint (a later IEEE TMC version is an unverified belief).
4. Yang J., Chen X., Zou H., Wang D., Xie L. "AutoFi: Toward Automatic Wi-Fi Human Sensing via Geometric Self-Supervised Learning." IEEE Internet of Things Journal 10(8), 2023. Peer-reviewed. arXiv:2205.01629.
5. Xiao R., Liu J., Han J., Ren K. "OneFi: One-Shot Recognition for Unseen Gesture via COTS WiFi." ACM SenSys 2021. Peer-reviewed. https://ruixiao24.github.io/files/rui_onefi.pdf
6. Ding S., Chen Z., Zheng T., Luo J. "RF-Net: a Unified Meta-learning Framework for RF-enabled One-shot Human Activity Recognition." ACM SenSys 2020. Peer-reviewed. arXiv:2111.04566.
7. Jiang C., Yan Y., Wang Y., Chou C.T., Hu W. "Scale What Counts, Mask What Matters: Evaluating Foundation Models for Zero-Shot Cross-Domain Wi-Fi Sensing." arXiv:2511.18792, 2025. Preprint.
8. Zhu G., Hu Y., Gao W., Wang W.-H., Wang B., Liu K.J.R. "CSI-Bench: A Large-Scale In-the-Wild Dataset for Multi-task WiFi Sensing." arXiv:2505.21866, 2025. Preprint.
9. Wang F., Wang G., Zhang D., Cui Y., Liu F., Zhang T., Han J., Xu J., Han T.X., Xi W., Ding H. "A Survey on Wi-Fi Sensing Generalizability: Taxonomy, Techniques, Datasets, and Future Research Prospects." IEEE COMST (accepted 2026). arXiv:2503.08008. Peer-reviewed (accepted).
10. M-FUDA (unsupervised DA, CSI). PMC11945895, 2025. Peer-reviewed journal (venue and authors not captured). https://pmc.ncbi.nlm.nih.gov/articles/PMC11945895/

## 4. Leads not chased (Round 1)

- DGSense (arXiv 2502.08155): general DG framework for wireless sensing.
- UniCrossFi (arXiv 2310.06328): semi-supervised DG.
- WiAnchor (arXiv 2510.17816): cross-domain multi-person HAR.
- DGAR (arXiv 2503.17667) and FM-Fi (arXiv 2410.19766): RF foundation model, few-shot.
- Strohmayer & Kampel 2024 (arXiv 2401.00964): augmentation for cross-scenario CSI.
- SHARP (Doppler features), CARM, CrossSense, WiAdapt: not yet retrieved.
- The SSL benchmark (Xu et al.?) for CSI was not retrieved.

## 5. Looked for, not found (Round 1)

- EI WiFi cross-environment numbers (the PDF came back as binary).
- AirFi in-domain accuracy and code link.
- Code link for 2511.18792.
- Widar3.0 per-factor (environment-only) cross-domain table; only the abstract range was seen.
