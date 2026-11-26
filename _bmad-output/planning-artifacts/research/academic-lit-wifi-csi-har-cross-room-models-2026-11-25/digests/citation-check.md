# Citation check (2026-11-25)

| # | Verdict | What the source actually says |
|---|---|---|
| 1 | supported | CSI-Bench (2505.21866v2): HAR multi-task Transformer 88.06±0.76 acc in-distribution (Table 4); 54.92±0.98 acc / 47.17 F1 cross-env (Table 5). Table 13 cross-env HAR: MLP 52.15, LSTM 53.65, TimeSformer-1D 54.65, Transformer 54.92, PatchTST 56.85, ResNet18 57.98, ViT 58.87 acc / 51.86 F1. |
| 2 | supported | 2511.18792 Table 3 cross-env: Widar3.0 supervised 33.5, LP 29.3, FT 41.2; XRF55 supervised 6.8, LP 13.2, FT 19.8. LP < FT on both (on Widar LP is even below supervised). Sec 4.2 (Widar3.0 only): model size saturates before ViT-Base, data shows log-linear scaling; abstract: "data, rather than model capacity, is the current bottleneck." |
| 3 | supported | AmbientFM (2602.11200v2): Table 7 HAR test accuracy AmbientFM+BA 0.800 (not explicitly labelled "in-domain"); Table 15 cross-env accuracy 0-shot 0.425 ... 20-shot 0.492 (1/5/10-shot 0.399/0.400/0.430). |
| 4 | partly supported | WavesFM Table III HAR mean per-class acc: ViT-SL (scratch) 98.32, ViT-WiFi 96.16, ViT-5G 79.33, ViT-All 95.67, ViT-RFS 89.29, ViT-RFS/WiFi 94.86. 95.67 is ViT-All (pretrained on all modalities), not a "frozen WiFi-pretrained" variant; for HAR all pretrained backbones are fully frozen (Sec V-B), so 96.16 is itself the frozen WiFi result. No cross-environment evaluation - correct. |
| 5 | supported | LWM (2411.08872v2): pretrained on >1M synthetic DeepMIMO channels (15 scenarios); downstream = sub-6 GHz-to-mmWave beam prediction and LoS/NLoS classification; no Wi-Fi CSI activity recognition. |
| 6 | supported | UniCSI (2610.09559) Table 3, SHARP Cross-Env macro-F1: Padded ViT (JEPA-pretrained, full FT) 75.71, UniCSI (full FT) 71.06, UniCSI scratch 58.50. |
| 7 | supported | "SHARP failed to generalize to new environments"; "In the best cases, the system did only slightly better than a random choice." Macroscopic room differences offered as "one possible explanation" (hypothesis, not established). |
| 8 | partly supported | 2601.02203v1 Table II (WiAR ablation): Linear Probe 61.30 (aug+SE), Full-FT 99.67 (aug+SE), Adapter-FT 98.84 is the no-augmentation+SE row; the matching aug+SE adapter row is 98.01 (96.84 without SE). Numbers exist but the triple mixes configurations. |
| 9 | supported | AirFi Table 1, no target-env data, 4 leave-one-environment-out settings: AirFi 87.26-92.78% per gesture; CNN Only 28.99-46.24%. |
| 10 | supported | OpenCSI (2607.26665v2): RF A->B F1 0.978 (Table II, calibrated features); two-layer MLP on same calibrated features F1 0.675 A->B (stated in prose, not in a table). |
| 11 | supported | SenseFi benchmarks MLP, CNN-5, ResNet18/50/101, RNN, GRU, LSTM, BiLSTM, CNN+GRU, ViT; SVM/RF/kNN only mentioned in passing. Sec V-B: "8:2 for all datasets using stratified sampling" (Table II counts for NTU-Fi Human-ID are ~65:35). |
| 12 | supported | 2310.11950 Table II: RF balanced accuracy on MILAN 92.91 (random split) vs 60.06 (group-based split). |

Supported: 10 / 12.
