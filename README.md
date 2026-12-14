# Well-Log Stratigraphic Marker Detection (Project PATTERN)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Status](https://img.shields.io/badge/Status-Active%20Research-brightgreen)

End-to-end PyTorch benchmark for automated geological horizon picking (`NIOBARA`, `FORT_HAYS`, `CODELL`) from univariate Gamma-Ray (GR) well-log time series, developed at **LISN (CentraleSupélec / Université Paris-Saclay)** for Carbon Capture & Storage (CCS) subsurface characterization.

The repository compares sliding-window convolutional/recurrent architectures against a full-well Seq2Seq Transformer (**LithoFormer**), and is currently being extended with a **LangGraph / LangChain** agentic orchestration layer to automate model routing, stratigraphic consistency checks, and human-in-the-loop verification.

---

## Key Highlights

* **Leakage-Safe Unified Pipeline:** Strict well-level partitioning on the Colorado GeoX benchmark (599 training wells, 100 test wells) so no window from a test well is ever seen during training.
* **Robust Preprocessing:** Invalid sentinel codes and spikes outside `[0, 400]` API are removed, logs are linearly interpolated onto a uniform `0.5 ft` grid, and each well is independently normalized using per-well robust scaling (Median / IQR, clipped to `[-5, 5]`).
* **Univariate Generalization:** All models operate strictly on the raw GR curve—excluding depth, latitude, and longitude—forcing the networks to learn intrinsic lithological signatures rather than memorizing regional depth trends.
* **Sliding-Window vs. Full-Well Seq2Seq:**
  * **Sliding-Window Classifiers (`1D-CNN`, `CNN-LSTM`, `LSTM-FCN`):** Binary classification over 256-sample (`128 ft`) windows with `±2 ft` positive jitter and a `20 ft` negative exclusion buffer.
  * **Full-Well Transformer (`LithoFormer`):** Channel-independent PatchTST (`patch_len=50`, `stride=8`, 6 layers, 4 heads) with **Rotary Positional Embeddings (RoPE)**, constrained cut-and-paste augmentation, and a **geology-informed composite loss** enforcing the Law of Superposition:
    $$\mathcal{L}_{total} = \mathcal{L}_{CE} + \lambda_m \mathcal{L}_{Mono} + \lambda_e \mathcal{L}_{Edge}$$

---

## Benchmark Results (Colorado GeoX Split — 100 Test Wells)

Metrics are reported as **MAE / MedAE (in feet)** and **Recall@10ft (%)** (percentage of test wells predicted within 10 ft of the geophysicist's pick):

| Marker | Train Median | 5-NN (IDW) | 1D-CNN | CNN-LSTM | **LSTM-FCN (Ours)** | GeoX Ref. (Multivariate) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NIOBARA** | 93.2 / 81.0 (4%) | 70.8 / 71.6 (6%) | 54.8 / 8.8 (55%) | 13.1 / 13.8 (43%) | **6.6 / 4.0 (83%)** | — |
| **FORT_HAYS** | 93.4 / 87.0 (9%) | 67.0 / 61.2 (7%) | 3.4 / 1.5 (93%) | 3.1 / 2.0 (97%) | **2.4 / 2.0 (98%)** | — |
| **CODELL** | 98.9 / 87.0 (2%) | 68.4 / 63.2 (4%) | 133.0 / 1.5 (81%) | 5.3 / 5.0 (92%) | **2.6 / 2.0 (93%)** | — |
| **All 3 Markers** | 95.1 / 86.0 (5%) | 68.7 / 64.8 (6%) | 63.7 / — (76%) | 7.2 / — (77%) | **3.8 / 2.0 (91%)** | 2.9 / — (95%) |

### Key Takeaways
1. **Morphology beats spatial interpolation:** Deep learning models achieve median errors of `1.5–4.0 ft` from the GR curve alone, whereas 5-NN spatial interpolation (IDW) yields `68.7 ft` MAE (`6%` Recall@10ft).
2. **Recurrent context eliminates catastrophic false positives:** While `1D-CNN` achieves `1.5 ft` MedAE on `CODELL`, local filters occasionally lock onto visually similar motifs thousands of feet away (e.g., a `4,677 ft` error on well `512325825`), inflating MAE to `133.0 ft`. Adding recurrence (`CNN-LSTM` / `LSTM-FCN`) suppresses these outliers, bringing `CODELL` MAE down to `2.6 ft`.
3. **Competitive with multivariate baselines:** Using only the univariate GR curve, `LSTM-FCN` reaches `3.8 ft` overall MAE and `91%` Recall@10ft, closely approaching the multivariate GeoX reference (`2.9 ft` MAE, `95%` Recall@10ft).

---

## Agentic Orchestration (In Progress)

Moving beyond standalone notebooks, the next phase wraps `LithoFormer` and `GeoTS` as callable tools inside a **LangGraph / LangChain** agent loop (ReAct / Reflexion):

* **Dynamic Model Routing:** Select between fast sliding-window models and full-well `LithoFormer` based on log length, missingness, and signal quality.
* **Stratigraphic Consistency Verification:** Automatically validate predicted marker ordering (Law of Superposition) and cross-check anomalies against neighboring wells.
* **Human-in-the-Loop Escalation:** Flag low-confidence predictions or ambiguous lithological transitions (e.g., gradual `NIOBARA` boundaries) for geophysicist review.

---

## Repository Structure

```text
well-log-marker-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── Report_PATTERN_Nov2026.pdf      # Technical report (preprocessing, architectures, error analysis)
├── assets/
│   └── prediction_example.png          # Example GR log with ground truth vs. predicted marker
├── src/
│   ├── preprocessing.py                # Cleaning, 0.5 ft resampling, per-well Median/IQR scaling
│   ├── datasets.py                     # Sliding-window generator & WellSeqDataset (cut-and-paste aug.)
│   ├── models/
│   │   ├── cnn_1d.py                   # 1D-CNN
│   │   ├── cnn_lstm.py                 # Sequential CNN-LSTM (91.5k params)
│   │   ├── lstm_fcn.py                 # Parallel dual-branch LSTM-FCN
│   │   └── lithoformer.py              # Channel-independent PatchTST + RoPE + dual zone/edge heads
│   ├── losses.py                       # LithoFormerLoss (weighted CE + monotonicity + Edge Focal)
│   └── baselines.py                    # Train median & 5-NN Haversine IDW
├── train.py                            # Unified CLI training & evaluation script
└── notebooks/
    └── demo_inference.ipynb            # Clean inference & visualization notebook
