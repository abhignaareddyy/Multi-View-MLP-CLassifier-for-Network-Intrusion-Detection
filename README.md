# 🛡️ Multi-View Self-Supervised Intrusion Detection System

> **CICIDS2018 · Network View + Flow View · Multi-Class Detection · Kaggle-Ready**

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Dataset Setup on Kaggle](#dataset-setup-on-kaggle)
4. [Project Structure](#project-structure)
5. [How to Run on Kaggle](#how-to-run-on-kaggle)
6. [Attack Classes Detected](#attack-classes-detected)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Generated Plots](#generated-plots)
9. [Key Design Decisions](#key-design-decisions)

---

## Overview

This project implements a **2-view self-supervised intrusion detection system** based on the multi-view autoencoder architecture from the research paper. It analyzes network traffic using two complementary views:

| View | Features | Autoencoder |
|------|----------|-------------|
| **Network View** | Packet header stats: lengths, flags, ratios | MLP Autoencoder |
| **Flow View** | Flow statistics: duration, IAT, bytes/sec, sub-flows | MLP Autoencoder |

**Key insight:** Autoencoders are trained **only on benign traffic**. Attack traffic will have high reconstruction error → detected as anomaly. No labels needed for training the detectors!

---

## Architecture

```
CICIDS2018 CSV Data
        │
        ├──► Network View Features (25 cols)
        │           │
        │    MLP Autoencoder (128→64→32→64→128)
        │           │                    │
        │    Reconstruction Error    Latent Z_net (32-D)
        │           │
        │    Threshold → [Attack/Benign]
        │
        └──► Flow View Features (46 cols)
                    │
             MLP Autoencoder (128→64→32→64→128)
                    │                    │
             Reconstruction Error   Latent Z_flow (32-D)
                    │
             Threshold → [Attack/Benign]
                                         │
                          ┌──────────────┘
                          │   Majority Voting (≥1 vote → Attack)
                          │         │
                          │   Self-Supervised Labels
                          │
                    [Z_net ‖ Z_flow ‖ err_net ‖ err_flow]
                                    │
                        Final MLP Classifier
                        128 → 64 → 32 → N_Classes
                                    │
                           Attack Type Prediction
```

---

## Dataset Setup on Kaggle

1. Go to [Kaggle](https://www.kaggle.com)
2. Create a new notebook
3. Add this dataset: **[IDS Intrusion CSV (CICIDS2018)](https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv)**
4. The notebook auto-detects the path `/kaggle/input/ids-intrusion-csv`

> ⚠️ If the real dataset is not attached, the notebook automatically generates **synthetic demo data** and runs the full pipeline — you'll see all plots and metrics without needing to download anything.

---

## Project Structure

```
multiview_ids/
├── notebooks/
│   └── multiview_ids_cicids2018.ipynb   ← MAIN NOTEBOOK (run this on Kaggle)
│
├── src/
│   ├── data/
│   │   ├── loader.py       ← CICIDS2018 loading, label mapping, feature extraction
│   │   └── synthetic.py    ← Synthetic data generator (fallback/testing)
│   │
│   ├── models/
│   │   ├── autoencoder.py  ← MLP Autoencoder builder + training utils
│   │   └── classifier.py   ← Final MLP classifier (128→64→32→N)
│   │
│   ├── evaluation/
│   │   └── metrics.py      ← All evaluation metrics computation
│   │
│   └── utils/
│       └── plots.py        ← All visualization functions
│
├── configs/
│   └── config.yaml         ← Hyperparameters and settings
│
└── outputs/
    ├── plots/              ← Generated PNG plots
    ├── results/            ← CSV result files
    └── models/             ← Saved .h5 model files
```

---

## How to Run on Kaggle

### Quick Start (3 steps)

1. **Upload notebook** → Go to Kaggle → New Notebook → Upload `notebooks/multiview_ids_cicids2018.ipynb`

2. **Add dataset** → In the notebook sidebar, click *Add Data* → search for `CICIDS2018` or `IDS Intrusion CSV`

3. **Run All** → Click *Run All* (or Shift+Enter through cells)

### GPU Acceleration

Enable GPU in Kaggle: *Settings → Accelerator → GPU T4 x2*

### Controlling Data Size

Adjust these at the top of the notebook to trade speed for accuracy:
```python
MAX_ROWS_PER_FILE = 50000   # rows per CSV file
MAX_TOTAL_ROWS    = 200000  # total rows across all files
```

---

## Attack Classes Detected

The system detects **11+ attack types** across network and application layers:

| Category | Attack Classes |
|----------|---------------|
| **Network Layer** | DDoS-UDP, DDoS-HTTP, DDoS-HOIC |
| **Application Layer** | FTP-BruteForce, SSH-BruteForce |
| **DoS** | DoS-Hulk, DoS-SlowHTTP, DoS-GoldenEye, DoS-Slowloris |
| **Web Attacks** | WebAttack-BruteForce, WebAttack-XSS, WebAttack-SQLi |
| **Advanced** | Bot, Infiltration, PortScan |

---

## Evaluation Metrics

The notebook computes all of the following:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions |
| **Weighted Precision** | Precision averaged by class support |
| **Weighted Recall** | Recall averaged by class support |
| **Weighted F1** | Harmonic mean, weighted by support |
| **Macro F1** | Unweighted F1 across all classes |
| **ROC-AUC** | One-vs-Rest weighted AUC |
| **mAP** | Mean Average Precision across classes |
| **Cohen's Kappa** | Agreement beyond chance |
| **MCC** | Matthews Correlation Coefficient (best single metric for imbalanced) |

---

## Generated Plots

| Plot File | Description |
|-----------|-------------|
| `class_distribution.png` | Bar + pie chart of attack class counts |
| `feature_correlation.png` | Correlation heatmaps for both views |
| `feature_distributions.png` | Benign vs Attack feature distributions |
| `ae_training_loss.png` | Autoencoder training curves |
| `reconstruction_errors.png` | Error distributions + per-class boxplots |
| `majority_voting.png` | View agreement + SSL label accuracy |
| `classifier_training.png` | Classifier loss + accuracy curves |
| `confusion_matrix.png` | Raw counts + normalized confusion matrix |
| `per_class_metrics.png` | Precision/Recall/F1 per attack class |
| `roc_curves.png` | Per-class ROC curves with AUC |
| `precision_recall_curves.png` | Per-class PR curves with mAP |
| `metrics_radar.png` | Radar chart of all metrics |
| `tsne_latent.png` | t-SNE visualization of latent space |
| `error_by_class.png` | Mean reconstruction error per class |
| `ablation_comparison.png` | Single-view vs Multi-view comparison |

---

## Key Design Decisions

### Why 2 Views Instead of 3?
The image view (converting packets to pixel images) requires CNN autoencoders and is computationally heavy for Kaggle's free tier. The 2-view (Network + Flow) system achieves excellent results and runs in reasonable time.

### Majority Voting with 2 Views
With 2 views, voting uses OR logic by default (≥1 vote → Attack). This gives higher recall (fewer missed attacks) at slight precision cost. Change `attack_vote_threshold = 2` in the notebook for AND logic (higher precision).

### Self-Supervised Labeling
The autoencoder thresholds are found by maximizing F1 on a subsample — **without using ground truth labels during threshold selection** (we use binary ground truth only for validation purposes in the ablation study).

### Class Imbalance Handling
- `class_weight='balanced'` during classifier training
- Evaluation uses weighted metrics (account for imbalance)
- MCC is reported as it's robust to class imbalance

---

## Paper Reference

This implementation is based on:
> *"Multi-View Self-Supervised Intrusion Detection System"* — analyzing network traffic using multiple view representations (network features, flow features, image representations) with self-supervised autoencoders and majority voting for anomaly labeling.
