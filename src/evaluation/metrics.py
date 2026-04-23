"""
evaluation/metrics.py
─────────────────────
All evaluation metrics and comparison utilities.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    cohen_kappa_score, matthews_corrcoef,
    precision_recall_fscore_support, average_precision_score,
)
from tensorflow.keras.utils import to_categorical


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        y_prob: np.ndarray, n_classes: int,
                        class_names: list, model_name: str = 'Model') -> dict:
    """
    Compute comprehensive evaluation metrics.

    Returns dict with all scalar metrics.
    """
    acc   = accuracy_score(y_true, y_pred)
    prec  = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec   = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1w   = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    f1m   = f1_score(y_true, y_pred, average='macro', zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc   = matthews_corrcoef(y_true, y_pred)

    # ROC-AUC
    try:
        if n_classes == 2:
            roc_auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            y_cat   = to_categorical(y_true, n_classes)
            roc_auc = roc_auc_score(y_cat, y_prob, multi_class='ovr', average='weighted')
    except Exception:
        roc_auc = float('nan')

    # mAP
    ap_list = []
    for i in range(n_classes):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() == 0:
            continue
        try:
            ap_list.append(average_precision_score(y_bin, y_prob[:, i]))
        except Exception:
            pass
    mean_ap = float(np.mean(ap_list)) if ap_list else float('nan')

    return {
        'Model':        model_name,
        'Accuracy':     acc,
        'W_Precision':  prec,
        'W_Recall':     rec,
        'W_F1':         f1w,
        'Macro_F1':     f1m,
        'ROC_AUC':      roc_auc,
        'mAP':          mean_ap,
        'Cohen_Kappa':  kappa,
        'MCC':          mcc,
    }


def print_metrics(metrics: dict):
    """Pretty-print a metrics dict."""
    print("=" * 55)
    print(f"  {metrics['Model']}")
    print("=" * 55)
    print(f"  Accuracy:          {metrics['Accuracy']*100:7.3f}%")
    print(f"  W-Precision:       {metrics['W_Precision']*100:7.3f}%")
    print(f"  W-Recall:          {metrics['W_Recall']*100:7.3f}%")
    print(f"  W-F1:              {metrics['W_F1']*100:7.3f}%")
    print(f"  Macro-F1:          {metrics['Macro_F1']*100:7.3f}%")
    print(f"  ROC-AUC:           {metrics['ROC_AUC']:.4f}")
    print(f"  mAP:               {metrics['mAP']:.4f}")
    print(f"  Cohen Kappa:       {metrics['Cohen_Kappa']:.4f}")
    print(f"  MCC:               {metrics['MCC']:.4f}")
    print("=" * 55)


def per_class_metrics_df(y_true, y_pred, class_names):
    """Return per-class P/R/F1/support as DataFrame."""
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0
    )
    return pd.DataFrame({
        'Class':     class_names,
        'Precision': prec,
        'Recall':    rec,
        'F1':        f1,
        'Support':   sup,
    }).set_index('Class')
