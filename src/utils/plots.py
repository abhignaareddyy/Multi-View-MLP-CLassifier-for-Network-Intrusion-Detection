"""
utils/plots.py
──────────────
Plotting utilities for Multi-View IDS experiments.
All functions save to disk AND display inline.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from tensorflow.keras.utils import to_categorical

# ── Palette ───────────────────────────────────────────────────────────────────
PALETTE = ['#2ECC71', '#E74C3C', '#3498DB', '#F39C12', '#9B59B6',
           '#1ABC9C', '#E67E22', '#34495E', '#EC407A', '#00BCD4', '#8BC34A']

plt.rcParams.update({
    'figure.dpi': 120,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'monospace',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})


def _save(fig, path: str, show: bool = True):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_class_distribution(label_counts: pd.Series, save_path='class_distribution.png'):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    ax = axes[0]
    colors = [PALETTE[0] if l == 'Benign' else PALETTE[1] for l in label_counts.index]
    bars = ax.barh(label_counts.index, label_counts.values, color=colors, edgecolor='white')
    ax.set_xlabel('Count')
    ax.set_title('Class Distribution — CICIDS2018')
    for bar, v in zip(bars, label_counts.values):
        ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f'{v:,}', va='center', fontsize=8)
    ax.set_xlim(0, max(label_counts) * 1.15)
    ax.legend(handles=[
        mpatches.Patch(color=PALETTE[0], label='Benign'),
        mpatches.Patch(color=PALETTE[1], label='Attack'),
    ])

    ax2 = axes[1]
    c = [PALETTE[i % len(PALETTE)] for i in range(len(label_counts))]
    wedges, _, ats = ax2.pie(label_counts.values, autopct='%1.1f%%', colors=c,
                              startangle=140, pctdistance=0.75,
                              wedgeprops={'linewidth': 1, 'edgecolor': 'white'})
    for at in ats:
        at.set_fontsize(7)
    ax2.legend(wedges, label_counts.index, loc='lower left', fontsize=7, bbox_to_anchor=(-0.1, -0.1))
    ax2.set_title('Attack Proportion')
    plt.tight_layout()
    _save(fig, save_path)


def plot_ae_training(hist_net, hist_flow, save_path='ae_training_loss.png'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, hist, title, color in [
        (axes[0], hist_net,  'Network AE Loss', '#3498DB'),
        (axes[1], hist_flow, 'Flow AE Loss',    '#E74C3C'),
    ]:
        ax.plot(hist.history['loss'],     label='Train',      color=color, lw=2)
        ax.plot(hist.history['val_loss'], label='Validation', color=color, lw=2, ls='--', alpha=0.7)
        best = np.argmin(hist.history['val_loss'])
        ax.axvline(best, color='gray', ls=':', alpha=0.7)
        ax.set_title(title); ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
        ax.legend()
    plt.suptitle('Autoencoder Training History', fontsize=13)
    plt.tight_layout()
    _save(fig, save_path)


def plot_reconstruction_errors(err_net, err_flow,
                                thresh_net, thresh_flow,
                                y_binary, y_raw, class_names, le,
                                save_path='reconstruction_errors.png'):
    benign_mask = (y_binary == 0)
    attack_mask = (y_binary == 1)
    SAMPLE = 5000
    idx_b = np.where(benign_mask)[0][:SAMPLE]
    idx_a = np.where(attack_mask)[0][:SAMPLE]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for row, (err, thresh, view) in enumerate([
        (err_net,  thresh_net,  'Network'),
        (err_flow, thresh_flow, 'Flow'),
    ]):
        ax = axes[row][0]
        ax.hist(np.log1p(err[idx_b]), bins=60, alpha=0.7, color=PALETTE[0], label='Benign', density=True)
        ax.hist(np.log1p(err[idx_a]), bins=60, alpha=0.7, color=PALETTE[1], label='Attack', density=True)
        ax.axvline(np.log1p(thresh), color='black', ls='--', lw=2, label='Threshold')
        ax.set_title(f'{view} — Error Distribution')
        ax.set_xlabel('log(1 + MSE)'); ax.set_ylabel('Density'); ax.legend()

        ax2 = axes[row][1]
        class_errs, cls_labels = [], []
        for c in class_names:
            mask = (y_raw == le.transform([c])[0])
            if mask.sum() > 10:
                class_errs.append(err[mask])
                cls_labels.append(c)
        bp = ax2.boxplot(class_errs, labels=cls_labels, patch_artist=True, showfliers=False)
        for i, patch in enumerate(bp['boxes']):
            patch.set_facecolor(PALETTE[0] if cls_labels[i] == 'Benign' else PALETTE[1])
            patch.set_alpha(0.75)
        ax2.axhline(thresh, color='black', ls='--', lw=1.5, label='Threshold')
        ax2.set_title(f'{view} — Error per Class')
        ax2.set_ylabel('MSE'); ax2.legend()
        ax2.set_xticklabels(cls_labels, rotation=40, ha='right', fontsize=8)

    plt.suptitle('Reconstruction Error Analysis', fontsize=14)
    plt.tight_layout()
    _save(fig, save_path)


def plot_majority_voting(ssl_net, ssl_flow, ssl_vote, y_binary, save_path='majority_voting.png'):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    agree = [
        ((ssl_net == 0) & (ssl_flow == 0)).sum(),
        ((ssl_net == 1) & (ssl_flow == 1)).sum(),
        ((ssl_net == 1) & (ssl_flow == 0)).sum(),
        ((ssl_net == 0) & (ssl_flow == 1)).sum(),
    ]
    axes[0].pie(agree, labels=['Both Benign', 'Both Attack', 'Net=Atk Flow=Ben', 'Net=Ben Flow=Atk'],
                colors=PALETTE[:4], autopct='%1.1f%%', startangle=90,
                wedgeprops={'linewidth': 1.5, 'edgecolor': 'white'})
    axes[0].set_title('View Agreement')

    tn = ((ssl_vote == 0) & (y_binary == 0)).sum()
    tp = ((ssl_vote == 1) & (y_binary == 1)).sum()
    fn = ((ssl_vote == 0) & (y_binary == 1)).sum()
    fp = ((ssl_vote == 1) & (y_binary == 0)).sum()
    bars = axes[1].bar(['TN', 'TP', 'FN', 'FP'], [tn, tp, fn, fp],
                        color=[PALETTE[0], PALETTE[2], PALETTE[1], PALETTE[3]], edgecolor='white')
    for bar, v in zip(bars, [tn, tp, fn, fp]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                     f'{v:,}', ha='center', fontsize=9)
    axes[1].set_title('SSL Label vs Ground Truth'); axes[1].set_ylabel('Count')
    plt.tight_layout()
    _save(fig, save_path)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, mat, title, fmt in [
        (axes[0], cm,      'Confusion Matrix (Counts)',     'd'),
        (axes[1], cm_norm, 'Confusion Matrix (Normalized)', '.2f'),
    ]:
        sns.heatmap(mat, annot=True, fmt=fmt, cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=0.5, ax=ax)
        ax.set_title(title); ax.set_ylabel('True'); ax.set_xlabel('Predicted')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    _save(fig, save_path)


def plot_per_class_metrics(y_true, y_pred, class_names, save_path='per_class_metrics.png'):
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0
    )
    x = np.arange(len(class_names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - w, prec, w, label='Precision', color='#3498DB', alpha=0.85)
    ax.bar(x,     rec,  w, label='Recall',    color='#2ECC71', alpha=0.85)
    ax.bar(x + w, f1,   w, label='F1',        color='#E74C3C', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=40, ha='right', fontsize=9)
    ax.set_ylim(0, 1.15); ax.set_ylabel('Score')
    ax.set_title('Per-Class Precision / Recall / F1')
    ax.legend()
    for i, s in enumerate(sup):
        ax.text(i, 1.07, f'n={s:,}', ha='center', fontsize=7, color='gray')
    plt.tight_layout()
    _save(fig, save_path)


def plot_roc_curves(y_true, y_prob, class_names, save_path='roc_curves.png'):
    y_cat = to_categorical(y_true, len(class_names))
    fig, ax = plt.subplots(figsize=(9, 7))
    aucs = []
    for i, c in enumerate(class_names):
        if y_cat[:, i].sum() == 0:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_cat[:, i], y_prob[:, i])
            v = auc(fpr, tpr); aucs.append(v)
            ax.plot(fpr, tpr, label=f'{c} (AUC={v:.3f})',
                    color=PALETTE[i % len(PALETTE)], lw=2)
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(f'ROC Curves — OvR (Mean AUC={np.mean(aucs):.3f})')
    ax.legend(loc='lower right', fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, save_path)


def plot_precision_recall(y_true, y_prob, class_names, save_path='precision_recall_curves.png'):
    fig, ax = plt.subplots(figsize=(9, 7))
    aps = []
    for i, c in enumerate(class_names):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() == 0:
            continue
        try:
            p, r, _ = precision_recall_curve(y_bin, y_prob[:, i])
            ap = average_precision_score(y_bin, y_prob[:, i]); aps.append(ap)
            ax.plot(r, p, label=f'{c} (AP={ap:.3f})', color=PALETTE[i % len(PALETTE)], lw=2)
        except Exception:
            pass
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title(f'Precision-Recall Curves (mAP={np.mean(aps):.3f})')
    ax.legend(loc='lower left', fontsize=8); ax.grid(alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    plt.tight_layout()
    _save(fig, save_path)


def plot_metrics_radar(metrics: dict, save_path='metrics_radar.png'):
    radar_keys = ['Accuracy', 'W_Precision', 'W_Recall', 'W_F1', 'Macro_F1', 'ROC_AUC', 'Cohen_Kappa', 'mAP']
    labels = [k.replace('_', ' ') for k in radar_keys]
    values = [float(metrics.get(k, 0)) for k in radar_keys]
    values = [max(v, 0) for v in values]  # clip negatives
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    vals_c  = values + [values[0]]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.fill(angles, vals_c, alpha=0.25, color='#3498DB')
    ax.plot(angles, vals_c, color='#3498DB', lw=2)
    ax.scatter(angles[:-1], values, color='#E74C3C', s=60, zorder=5)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_title(f"Performance Radar — {metrics.get('Model', '')}", fontsize=13, pad=20)
    ax.grid(True, alpha=0.4)
    for angle, val, label in zip(angles[:-1], values, labels):
        ax.annotate(f'{val:.3f}', xy=(angle, val), xytext=(angle, val + 0.07),
                    ha='center', fontsize=8, color='#2C3E50')
    plt.tight_layout()
    _save(fig, save_path)


def plot_tsne(Z_combined, y_raw, class_names, n_samples=3000, save_path='tsne_latent.png'):
    idx = np.random.choice(len(Z_combined), min(n_samples, len(Z_combined)), replace=False)
    Z   = Z_combined[idx]
    y   = y_raw[idx]

    pca  = PCA(n_components=min(50, Z.shape[1]))
    Z2   = pca.fit_transform(Z)
    tsne = TSNE(n_components=2, random_state=42, perplexity=40, n_iter=500)
    Z2d  = tsne.fit_transform(Z2)

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, c in enumerate(class_names):
        m = (y == i)
        if m.sum() > 0:
            ax.scatter(Z2d[m, 0], Z2d[m, 1], c=PALETTE[i % len(PALETTE)],
                       label=c, alpha=0.6, s=12, edgecolors='none')
    ax.set_title('t-SNE: Latent Space (Combined Views)')
    ax.set_xlabel('Dim 1'); ax.set_ylabel('Dim 2')
    ax.legend(markerscale=3, fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    _save(fig, save_path)


def plot_ablation(comparison_df: pd.DataFrame, save_path='ablation_comparison.png'):
    cols = ['Accuracy', 'W_F1', 'Macro_F1', 'W_Precision', 'W_Recall', 'Cohen_Kappa']
    cols = [c for c in cols if c in comparison_df.columns]
    x = np.arange(len(cols))
    w = 0.25
    models = comparison_df.index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    ax = axes[0]
    for i, (m, color) in enumerate(zip(models, ['#3498DB', '#E74C3C', '#2ECC71'])):
        vals = [comparison_df.loc[m, c] for c in cols]
        ax.bar(x + (i - 1) * w, vals, w, label=m, color=color, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(cols, rotation=30, ha='right')
    ax.set_ylim(0, 1.1); ax.set_ylabel('Score')
    ax.set_title('Single-View vs Multi-View Comparison'); ax.legend(fontsize=8)

    ax2 = axes[1]
    sns.heatmap(comparison_df[cols], annot=True, fmt='.3f', cmap='YlOrRd',
                linewidths=0.5, ax=ax2)
    ax2.set_title('Performance Heatmap')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30, ha='right')
    plt.tight_layout()
    _save(fig, save_path)
