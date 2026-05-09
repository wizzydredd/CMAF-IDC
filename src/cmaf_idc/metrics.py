import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


def compute_binary_metrics(y_true, y_pred, y_prob_malignant):
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    sensitivity = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    specificity = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    try:
        auc = roc_auc_score(y_true, y_prob_malignant)
    except Exception:
        auc = np.nan

    try:
        auprc = average_precision_score(y_true, y_prob_malignant)
    except Exception:
        auprc = np.nan

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "sensitivity_malignant": float(sensitivity),
        "specificity_benign": float(specificity),
        "precision_malignant": float(precision),
        "f1_malignant": float(f1),
        "auc": float(auc),
        "auprc": float(auprc),
    }


def metrics_at_threshold(y_true, prob_malignant, threshold):
    y_pred = (prob_malignant >= threshold).astype(int)
    return compute_binary_metrics(y_true, y_pred, prob_malignant)


def find_best_threshold(y_true, prob_malignant, metric="balanced_accuracy"):
    records = []
    thresholds = np.arange(0.05, 0.96, 0.01)
    for th in thresholds:
        m = metrics_at_threshold(y_true, prob_malignant, th)
        records.append({"threshold": float(th), **m})

    import pandas as pd
    df = pd.DataFrame(records)
    best_threshold = float(df.sort_values(metric, ascending=False).iloc[0]["threshold"])
    return best_threshold, df
