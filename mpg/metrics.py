from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    confusion_matrix, recall_score, precision_score, f1_score,
    accuracy_score, balanced_accuracy_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, precision_recall_curve, auc,
)

CLASS_METRICS = ["Recall", "Precision", "F1", "Specificity", "Accuracy",
                 "Balanced_Accuracy", "MCC"]
SCORE_METRICS = ["ROC_AUC", "PR_AUC", "Average_Precision"]


def calculate_metrics(y_true, y_pred, y_score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    if y_score is not None:
        result["ROC_AUC"] = roc_auc_score(y_true, y_score)
        # AUC da curva Precisão-Recall (regra do trapézio); difere da AP.
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        result["PR_AUC"] = auc(recall, precision)
        result["Average_Precision"] = average_precision_score(y_true, y_score)
    else:
        result["ROC_AUC"] = np.nan
        result["PR_AUC"] = np.nan
        result["Average_Precision"] = np.nan
    return result
