import numpy as np
from mpg.metrics import calculate_metrics


def test_nine_metrics_and_confusion_counts():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    score = np.array([0.1, 0.7, 0.8, 0.9])
    result = calculate_metrics(y, pred, score)
    for key in ["Recall", "Precision", "F1", "Specificity", "Accuracy",
                "Balanced_Accuracy", "MCC", "ROC_AUC", "PR_AUC", "Average_Precision"]:
        assert key in result
        assert 0 <= result[key] <= 1
    assert (result["TN"], result["FP"], result["FN"], result["TP"]) == (1, 1, 0, 2)
