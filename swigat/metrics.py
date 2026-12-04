"""Metrics matching the supplied legacy experiment.

classification_metrics computes whole-set metrics from raw class scores.
engine.evaluate replaces PRF with the simple mean of batch-weighted PRF.
"""

import numpy as np
from sklearn.metrics import accuracy_score, auc, precision_recall_fscore_support, roc_curve


def classification_metrics(labels, probabilities, num_classes):
    # Retain the existing argument name for compatibility; accept raw logits.
    labels = np.asarray(labels)
    scores = np.asarray(probabilities)
    predictions = scores.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    class_aucs = []
    # Binary classification uses the positive-class score; multiclass uses OvR.
    class_ids = [1] if num_classes == 2 else range(num_classes)
    for class_id in class_ids:
        targets = (labels == class_id).astype(int)
        if np.unique(targets).size < 2:
            class_aucs.append(float("nan"))
            continue
        fpr, tpr, _ = roc_curve(targets, scores[:, class_id])
        class_aucs.append(float(auc(fpr, tpr)))
    valid_aucs = [value for value in class_aucs if not np.isnan(value)]
    auc_value = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "auc": auc_value,
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
    }


def weighted_prf(labels, probabilities):
    labels = np.asarray(labels)
    predictions = np.asarray(probabilities).argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    return float(precision), float(recall), float(f1)
