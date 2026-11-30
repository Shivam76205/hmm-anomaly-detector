"""Point-level evaluation against known injected anomaly labels."""
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def evaluate(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "confusion_matrix": matrix.tolist(),
            "tn": int(matrix[0, 0]), "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]), "tp": int(matrix[1, 1])}

