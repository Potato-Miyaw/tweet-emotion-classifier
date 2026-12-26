"""Scores shared by training and evaluation."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import LABELS


def score(true_labels, predicted_labels):
    """Accuracy, macro F1 (every emotion counts equally), F1 per emotion, confusion matrix."""
    per_emotion = f1_score(
        true_labels, predicted_labels, labels=LABELS, average=None, zero_division=0)
    return {
        "examples": len(true_labels),
        "accuracy": round(float(accuracy_score(true_labels, predicted_labels)), 4),
        "macro_f1": round(float(per_emotion.mean()), 4),
        "f1_per_emotion": {label: round(float(f), 4) for label, f in zip(LABELS, per_emotion)},
        # Rows are the true emotion and columns the predicted one, both in LABELS order.
        "confusion_matrix": confusion_matrix(
            true_labels, predicted_labels, labels=LABELS).tolist(),
    }
