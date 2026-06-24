"""분류 지표 계산 유틸 (sklearn 래퍼)."""
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_score)


def weighted_precision(labels, preds):
    return precision_score(labels, preds, average="weighted", zero_division=0)


def per_class_precision(labels, preds, num_classes):
    """클래스 인덱스 -> precision dict (해당 클래스만 macro)."""
    return {
        c: precision_score(labels, preds, labels=[c], average="macro", zero_division=0)
        for c in range(num_classes)
    }


def accuracy(labels, preds):
    return accuracy_score(labels, preds)


def text_report(labels, preds, target_names=None):
    return classification_report(
        labels, preds, target_names=target_names, zero_division=0
    )
