from __future__ import annotations
import json
from collections.abc import Iterable

import nervaluate
from cyy_naive_lib.algorithm.sequence_op import flatten_list
from NER_evaluation.common import replace_tag
from ner_metrics import classification_report


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _binary_auc_from_hard_predictions(tp: int, fp: int, tn: int, fn: int) -> float | None:
    positives = tp + fn
    negatives = tn + fp
    if positives == 0 or negatives == 0:
        return None
    tpr = _safe_div(tp, positives)
    tnr = _safe_div(tn, negatives)
    # With hard (0/1) scores, one-vs-rest AUROC collapses to balanced accuracy.
    return (tpr + tnr) / 2.0


def _compute_extra_metrics(
    tags_true: Iterable[str],
    tags_pred: Iterable[str],
) -> dict:
    true_list = list(tags_true)
    pred_list = list(tags_pred)
    assert len(true_list) == len(pred_list), (len(true_list), len(pred_list))

    token_count = len(true_list)
    if token_count == 0:
        return {
            "token_count": 0,
            "accuracy": 0.0,
            "f1": {"micro": 0.0, "macro": 0.0, "weighted": 0.0},
            "auroc": {
                "macro_ovr_hard": None,
                "weighted_ovr_hard": None,
                "per_class_ovr_hard": {},
            },
        }

    labels = sorted(set(true_list) | set(pred_list))
    per_class_f1: dict[str, float] = {}
    per_class_support: dict[str, int] = {}
    per_class_auc: dict[str, float | None] = {}

    correct = sum(1 for y_true, y_pred in zip(true_list, pred_list, strict=False) if y_true == y_pred)
    accuracy = _safe_div(correct, token_count)

    for label in labels:
        tp = fp = tn = fn = 0
        for y_true, y_pred in zip(true_list, pred_list, strict=False):
            true_is_label = y_true == label
            pred_is_label = y_pred == label
            if true_is_label and pred_is_label:
                tp += 1
            elif (not true_is_label) and pred_is_label:
                fp += 1
            elif true_is_label and (not pred_is_label):
                fn += 1
            else:
                tn += 1

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        per_class_f1[label] = _f1(precision, recall)
        per_class_support[label] = tp + fn
        per_class_auc[label] = _binary_auc_from_hard_predictions(tp=tp, fp=fp, tn=tn, fn=fn)

    macro_f1 = _safe_div(sum(per_class_f1.values()), len(per_class_f1))
    weighted_f1 = _safe_div(
        sum(per_class_f1[label] * per_class_support[label] for label in labels),
        sum(per_class_support.values()),
    )

    auc_values = [auc for auc in per_class_auc.values() if auc is not None]
    macro_auc = _safe_div(sum(auc_values), len(auc_values)) if auc_values else None
    auc_weight_denominator = sum(
        per_class_support[label] for label, auc in per_class_auc.items() if auc is not None
    )
    weighted_auc = (
        _safe_div(
            sum(
                per_class_auc[label] * per_class_support[label]
                for label in labels
                if per_class_auc[label] is not None
            ),
            auc_weight_denominator,
        )
        if auc_values
        else None
    )

    # For single-label token classification, micro F1 equals accuracy.
    return {
        "token_count": token_count,
        "accuracy": accuracy,
        "f1": {
            "micro": accuracy,
            "macro": macro_f1,
            "weighted": weighted_f1,
        },
        "auroc": {
            "macro_ovr_hard": macro_auc,
            "weighted_ovr_hard": weighted_auc,
            "per_class_ovr_hard": per_class_auc,
        },
    }


def get_metrics(ground_tags, prediction, canonical_tags) -> dict:
    results = nervaluate.Evaluator(
        ground_tags, prediction, tags=list(canonical_tags), loader="list"
    )
    print("new metric results ", results.summary_report())

    for mode in ("lenient", "strict"):
        result = classification_report(
            tags_true=flatten_list(ground_tags),
            tags_pred=flatten_list(prediction),
            mode=mode,
        )
        print(mode, " metric ", json.dumps(result, sort_keys=True))

    result = {}
    for mode in ("lenient", "strict"):
        report = classification_report(
            tags_true=flatten_list(replace_tag(ground_tags, canonical_tags)),
            tags_pred=flatten_list(replace_tag(prediction, canonical_tags)),
            mode=mode,
        )
        result[mode] = report

    merged_ground_tags = flatten_list(replace_tag(ground_tags, canonical_tags))
    merged_prediction = flatten_list(replace_tag(prediction, canonical_tags))
    result["extra"] = _compute_extra_metrics(
        tags_true=merged_ground_tags,
        tags_pred=merged_prediction,
    )

    print("extra metric ", json.dumps(result["extra"], sort_keys=True))
    print(" metric ", json.dumps(result, sort_keys=True))
    return result
