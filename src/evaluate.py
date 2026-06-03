"""
evaluate.py
─────────────────────────────────────────────────────
Sequence-level evaluation metrics for anomaly detection.

Uses the overlap-based TP/FP/FN counting strategy from
the original Telemanom paper — a predicted sequence is a
True Positive if it overlaps with any labeled sequence.
─────────────────────────────────────────────────────
"""

import json
import ast
import pandas as pd
import numpy as np
from typing import List, Tuple


def sequences_overlap(pred: Tuple[int, int], label: Tuple[int, int]) -> bool:
    """Check if two (start, end) sequences overlap."""
    return pred[0] <= label[1] and pred[1] >= label[0]


def score_channel(
    predicted_seqs: List[Tuple[int, int]],
    labeled_seqs: List[Tuple[int, int]],
) -> Tuple[int, int, int]:
    """
    Compute TP, FP, FN for a single channel.

    A predicted sequence is TP if it overlaps any labeled sequence.
    A labeled sequence is FN if no predicted sequence overlaps it.

    Parameters
    ----------
    predicted_seqs : list of (start, end)
    labeled_seqs   : list of (start, end)

    Returns
    -------
    tp, fp, fn : int
    """
    tp = 0
    fp = 0
    matched_labels = set()

    for pred in predicted_seqs:
        hit = False
        for i, label in enumerate(labeled_seqs):
            if sequences_overlap(pred, label):
                hit = True
                matched_labels.add(i)
        if hit:
            tp += 1
        else:
            fp += 1

    fn = len(labeled_seqs) - len(matched_labels)
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict:
    """
    Compute precision, recall, and F1 score.

    Parameters
    ----------
    tp, fp, fn : int

    Returns
    -------
    dict with precision, recall, f1
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_all_channels(
    results: List[dict],
    labels_path: str = "data/labeled_anomalies.csv",
) -> dict:
    """
    Evaluate predicted anomalies across all channels.

    Parameters
    ----------
    results : list of dict
        Each dict: {"channel_id": str, "anomaly_seqs": list of (start, end)}
    labels_path : str
        Path to labeled_anomalies.csv

    Returns
    -------
    summary : dict with overall and per-channel metrics
    """
    labels_df = pd.read_csv(labels_path)
    label_map = {}
    for _, row in labels_df.iterrows():
        seqs = ast.literal_eval(row["anomaly_sequences"])
        label_map[row["chan_id"]] = [tuple(s) for s in seqs]

    total_tp, total_fp, total_fn = 0, 0, 0
    per_channel = {}

    for result in results:
        cid = result["channel_id"]
        pred_seqs = result.get("anomaly_seqs", [])
        true_seqs = label_map.get(cid, [])

        tp, fp, fn = score_channel(pred_seqs, true_seqs)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        per_channel[cid] = {
            "tp": tp, "fp": fp, "fn": fn,
            **precision_recall_f1(tp, fp, fn),
        }

    overall = precision_recall_f1(total_tp, total_fp, total_fn)
    overall.update({"tp": total_tp, "fp": total_fp, "fn": total_fn})

    return {"overall": overall, "per_channel": per_channel}


def print_summary(summary: dict) -> None:
    """Pretty-print the evaluation summary."""
    o = summary["overall"]
    print("\n" + "=" * 45)
    print("  Anomaly Detection Evaluation Summary")
    print("=" * 45)
    print(f"  True Positives  : {o['tp']}")
    print(f"  False Positives : {o['fp']}")
    print(f"  False Negatives : {o['fn']}")
    print(f"  Precision       : {o['precision']:.4f}  ({o['precision']*100:.1f}%)")
    print(f"  Recall          : {o['recall']:.4f}  ({o['recall']*100:.1f}%)")
    print(f"  F1 Score        : {o['f1']:.4f}  ({o['f1']*100:.1f}%)")
    print("=" * 45 + "\n")
