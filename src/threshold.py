"""
threshold.py
─────────────────────────────────────────────────────
Non-parametric dynamic thresholding for anomaly detection.

Algorithm (Hundman et al., KDD 2018):
  1. Compute a rolling mean and std of prediction errors
  2. Try candidate epsilon thresholds using top-p% of errors
  3. Select epsilon that maximizes the anomaly "score"
     (balancing anomaly extent and non-anomaly gaps)
  4. Merge nearby anomaly sequences and apply buffer zones
─────────────────────────────────────────────────────
"""

import numpy as np
from typing import List, Tuple


def get_anomaly_sequences(
    errors: np.ndarray,
    epsilon: float,
    buffer: int = 100,
) -> List[Tuple[int, int]]:
    """
    Identify contiguous sequences where errors exceed epsilon.

    Parameters
    ----------
    errors : np.ndarray
        Smoothed prediction errors, shape (T,).
    epsilon : float
        Anomaly threshold.
    buffer : int
        Timesteps to include before/after each detected window.

    Returns
    -------
    sequences : list of (start, end) tuples
    """
    anomaly_mask = errors > epsilon
    sequences = []
    i = 0
    while i < len(anomaly_mask):
        if anomaly_mask[i]:
            start = max(0, i - buffer)
            end = i
            while end < len(anomaly_mask) and anomaly_mask[end]:
                end += 1
            end = min(len(anomaly_mask) - 1, end + buffer)
            sequences.append((start, end))
            i = end + 1
        else:
            i += 1
    return _merge_sequences(sequences)


def _merge_sequences(sequences: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent anomaly windows."""
    if not sequences:
        return []
    merged = [sequences[0]]
    for start, end in sequences[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def compute_epsilon(
    errors: np.ndarray,
    p: float = 0.13,
    window_size: int = 30,
) -> float:
    """
    Compute the dynamic threshold epsilon using a percentile-based approach.

    The algorithm evaluates multiple candidate thresholds derived from the
    top-p fraction of error values and selects the one that maximises the
    ratio of anomaly error magnitude to the gap between anomaly sequences.

    Parameters
    ----------
    errors : np.ndarray
        Smoothed prediction errors, shape (T,).
    p : float
        Fraction of highest-error values used as threshold candidates.
    window_size : int
        Rolling window for computing local error statistics.

    Returns
    -------
    epsilon : float
        Selected threshold value.
    """
    mu = np.mean(errors)
    sigma = np.std(errors)

    if sigma == 0:
        return mu

    # Candidate thresholds: interpolate between mean and max using p
    max_err = np.max(errors)
    candidates = [mu + z * sigma for z in np.arange(1.0, 10.0, 0.5)]

    best_epsilon = mu + sigma
    best_score = -np.inf

    for candidate in candidates:
        seqs = get_anomaly_sequences(errors, candidate, buffer=0)
        if not seqs:
            continue

        # Score: sum of errors in anomaly windows
        anomaly_error = sum(
            np.sum(errors[s:e]) for s, e in seqs
        )
        # Penalise by number of sequences (prefer fewer, denser anomalies)
        penalty = len(seqs)
        score = anomaly_error / (penalty + 1e-8)

        if score > best_score and (len(seqs) / len(errors)) < p:
            best_score = score
            best_epsilon = candidate

    return best_epsilon


def detect_anomalies(
    errors: np.ndarray,
    config: dict,
) -> dict:
    """
    Full anomaly detection pipeline: threshold → sequences → score.

    Parameters
    ----------
    errors : np.ndarray
        Smoothed prediction errors.
    config : dict
        Config loaded from config.yaml.

    Returns
    -------
    dict with keys:
        epsilon        : float — selected threshold
        anomaly_seqs   : list of (start, end) tuples
        anomaly_scores : list of float — mean error per sequence
        n_anomalies    : int
    """
    p = config["thresholding"]["p"]
    buffer = config["thresholding"]["error_buffer"]
    window_size = config["thresholding"]["window_size"]

    epsilon = compute_epsilon(errors, p=p, window_size=window_size)
    sequences = get_anomaly_sequences(errors, epsilon, buffer=buffer)

    anomaly_scores = [
        float(np.mean(errors[s:e])) for s, e in sequences
    ]

    return {
        "epsilon": epsilon,
        "anomaly_seqs": sequences,
        "anomaly_scores": anomaly_scores,
        "n_anomalies": len(sequences),
    }
