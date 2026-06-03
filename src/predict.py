"""
predict.py
─────────────────────────────────────────────────────
Runs inference with pre-trained LSTM models and
computes channel-level prediction errors.

Steps:
  1. Load pre-trained model (.h5)
  2. Slide window over test telemetry
  3. Collect predictions → y_hat
  4. Compute absolute prediction errors
  5. Apply EWMA smoothing
─────────────────────────────────────────────────────
"""

import os
import numpy as np
from tqdm import tqdm
from src.model import load_pretrained, create_sequences


def predict_channel(
    channel_id: str,
    model_path: str,
    test_data: np.ndarray,
    config: dict,
    cache_dir: str = None,
) -> np.ndarray:
    """
    Generate predictions for a single telemetry channel.

    Parameters
    ----------
    channel_id : str
        E.g., "E-1", "P-1", "M-3"
    model_path : str
        Path to the pre-trained .h5 model file.
    test_data : np.ndarray
        Shape (T, n_features) — test telemetry.
    config : dict
        Loaded config from config.yaml.
    cache_dir : str or None
        If provided, save/load y_hat cache here.

    Returns
    -------
    y_hat : np.ndarray
        Shape (T,) — smoothed predictions aligned to the time axis.
    """
    l_s = config["data"]["l_s"]
    n_pred = config["data"]["n_predictions"]
    batch_size = config["model"]["lstm_batch_size"]
    smoothing_perc = config["thresholding"]["smoothing_perc"]

    cache_path = os.path.join(cache_dir, f"{channel_id}.npy") if cache_dir else None

    if cache_path and os.path.exists(cache_path):
        print(f"[{channel_id}] Loading cached predictions from {cache_path}")
        return np.load(cache_path)

    model = load_pretrained(model_path)
    X, _ = create_sequences(test_data, l_s, n_pred)

    print(f"[{channel_id}] Running inference on {len(X)} windows...")
    raw_preds = model.predict(X, batch_size=batch_size, verbose=0)

    # Reconstruct a single prediction per timestep using the first step of each window
    # raw_preds shape: (N, n_predictions) → take column 0 for step-ahead
    T = len(test_data)
    y_hat = np.zeros(T)
    counts = np.zeros(T)

    for i in range(len(raw_preds)):
        for j in range(n_pred):
            idx = i + l_s + j
            if idx < T:
                y_hat[idx] += raw_preds[i, j]
                counts[idx] += 1

    # Average overlapping predictions
    nonzero = counts > 0
    y_hat[nonzero] /= counts[nonzero]

    # EWMA smoothing
    y_hat = _ewma_smooth(y_hat, smoothing_perc)

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache_path, y_hat)
        print(f"[{channel_id}] Predictions cached → {cache_path}")

    return y_hat


def compute_errors(test_data: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
    """
    Compute absolute prediction error between actual and predicted values.

    Parameters
    ----------
    test_data : np.ndarray
        Shape (T, n_features) — actual telemetry (uses channel 0).
    y_hat : np.ndarray
        Shape (T,) — predicted values.

    Returns
    -------
    errors : np.ndarray
        Shape (T,) — absolute prediction errors.
    """
    actual = test_data[:, 0]
    errors = np.abs(actual - y_hat)
    return errors


def _ewma_smooth(series: np.ndarray, alpha: float) -> np.ndarray:
    """
    Apply Exponential Weighted Moving Average smoothing.

    Parameters
    ----------
    series : np.ndarray
        1-D array to smooth.
    alpha : float
        Smoothing factor (0 < alpha < 1). Lower = more smoothing.

    Returns
    -------
    smoothed : np.ndarray
    """
    smoothed = np.zeros_like(series)
    smoothed[0] = series[0]
    for t in range(1, len(series)):
        smoothed[t] = alpha * series[t] + (1 - alpha) * smoothed[t - 1]
    return smoothed


def load_model_and_predict(
    channel_id: str,
    model_path: str,
    test_data_path: str,
    config_path: str = "config.yaml",
) -> dict:
    """
    High-level convenience function: load model, run inference, return results.

    Parameters
    ----------
    channel_id : str
    model_path : str
    test_data_path : str
    config_path : str

    Returns
    -------
    dict with keys: channel_id, y_hat, errors, smoothed_errors
    """
    import yaml

    with open(config_path) as f:
        config = yaml.safe_load(f)

    test_data = np.load(test_data_path)
    y_hat = predict_channel(channel_id, model_path, test_data, config)
    errors = compute_errors(test_data, y_hat)

    return {
        "channel_id": channel_id,
        "y_hat": y_hat,
        "errors": errors,
        "test_data": test_data[:, 0],
    }
