"""
model.py
─────────────────────────────────────────────────────
Stacked LSTM model for telemetry forecasting.
Architecture: LSTM(80) → LSTM(80) → Dense(n_predictions)

Trained per channel in an unsupervised manner on
nominal (anomaly-free) telemetry data.

Reference: Hundman et al., KDD 2018
─────────────────────────────────────────────────────
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam


def build_lstm_model(
    input_shape: tuple,
    layers: list = [80, 80],
    n_predictions: int = 10,
    dropout: float = 0.3,
) -> tf.keras.Model:
    """
    Build the stacked LSTM forecasting model.

    Parameters
    ----------
    input_shape : tuple
        Shape of input (l_s, n_features), e.g., (250, 25) for SMAP.
    layers : list
        List of LSTM unit counts per layer, e.g., [80, 80].
    n_predictions : int
        Number of future timesteps to predict (forecast horizon).
    dropout : float
        Dropout rate applied after each LSTM layer.

    Returns
    -------
    model : tf.keras.Model
        Compiled Keras model ready for training or inference.
    """
    model = Sequential(name="telemanom_lstm")

    # First LSTM layer — return sequences for stacking
    model.add(
        LSTM(
            units=layers[0],
            input_shape=input_shape,
            return_sequences=len(layers) > 1,
            name="lstm_1",
        )
    )
    model.add(Dropout(dropout, name="dropout_1"))

    # Additional LSTM layers
    for i, units in enumerate(layers[1:], start=2):
        return_seq = i < len(layers)
        model.add(LSTM(units=units, return_sequences=return_seq, name=f"lstm_{i}"))
        model.add(Dropout(dropout, name=f"dropout_{i}"))

    # Output layer — predict n_predictions values
    model.add(Dense(n_predictions, activation="linear", name="output"))

    model.compile(optimizer=Adam(), loss="mse", metrics=["mae"])
    return model


def create_sequences(data: np.ndarray, l_s: int, n_predictions: int):
    """
    Slide a window over the time series to create (X, y) pairs.

    Parameters
    ----------
    data : np.ndarray
        Shape (T, n_features) — full channel telemetry.
    l_s : int
        Lookback window size.
    n_predictions : int
        Number of future steps to predict.

    Returns
    -------
    X : np.ndarray  — shape (N, l_s, n_features)
    y : np.ndarray  — shape (N, n_predictions)  [first channel only as target]
    """
    X, y = [], []
    for i in range(len(data) - l_s - n_predictions + 1):
        X.append(data[i : i + l_s])
        # Target: next n_predictions values of the FIRST (primary) channel
        y.append(data[i + l_s : i + l_s + n_predictions, 0])
    return np.array(X), np.array(y)


def train(
    channel_id: str,
    train_data: np.ndarray,
    config: dict,
    save_dir: str = "models/",
) -> tf.keras.Model:
    """
    Train an LSTM model for a single telemetry channel.

    Parameters
    ----------
    channel_id : str
        Channel identifier, e.g., "E-1".
    train_data : np.ndarray
        Shape (T, n_features) — training telemetry.
    config : dict
        Hyperparameters from config.yaml.
    save_dir : str
        Directory to save the trained .h5 model file.

    Returns
    -------
    model : tf.keras.Model
        Trained model.
    """
    l_s = config["data"]["l_s"]
    n_pred = config["data"]["n_predictions"]
    layers = config["model"]["layers"]
    dropout = config["model"]["dropout"]
    epochs = config["model"]["epochs"]
    batch_size = config["model"]["batch_size"]
    val_split = config["model"]["validation_split"]
    patience = config["model"]["patience"]
    min_delta = config["model"]["min_delta"]

    print(f"\n[{channel_id}] Building sequences (l_s={l_s}, n_predictions={n_pred})")
    X, y = create_sequences(train_data, l_s, n_pred)
    print(f"[{channel_id}] X shape: {X.shape}, y shape: {y.shape}")

    input_shape = (X.shape[1], X.shape[2])
    model = build_lstm_model(input_shape, layers, n_pred, dropout)
    model.summary()

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f"{channel_id}.h5")

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=patience, min_delta=min_delta),
        ModelCheckpoint(model_path, save_best_only=True, monitor="val_loss"),
    ]

    print(f"[{channel_id}] Training...")
    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        callbacks=callbacks,
        verbose=1,
    )
    print(f"[{channel_id}] Model saved → {model_path}")
    return model


def load_pretrained(model_path: str) -> tf.keras.Model:
    """
    Load a pre-trained .h5 model from disk.

    Parameters
    ----------
    model_path : str
        Full path to the .h5 file.

    Returns
    -------
    model : tf.keras.Model
    """
    print(f"Loading model from: {model_path}")
    return load_model(model_path)
