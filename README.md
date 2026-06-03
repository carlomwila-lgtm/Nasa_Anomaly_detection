# 🛸 NASA Spacecraft Anomaly Detection — SMAP & MSL

> **Pre-trained LSTM-based anomaly detection system** for NASA telemetry data from the **Soil Moisture Active Passive (SMAP)** satellite and **Mars Science Laboratory (MSL / Curiosity Rover)**.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-NASA%20SMAP%20%26%20MSL-blueviolet)
![Precision](https://img.shields.io/badge/Precision-88.4%25-success)
![Recall](https://img.shields.io/badge/Recall-80.0%25-success)

---

## 📌 Project Overview

This project implements **TELEMANOM** — an unsupervised, LSTM-based anomaly detection system originally developed by NASA's Jet Propulsion Laboratory (JPL). It detects anomalous patterns in multivariate telemetry time-series data from two real spacecraft missions.

The models are fully **pre-trained** and ready for inference across **82 telemetry channels** (55 SMAP + 27 MSL), covering sensors such as power systems, attitude control, thermal subsystems, and command execution.

---

## 🏗️ Architecture

```
Input Telemetry Sequence (window=250 timesteps)
        │
        ▼
┌───────────────────────┐
│  LSTM Layer 1         │  80 units, dropout=0.3
│  (input → hidden)     │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  LSTM Layer 2         │  80 units, dropout=0.3
│  (hidden → hidden)    │
└───────────────────────┘
        │
        ▼
┌───────────────────────┐
│  Dense Output Layer   │  → 10 future predictions
└───────────────────────┘
        │
        ▼
  Prediction Error  →  EWMA Smoothing  →  Dynamic Thresholding  →  Anomaly Flag
```

**Key Design Choices:**
- **Stacked LSTM** for temporal dependencies across long telemetry sequences
- **Multi-step forecasting**: predicts 10 future values per window
- **EWMA smoothing** (smoothing_perc=0.05) to reduce noise in prediction errors
- **Non-parametric dynamic thresholding** using percentile-based epsilon (`p=0.13`)

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | NASA JPL (publicly available) |
| Missions | SMAP Satellite + MSL Curiosity Rover |
| Total Channels | 82 |
| SMAP Channels | 55 |
| MSL Channels | 27 |
| Anomaly Types | Point anomalies, Contextual anomalies |
| Time-series Length | ~7,000–10,000 timesteps per channel |
| Features (SMAP) | 25 telemetry dimensions |
| Features (MSL) | 55 telemetry dimensions |

**Anomaly Types Explained:**
- **Point anomaly**: A single reading is drastically different from the rest (e.g., a sudden voltage spike)
- **Contextual anomaly**: A value that is normal globally but abnormal given its surrounding context (e.g., correct temperature in the wrong phase of a mission)

---

## 📁 Repository Structure

```
nasa-anomaly-detection/
│
├── 📂 data/
│   ├── train/              # Training time-series (.npy per channel)
│   ├── test/               # Test time-series (.npy per channel)
│   └── labeled_anomalies.csv  # Ground truth anomaly labels
│
├── 📂 models/
│   └── 2018-05-19_15.00.10/
│       ├── models/         # Pre-trained .h5 files (one per channel)
│       ├── smoothed_errors/ # Cached prediction errors
│       ├── y_hat/           # Model predictions
│       └── params.log       # Training run log with per-channel results
│
├── 📂 src/
│   ├── model.py            # LSTM model definition & training
│   ├── predict.py          # Inference & error calculation
│   ├── threshold.py        # Dynamic thresholding algorithm
│   └── evaluate.py         # Precision / Recall / F1 scoring
│
├── 📂 notebooks/
│   ├── 01_data_exploration.ipynb     # Dataset analysis & visualization
│   ├── 02_model_inference.ipynb      # Run predictions using pre-trained models
│   └── 03_anomaly_visualization.ipynb # Visualize detected anomalies
│
├── 📂 results/
│   └── summary.json        # Final evaluation metrics
│
├── requirements.txt
├── config.yaml
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/nasa-anomaly-detection.git
cd nasa-anomaly-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run inference on a channel
```python
from src.predict import load_model_and_predict

# Run inference on SMAP channel E-1
results = load_model_and_predict(
    channel_id="E-1",
    model_path="models/2018-05-19_15.00.10/models/E-1.h5",
    test_data_path="data/test/E-1.npy"
)

print(f"Anomalies detected at: {results['anomaly_sequences']}")
```

### 4. Explore with Jupyter Notebooks
```bash
jupyter notebook notebooks/
```

---

## 📈 Results

Final evaluation across all 82 telemetry channels:

| Metric | Score |
|---|---|
| **True Positives** | 84 |
| **False Positives** | 11 |
| **False Negatives** | 21 |
| **Precision** | **88.4%** |
| **Recall** | **80.0%** |
| **F1 Score** | **~84.0%** |

These results were achieved with **no labeled training data** — the model is trained in an unsupervised manner solely on nominal (non-anomalous) telemetry.

---

## ⚙️ Model Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `layers` | [80, 80] | LSTM units per layer |
| `dropout` | 0.3 | Dropout rate |
| `epochs` | 35 | Training epochs |
| `batch_size` | 70 | Mini-batch size |
| `l_s` | 250 | Lookback window (timesteps) |
| `n_predictions` | 10 | Forecasting horizon |
| `loss_metric` | MSE | Loss function |
| `optimizer` | Adam | Optimizer |
| `validation_split` | 0.2 | Train/validation split |
| `smoothing_perc` | 0.05 | EWMA smoothing factor |
| `p` | 0.13 | Anomaly threshold percentile |
| `error_buffer` | 100 | Post-anomaly buffer window |

---

## 🧠 How It Works

1. **Training (offline):** Each LSTM model is trained on 1–3 months of nominal (anomaly-free) telemetry for a single channel. It learns to predict the next `n_predictions` values from a `l_s`-length window.

2. **Inference:** The trained model predicts future values on the test set. The difference between prediction and reality yields a sequence of **prediction errors**.

3. **Smoothing:** Errors are smoothed using an **Exponential Weighted Moving Average (EWMA)** to dampen noise.

4. **Thresholding:** A dynamic epsilon threshold is computed using a non-parametric, percentile-based approach. Sequences of errors exceeding this threshold are flagged as anomalies.

5. **Evaluation:** Detected anomaly windows are compared against ground truth using a sequence-level TP/FP/FN count.

---

## 📚 References

- **Original Paper:** Hundman et al. (2018) — *"Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding"* — [KDD 2018](https://arxiv.org/abs/1802.04431)
- **NASA Dataset:** [https://github.com/khundman/telemanom](https://github.com/khundman/telemanom)
- **SMAP Mission:** [NASA Jet Propulsion Laboratory](https://smap.jpl.nasa.gov/)
- **MSL Mission:** [NASA Mars Science Laboratory](https://mars.nasa.gov/msl/)

---

## 📜 License

This project uses the NASA SMAP/MSL dataset which is publicly available for research. Code is licensed under the [MIT License](LICENSE).

---

## 🙋 About

Built as part of a machine learning portfolio demonstrating applied deep learning for real-world anomaly detection in safety-critical systems.

If you find this useful, please ⭐ star the repository!
