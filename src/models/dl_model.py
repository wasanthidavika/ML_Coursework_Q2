"""
3c. Deep Learning Forecasting (GRU)
--------------------------------------
Builds a windowed (look-back) supervised dataset, scales it, and trains a
GRU recurrent neural network. Includes a small hyperparameter search over
units / dropout / learning rate using the validation set (kept separate
from the test set, standard practice for time series).
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from config import (
    PROCESSED_CSV_PATH, TARGET_COLUMN, TEST_SIZE, VAL_SIZE,
    LOOK_BACK, RANDOM_STATE, FIGURES_DIR, METRICS_DIR, MODELS_DIR,
)
from utils import chronological_split, all_metrics

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def make_windows(series: np.ndarray, look_back: int):
    X, y = [], []
    for i in range(look_back, len(series)):
        X.append(series[i - look_back:i])
        y.append(series[i])
    return np.array(X), np.array(y)


def build_model(units=64, dropout=0.2, lr=1e-3, look_back=LOOK_BACK):
    model = Sequential([
        GRU(units, return_sequences=True, input_shape=(look_back, 1)),
        Dropout(dropout),
        GRU(units // 2),
        Dropout(dropout),
        Dense(1),
    ])
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse")
    return model


def run():
    df = pd.read_csv(PROCESSED_CSV_PATH, index_col=0, parse_dates=True)
    series = df[TARGET_COLUMN].values.reshape(-1, 1)
    dates = df.index

    train_val_end = len(series) - TEST_SIZE - VAL_SIZE
    val_end = len(series) - TEST_SIZE

    # Fit scaler on training portion ONLY to avoid look-ahead leakage.
    scaler = MinMaxScaler()
    scaler.fit(series[:train_val_end])
    scaled = scaler.transform(series)

    X_all, y_all = make_windows(scaled.flatten(), LOOK_BACK)
    # window i corresponds to predicting original index i+LOOK_BACK
    win_dates = dates[LOOK_BACK:]

    train_mask = win_dates < dates[train_val_end]
    val_mask = (win_dates >= dates[train_val_end]) & (win_dates < dates[val_end])
    test_mask = win_dates >= dates[val_end]

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]
    test_dates = win_dates[test_mask]

    X_train = X_train.reshape(-1, LOOK_BACK, 1)
    X_val = X_val.reshape(-1, LOOK_BACK, 1)
    X_test = X_test.reshape(-1, LOOK_BACK, 1)

    print(f"Train/Val/Test windows: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    # --- lightweight hyperparameter search on the validation set ---
    search_space = list(itertools.product([32, 64], [0.1, 0.2]))
    best_val_loss, best_cfg, best_model = np.inf, None, None
    lr = 1e-3
    for units, dropout in search_space:
        model = build_model(units=units, dropout=dropout, lr=lr)
        es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        hist = model.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            epochs=15, batch_size=128, verbose=0, callbacks=[es],
        )
        val_loss = min(hist.history["val_loss"])
        print(f"  units={units} dropout={dropout} -> val_loss={val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss, best_cfg, best_model = val_loss, (units, dropout, lr), model

    print(f"Best GRU config: units/dropout/lr = {best_cfg}")

    # Retrain best config on train+val for the final test evaluation
    units, dropout, lr = best_cfg
    final_model = build_model(units=units, dropout=dropout, lr=lr)
    X_trainval = np.concatenate([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    es = EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
    final_model.fit(X_trainval, y_trainval, epochs=20, batch_size=128, verbose=0, callbacks=[es])

    preds_scaled = final_model.predict(X_test, verbose=0).flatten()
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = all_metrics(y_test_actual, preds)
    print("GRU test metrics:", metrics)

    os.makedirs(MODELS_DIR, exist_ok=True)
    final_model.save(f"{MODELS_DIR}/gru_model.keras")
    with open(f"{METRICS_DIR}/gru_metrics.json", "w") as f:
        json.dump({"config": {"units": units, "dropout": dropout, "lr": lr}, "metrics": metrics}, f, indent=2)

    pd.DataFrame({"date": test_dates, "actual": y_test_actual, "predicted": preds}) \
        .to_csv(f"{MODELS_DIR}/gru_test_predictions.csv", index=False)

    plt.figure(figsize=(12, 5))
    plt.plot(test_dates, y_test_actual, label="Actual")
    plt.plot(test_dates, preds, label="GRU forecast")
    plt.title(f"GRU (units={units}, dropout={dropout}, lr={lr}) — Test Set Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/08_gru_forecast.png", dpi=120)
    plt.close()

    return metrics, preds, y_test_actual


if __name__ == "__main__":
    run()
