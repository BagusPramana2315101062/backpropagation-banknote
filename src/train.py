# src/train.py

"""
Training model ANN Backpropagation 4-2-1.

Tahapan:
1. Membaca data hasil preprocessing
2. Membagi data latih menjadi train dan validation
3. Melatih ANN dengan backpropagation
4. Menggunakan target error dan early stopping
5. Menyimpan history training
6. Menyimpan bobot terbaik
7. Menyimpan grafik MSE
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src import config as cfg
from src.backpropagation import BackpropagationANN


def ensure_output_directories():
    """Membuat folder output jika belum tersedia."""
    Path(cfg.LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.FIGURES_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.MODEL_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.METRICS_DIR).mkdir(parents=True, exist_ok=True)


def load_processed_data():
    """Membaca data hasil preprocessing."""
    X_train = pd.read_csv(cfg.X_TRAIN_PATH)
    X_test = pd.read_csv(cfg.X_TEST_PATH)
    y_train = pd.read_csv(cfg.Y_TRAIN_PATH).iloc[:, 0]
    y_test = pd.read_csv(cfg.Y_TEST_PATH).iloc[:, 0]

    return X_train, X_test, y_train, y_test


def split_train_validation(X_train, y_train):
    """
    Membagi data latih menjadi train dan validation.

    Catatan:
    Data test tidak digunakan untuk early stopping agar tidak terjadi data leakage.
    """
    X_train_fit, X_val, y_train_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=cfg.RANDOM_STATE,
        stratify=y_train
    )

    print("\n=== SPLIT TRAINING DAN VALIDATION ===")
    print(f"Data training utama : {X_train_fit.shape[0]}")
    print(f"Data validation     : {X_val.shape[0]}")

    print("\nDistribusi kelas training utama:")
    print(y_train_fit.value_counts().sort_index())

    print("\nDistribusi kelas validation:")
    print(y_val.value_counts().sort_index())

    return X_train_fit, X_val, y_train_fit, y_val


def save_training_history(history):
    """Menyimpan history training ke CSV."""
    history_df = pd.DataFrame(history)
    history_df.to_csv(cfg.TRAINING_HISTORY_PATH, index=False)

    print("\n=== HISTORY TRAINING DISIMPAN ===")
    print(cfg.TRAINING_HISTORY_PATH)

    return history_df


def save_best_weights(model):
    """Menyimpan bobot terbaik model."""
    weights = model.get_weights()
    joblib.dump(weights, cfg.BEST_WEIGHTS_PATH)

    print("\n=== BOBOT TERBAIK DISIMPAN ===")
    print(cfg.BEST_WEIGHTS_PATH)


def plot_mse(history_df):
    """Membuat grafik MSE training dan validation."""
    figure_path = Path(cfg.FIGURES_DIR) / "kurva_mse.png"

    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_mse"], label="MSE Training")

    if "val_mse" in history_df.columns:
        plt.plot(history_df["epoch"], history_df["val_mse"], label="MSE Validation")

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Kurva Penurunan MSE Selama Training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()

    print("\n=== GRAFIK MSE DISIMPAN ===")
    print(figure_path)


def save_training_summary(training_info, history_df, test_accuracy):
    """Menyimpan ringkasan training ke file TXT."""
    summary_path = Path(cfg.METRICS_DIR) / "training_summary.txt"

    best_row = history_df.loc[history_df["val_mse"].idxmin()]

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("RINGKASAN TRAINING ANN BACKPROPAGATION\n")
        file.write("=" * 60 + "\n\n")

        file.write("Parameter Training:\n")
        file.write(f"Arsitektur ANN       : {cfg.INPUT_NEURONS}-{cfg.HIDDEN_NEURONS}-{cfg.OUTPUT_NEURONS}\n")
        file.write(f"Learning rate        : {cfg.LEARNING_RATE}\n")
        file.write(f"Maksimum epoch       : {cfg.MAX_EPOCH}\n")
        file.write(f"Target error         : {cfg.TARGET_ERROR}\n")
        file.write(f"Patience             : {cfg.PATIENCE}\n")
        file.write(f"Min delta            : {cfg.MIN_DELTA}\n")
        file.write(f"Threshold klasifikasi: {cfg.CLASSIFICATION_THRESHOLD}\n\n")

        file.write("Hasil Training:\n")
        file.write(f"Epoch berhenti       : {training_info['stopped_epoch']}\n")
        file.write(f"Alasan berhenti      : {training_info['stopped_reason']}\n")
        file.write(f"Best validation MSE  : {best_row['val_mse']:.6f}\n")
        file.write(f"Best validation acc  : {best_row['val_accuracy']:.6f}\n")
        file.write(f"Akurasi data uji     : {test_accuracy:.6f}\n\n")

        file.write("Catatan:\n")
        file.write(
            "Early stopping memantau nilai MSE pada data validation. "
            "Data test tidak digunakan untuk menghentikan training agar evaluasi akhir tetap objektif.\n"
        )

    print("\n=== RINGKASAN TRAINING DISIMPAN ===")
    print(summary_path)


def run_training():
    """Menjalankan seluruh proses training."""
    ensure_output_directories()

    X_train, X_test, y_train, y_test = load_processed_data()

    X_train_fit, X_val, y_train_fit, y_val = split_train_validation(X_train, y_train)

    model = BackpropagationANN(
        input_neurons=cfg.INPUT_NEURONS,
        hidden_neurons=cfg.HIDDEN_NEURONS,
        output_neurons=cfg.OUTPUT_NEURONS,
        learning_rate=cfg.LEARNING_RATE,
        random_state=cfg.RANDOM_STATE
    )

    print("\n=== MULAI TRAINING ANN BACKPROPAGATION ===")
    print(f"Arsitektur       : {cfg.INPUT_NEURONS}-{cfg.HIDDEN_NEURONS}-{cfg.OUTPUT_NEURONS}")
    print(f"Learning rate    : {cfg.LEARNING_RATE}")
    print(f"Maksimum epoch   : {cfg.MAX_EPOCH}")
    print(f"Target error     : {cfg.TARGET_ERROR}")
    print(f"Patience         : {cfg.PATIENCE}")
    print(f"Min delta        : {cfg.MIN_DELTA}")

    training_info = model.train(
        X_train=X_train_fit.values,
        y_train=y_train_fit.values,
        X_val=X_val.values,
        y_val=y_val.values,
        max_epoch=cfg.MAX_EPOCH,
        target_error=cfg.TARGET_ERROR,
        patience=cfg.PATIENCE,
        min_delta=cfg.MIN_DELTA,
        verbose=True
    )

    history_df = save_training_history(training_info["history"])
    save_best_weights(model)
    plot_mse(history_df)

    test_accuracy = model.accuracy(
        X_test.values,
        y_test.values,
        threshold=cfg.CLASSIFICATION_THRESHOLD
    )

    save_training_summary(training_info, history_df, test_accuracy)

    print("\n=== TRAINING SELESAI ===")
    print(f"Epoch berhenti  : {training_info['stopped_epoch']}")
    print(f"Alasan berhenti : {training_info['stopped_reason']}")
    print(f"Akurasi data uji: {test_accuracy:.4f}")


if __name__ == "__main__":
    run_training()