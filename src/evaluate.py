# src/evaluate.py

"""
Evaluasi model ANN Backpropagation.

Tahapan:
1. Membaca data hasil preprocessing
2. Memuat bobot terbaik dari hasil training
3. Melakukan prediksi pada data uji
4. Menghitung akurasi, confusion matrix, precision, recall, dan F1-score
5. Menyimpan hasil evaluasi ke folder outputs/metrics
6. Menyimpan gambar confusion matrix ke folder outputs/figures
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

from src import config as cfg
from src.backpropagation import BackpropagationANN


def ensure_output_directories():
    """Membuat folder output jika belum tersedia."""
    Path(cfg.METRICS_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.FIGURES_DIR).mkdir(parents=True, exist_ok=True)


def load_test_data():
    """Membaca data uji hasil preprocessing."""
    X_test = pd.read_csv(cfg.X_TEST_PATH)
    y_test = pd.read_csv(cfg.Y_TEST_PATH).iloc[:, 0]

    return X_test, y_test


def load_trained_model():
    """Memuat model ANN dan bobot terbaik."""
    weights_path = Path(cfg.BEST_WEIGHTS_PATH)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"File bobot tidak ditemukan: {weights_path}\n"
            "Jalankan training terlebih dahulu dengan perintah: python -m src.train"
        )

    weights = joblib.load(weights_path)

    model = BackpropagationANN(
        input_neurons=cfg.INPUT_NEURONS,
        hidden_neurons=cfg.HIDDEN_NEURONS,
        output_neurons=cfg.OUTPUT_NEURONS,
        learning_rate=cfg.LEARNING_RATE,
        random_state=cfg.RANDOM_STATE
    )

    model.set_weights(weights)

    return model


def save_confusion_matrix(cm):
    """Menyimpan confusion matrix dalam format CSV."""
    cm_df = pd.DataFrame(
        cm,
        index=["Aktual 0", "Aktual 1"],
        columns=["Prediksi 0", "Prediksi 1"]
    )

    cm_df.to_csv(cfg.CONFUSION_MATRIX_PATH)

    print("\n=== CONFUSION MATRIX DISIMPAN ===")
    print(cfg.CONFUSION_MATRIX_PATH)

    return cm_df


def plot_confusion_matrix(cm):
    """Membuat dan menyimpan gambar confusion matrix."""
    figure_path = Path(cfg.FIGURES_DIR) / "confusion_matrix.png"

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix Data Uji")
    plt.colorbar()

    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Prediksi 0", "Prediksi 1"])
    plt.yticks(tick_marks, ["Aktual 0", "Aktual 1"])

    # Menampilkan angka pada setiap kotak
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                verticalalignment="center"
            )

    plt.xlabel("Kelas Prediksi")
    plt.ylabel("Kelas Aktual")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()

    print("\n=== GAMBAR CONFUSION MATRIX DISIMPAN ===")
    print(figure_path)


def save_classification_report(y_test, y_pred, y_proba):
    """Menyimpan classification report dan ringkasan metrik."""
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    report = classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0
    )

    with open(cfg.CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("HASIL EVALUASI MODEL ANN BACKPROPAGATION\n")
        file.write("=" * 60 + "\n\n")

        file.write("Parameter Model:\n")
        file.write(f"Arsitektur ANN       : {cfg.INPUT_NEURONS}-{cfg.HIDDEN_NEURONS}-{cfg.OUTPUT_NEURONS}\n")
        file.write(f"Learning rate        : {cfg.LEARNING_RATE}\n")
        file.write(f"Threshold klasifikasi: {cfg.CLASSIFICATION_THRESHOLD}\n\n")

        file.write("Ringkasan Metrik:\n")
        file.write(f"Akurasi   : {accuracy:.6f}\n")
        file.write(f"Precision : {precision:.6f}\n")
        file.write(f"Recall    : {recall:.6f}\n")
        file.write(f"F1-score  : {f1:.6f}\n\n")

        file.write("Classification Report:\n")
        file.write(report)
        file.write("\n\n")

        file.write("Contoh 10 Probabilitas Prediksi Pertama:\n")
        for i in range(min(10, len(y_proba))):
            file.write(
                f"Data ke-{i+1}: probabilitas={y_proba[i]:.6f}, "
                f"prediksi={y_pred[i]}, aktual={y_test.iloc[i]}\n"
            )

    print("\n=== CLASSIFICATION REPORT DISIMPAN ===")
    print(cfg.CLASSIFICATION_REPORT_PATH)

    return accuracy, precision, recall, f1, report


def save_prediction_results(y_test, y_pred, y_proba):
    """Menyimpan hasil prediksi tiap data uji."""
    prediction_path = Path(cfg.METRICS_DIR) / "prediction_results.csv"

    result_df = pd.DataFrame({
        "actual": y_test.values,
        "probability": y_proba,
        "prediction": y_pred,
        "correct": y_test.values == y_pred
    })

    result_df.to_csv(prediction_path, index=False)

    print("\n=== HASIL PREDIKSI DATA UJI DISIMPAN ===")
    print(prediction_path)

    return result_df


def run_evaluation():
    """Menjalankan seluruh proses evaluasi."""
    ensure_output_directories()

    X_test, y_test = load_test_data()
    model = load_trained_model()

    y_proba = model.predict_proba(X_test.values)
    y_pred = model.predict(
        X_test.values,
        threshold=cfg.CLASSIFICATION_THRESHOLD
    )

    cm = confusion_matrix(y_test, y_pred)

    cm_df = save_confusion_matrix(cm)
    plot_confusion_matrix(cm)

    accuracy, precision, recall, f1, report = save_classification_report(
        y_test,
        y_pred,
        y_proba
    )

    save_prediction_results(y_test, y_pred, y_proba)

    print("\n=== HASIL EVALUASI MODEL ===")
    print("\nConfusion Matrix:")
    print(cm_df)

    print("\nClassification Report:")
    print(report)

    print("Ringkasan:")
    print(f"Akurasi   : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")


if __name__ == "__main__":
    run_evaluation()