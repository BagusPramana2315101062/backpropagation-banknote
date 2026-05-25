# src/config.py

"""
File konfigurasi proyek Backpropagation Banknote Authentication.
Semua parameter utama disimpan di sini agar mudah diubah.
"""

# Path dataset
RAW_DATA_PATH = "data/raw/BankNote_Authentication.csv"

# Path data hasil preprocessing
PROCESSED_DATA_DIR = "data/processed"
X_TRAIN_PATH = "data/processed/X_train.csv"
X_TEST_PATH = "data/processed/X_test.csv"
Y_TRAIN_PATH = "data/processed/y_train.csv"
Y_TEST_PATH = "data/processed/y_test.csv"

# Path output
FIGURES_DIR = "outputs/figures"
LOGS_DIR = "outputs/logs"
METRICS_DIR = "outputs/metrics"
MODEL_DIR = "outputs/model"

TRAINING_HISTORY_PATH = "outputs/logs/training_history.csv"
CONFUSION_MATRIX_PATH = "outputs/metrics/confusion_matrix.csv"
CLASSIFICATION_REPORT_PATH = "outputs/metrics/classification_report.txt"
BEST_WEIGHTS_PATH = "outputs/model/best_weights.pkl"

# Kolom dataset
FEATURE_COLUMNS = ["variance", "skewness", "curtosis", "entropy"]
TARGET_COLUMN = "class"

# Split data
TEST_SIZE = 0.30
RANDOM_STATE = 42

# Parameter ANN Backpropagation
INPUT_NEURONS = 4
HIDDEN_NEURONS = 2
OUTPUT_NEURONS = 1

LEARNING_RATE = 0.5
MAX_EPOCH = 1000
TARGET_ERROR = 0.01

# Early stopping
PATIENCE = 30
MIN_DELTA = 0.00001

# Threshold klasifikasi
CLASSIFICATION_THRESHOLD = 0.5