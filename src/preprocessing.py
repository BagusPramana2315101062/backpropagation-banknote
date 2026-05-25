# src/preprocessing.py

"""
Preprocessing dataset Banknote Authentication.

Tahapan:
1. Membaca dataset
2. Validasi kolom
3. Cek missing value
4. Cek dan hapus duplikasi
5. Split data 70:30 dengan stratifikasi
6. Deteksi outlier dengan IQR dan Z-score
7. Clipping outlier berdasarkan batas IQR data latih
8. Normalisasi Min-Max
9. Simpan data hasil preprocessing
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

try:
    from src import config as cfg
except ImportError:
    import config as cfg


def ensure_directories():
    """Membuat folder output jika belum ada."""
    Path(cfg.PROCESSED_DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.LOGS_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.METRICS_DIR).mkdir(parents=True, exist_ok=True)


def load_dataset():
    """Membaca dataset dari folder data/raw."""
    data_path = Path(cfg.RAW_DATA_PATH)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di: {data_path}\n"
            "Pastikan file BankNote_Authentication.csv sudah berada di folder data/raw/"
        )

    df = pd.read_csv(data_path)
    return df


def validate_columns(df):
    """Memastikan semua kolom yang dibutuhkan tersedia."""
    required_columns = cfg.FEATURE_COLUMNS + [cfg.TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Kolom berikut tidak ditemukan dalam dataset: {missing_columns}")

    return df[required_columns].copy()


def initial_data_check(df):
    """Melakukan pemeriksaan awal dataset."""
    print("\n=== PEMERIKSAAN AWAL DATASET ===")
    print(f"Jumlah data awal       : {df.shape[0]}")
    print(f"Jumlah kolom           : {df.shape[1]}")
    print(f"Kolom dataset          : {list(df.columns)}")

    print("\n=== TIPE DATA ===")
    print(df.dtypes)

    print("\n=== MISSING VALUE ===")
    print(df.isna().sum())

    print("\n=== DISTRIBUSI KELAS AWAL ===")
    print(df[cfg.TARGET_COLUMN].value_counts().sort_index())

    print("\n=== JUMLAH DUPLIKASI ===")
    print(df.duplicated().sum())


def clean_dataset(df):
    """Membersihkan dataset dari missing value dan duplikasi."""
    df_clean = df.copy()

    # Pastikan fitur numerik
    for col in cfg.FEATURE_COLUMNS:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    # Pastikan target numerik
    df_clean[cfg.TARGET_COLUMN] = pd.to_numeric(df_clean[cfg.TARGET_COLUMN], errors="coerce")

    # Hapus missing value jika ada
    before_missing = df_clean.shape[0]
    df_clean = df_clean.dropna()
    after_missing = df_clean.shape[0]

    # Hapus duplikasi exact duplicate
    before_duplicate = df_clean.shape[0]
    df_clean = df_clean.drop_duplicates()
    after_duplicate = df_clean.shape[0]

    # Pastikan target hanya 0 dan 1
    valid_targets = {0, 1}
    unique_targets = set(df_clean[cfg.TARGET_COLUMN].unique())

    if not unique_targets.issubset(valid_targets):
        raise ValueError(
            f"Target harus hanya bernilai 0 dan 1. Nilai target ditemukan: {unique_targets}"
        )

    df_clean[cfg.TARGET_COLUMN] = df_clean[cfg.TARGET_COLUMN].astype(int)

    print("\n=== HASIL CLEANING DATA ===")
    print(f"Data sebelum drop missing       : {before_missing}")
    print(f"Data setelah drop missing       : {after_missing}")
    print(f"Data sebelum hapus duplikasi    : {before_duplicate}")
    print(f"Data setelah hapus duplikasi    : {after_duplicate}")
    print(f"Jumlah duplikasi dihapus        : {before_duplicate - after_duplicate}")

    print("\n=== DISTRIBUSI KELAS SETELAH CLEANING ===")
    print(df_clean[cfg.TARGET_COLUMN].value_counts().sort_index())

    return df_clean


def split_data(df):
    """Membagi data menjadi training dan testing dengan rasio 70:30."""
    X = df[cfg.FEATURE_COLUMNS].copy()
    y = df[cfg.TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y
    )

    print("\n=== SPLIT DATA 70:30 ===")
    print(f"Jumlah data latih : {X_train.shape[0]}")
    print(f"Jumlah data uji   : {X_test.shape[0]}")

    print("\nDistribusi kelas data latih:")
    print(y_train.value_counts().sort_index())

    print("\nDistribusi kelas data uji:")
    print(y_test.value_counts().sort_index())

    return X_train, X_test, y_train, y_test


def calculate_iqr_bounds(X_train):
    """Menghitung batas bawah dan atas outlier berdasarkan IQR data latih."""
    bounds = {}

    for col in cfg.FEATURE_COLUMNS:
        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        bounds[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound
        }

    return bounds


def detect_outliers_iqr(X, bounds):
    """Menghitung jumlah outlier berdasarkan batas IQR."""
    result = {}

    for col in cfg.FEATURE_COLUMNS:
        lower = bounds[col]["lower_bound"]
        upper = bounds[col]["upper_bound"]

        outlier_mask = (X[col] < lower) | (X[col] > upper)
        result[col] = int(outlier_mask.sum())

    return result


def detect_outliers_zscore(X, threshold=3):
    """Menghitung jumlah outlier berdasarkan Z-score."""
    result = {}

    for col in cfg.FEATURE_COLUMNS:
        mean_value = X[col].mean()
        std_value = X[col].std()

        if std_value == 0:
            result[col] = 0
        else:
            z_scores = np.abs((X[col] - mean_value) / std_value)
            result[col] = int((z_scores > threshold).sum())

    return result


def clip_outliers(X_train, X_test, bounds):
    """
    Melakukan clipping outlier.
    Batas clipping dihitung dari data latih, lalu diterapkan ke data latih dan data uji.
    """
    X_train_clipped = X_train.copy()
    X_test_clipped = X_test.copy()

    clipped_summary = []

    for col in cfg.FEATURE_COLUMNS:
        lower = bounds[col]["lower_bound"]
        upper = bounds[col]["upper_bound"]

        train_before = X_train_clipped[col].copy()
        test_before = X_test_clipped[col].copy()

        X_train_clipped[col] = X_train_clipped[col].clip(lower, upper)
        X_test_clipped[col] = X_test_clipped[col].clip(lower, upper)

        train_clipped_count = int((train_before != X_train_clipped[col]).sum())
        test_clipped_count = int((test_before != X_test_clipped[col]).sum())

        clipped_summary.append({
            "feature": col,
            "lower_bound": lower,
            "upper_bound": upper,
            "train_clipped_count": train_clipped_count,
            "test_clipped_count": test_clipped_count
        })

    clipped_summary_df = pd.DataFrame(clipped_summary)

    print("\n=== HASIL CLIPPING OUTLIER ===")
    print(clipped_summary_df)

    return X_train_clipped, X_test_clipped, clipped_summary_df


def normalize_data(X_train, X_test):
    """
    Normalisasi Min-Max.
    Scaler hanya fit pada data latih untuk mencegah data leakage.
    """
    scaler = MinMaxScaler()

    X_train_scaled_array = scaler.fit_transform(X_train)
    X_test_scaled_array = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(
        X_train_scaled_array,
        columns=cfg.FEATURE_COLUMNS,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled_array,
        columns=cfg.FEATURE_COLUMNS,
        index=X_test.index
    )

    print("\n=== NORMALISASI MIN-MAX ===")
    print("Min data latih setelah normalisasi:")
    print(X_train_scaled.min())

    print("\nMax data latih setelah normalisasi:")
    print(X_train_scaled.max())

    return X_train_scaled, X_test_scaled, scaler


def save_processed_data(X_train, X_test, y_train, y_test):
    """Menyimpan data hasil preprocessing."""
    X_train.to_csv(cfg.X_TRAIN_PATH, index=False)
    X_test.to_csv(cfg.X_TEST_PATH, index=False)
    y_train.to_csv(cfg.Y_TRAIN_PATH, index=False)
    y_test.to_csv(cfg.Y_TEST_PATH, index=False)

    print("\n=== DATA HASIL PREPROCESSING DISIMPAN ===")
    print(f"X_train : {cfg.X_TRAIN_PATH}")
    print(f"X_test  : {cfg.X_TEST_PATH}")
    print(f"y_train : {cfg.Y_TRAIN_PATH}")
    print(f"y_test  : {cfg.Y_TEST_PATH}")


def save_preprocessing_report(
    df_raw,
    df_clean,
    iqr_bounds,
    outlier_iqr_train,
    outlier_z_train,
    clipped_summary_df
):
    """Menyimpan ringkasan preprocessing ke file txt dan csv."""
    report_path = Path(cfg.METRICS_DIR) / "preprocessing_report.txt"
    iqr_path = Path(cfg.METRICS_DIR) / "iqr_bounds.csv"
    clipped_path = Path(cfg.METRICS_DIR) / "clipping_summary.csv"

    iqr_rows = []
    for col, values in iqr_bounds.items():
        iqr_rows.append({
            "feature": col,
            "q1": values["q1"],
            "q3": values["q3"],
            "iqr": values["iqr"],
            "lower_bound": values["lower_bound"],
            "upper_bound": values["upper_bound"],
            "outlier_iqr_train": outlier_iqr_train[col],
            "outlier_zscore_train": outlier_z_train[col]
        })

    iqr_df = pd.DataFrame(iqr_rows)
    iqr_df.to_csv(iqr_path, index=False)
    clipped_summary_df.to_csv(clipped_path, index=False)

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("LAPORAN PREPROCESSING DATASET BANKNOTE AUTHENTICATION\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Jumlah data awal                 : {df_raw.shape[0]}\n")
        file.write(f"Jumlah data setelah cleaning     : {df_clean.shape[0]}\n")
        file.write(f"Jumlah duplikasi dihapus         : {df_raw.shape[0] - df_clean.shape[0]}\n")
        file.write(f"Jumlah fitur                     : {len(cfg.FEATURE_COLUMNS)}\n")
        file.write(f"Kolom fitur                      : {cfg.FEATURE_COLUMNS}\n")
        file.write(f"Kolom target                     : {cfg.TARGET_COLUMN}\n\n")

        file.write("Missing value setelah cleaning:\n")
        file.write(str(df_clean.isna().sum()))
        file.write("\n\n")

        file.write("Distribusi kelas setelah cleaning:\n")
        file.write(str(df_clean[cfg.TARGET_COLUMN].value_counts().sort_index()))
        file.write("\n\n")

        file.write("Ringkasan batas IQR dan outlier:\n")
        file.write(str(iqr_df))
        file.write("\n\n")

        file.write("Ringkasan clipping:\n")
        file.write(str(clipped_summary_df))
        file.write("\n")

    print("\n=== LAPORAN PREPROCESSING DISIMPAN ===")
    print(f"Report preprocessing : {report_path}")
    print(f"Batas IQR            : {iqr_path}")
    print(f"Ringkasan clipping   : {clipped_path}")


def run_preprocessing():
    """Menjalankan seluruh pipeline preprocessing."""
    ensure_directories()

    df_raw = load_dataset()
    df_raw = validate_columns(df_raw)

    initial_data_check(df_raw)

    df_clean = clean_dataset(df_raw)

    X_train, X_test, y_train, y_test = split_data(df_clean)

    iqr_bounds = calculate_iqr_bounds(X_train)

    outlier_iqr_train = detect_outliers_iqr(X_train, iqr_bounds)
    outlier_z_train = detect_outliers_zscore(X_train)

    print("\n=== DETEKSI OUTLIER DATA LATIH ===")
    print("Outlier IQR:")
    print(outlier_iqr_train)

    print("\nOutlier Z-score > 3:")
    print(outlier_z_train)

    X_train_clipped, X_test_clipped, clipped_summary_df = clip_outliers(
        X_train,
        X_test,
        iqr_bounds
    )

    X_train_scaled, X_test_scaled, scaler = normalize_data(
        X_train_clipped,
        X_test_clipped
    )

    save_processed_data(
        X_train_scaled,
        X_test_scaled,
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True)
    )

    save_preprocessing_report(
        df_raw=df_raw,
        df_clean=df_clean,
        iqr_bounds=iqr_bounds,
        outlier_iqr_train=outlier_iqr_train,
        outlier_z_train=outlier_z_train,
        clipped_summary_df=clipped_summary_df
    )

    print("\nPREPROCESSING SELESAI.")


if __name__ == "__main__":
    run_preprocessing()