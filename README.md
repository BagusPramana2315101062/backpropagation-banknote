# Backpropagation Banknote Authentication

Project ini menerapkan metode **Artificial Neural Network (ANN)** dengan algoritma **Backpropagation** pada **Banknote Authentication Dataset**. Project ini dibuat untuk tugas mata kuliah Machine Learning dengan fokus pada proses preprocessing data, training model, evaluasi model, dan pemahaman perhitungan backpropagation.

---

## 1. Deskripsi Project

Backpropagation merupakan algoritma pembelajaran pada jaringan saraf tiruan yang bekerja dengan cara menghitung error dari output prediksi, kemudian mengirimkan error tersebut kembali ke layer sebelumnya untuk memperbarui bobot.

Pada project ini, model digunakan untuk melakukan klasifikasi terhadap data banknote berdasarkan empat fitur numerik. Target klasifikasi terdiri dari dua kelas, yaitu:

- `0` = uang asli / genuine banknote
- `1` = uang palsu / forged banknote

Model ANN yang digunakan memiliki arsitektur:

```text
4 input neuron → 2 hidden neuron → 1 output neuron
```

---

## 2. Dataset

Dataset yang digunakan adalah **Banknote Authentication Dataset**.

Dataset ini memiliki 5 kolom utama:

| Kolom      | Jenis         | Keterangan                                     |
| ---------- | ------------- | ---------------------------------------------- |
| `variance` | Fitur numerik | Variance of Wavelet Transformed image          |
| `skewness` | Fitur numerik | Skewness of Wavelet Transformed image          |
| `curtosis` | Fitur numerik | Curtosis/Kurtosis of Wavelet Transformed image |
| `entropy`  | Fitur numerik | Entropy of image                               |
| `class`    | Target        | Label klasifikasi 0 atau 1                     |

Makna kelas target:

| Class | Makna      |
| ----- | ---------- |
| `0`   | Uang asli  |
| `1`   | Uang palsu |

---

## 3. Tujuan Project

Tujuan project ini adalah:

1. Menerapkan metode ANN dengan algoritma Backpropagation.
2. Melakukan preprocessing data secara sistematis.
3. Melatih model menggunakan data Banknote Authentication.
4. Mengevaluasi hasil klasifikasi menggunakan data uji.
5. Menampilkan hasil evaluasi berupa akurasi, confusion matrix, precision, recall, dan F1-score.
6. Menyediakan dasar implementasi program untuk mendukung penjelasan perhitungan manual backpropagation.

---

## 4. Struktur Folder

Struktur folder project:

```text
backpropagation-banknote/
│
├── data/
│   ├── raw/
│   │   └── BankNote_Authentication.csv
│   │
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── outputs/
│   ├── figures/
│   │   ├── kurva_mse.png
│   │   └── confusion_matrix.png
│   │
│   ├── logs/
│   │   └── training_history.csv
│   │
│   ├── metrics/
│   │   ├── preprocessing_report.txt
│   │   ├── iqr_bounds.csv
│   │   ├── clipping_summary.csv
│   │   ├── training_summary.txt
│   │   ├── classification_report.txt
│   │   ├── confusion_matrix.csv
│   │   └── prediction_results.csv
│   │
│   └── model/
│       └── best_weights.pkl
│
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── backpropagation.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 5. Metode yang Digunakan

Metode utama yang digunakan adalah **Artificial Neural Network (ANN)** dengan algoritma **Backpropagation**.

Tahapan utama metode:

```text
Input Data
→ Forward Propagation
→ Menghitung Error
→ Backward Propagation
→ Update Bobot
→ Evaluasi Model
```

---

## 6. Preprocessing Data

Preprocessing dilakukan agar data lebih siap digunakan dalam proses training ANN.

Tahapan preprocessing:

1. Membaca dataset dari folder `data/raw/`.
2. Mengecek struktur kolom dataset.
3. Mengecek tipe data.
4. Mengecek missing value.
5. Menghapus data duplikat.
6. Membagi data menjadi data latih dan data uji dengan rasio 70:30.
7. Melakukan deteksi outlier menggunakan metode IQR dan Z-score.
8. Melakukan clipping outlier berdasarkan batas IQR data latih.
9. Melakukan normalisasi Min-Max.
10. Menyimpan data hasil preprocessing ke folder `data/processed/`.

Rumus normalisasi Min-Max:

```text
x' = (x - x_min) / (x_max - x_min)
```

---

## 7. Arsitektur Model

Arsitektur ANN yang digunakan:

| Layer        | Jumlah Neuron | Keterangan                                    |
| ------------ | ------------: | --------------------------------------------- |
| Input layer  |             4 | `variance`, `skewness`, `curtosis`, `entropy` |
| Hidden layer |             2 | Neuron tersembunyi                            |
| Output layer |             1 | Prediksi kelas 0 atau 1                       |

Bentuk arsitektur:

```text
4 - 2 - 1
```

Fungsi aktivasi yang digunakan adalah sigmoid:

```text
f(x) = 1 / (1 + e^(-x))
```

Aturan klasifikasi:

```text
Jika y >= 0.5, maka prediksi = class 1
Jika y < 0.5, maka prediksi = class 0
```

---

## 8. Parameter Training

Parameter training yang digunakan:

| Parameter             |                      Nilai |
| --------------------- | -------------------------: |
| Learning rate         |                        0.5 |
| Maksimum epoch        |                       1000 |
| Target error          |                       0.01 |
| Early stopping        |                         Ya |
| Patience              |                         30 |
| Min delta             |                    0.00001 |
| Split data            | 70% training : 30% testing |
| Threshold klasifikasi |                        0.5 |

Keterangan:

- **Learning rate** digunakan untuk menentukan besar perubahan bobot pada setiap proses update.
- **Epoch** adalah satu kali proses ketika seluruh data latih melewati proses training.
- **Target error** adalah batas nilai error yang ingin dicapai oleh model.
- **Early stopping** digunakan untuk menghentikan training jika model tidak mengalami perbaikan.
- **Patience** adalah jumlah epoch yang ditunggu sebelum training dihentikan.
- **Min delta** adalah batas minimum penurunan error agar dianggap sebagai perbaikan.
- Target error `0.01` digunakan agar training tidak berjalan terlalu lama dan mengurangi risiko model terlalu menyesuaikan diri terhadap data latih.

---

## 9. Rumus Backpropagation

### 9.1 Forward Propagation

Input ke hidden layer:

```text
z_in1 = v01 + x1.v11 + x2.v21 + x3.v31 + x4.v41
z_in2 = v02 + x1.v12 + x2.v22 + x3.v32 + x4.v42
```

Aktivasi hidden layer:

```text
z1 = f(z_in1)
z2 = f(z_in2)
```

Input ke output layer:

```text
y_in = w0 + z1.w1 + z2.w2
```

Aktivasi output:

```text
y = f(y_in)
```

---

### 9.2 Error

Error untuk satu data:

```text
E = 1/2 (t - y)^2
```

MSE untuk seluruh data:

```text
MSE = 1/n Σ(t_i - y_i)^2
```

Keterangan:

| Simbol | Keterangan                   |
| ------ | ---------------------------- |
| `t`    | Target sebenarnya            |
| `y`    | Output prediksi              |
| `n`    | Jumlah data                  |
| `E`    | Error untuk satu data        |
| `MSE`  | Rata-rata error seluruh data |

---

### 9.3 Backward Propagation

Delta output:

```text
δ = (t - y)y(1 - y)
```

Update bobot hidden ke output:

```text
Δwj = α . δ . zj
wj_baru = wj_lama + Δwj
```

Delta hidden layer:

```text
δj = δ . wj . zj(1 - zj)
```

Update bobot input ke hidden:

```text
Δvij = α . δj . xi
vij_baru = vij_lama + Δvij
```

---

## 10. Cara Instalasi

Pastikan Python sudah terinstall.

Clone repository:

```bash
git clone https://github.com/username/backpropagation-banknote.git
```

Masuk ke folder project:

```bash
cd backpropagation-banknote
```

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan virtual environment di Windows:

```bash
.venv\Scripts\activate
```

Install library:

```bash
pip install -r requirements.txt
```

---

## 11. Cara Menjalankan Program

Program sebaiknya dijalankan dari folder utama project:

```text
backpropagation-banknote/
```

Jalankan seluruh pipeline:

```bash
python main.py --step all
```

Jalankan preprocessing saja:

```bash
python main.py --step preprocessing
```

Jalankan training saja:

```bash
python main.py --step train
```

Jalankan evaluasi saja:

```bash
python main.py --step evaluate
```

---

## 12. Output Program

Program menghasilkan beberapa file output.

### 12.1 Output Data Preprocessing

Folder:

```text
data/processed/
```

File yang dihasilkan:

| File          | Keterangan        |
| ------------- | ----------------- |
| `X_train.csv` | Fitur data latih  |
| `X_test.csv`  | Fitur data uji    |
| `y_train.csv` | Target data latih |
| `y_test.csv`  | Target data uji   |

---

### 12.2 Output Training

Folder:

```text
outputs/logs/
```

File:

| File                   | Keterangan                           |
| ---------------------- | ------------------------------------ |
| `training_history.csv` | Riwayat MSE dan akurasi setiap epoch |

Folder:

```text
outputs/model/
```

File:

| File               | Keterangan          |
| ------------------ | ------------------- |
| `best_weights.pkl` | Bobot terbaik model |

Folder:

```text
outputs/figures/
```

File:

| File            | Keterangan                           |
| --------------- | ------------------------------------ |
| `kurva_mse.png` | Grafik penurunan MSE selama training |

---

### 12.3 Output Evaluasi

Folder:

```text
outputs/metrics/
```

File:

| File                        | Keterangan                               |
| --------------------------- | ---------------------------------------- |
| `classification_report.txt` | Precision, recall, F1-score, dan akurasi |
| `confusion_matrix.csv`      | Confusion matrix dalam format CSV        |
| `prediction_results.csv`    | Hasil prediksi seluruh data uji          |
| `training_summary.txt`      | Ringkasan hasil training                 |
| `preprocessing_report.txt`  | Ringkasan preprocessing data             |

Folder:

```text
outputs/figures/
```

File:

| File                   | Keterangan              |
| ---------------------- | ----------------------- |
| `confusion_matrix.png` | Gambar confusion matrix |

---

## 13. Hasil Evaluasi

Berdasarkan hasil training dan evaluasi dengan konfigurasi terbaru, model ANN Backpropagation menghasilkan performa yang baik pada data uji.

Ringkasan hasil:

| Komponen                       |       Hasil |
| ------------------------------ | ----------: |
| Data awal                      | 1.372 baris |
| Data setelah duplikasi dihapus | 1.348 baris |
| Data latih                     |   943 baris |
| Data uji                       |   405 baris |
| Learning rate                  |         0.5 |
| Maksimum epoch                 |        1000 |
| Target error                   |        0.01 |
| Epoch berhenti                 |          11 |
| Akurasi data uji               |      0.9877 |
| Precision                      |      0.9734 |
| Recall                         |      1.0000 |
| F1-score                       |      0.9865 |
| Jumlah salah klasifikasi       |      5 data |

Confusion matrix:

| Aktual / Prediksi | Prediksi 0 | Prediksi 1 |
| ----------------- | ---------: | ---------: |
| Aktual 0          |        217 |          5 |
| Aktual 1          |          0 |        183 |

Interpretasi:

- Model berhasil mengklasifikasikan 400 dari 405 data uji dengan benar.
- Terdapat 5 data kelas 0 yang diprediksi sebagai kelas 1.
- Semua data kelas 1 berhasil diprediksi dengan benar.
- Nilai akurasi sebesar 0.9877 menunjukkan bahwa model memiliki performa klasifikasi yang baik.
- Training berhenti pada epoch ke-11 karena target error 0.01 telah tercapai.

---

## 14. Perhitungan Manual Backpropagation

Selain implementasi program, project ini juga didukung dengan dokumen perhitungan manual backpropagation.

Perhitungan manual menggunakan 5 data sampel agar alur perhitungan mudah dipahami.

Tahapan perhitungan manual:

1. Menentukan 5 data sampel.
2. Menghitung nilai minimum dan maksimum dari 5 data.
3. Melakukan normalisasi Min-Max.
4. Menentukan bobot awal.
5. Melakukan forward propagation.
6. Menghitung error.
7. Melakukan backward propagation.
8. Memperbarui bobot.
9. Menghitung MSE.
10. Menggunakan bobot akhir untuk memprediksi data baru.

Pada perhitungan manual, learning rate dibuat:

```text
α = 1
```

Hal ini dilakukan agar proses perhitungan lebih mudah diikuti.

---

## 15. Perbedaan Program dan Perhitungan Manual

| Bagian        | Program                      | Perhitungan Manual        |
| ------------- | ---------------------------- | ------------------------- |
| Jumlah data   | Seluruh dataset              | 5 data sampel             |
| Learning rate | 0.5                          | 1                         |
| Target error  | 0.01                         | 0.13                      |
| Tujuan        | Evaluasi model               | Memahami alur perhitungan |
| Preprocessing | Lengkap dan ketat            | Disederhanakan            |
| Output        | Akurasi dan confusion matrix | Langkah hitung bobot      |

Perhitungan manual tidak dimaksudkan untuk menggantikan program, tetapi untuk menjelaskan bagaimana proses backpropagation bekerja secara matematis.

---

## 16. File Utama Project

| File                     | Fungsi                                    |
| ------------------------ | ----------------------------------------- |
| `main.py`                | Menjalankan seluruh pipeline              |
| `src/config.py`          | Menyimpan konfigurasi project             |
| `src/preprocessing.py`   | Melakukan preprocessing data              |
| `src/backpropagation.py` | Implementasi ANN Backpropagation dari nol |
| `src/train.py`           | Melatih model                             |
| `src/evaluate.py`        | Mengevaluasi model                        |
| `src/utils.py`           | Fungsi tambahan jika diperlukan           |

---

## 17. Library yang Digunakan

Library utama:

| Library        | Fungsi                                       |
| -------------- | -------------------------------------------- |
| `numpy`        | Perhitungan numerik                          |
| `pandas`       | Pengolahan dataset                           |
| `scikit-learn` | Split data, normalisasi, dan metrik evaluasi |
| `matplotlib`   | Visualisasi grafik                           |
| `joblib`       | Menyimpan bobot model                        |

---

## 18. Requirements

Isi file `requirements.txt`:

```text
numpy
pandas
scikit-learn
matplotlib
joblib
```

---

## 19. Catatan Penting

1. File dataset harus berada di folder:

```text
data/raw/BankNote_Authentication.csv
```

2. Program sebaiknya dijalankan dari folder utama project:

```text
backpropagation-banknote/
```

3. Jika program dijalankan dari luar folder project, path dataset dapat tidak terbaca karena konfigurasi path masih menggunakan path relatif.

4. File `.venv/` tidak perlu diupload ke GitHub karena ukurannya besar dan dapat dibuat ulang menggunakan `requirements.txt`.

5. File model `.pkl` dapat tidak diupload jika ingin repository lebih ringan.

---

## 20. Kesimpulan

Project ini menunjukkan bahwa algoritma Backpropagation dapat digunakan untuk menyelesaikan masalah klasifikasi biner pada Banknote Authentication Dataset. Dengan arsitektur ANN 4-2-1, preprocessing yang sistematis, dan evaluasi menggunakan data uji, model mampu menghasilkan akurasi tinggi.

Konfigurasi akhir menggunakan target error 0.01 agar proses training tidak berjalan terlalu lama dan mengurangi risiko overfitting. Hasil evaluasi menunjukkan bahwa model tetap memiliki performa yang baik, dengan akurasi data uji sebesar 0.9877.

Selain itu, dokumen perhitungan manual membantu menjelaskan proses matematis backpropagation, mulai dari forward propagation, perhitungan error, backward propagation, update bobot, hingga prediksi data baru.

---

## 21. Author

Nama:  
NIM:  
Mata Kuliah: Machine Learning  
Program Studi: Ilmu Komputer  
Universitas Pendidikan Ganesha
