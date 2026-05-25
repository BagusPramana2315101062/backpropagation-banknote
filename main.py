# main.py

"""
Program utama Backpropagation Banknote Authentication.

Pilihan eksekusi:
1. preprocessing : menjalankan preprocessing data
2. train         : menjalankan training ANN Backpropagation
3. evaluate      : menjalankan evaluasi model
4. all           : menjalankan semua proses dari awal sampai akhir

Contoh:
python main.py --step preprocessing
python main.py --step train
python main.py --step evaluate
python main.py --step all
"""

import argparse
import time

from src.preprocessing import run_preprocessing
from src.train import run_training
from src.evaluate import run_evaluation


def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Program ANN Backpropagation untuk Banknote Authentication Dataset"
    )

    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["preprocessing", "train", "evaluate", "all"],
        help="Pilih proses yang ingin dijalankan"
    )

    args = parser.parse_args()

    start_time = time.time()

    if args.step == "preprocessing":
        print_header("MENJALANKAN PREPROCESSING DATA")
        run_preprocessing()

    elif args.step == "train":
        print_header("MENJALANKAN TRAINING MODEL")
        run_training()

    elif args.step == "evaluate":
        print_header("MENJALANKAN EVALUASI MODEL")
        run_evaluation()

    elif args.step == "all":
        print_header("MENJALANKAN SELURUH PIPELINE")
        run_preprocessing()

        print_header("MENJALANKAN TRAINING MODEL")
        run_training()

        print_header("MENJALANKAN EVALUASI MODEL")
        run_evaluation()

    end_time = time.time()
    duration = end_time - start_time

    print("\n" + "=" * 70)
    print("PROGRAM SELESAI")
    print(f"Durasi eksekusi: {duration:.2f} detik")
    print("=" * 70)


if __name__ == "__main__":
    main()