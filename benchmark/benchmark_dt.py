import sys
import os

# =========================================
# TAMBAHKAN ROOT PROJECT
# =========================================

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

# =========================================
# IMPORT LIBRARY
# =========================================

import time
import tracemalloc
import psutil
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from core.preprocessing import Preprocessor
from core.decision_tree import DecisionTree

# =========================================
# HEADER
# =========================================

print("=" * 70)
print("BENCHMARK ALGORITMA DECISION TREE")
print("=" * 70)

# =========================================
# LOAD DATASET
# =========================================

print("\n[1] LOAD DATASET")

prep = Preprocessor()

# =========================================
# TRAINING DATASET
# =========================================

_, X_train, y_train = (
    prep.fit_transform(
        "data/data_mahasiswa_640_ok.csv"
    )
)

# =========================================
# TESTING DATASET
# =========================================

df_test = pd.read_csv(
    "data/data_mahasiswa_160_ok.csv"
)

metadata, X_test, y_test = (
    prep.separate_features_target(
        df_test
    )
)

# =========================================
# ENCODE TESTING DATA
# =========================================

X_test = prep.transform_new_data(
    X_test
)

y_test = (
    prep.target_encoder.transform(
        y_test
    )
)

print("Dataset berhasil di-load!")

print(
    f"Jumlah data training : "
    f"{len(X_train)}"
)

print(
    f"Jumlah data testing  : "
    f"{len(X_test)}"
)

print(
    f"Jumlah fitur OneHot  : "
    f"{X_train.shape[1]}"
)

# =========================================
# INISIALISASI MODEL
# =========================================

print("\n[2] INISIALISASI MODEL")

model = DecisionTree(

    criterion="entropy",

    max_depth=5,

    min_samples_split=2,

    random_state=42
)

print("Model berhasil dibuat!")

# =========================================
# BENCHMARK TRAINING
# =========================================

print("\n[3] BENCHMARK TRAINING")

process = psutil.Process(
    os.getpid()
)

# memory sebelum training
memory_before_train = (
    process.memory_info().rss / 1024 / 1024
)

# tracking memory python
tracemalloc.start()

# timer mulai
start_train = time.perf_counter()

# =========================================
# TRAINING MODEL
# =========================================

model.fit(
    X_train,
    y_train
)

# =========================================
# SELESAI TRAINING
# =========================================

# timer selesai
end_train = time.perf_counter()

# memory tracking
current_train, peak_train = (
    tracemalloc.get_traced_memory()
)

# stop tracking
tracemalloc.stop()

# memory setelah training
memory_after_train = (
    process.memory_info().rss / 1024 / 1024
)

# waktu training
training_time = (
    end_train - start_train
)

# penggunaan memory
training_memory = (
    memory_after_train -
    memory_before_train
)

print("Training selesai!")

# =========================================
# BENCHMARK PREDICTION
# =========================================

print("\n[4] BENCHMARK PREDICTION")

# memory sebelum prediction
memory_before_predict = (
    process.memory_info().rss / 1024 / 1024
)

# tracking memory
tracemalloc.start()

# timer mulai
start_predict = time.perf_counter()

# =========================================
# PREDIKSI
# =========================================

y_pred = model.predict(
    X_test
)

# =========================================
# SELESAI PREDIKSI
# =========================================

# timer selesai
end_predict = time.perf_counter()

# memory tracking
current_predict, peak_predict = (
    tracemalloc.get_traced_memory()
)

# stop tracking
tracemalloc.stop()

# memory setelah prediction
memory_after_predict = (
    process.memory_info().rss / 1024 / 1024
)

# waktu prediction
prediction_time = (
    end_predict - start_predict
)

# penggunaan memory
prediction_memory = (
    memory_after_predict -
    memory_before_predict
)

print("Prediksi selesai!")

# =========================================
# EVALUASI MODEL
# =========================================

print("\n[5] EVALUASI MODEL")

accuracy = accuracy_score(
    y_test,
    y_pred
)

cm = confusion_matrix(
    y_test,
    y_pred
)

target_names = (
    prep.target_encoder.classes_
)

report = classification_report(

    y_test,

    y_pred,

    target_names=target_names
)

# =========================================
# INFORMASI TREE
# =========================================

print("\n[6] INFORMASI DECISION TREE")

print(
    f"Kedalaman Tree       : "
    f"{model.get_depth()}"
)

print(
    f"Jumlah Leaf          : "
    f"{model.get_n_leaves()}"
)

# =========================================
# FEATURE IMPORTANCE
# =========================================

print("\n[7] FEATURE IMPORTANCE")

importance = (
    model.get_feature_importance()
)

feature_names = X_train.columns

importance_data = []

for feature, score in zip(
    feature_names,
    importance
):

    importance_data.append(
        (feature, score)
    )

# urutkan dari terbesar
importance_data = sorted(

    importance_data,

    key=lambda x: x[1],

    reverse=True
)

# tampilkan
for feature, score in importance_data:

    print(
        f"{feature:<35} : "
        f"{score:.6f}"
    )

# =========================================
# HASIL BENCHMARK
# =========================================

print("\n" + "=" * 70)
print("HASIL BENCHMARK")
print("=" * 70)

# =========================================
# TRAINING PERFORMANCE
# =========================================

print("\n[TRAINING PERFORMANCE]")

print(
    f"Waktu Training        : "
    f"{training_time:.6f} detik"
)

print(
    f"Memory Training       : "
    f"{training_memory:.6f} MB"
)

print(
    f"Peak Memory Training  : "
    f"{peak_train / 1024 / 1024:.6f} MB"
)

# =========================================
# PREDICTION PERFORMANCE
# =========================================

print("\n[PREDICTION PERFORMANCE]")

print(
    f"Waktu Prediksi        : "
    f"{prediction_time:.6f} detik"
)

print(
    f"Memory Prediksi       : "
    f"{prediction_memory:.6f} MB"
)

print(
    f"Peak Memory Prediksi  : "
    f"{peak_predict / 1024 / 1024:.6f} MB"
)

# =========================================
# MODEL ACCURACY
# =========================================

print("\n[MODEL ACCURACY]")

print(
    f"Akurasi Model         : "
    f"{accuracy:.4f}"
)

# =========================================
# CONFUSION MATRIX
# =========================================

print("\n[CONFUSION MATRIX]")

print(cm)

# =========================================
# CLASSIFICATION REPORT
# =========================================

print("\n[CLASSIFICATION REPORT]")

print(report)

print("=" * 70)
print("BENCHMARK SELESAI")
print("=" * 70)