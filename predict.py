import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# HEADER
# =====================================

print("=" * 70)
print("TESTING & EVALUASI DECISION TREE")
print("=" * 70)

# =====================================
# LOAD MODEL & PREPROCESSOR
# =====================================

print("\n[1] LOAD MODEL")

model = joblib.load(
    "model/model.pkl"
)

prep = joblib.load(
    "model/preprocessor.pkl"
)

print("Model berhasil di-load!")

# =====================================
# LOAD DATA TESTING
# =====================================

print("\n[2] LOAD DATA TESTING")

df_test = pd.read_csv(
    "data/data_mahasiswa_160_ok.csv"
)

print("Dataset testing berhasil di-load!")

# =====================================
# VALIDASI DATASET
# =====================================

print("\n[3] VALIDASI DATASET")

prep.validate_data(df_test)

print("Dataset valid!")

# =====================================
# PISAHKAN FITUR & TARGET
# =====================================

print("\n[4] PISAHKAN FITUR & TARGET")

metadata, X_test, y_test = (
    prep.separate_features_target(
        df_test
    )
)

print("Pemisahan selesai!")

# =====================================
# ENCODE DATA TESTING
# =====================================

print("\n[5] ENCODE DATA TESTING")

# transform fitur menggunakan
# OneHotEncoder lama
X_test_encoded = (
    prep.transform_new_data(
        X_test
    )
)

# encode target menggunakan
# target_encoder
y_test_encoded = (
    prep.target_encoder.transform(
        y_test
    )
)

print("Encoding selesai!")

# =====================================
# PREDIKSI MODEL
# =====================================

print("\n[6] PREDIKSI MODEL")

y_pred = model.predict(
    X_test_encoded
)

print("Prediksi selesai!")

# =====================================
# DECODE HASIL PREDIKSI
# =====================================

y_pred_label = (
    prep.target_encoder
    .inverse_transform(y_pred)
)

# =====================================
# TAMPILKAN HASIL PREDIKSI
# =====================================

print("\n[7] HASIL PREDIKSI")

hasil_df = pd.DataFrame({

    "kode_pendaftar":
    metadata["kode_pendaftar"],

    "nama":
    metadata["nama"],

    "actual":
    y_test.values,

    "predicted":
    y_pred_label
})

print(
    hasil_df.head(10)
)

# =====================================
# ACCURACY
# =====================================

print("\n[8] ACCURACY")

accuracy = accuracy_score(
    y_test_encoded,
    y_pred
)

print(
    f"Akurasi Model : "
    f"{accuracy:.4f}"
)

# =====================================
# CONFUSION MATRIX
# =====================================

print("\n[9] CONFUSION MATRIX")

cm = confusion_matrix(
    y_test_encoded,
    y_pred
)

print(cm)

# =====================================
# CLASSIFICATION REPORT
# =====================================

print("\n[10] CLASSIFICATION REPORT")

target_names = (
    prep.target_encoder.classes_
)

report = classification_report(

    y_test_encoded,

    y_pred,

    target_names=target_names
)

print(report)

print("=" * 70)
print("TESTING DECISION TREE SELESAI")
print("=" * 70)