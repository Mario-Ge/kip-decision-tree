import joblib

from core.preprocessing import Preprocessor
from core.decision_tree import DecisionTree


def main():

    print("=" * 70)
    print("TRAINING MODEL DECISION TREE")
    print("=" * 70)

    # =====================================
    # LOAD & PREPROCESSING DATASET
    # =====================================

    print("\n[1] LOAD DAN PREPROCESSING DATASET")

    prep = Preprocessor()

    metadata, X_train, y_train = (
        prep.fit_transform(
            "data/data_mahasiswa_640_ok.csv"
        )
    )

    print("Preprocessing selesai!")

    # =====================================
    # INFORMASI DATASET
    # =====================================

    print("\n[2] INFORMASI DATASET")

    print(
        f"Jumlah data training : "
        f"{len(X_train)}"
    )

    print(
        f"Jumlah fitur hasil OneHot : "
        f"{X_train.shape[1]}"
    )

    print("\nDaftar fitur hasil encoding:\n")

    for col in X_train.columns:

        print(f"- {col}")

    # =====================================
    # INISIALISASI MODEL
    # =====================================

    print("\n[3] INISIALISASI MODEL")

    model = DecisionTree(

        criterion="entropy",

        max_depth=5,

        min_samples_split=2,

        random_state=42
    )

    print("Model berhasil dibuat!")

    # =====================================
    # TRAINING MODEL
    # =====================================

    print("\n[4] TRAINING MODEL")

    model.fit(
        X_train,
        y_train
    )

    print("Training selesai!")

    # =====================================
    # INFORMASI TREE
    # =====================================

    print("\n[5] INFORMASI DECISION TREE")

    print(
        f"Kedalaman Tree : "
        f"{model.get_depth()}"
    )

    print(
        f"Jumlah Leaf    : "
        f"{model.get_n_leaves()}"
    )

    # =====================================
    # FEATURE IMPORTANCE
    # =====================================

    print("\n[6] FEATURE IMPORTANCE")

    importance = (
        model.get_feature_importance()
    )

    feature_names = X_train.columns

    importance_df = []

    for feature, score in zip(
        feature_names,
        importance
    ):

        importance_df.append(
            (feature, score)
        )

    # urutkan terbesar
    importance_df = sorted(

        importance_df,

        key=lambda x: x[1],

        reverse=True
    )

    # tampilkan
    for feature, score in importance_df:

        print(
            f"{feature:<35} : "
            f"{score:.6f}"
        )

    # =====================================
    # PARAMETER MODEL
    # =====================================

    print("\n[7] PARAMETER MODEL")

    params = model.get_params()

    for key, value in params.items():

        print(f"{key} : {value}")

    # =====================================
    # SIMPAN MODEL
    # =====================================

    print("\n[8] MENYIMPAN MODEL")

    joblib.dump(
        model,
        "model/model.pkl"
    )

    print(
        "Model berhasil disimpan!"
    )

    # =====================================
    # SIMPAN PREPROCESSOR
    # =====================================

    print(
        "\n[9] MENYIMPAN PREPROCESSOR"
    )

    joblib.dump(
        prep,
        "model/preprocessor.pkl"
    )

    print(
        "Preprocessor berhasil disimpan!"
    )

    # =====================================
    # INFORMASI ENCODER
    # =====================================

    print(
        "\n[10] INFORMASI ENCODER"
    )

    print(
        f"Jumlah fitur original : 10"
    )

    print(
        f"Jumlah fitur OneHot   : "
        f"{X_train.shape[1]}"
    )

    print("\nTarget classes:")

    print(
        prep.target_encoder.classes_
    )

    print("\n" + "=" * 70)
    print("TRAINING DECISION TREE SELESAI")
    print("=" * 70)


if __name__ == "__main__":
    main()