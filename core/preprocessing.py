import pandas as pd

from sklearn.preprocessing import (
    OneHotEncoder,
    LabelEncoder
)


class Preprocessor:

    def __init__(self):
        """
        Menyimpan encoder
        """

        self.feature_encoder = None

        self.target_encoder = None

        self.feature_columns = None

    # =====================================
    # LOAD DATASET
    # =====================================

    def load_data(self, file_path):

        """
        Load dataset CSV
        """

        df = pd.read_csv(file_path)

        return df

    # =====================================
    # VALIDASI DATASET
    # =====================================

    def validate_data(self, df):

        """
        Validasi dataset
        """

        # cek missing value
        if df.isnull().sum().sum() > 0:

            raise ValueError(
                "Dataset memiliki data kosong!"
            )

        # kolom wajib
        required_columns = [

            "kode_pendaftar",
            "nama",
            "penghasilan",
            "pekerjaan",
            "status",
            "tanggungan",
            "nilai_raport",
            "nilai_tes",
            "prestasi",
            "pkh",
            "kks",
            "kip",
            "target"
        ]

        for column in required_columns:

            if column not in df.columns:

                raise ValueError(
                    f"Kolom '{column}' tidak ditemukan!"
                )

        return True

    # =====================================
    # PISAHKAN FITUR & TARGET
    # =====================================

    def separate_features_target(self, df):

        """
        Pisahkan metadata,
        fitur, dan target
        """

        # metadata
        metadata = df[[
            "kode_pendaftar",
            "nama"
        ]]

        # fitur
        X = df.drop(columns=[

            "kode_pendaftar",
            "nama",
            "target"
        ])

        # target
        y = df["target"]

        return metadata, X, y

    # =====================================
    # ENCODE FITUR
    # =====================================

    def encode_features(self, X):

        """
        OneHotEncoding fitur
        """

        self.feature_encoder = (
            OneHotEncoder(

                sparse_output=False,

                handle_unknown="ignore"
            )
        )

        X_encoded = self.feature_encoder.fit_transform(X)

        # nama kolom hasil onehot
        self.feature_columns = (
            self.feature_encoder
            .get_feature_names_out(
                X.columns
            )
        )

        # ubah ke dataframe
        X_encoded = pd.DataFrame(

            X_encoded,

            columns=self.feature_columns
        )

        return X_encoded

    # =====================================
    # ENCODE TARGET
    # =====================================

    def encode_target(self, y):

        """
        Encode target label
        """

        self.target_encoder = (
            LabelEncoder()
        )

        y_encoded = (
            self.target_encoder
            .fit_transform(y)
        )

        return y_encoded

    # =====================================
    # FIT TRANSFORM
    # =====================================

    def fit_transform(self, file_path):

        """
        Pipeline preprocessing lengkap
        """

        # load dataset
        df = self.load_data(file_path)

        # validasi
        self.validate_data(df)

        # pisahkan fitur
        metadata, X, y = (
            self.separate_features_target(df)
        )

        # encode fitur
        X_encoded = (
            self.encode_features(X)
        )

        # encode target
        y_encoded = (
            self.encode_target(y)
        )

        return (
            metadata,
            X_encoded,
            y_encoded
        )

    # =====================================
    # TRANSFORM DATA BARU
    # =====================================

    def transform_new_data(self, X_new):

        """
        Transform data baru
        menggunakan encoder lama
        """

        X_encoded = (
            self.feature_encoder
            .transform(X_new)
        )

        X_encoded = pd.DataFrame(

            X_encoded,

            columns=self.feature_columns
        )

        return X_encoded

    # =====================================
    # DECODE TARGET
    # =====================================

    def decode_target(self, y_pred):

        """
        Decode hasil prediksi
        """

        return (
            self.target_encoder
            .inverse_transform(y_pred)
        )