from sklearn.tree import (
    DecisionTreeClassifier
)

import numpy as np


class DecisionTree:

    def __init__(

        self,

        criterion="gini",

        max_depth=4,

        min_samples_split=5,

        min_samples_leaf=3,

        class_weight="balanced",

        splitter="best",

        random_state=42
    ):

        """
        Inisialisasi model
        Decision Tree
        """

        self.model = DecisionTreeClassifier(

            # metode impurity
            criterion=criterion,

            # kedalaman tree
            max_depth=max_depth,

            # minimum sample split
            min_samples_split=min_samples_split,

            # minimum sample leaf
            min_samples_leaf=min_samples_leaf,

            # handle imbalance class
            class_weight=class_weight,

            # metode split
            splitter=splitter,

            # random state
            random_state=random_state
        )

    # =====================================
    # TRAINING MODEL
    # =====================================

    def fit(self, X, y):

        """
        Training model
        """

        self.model.fit(X, y)

    # =====================================
    # PREDIKSI BANYAK DATA
    # =====================================

    def predict(self, X):

        """
        Prediksi banyak data
        """

        return self.model.predict(X)

    # =====================================
    # PREDIKSI SATU DATA
    # =====================================

    def predict_single(self, row):

        """
        Prediksi 1 data
        """

        row_array = np.array(
            row
        ).reshape(1, -1)

        prediction = self.model.predict(
            row_array
        )

        probabilities = (
            self.model.predict_proba(
                row_array
            )
        )

        return (

            prediction[0],

            probabilities[0]
        )

    # =====================================
    # PROBABILITAS
    # =====================================

    def predict_proba(self, X):

        """
        Ambil probabilitas prediksi
        """

        return self.model.predict_proba(X)

    # =====================================
    # FEATURE IMPORTANCE
    # =====================================

    def get_feature_importance(self):

        """
        Ambil feature importance
        """

        return (
            self.model
            .feature_importances_
        )

    # =====================================
    # KELAS TARGET
    # =====================================

    def get_classes(self):

        """
        Ambil daftar kelas
        """

        return (
            self.model.classes_
        )

    # =====================================
    # DEPTH TREE
    # =====================================

    def get_depth(self):

        """
        Ambil kedalaman tree
        """

        return (
            self.model.get_depth()
        )

    # =====================================
    # JUMLAH LEAF
    # =====================================

    def get_n_leaves(self):

        """
        Ambil jumlah leaf
        """

        return (
            self.model.get_n_leaves()
        )

    # =====================================
    # PARAMETER MODEL
    # =====================================

    def get_params(self):

        """
        Ambil parameter model
        """

        return (
            self.model.get_params()
        )

    # =====================================
    # AKSES MODEL ASLI SKLEARN
    # =====================================

    def get_model(self):

        """
        Ambil model sklearn asli
        """

        return self.model