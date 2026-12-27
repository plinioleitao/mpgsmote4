CONFIG = {
    "id_configuracao": "param_02_conservadora_ordinal",

    "scenarios": ["ordinal"],

    "strategies": {
        "ordinal": ["original", "smote", "borderline_smote", "kmeans_smote", "mpg_smote"],
    },

    "classifiers": [
        "LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "XGB", "CAT",
    ],

    "mpg": {
        "Sobreposicao": 0,

        "K": 8,
        "kmeans_n_init": 15,
        "kmeans_max_iter": 400,

        "gamma_V": 0.35,
        "gamma_A": 0.55,

        "alpha": 0.40,
        "peso_verde": 3.0,
        "peso_amarelo": 1.0,

        "k_neighbors": 5,

        "rho": 0.60,
        "beta": 40,

        "percentil_p": 80,
        # Baselines da biblioteca (imbalanced-learn)
        "kmeans_smote_threshold": 0.1,   # limiar de balanceamento do KMeans-SMOTE
        "baselines_igualar_mpg": False,  # True: baselines geram o mesmo no. de sintéticos do MPG

        "tau_min": 0.55,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
