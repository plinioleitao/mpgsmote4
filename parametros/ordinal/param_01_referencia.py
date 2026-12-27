CONFIG = {
    "id_configuracao": "param_01_referencia_ordinal",

    # Esta configuração é exclusiva do cenário indicado no diretório.
    "scenarios": ["ordinal"],

    "strategies": {
        "ordinal": ["original", "smote", "borderline_smote", "kmeans_smote", "mpg_smote"],
    },

    "classifiers": [
        "LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "XGB", "CAT",
    ],

    "mpg": {
        "Sobreposicao": 0,

        "K": 10,
        "kmeans_n_init": 10,
        "kmeans_max_iter": 300,

        "gamma_V": 0.40,
        "gamma_A": 0.60,

        "alpha": 0.60,
        "peso_verde": 2.0,
        "peso_amarelo": 1.0,

        "k_neighbors": 5,

        "rho": 0.80,
        "beta": 30,

        "percentil_p": 75,
        # Baselines da biblioteca (imbalanced-learn)
        "kmeans_smote_threshold": 0.1,   # limiar de balanceamento do KMeans-SMOTE
        "baselines_igualar_mpg": False,  # True: baselines geram o mesmo no. de sintéticos do MPG

        "tau_min": 0.50,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
