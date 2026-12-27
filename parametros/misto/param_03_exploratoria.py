CONFIG = {
    "id_configuracao": "param_03_exploratoria_misto",

    "scenarios": ["misto"],

    "strategies": {
        "misto": ["original", "smotenc", "mpg_smotenc"],
    },

    "classifiers": [
        "LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "XGB", "CAT",
    ],

    "mpg": {
        "Sobreposicao": 1,

        "K": 12,
        "kmeans_n_init": 10,
        "kmeans_max_iter": 300,

        "gamma_V": 0.45,
        "gamma_A": 0.65,

        "alpha": 0.70,
        "peso_verde": 2.0,
        "peso_amarelo": 1.0,

        "k_neighbors": 5,

        "rho": 0.90,
        "beta": 40,

        "percentil_p": 70,
        # Nominais: VDM no agrupamento e nos vizinhos (min-max nos numéricos/ordinais)
        "vdm_q": 1,                      # expoente do VDM: 1 ou 2
        "peso_nominal": 1.0,             # peso do bloco nominal (VDM) no agrupamento K-Prototypes
        "baselines_igualar_mpg": False,

        "tau_min": 0.45,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
