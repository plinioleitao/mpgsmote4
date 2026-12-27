CONFIG = {
    "id_configuracao": "param_02_conservadora_nominal",

    "scenarios": ["nominal"],

    "strategies": {
        "nominal": ["original", "smoten", "mpg_smoten"],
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
        # Atributos nominais: VDM no agrupamento, na atribuição de cluster e nos vizinhos
        "vdm_q": 1,                      # expoente do VDM: 1 ou 2
        "baselines_igualar_mpg": False,

        "tau_min": 0.55,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
