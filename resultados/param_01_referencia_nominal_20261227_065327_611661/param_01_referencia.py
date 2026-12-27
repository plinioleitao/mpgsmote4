CONFIG = {
    "id_configuracao": "param_01_referencia_nominal",

    # Esta configuração é exclusiva do cenário indicado no diretório.
    "scenarios": ["nominal"],

    "strategies": {
        "nominal": ["original", "smoten", "mpg_smoten"],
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
        # Atributos nominais: VDM no agrupamento, na atribuição de cluster e nos vizinhos
        "vdm_q": 1,                      # expoente do VDM: 1 ou 2
        "baselines_igualar_mpg": False,

        "tau_min": 0.50,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
