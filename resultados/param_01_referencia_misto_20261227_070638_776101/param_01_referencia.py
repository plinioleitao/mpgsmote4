CONFIG = {
    "id_configuracao": "param_01_referencia_misto",

    # Esta configuração é exclusiva do cenário 'misto' (tipos em dados/metadados.csv).
    "scenarios": ["misto"],

    "strategies": {
        "misto": ["original", "smotenc", "mpg_smotenc"],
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
        # Nominais: VDM no agrupamento e nos vizinhos (min-max nos numéricos/ordinais)
        "vdm_q": 1,                      # expoente do VDM: 1 ou 2
        "peso_nominal": 1.0,             # peso do bloco nominal (VDM) no agrupamento K-Prototypes
        "baselines_igualar_mpg": False,

        "tau_min": 0.50,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
