import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def test_scaler_fit_only_on_training_partition():
    train = pd.DataFrame({"a": [0., 2., 4.], "b": [10., 10., 10.]})
    test = pd.DataFrame({"a": [1000.], "b": [999.]})
    scaler = StandardScaler().fit(train)
    transformed_test = scaler.transform(test)
    assert np.allclose(scaler.mean_, [2., 10.])
    assert transformed_test[0, 0] > 100


def test_mpg_ordinal_uses_scaled_geometry_but_keeps_original_ordinal_scale():
    import pandas as pd
    from mpg.resampling import mpg_resample

    rng = np.random.default_rng(12)
    X = pd.DataFrame({
        "large_scale": np.r_[rng.normal(100, 20, 30), rng.normal(105, 20, 8)],
        "small_scale": np.r_[rng.integers(1, 5, 30), rng.integers(1, 5, 8)],
    })
    y = pd.Series([0] * 30 + [1] * 8)
    scaler = StandardScaler().fit(X)
    params = {
        "K": 3, "kmeans_n_init": 3, "kmeans_max_iter": 50,
        "gamma_V": 1.1, "gamma_A": 1.2, "alpha": 1.0,
        "peso_verde": 2.0, "peso_amarelo": 1.0, "k_neighbors": 3,
        "rho": 0.3, "beta": 20, "percentil_p": 100,
        "tau_min": 1.1, "Sobreposicao": 1,
    }
    X_res, y_res, info = mpg_resample(X, y, params, "ordinal", 42, scaler)
    assert len(X_res) > len(X)
    assert len(y_res) == len(X_res)
    # A coluna permanece em sua escala ordinal original no retorno do MPG.
    assert X_res["large_scale"].abs().median() > 10
    assert info["synthetic_count"] == len(X_res) - len(X)
