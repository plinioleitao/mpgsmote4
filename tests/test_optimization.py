import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from mpg.resampling import _precompute_neighbor_indices


def test_precomputed_neighbors_match_individual_queries():
    geometry = np.array([
        [0.0, 0.0], [0.1, 0.0], [0.0, 0.2],
        [1.0, 1.0], [0.9, 1.0], [1.0, 0.8],
    ])
    nn = NearestNeighbors(n_neighbors=4, metric="euclidean").fit(geometry)
    precomputed = _precompute_neighbor_indices(nn, geometry)

    for seed_idx, seed in enumerate(geometry):
        _, indices = nn.kneighbors(seed.reshape(1, -1))
        expected = np.asarray([i for i in indices[0] if i != seed_idx])
        np.testing.assert_array_equal(precomputed[seed_idx], expected)


def test_resampling_is_called_once_per_strategy_and_fold(monkeypatch):
    import mpg.experiment as experiment

    calls = []

    def fake_apply_strategy(X, y, strategy, scenario, random_state, params,
                            distance_scaler=None):
        calls.append((strategy, random_state))
        return X.copy(), y.copy(), {"synthetic_count": 0}

    monkeypatch.setattr(experiment, "apply_strategy", fake_apply_strategy)

    rng = np.random.default_rng(31)
    X = pd.DataFrame({
        "a": np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20)],
        "b": np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20)],
    })
    df = X.copy()
    df["target"] = [0] * 20 + [1] * 20
    config = {
        "id_configuracao": "teste_ordinal",
        "random_state": 11,
        "validation": {"n_splits": 2},
        "strategies": {"ordinal": ["original"]},
        "classifiers": ["LR", "DT", "RF"],
        "mpg": {},
    }

    folds, summaries = experiment.run_configuration(
        df, ["a", "b"], config, "ordinal"
    )

    assert len(calls) == 2  # 2 folds, não 2 folds x 3 classificadores
    assert len(folds) == 2 * 3
    assert len(summaries) == 3
