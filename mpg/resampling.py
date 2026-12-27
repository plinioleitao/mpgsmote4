from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import (
    SMOTE, SMOTEN, SMOTENC, BorderlineSMOTE, KMeansSMOTE,
)

from mpg.clustering import VDMPrototypes
from mpg.vdm import build_search_space

# Tamanho máximo de cada lote de candidatos (limita a memória das comparações
# candidato x centróide).
_MAX_CHUNK = 50_000


def _profiles(majority: pd.DataFrame, labels: np.ndarray, features: list[str], k: int) -> dict:
    profiles = {}
    for cluster in range(k):
        part = majority.loc[labels == cluster, features]
        profiles[cluster] = {
            col: part[col].value_counts(normalize=True).to_dict()
            for col in features
        }
    return profiles


def _similarity_matrix(values: np.ndarray, features: list[str], profiles: dict,
                       k: int) -> np.ndarray:
    """Similaridade de cada linha a cada perfil: média das frequências relativas.

    Versão vetorizada do cálculo linha a linha: as consultas aos dicionários de
    frequência são feitas só para os valores distintos de cada atributo.
    Retorna (n_linhas, k).
    """
    sums = np.zeros((values.shape[0], k))
    for i, col in enumerate(features):
        uniq, inverse = np.unique(values[:, i], return_inverse=True)
        inverse = inverse.reshape(-1)
        uniq_list = uniq.tolist()
        for c in range(k):
            freq = profiles[c][col]
            table = np.fromiter(
                (freq.get(v, 0.0) for v in uniq_list), dtype=float, count=len(uniq_list)
            )
            sums[:, c] += table[inverse]
    return sums / len(features)


def _precompute_neighbor_indices(nn: NearestNeighbors, pool_geometry: np.ndarray) -> list[np.ndarray]:
    """Pré-calcula os vizinhos de cada semente do pool em uma única operação.

    Mantém a mesma consulta explícita usada anteriormente para cada semente e
    remove o próprio índice da respectiva lista, como fazia o laço original.
    """
    all_indices = nn.kneighbors(pool_geometry, return_distance=False)
    return [
        indices[indices != seed_idx]
        for seed_idx, indices in enumerate(all_indices)
    ]


def _nearest_center(geometry: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Índice do centróide mais próximo (Euclidiana), em blocos."""
    out = np.empty(len(geometry), dtype=np.int64)
    for start in range(0, len(geometry), _MAX_CHUNK):
        block = geometry[start:start + _MAX_CHUNK]
        d2 = ((block[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        out[start:start + _MAX_CHUNK] = d2.argmin(axis=1)
    return out


def _nearest_level(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Ajusta cada valor ao nível observado mais próximo (levels ordenado)."""
    if len(levels) == 1:
        return np.full_like(values, levels[0], dtype=float)
    pos = np.clip(np.searchsorted(levels, values), 1, len(levels) - 1)
    left, right = levels[pos - 1], levels[pos]
    return np.where(np.abs(values - left) <= np.abs(right - values), left, right)


def _scenario_types(scenario: str, features: list[str], feature_types) -> list[str]:
    if scenario == "ordinal":
        return ["ordinal"] * len(features)
    if scenario == "nominal":
        return ["nominal"] * len(features)
    if scenario == "misto":
        if feature_types is None:
            raise ValueError(
                "O cenário 'misto' exige os tipos dos atributos (dados/metadados.csv)."
            )
        missing = [f for f in features if f not in feature_types]
        if missing:
            raise ValueError(f"Atributos sem tipo definido: {missing}")
        return [feature_types[f] for f in features]
    raise ValueError(f"Cenário desconhecido: {scenario}")


def mpg_resample(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    scenario: str,
    random_state: int,
    distance_scaler=None,
    feature_types: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Gera sintéticos na classe minoritária, ajustando tudo só no fold de treino.

    ordinal : todos os atributos ordinais. K-Means e vizinhos no espaço padronizado;
              interpolação + arredondamento.
    nominal : todos os atributos nominais. K-Modes com dissimilaridade VDM, atribuição
              de cluster por VDM e vizinhos por VDM; sorteio semente/vizinho.
    misto   : tipos vindos de dados/metadados.csv. Numérico -> interpolação e
              arredondamento; ordinal -> interpolação e nível observado mais
              próximo; nominal -> sorteio semente/vizinho. Agrupamento K-Prototypes
              (média nos numéricos/ordinais, moda + VDM nos nominais); vizinhos por
              min-max + VDM.
    """
    features = list(X.columns)
    types = _scenario_types(scenario, features, feature_types)
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError("MPG exige exatamente duas classes.")
    majority_label = int(counts.idxmax())
    minority_label = int(counts.idxmin())
    majority = X.loc[y == majority_label].reset_index(drop=True)
    minority = X.loc[y == minority_label].reset_index(drop=True)
    if len(minority) < 2 or len(majority) < 2:
        raise ValueError("Cada classe precisa ter pelo menos duas observações.")

    n_feat = len(features)
    k = min(int(params["K"]), len(majority))
    majority_values = majority.to_numpy(dtype=float)
    minority_values = minority.to_numpy(dtype=float)
    vdm_q = int(params.get("vdm_q", 1))

    # ---- Agrupamento da maioria e atribuição de objetos ao agrupamento ----
    if scenario == "ordinal":
        # Todos os atributos ordinais: K-Means/Euclidiana no espaço padronizado.
        if distance_scaler is not None:
            mean, scale = distance_scaler.mean_, distance_scaler.scale_
        else:
            mean, scale = np.zeros(n_feat), np.ones(n_feat)

        def to_geometry(values):
            return (values - mean) / scale

        clusterer = KMeans(
            n_clusters=k,
            n_init=int(params["kmeans_n_init"]),
            max_iter=int(params["kmeans_max_iter"]),
            random_state=random_state,
        )
        labels = clusterer.fit_predict(to_geometry(majority_values))
        centers = clusterer.cluster_centers_

        def assign_cluster(values):
            return _nearest_center(to_geometry(values), centers)
    else:
        # Nominal: K-Modes com dissimilaridade VDM. Misto: K-Prototypes (média nos
        # numéricos/ordinais, moda + VDM nos nominais). VDM estimado só no treino.
        clusterer = VDMPrototypes(
            n_clusters=k, types=types, X=X, y=y, q=vdm_q,
            n_init=int(params["kmeans_n_init"]),
            max_iter=int(params["kmeans_max_iter"]),
            random_state=random_state,
            nominal_weight=float(params.get("peso_nominal", 1.0)),
        )
        labels = clusterer.fit_predict(majority_values)
        assign_cluster = clusterer.predict

    # ---- Perfis, limiares tau e classificação Verde/Amarelo/Vermelho ----
    profiles = _profiles(majority, labels, features, k)
    maj_sim = _similarity_matrix(majority_values, features, profiles, k)
    own_score = maj_sim[np.arange(len(labels)), labels]
    taus = {}
    for cluster_id in range(k):
        scores = own_score[labels == cluster_id]
        taus[cluster_id] = max(
            float(np.percentile(scores, params["percentil_p"])) if len(scores) else 0.0,
            float(params["tau_min"]),
        )
    tau_array = np.array([taus[c] for c in range(k)])

    min_cluster = assign_cluster(minority_values)
    min_sim = _similarity_matrix(minority_values, features, profiles, k)
    min_score = min_sim[np.arange(len(min_cluster)), min_cluster]
    colors = np.where(
        min_score < params["gamma_V"], "Verde",
        np.where(min_score < params["gamma_A"], "Amarelo", "Vermelho"),
    )

    minor = minority.copy()
    minor["_cluster"] = min_cluster
    minor["_score"] = min_score
    minor["_color"] = colors
    green = minor[minor["_color"] == "Verde"]
    yellow = minor[minor["_color"] == "Amarelo"]
    red = minor[minor["_color"] == "Vermelho"]
    yellow_sample = yellow.sample(
        frac=float(params["alpha"]), random_state=random_state
    ) if len(yellow) else yellow
    pool = pd.concat([green, yellow_sample], ignore_index=True)
    if len(pool) < 2:
        raise ValueError(
            "Pool MPG com menos de duas sementes. Ajuste gamma_V/gamma_A/alpha."
        )

    weights = np.where(
        pool["_color"].eq("Verde"),
        float(params["peso_verde"]),
        float(params["peso_amarelo"]),
    )
    if weights.sum() <= 0:
        raise ValueError("Os pesos do pool não permitem selecionar sementes.")
    probabilities = weights / weights.sum()

    target_n = max(0, int(np.floor(
        float(params["rho"]) * (len(majority) - len(minority))
    )))
    rng = np.random.default_rng(random_state)
    pool_values = pool[features].to_numpy(dtype=float)
    n_pool = len(pool_values)

    # ---- Espaço de busca dos vizinhos ----
    if scenario == "ordinal":
        # Geometria padronizada pelo scaler ajustado no treino do fold.
        pool_geometry, neighbor_metric = to_geometry(pool_values), "euclidean"
    else:
        # VDM nos atributos nominais (e min-max nos numéricos/ordinais, no misto).
        pool_geometry, neighbor_metric = build_search_space(
            pool_values, features, types, X, y, q=vdm_q
        )
    nn = NearestNeighbors(
        n_neighbors=min(int(params["k_neighbors"]) + 1, n_pool),
        metric=neighbor_metric,
    )
    nn.fit(pool_geometry)
    # Uma consulta em lote substitui até milhões de consultas individuais.
    neighbor_lists = _precompute_neighbor_indices(nn, pool_geometry)
    lengths = np.array([len(a) for a in neighbor_lists], dtype=np.int64)
    padded = np.full((n_pool, max(int(lengths.max()), 1)), -1, dtype=np.int64)
    for i, arr in enumerate(neighbor_lists):
        padded[i, :len(arr)] = arr

    original = (
        set(map(tuple, X.to_numpy(dtype=float).tolist()))
        if params["Sobreposicao"] == 0 else None
    )
    limit = int(params["beta"] * max(target_n, 1))
    if params["Sobreposicao"] == 0:
        limit *= 2

    levels = {
        i: np.sort(X.iloc[:, i].unique().astype(float))
        for i, t in enumerate(types) if t == "ordinal"
    } if scenario == "misto" else {}
    is_nominal = np.array([t == "nominal" for t in types])

    def make_candidates(seed, other):
        m = len(seed)
        if scenario == "ordinal":
            lam = rng.random((m, 1))
            return np.rint(seed + lam * (other - seed))
        choose_seed = rng.integers(0, 2, size=(m, n_feat)).astype(bool)
        picked = np.where(choose_seed, seed, other)
        if scenario == "nominal":
            return picked
        lam = rng.random((m, 1))
        interpolated = seed + lam * (other - seed)
        candidate = np.where(is_nominal[None, :], picked, np.rint(interpolated))
        for i, lv in levels.items():
            candidate[:, i] = _nearest_level(interpolated[:, i], lv)
        return candidate

    accepted: list[np.ndarray] = []
    n_accepted = 0
    attempts = 0
    rate = 0.5  # estimativa inicial da taxa de aceitação, ajustada a cada lote

    while n_accepted < target_n and attempts < limit:
        missing = target_n - n_accepted
        m = int(np.ceil(missing / max(rate, 0.02) * 1.2))
        m = max(512, min(m, _MAX_CHUNK, limit - attempts))

        seeds = rng.choice(n_pool, size=m, p=probabilities)
        seed_len = lengths[seeds]
        valid = seed_len > 0
        pos = np.minimum((rng.random(m) * seed_len).astype(np.int64),
                         np.maximum(seed_len - 1, 0))
        other_idx = np.where(valid, padded[seeds, pos], seeds)
        candidates = make_candidates(pool_values[seeds], pool_values[other_idx])

        cluster = assign_cluster(candidates)
        sim = _similarity_matrix(candidates, features, profiles, k)
        score = sim[np.arange(m), cluster]
        ok = valid & (score < tau_array[cluster])

        if original is not None:
            idx_ok = np.flatnonzero(ok)
            duplicated = np.fromiter(
                (tuple(row) in original for row in candidates[idx_ok].tolist()),
                dtype=bool, count=len(idx_ok),
            )
            ok[idx_ok[duplicated]] = False

        positions = np.flatnonzero(ok)
        if len(positions) >= missing:
            positions = positions[:missing]
            attempts += int(positions[-1]) + 1
        else:
            attempts += m
        accepted.append(candidates[positions])
        n_accepted += len(positions)
        rate = n_accepted / attempts if attempts else rate

    if n_accepted < target_n:
        logging.warning(
            "MPG gerou %d de %d sintéticos após %d tentativas.",
            n_accepted, target_n, attempts
        )

    matrix = np.vstack(accepted) if accepted else np.empty((0, n_feat))
    synthetic = pd.DataFrame(matrix, columns=features)
    if scenario in ("nominal", "misto"):
        # Códigos inteiros permanecem inteiros (como nos dados originais).
        int_cols = {c: X[c].dtype for c in features if X[c].dtype.kind in "iu"}
        synthetic = synthetic.astype(int_cols)
    X_out = pd.concat([X.reset_index(drop=True), synthetic], ignore_index=True)
    y_out = pd.concat([
        y.reset_index(drop=True),
        pd.Series([minority_label] * len(synthetic), name=y.name),
    ], ignore_index=True)
    info = {
        "synthetic_count": len(synthetic),
        "synthetic_target": target_n,
        "green": len(green),
        "yellow": len(yellow),
        "red": len(red),
        "pool": len(pool),
        "attempts": attempts,
    }
    return X_out, y_out, info


def _library_sampling_strategy(y: pd.Series, params: dict):
    """'auto' (balanceia por completo, como SMOTE/SMOTEN do projeto) ou, se
    baselines_igualar_mpg=True, o mesmo número de sintéticos do MPG."""
    if not params.get("baselines_igualar_mpg", False):
        return "auto"
    counts = y.value_counts()
    n_min, n_maj = int(counts.min()), int(counts.max())
    extra = max(0, int(np.floor(float(params["rho"]) * (n_maj - n_min))))
    return {int(counts.idxmin()): n_min + extra}


def apply_strategy(X, y, strategy, scenario, random_state, params,
                   distance_scaler=None, feature_types=None):
    if strategy == "original":
        return X.copy(), y.copy(), {"synthetic_count": 0}
    if strategy in {"mpg_smote", "mpg_smoten", "mpg_smotenc"}:
        return mpg_resample(X, y, params, scenario, random_state,
                            distance_scaler, feature_types)

    k_neighbors = min(5, int(y.value_counts().min()) - 1)
    common = dict(sampling_strategy=_library_sampling_strategy(y, params),
                  random_state=random_state)
    if strategy == "smote":
        sampler = SMOTE(k_neighbors=k_neighbors, **common)
    elif strategy == "smoten":
        sampler = SMOTEN(k_neighbors=k_neighbors, **common)
    elif strategy == "borderline_smote":
        sampler = BorderlineSMOTE(k_neighbors=k_neighbors, **common)
    elif strategy == "kmeans_smote":
        sampler = KMeansSMOTE(
            k_neighbors=k_neighbors,
            kmeans_estimator=MiniBatchKMeans(
                n_clusters=int(params.get("K", 10)), n_init=3, random_state=random_state
            ),
            cluster_balance_threshold=float(params.get("kmeans_smote_threshold", 0.1)),
            **common,
        )
    elif strategy == "smotenc":
        types = _scenario_types(scenario, list(X.columns), feature_types)
        nominal_idx = [i for i, t in enumerate(types) if t == "nominal"]
        sampler = SMOTENC(categorical_features=nominal_idx,
                          k_neighbors=k_neighbors, **common)
    else:
        raise ValueError(f"Estratégia desconhecida: {strategy}")

    try:
        Xr, yr = sampler.fit_resample(X, y)
    except RuntimeError as exc:
        if strategy == "kmeans_smote":
            raise RuntimeError(
                "KMeans-SMOTE não encontrou clusters com amostras suficientes. "
                "Reduza 'kmeans_smote_threshold' ou o número de clusters K."
            ) from exc
        raise
    return pd.DataFrame(Xr, columns=X.columns), pd.Series(yr, name=y.name), {
        "synthetic_count": len(yr) - len(y)
    }
