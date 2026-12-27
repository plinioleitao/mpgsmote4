import numpy as np
import pandas as pd
import pytest

from mpg.classifiers import build_classifier, CLASSIFIERS, get_positive_scores
from mpg.data import load_feature_types
from mpg.resampling import apply_strategy, mpg_resample
from mpg.vdm import build_search_space, build_vdm_tables, vdm_embed


def make_data(n_major=400, n_minor=80, seed=0):
    rng = np.random.default_rng(seed)
    n = n_major + n_minor
    y = pd.Series([0] * n_major + [1] * n_minor, name="target")
    X = pd.DataFrame({
        "ord_a": rng.choice([1, 2, 4, 7], size=n),          # níveis com "buracos"
        "ord_b": rng.integers(0, 5, size=n),
        "nom_a": rng.integers(0, 4, size=n),
        "nom_b": rng.integers(0, 3, size=n),
    })
    # deixa a minoria um pouco diferente da maioria
    X.loc[y == 1, "nom_a"] = rng.choice([0, 1], size=n_minor)
    return X, y


PARAMS = {
    "K": 3, "kmeans_n_init": 3, "kmeans_max_iter": 50,
    "gamma_V": 1.1, "gamma_A": 1.2, "alpha": 1.0,
    "peso_verde": 2.0, "peso_amarelo": 1.0, "k_neighbors": 3,
    "rho": 0.3, "beta": 20, "percentil_p": 100,
    "tau_min": 1.1, "Sobreposicao": 1,
}
TYPES = {"ord_a": "ordinal", "ord_b": "ordinal", "nom_a": "nominal", "nom_b": "nominal"}


def test_vdm_embedding_reproduz_o_vdm_direto():
    X, y = make_data()
    cols = ["nom_a", "nom_b"]
    tables = build_vdm_tables(X, y, cols)
    Z = vdm_embed(X[cols].to_numpy(float), cols, tables)
    rng = np.random.default_rng(1)
    for _ in range(50):
        i, j = rng.integers(0, len(X), 2)
        direct = sum(
            np.abs(tables[c].loc[float(X.iloc[i][c])].to_numpy()
                   - tables[c].loc[float(X.iloc[j][c])].to_numpy()).sum()
            for c in cols
        )
        assert np.isclose(np.abs(Z[i] - Z[j]).sum(), direct)


def test_espaco_de_busca_misto_tem_metrica_e_escala_corretas():
    X, y = make_data()
    types = [TYPES[c] for c in X.columns]
    space, metric = build_search_space(X.to_numpy(float), list(X.columns), types, X, y, q=1)
    assert metric == "manhattan"
    assert space.shape[0] == len(X)
    # coluna min-max dos ordinais fica em [0, 1]
    assert space[:, :2].min() >= 0 and space[:, :2].max() <= 1
    _, metric2 = build_search_space(X.to_numpy(float), list(X.columns), types, X, y, q=2)
    assert metric2 == "euclidean"


def test_mpg_misto_respeita_dominios_e_tipos():
    X, y = make_data()
    X_res, y_res, info = mpg_resample(X, y, PARAMS, "misto", 7, feature_types=TYPES)
    assert info["synthetic_count"] == len(X_res) - len(X) > 0
    assert len(y_res) == len(X_res)
    synth = X_res.iloc[len(X):]
    # ordinais só assumem níveis observados no treino; nominais, categorias observadas
    for col in X.columns:
        assert set(synth[col].unique()) <= set(X[col].unique()), col
    assert all(X_res[c].dtype.kind in "iu" for c in X.columns)


def test_mpg_nominal_com_vdm():
    X, y = make_data()
    X_res, _, info = mpg_resample(X, y, PARAMS, "nominal", 7)
    assert info["synthetic_count"] > 0
    assert len(X_res) == len(X) + info["synthetic_count"]


def test_mpg_misto_exige_tipos():
    X, y = make_data()
    with pytest.raises(ValueError):
        mpg_resample(X, y, PARAMS, "misto", 7)


def test_geracao_reprodutivel_com_a_mesma_semente():
    X, y = make_data()
    a, _, _ = mpg_resample(X, y, PARAMS, "misto", 11, feature_types=TYPES)
    b, _, _ = mpg_resample(X, y, PARAMS, "misto", 11, feature_types=TYPES)
    pd.testing.assert_frame_equal(a, b)


def test_filtro_de_duplicatas_com_sobreposicao_zero():
    X, y = make_data()
    params = dict(PARAMS, Sobreposicao=0, gamma_V=0.0, gamma_A=1.2, tau_min=1.1)
    X_res, _, info = mpg_resample(X, y, params, "nominal", 3)
    original = set(map(tuple, X.to_numpy().tolist()))
    synth = X_res.iloc[len(X):].to_numpy().tolist()
    assert not any(tuple(r) in original for r in synth)


@pytest.mark.parametrize("strategy,scenario", [
    ("borderline_smote", "ordinal"), ("kmeans_smote", "ordinal"),
    ("smotenc", "misto"),
])
def test_baselines_da_biblioteca(strategy, scenario):
    X, y = make_data(n_major=600, n_minor=150)
    params = {"K": 3, "kmeans_smote_threshold": 0.1}
    kwargs = {"feature_types": TYPES} if scenario == "misto" else {}
    Xr, yr, info = apply_strategy(X.astype(float), y, strategy, scenario, 5, params, **kwargs)
    assert info["synthetic_count"] > 0
    counts = yr.value_counts()
    # balanceamento completo (auto); o KMeans-SMOTE da biblioteca é aproximado
    assert abs(int(counts[1]) - int(counts[0])) <= 0.02 * int(counts[0])


def test_baselines_igualar_mpg():
    X, y = make_data(n_major=600, n_minor=150)
    params = {"K": 3, "rho": 0.5, "baselines_igualar_mpg": True}
    _, _, info = apply_strategy(X.astype(float), y, "borderline_smote", "ordinal", 5, params)
    assert info["synthetic_count"] == int(np.floor(0.5 * (600 - 150)))


def test_classificadores_no_cenario_misto():
    X, y = make_data(n_major=60, n_minor=30)
    types = [TYPES[c] for c in X.columns]
    for name in CLASSIFIERS:
        model = build_classifier(name, "misto", 3, X.shape[1], feature_types=types)
        model.fit(X, y)
        scores = get_positive_scores(model, X)
        assert scores.shape == (len(y),) and np.isfinite(scores).all()


def test_tipos_de_atributos_aceita_nomes_originais_e_ponto_e_virgula(tmp_path):
    path = tmp_path / "tipos.csv"
    path.write_text('atributo;tipo\n"Age recode (x, y)";Ordinal\nSex;nominal\n', encoding="utf-8")
    mapping = {"Age recode (x, y)": "Age_recode_x_y", "Sex": "Sex"}
    types = load_feature_types(path, ["Age_recode_x_y", "Sex"], mapping)
    assert types == {"Age_recode_x_y": "ordinal", "Sex": "nominal"}
    with pytest.raises(ValueError):
        load_feature_types(path, ["Age_recode_x_y", "Sex", "Falta"], mapping)
    path.write_text("atributo,tipo\nSex,xyz\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_feature_types(path, ["Sex"], mapping)


@pytest.mark.parametrize("scenario", ["ordinal", "nominal"])
def test_ordinal_e_nominal_ignoram_os_metadados(scenario):
    """Ordinal = todos ordinais; nominal = todos nominais, qualquer que seja o metadados."""
    X, y = make_data()
    contrary = {c: ("nominal" if scenario == "ordinal" else "ordinal") for c in X.columns}
    a, _, _ = mpg_resample(X, y, PARAMS, scenario, 5)
    b, _, _ = mpg_resample(X, y, PARAMS, scenario, 5, feature_types=contrary)
    pd.testing.assert_frame_equal(a, b)


def test_resumo_traz_media_dp_e_melhor_fold():
    import mpg.experiment as experiment
    from mpg.metrics import CLASS_METRICS, SCORE_METRICS

    rng = np.random.default_rng(3)
    n = 120
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = pd.Series((X["a"] + rng.normal(scale=0.8, size=n) > 0.4).astype(int), name="target")
    df = X.copy()
    df["target"] = y
    config = {
        "id_configuracao": "t", "random_state": 5, "validation": {"n_splits": 3},
        "strategies": {"ordinal": ["original"]}, "classifiers": ["LR"], "mpg": {},
    }
    folds, summaries = experiment.run_configuration(df, ["a", "b"], config, "ordinal")
    summary = summaries[0]
    for metric in CLASS_METRICS + SCORE_METRICS:
        values = np.array([r[metric] for r in folds])
        assert summary[f"{metric}_best"] == pytest.approx(values.max())
        assert summary[f"{metric}_best"] >= summary[f"{metric}_media"] - 1e-12
        assert f"{metric}_dp" in summary
    assert "PR_AUC_best" in summary and "ROC_AUC_best" in summary


def _vdm_direto(tables, cols, a, b, q=1):
    return sum(
        (np.abs(tables[c].loc[float(a[i])].to_numpy() - tables[c].loc[float(b[i])].to_numpy()) ** q).sum() / 2
        for i, c in enumerate(cols)
    )


def test_agrupamento_nominal_usa_dissimilaridade_vdm():
    from mpg.clustering import VDMPrototypes
    X, y = make_data()
    cols = ["nom_a", "nom_b"]
    Xn = X[cols]
    km = VDMPrototypes(3, ["nominal"] * 2, Xn, y, q=1, n_init=3, max_iter=50, random_state=1)
    labels = km.fit_predict(Xn.to_numpy(float))
    tables = build_vdm_tables(Xn, y, cols)
    cats = [km.categories_[j] for j in range(2)]
    modes = [[cats[j][km.modes_[k, j]] for j in range(2)] for k in range(3)]
    # a distância usada na atribuição é exatamente o VDM entre o objeto e a moda
    for i in np.random.default_rng(0).choice(len(Xn), 40, replace=False):
        d = [_vdm_direto(tables, cols, Xn.iloc[i].to_numpy(), m) for m in modes]
        assert labels[i] == int(np.argmin(d))
    # predict reproduz o fit_predict e o resultado é reprodutível
    np.testing.assert_array_equal(km.predict(Xn.to_numpy(float)), labels)
    km2 = VDMPrototypes(3, ["nominal"] * 2, Xn, y, q=1, n_init=3, max_iter=50, random_state=1)
    np.testing.assert_array_equal(km2.fit_predict(Xn.to_numpy(float)), labels)


def test_agrupamento_separa_categorias_com_perfis_de_classe_distintos():
    from mpg.clustering import VDMPrototypes
    rng = np.random.default_rng(4)
    # categorias 0/1 quase só da classe 0; 2/3 quase só da classe 1 => VDM(0,1)~0, VDM(0,2)~1
    cat = np.r_[rng.choice([0, 1], 300), rng.choice([2, 3], 300)]
    y = pd.Series(np.r_[np.zeros(300, int), np.ones(300, int)])
    X = pd.DataFrame({"a": cat})
    km = VDMPrototypes(2, ["nominal"], X, y, q=1, n_init=5, random_state=0)
    labels = km.fit_predict(X.to_numpy(float))
    assert len(set(labels[:300])) == 1 and len(set(labels[300:])) == 1
    assert labels[0] != labels[-1]


def test_agrupamento_misto_roda_e_mantem_clusters_nao_vazios():
    from mpg.clustering import VDMPrototypes
    X, y = make_data()
    types = [TYPES[c] for c in X.columns]
    km = VDMPrototypes(4, types, X, y, q=2, n_init=3, max_iter=50, random_state=2)
    labels = km.fit_predict(X.to_numpy(float))
    assert set(labels) == {0, 1, 2, 3}
    assert km.predict(X.to_numpy(float)).shape == (len(X),)


def test_vdm_encoder_e_categoria_desconhecida():
    from mpg.vdm import VDMEncoder
    X, y = make_data()
    enc = VDMEncoder().fit(X[["nom_a"]], y)
    out = enc.transform(np.array([[0.0], [99.0]]))   # 99 não existe no treino
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out[1], enc.prior_ * 0.5)  # categoria nova -> a priori


def test_configuracao_rejeita_hamming():
    from pathlib import Path
    from mpg.config import load_config, validate_config
    cfg = load_config(Path(__file__).parents[1] / "parametros" / "nominal" / "param_01_referencia.py")
    cfg["mpg"]["distancia_categorica"] = "hamming"
    with pytest.raises(ValueError):
        validate_config(cfg)


def _mixed_toy():
    rng = np.random.default_rng(8)
    n = 400
    group_ord = rng.integers(0, 2, n)          # grupo definido pelo atributo ordinal
    group_nom = rng.integers(0, 2, n)          # grupo definido pelo atributo nominal (independente)
    y = pd.Series(group_nom.copy())            # P(classe | categoria) bem distinta => VDM = 1
    X = pd.DataFrame({"o": group_ord * 10 + rng.integers(0, 2, n), "n": group_nom})
    return X, y, group_ord, group_nom


def test_peso_nominal_controla_qual_bloco_forma_os_clusters():
    from mpg.clustering import VDMPrototypes
    X, y, g_ord, g_nom = _mixed_toy()
    types = ["ordinal", "nominal"]

    def agreement(labels, group):
        same = (labels == group).mean()
        return max(same, 1 - same)

    low = VDMPrototypes(2, types, X, y, n_init=5, random_state=0, nominal_weight=0.01)
    high = VDMPrototypes(2, types, X, y, n_init=5, random_state=0, nominal_weight=100.0)
    vals = X.to_numpy(float)
    assert agreement(low.fit_predict(vals), g_ord) > 0.95    # manda o ordinal
    assert agreement(high.fit_predict(vals), g_nom) > 0.95   # manda o nominal


def test_peso_nominal_padrao_e_um():
    from mpg.clustering import VDMPrototypes
    X, y, _, _ = _mixed_toy()
    types = ["ordinal", "nominal"]
    a = VDMPrototypes(2, types, X, y, n_init=3, random_state=1).fit_predict(X.to_numpy(float))
    b = VDMPrototypes(2, types, X, y, n_init=3, random_state=1, nominal_weight=1.0).fit_predict(X.to_numpy(float))
    np.testing.assert_array_equal(a, b)


def test_config_valida_peso_nominal_e_shuffle_efetivo():
    from pathlib import Path
    from mpg.config import load_config, validate_config
    import mpg.experiment as experiment
    cfg = load_config(Path(__file__).parents[1] / "parametros" / "misto" / "param_01_referencia.py")
    assert cfg["mpg"]["peso_nominal"] == 1.0
    cfg["mpg"]["peso_nominal"] = 0
    with pytest.raises(ValueError):
        validate_config(cfg)

    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    df["target"] = [0] * 60 + [1] * 20
    config = {"id_configuracao": "t", "random_state": 3, "validation": {"n_splits": 2, "shuffle": False},
              "strategies": {"ordinal": ["original"]}, "classifiers": ["LR"], "mpg": {}}
    folds, _ = experiment.run_configuration(df, ["a", "b"], config, "ordinal")
    assert len(folds) == 2
