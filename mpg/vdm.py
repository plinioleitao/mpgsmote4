"""Distância VDM (Value Difference Metric) para atributos categóricos.

Em vez de comparar apenas igualdade (Hamming), o VDM considera dois valores
próximos quando eles têm distribuições de classe parecidas:

    VDM_q(a, b) = sum_c |P(c | a) - P(c | b)|^q

Cada valor categórico é substituído pelo vetor P(classe | valor), estimado só
no treino do fold. Nesse espaço, a distância de Manhattan equivale à soma de
VDM com q=1 e a Euclidiana ao quadrado equivale a q=2. Assim o NearestNeighbors
do scikit-learn é reaproveitado, sem métrica customizada em Python.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC_TYPES = ("numerico", "ordinal")


def build_vdm_tables(X: pd.DataFrame, y, columns: list[str]) -> dict[str, pd.DataFrame]:
    """P(classe | valor) por atributo. Linhas = valores; colunas = classes."""
    target = np.asarray(y)
    classes = np.sort(np.unique(target))
    tables = {}
    for col in columns:
        counts = pd.crosstab(X[col].to_numpy(), target).reindex(
            columns=classes, fill_value=0
        )
        prob = counts.div(counts.sum(axis=1), axis=0)
        prob.index = prob.index.astype(float)
        tables[col] = prob
    return tables


def vdm_embed(values: np.ndarray, columns: list[str],
              tables: dict[str, pd.DataFrame]) -> np.ndarray:
    """Troca cada valor pelo vetor P(classe | valor)."""
    parts = []
    for i, col in enumerate(columns):
        prob = tables[col].reindex(np.asarray(values[:, i], dtype=float))
        parts.append(prob.to_numpy(dtype=float))
    return np.nan_to_num(np.hstack(parts), nan=0.0)


def build_search_space(pool_values: np.ndarray, features: list[str],
                       types: list[str], X: pd.DataFrame, y,
                       q: int = 1) -> tuple[np.ndarray, str]:
    """Matriz do pool no espaço de busca de vizinhos e a métrica a usar.

    - atributos nominais: VDM (reescalado para [0, 1] por atributo);
    - atributos numéricos/ordinais: normalização min-max (valores do treino).
    Se todos forem nominais, só há VDM. A métrica é Manhattan (q=1) ou
    Euclidiana (q=2).
    """
    idx_cont = [i for i, t in enumerate(types) if t in NUMERIC_TYPES]
    idx_nom = [i for i, t in enumerate(types) if t == "nominal"]
    parts = []
    if idx_cont:
        cols = [features[i] for i in idx_cont]
        low = X[cols].min().to_numpy(dtype=float)
        high = X[cols].max().to_numpy(dtype=float)
        span = np.where(high > low, high - low, 1.0)
        parts.append((pool_values[:, idx_cont] - low) / span)
    if idx_nom:
        cols = [features[i] for i in idx_nom]
        tables = build_vdm_tables(X, y, cols)
        scale = 0.5 if q == 1 else 1.0 / np.sqrt(2.0)  # máx. do VDM por atributo = 2
        parts.append(vdm_embed(pool_values[:, idx_nom], cols, tables) * scale)
    return np.hstack(parts), ("manhattan" if q == 1 else "euclidean")


class VDMEncoder(TransformerMixin, BaseEstimator):
    """Substitui cada valor nominal pelo vetor P(classe | valor) (supervisionado).

    Ajustado só nos dados de treino do fold (usado dentro de Pipeline). Com
    ``scale=0.5``, a distância de Manhattan entre dois vetores é o VDM (q=1)
    normalizado em [0, 1] por atributo, que é o que o KNN usa. Valores
    ausentes do treino recebem a distribuição a priori das classes.
    """

    def __init__(self, scale: float = 0.5):
        self.scale = scale

    def fit(self, X, y):
        frame = pd.DataFrame(np.asarray(X, dtype=float))
        target = np.asarray(y)
        self.columns_ = list(frame.columns)
        self.tables_ = build_vdm_tables(frame, target, self.columns_)
        classes, counts = np.unique(target, return_counts=True)
        self.prior_ = counts / counts.sum()
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        parts = []
        for i, col in enumerate(self.columns_):
            emb = self.tables_[col].reindex(values[:, i]).to_numpy(dtype=float).copy()
            unseen = np.isnan(emb).any(axis=1)
            emb[unseen] = self.prior_
            parts.append(emb * self.scale)
        return np.hstack(parts)
