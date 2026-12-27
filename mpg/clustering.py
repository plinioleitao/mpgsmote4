"""Agrupamento da classe majoritária com dissimilaridade VDM nos atributos nominais.

Cenário nominal : K-Modes cuja dissimilaridade é o VDM (não o casamento/Hamming).
Cenário misto   : K-Prototypes. Atributos numéricos/ordinais usam média e distância
                  euclidiana quadrática no espaço padronizado; atributos nominais usam
                  moda e VDM.

Dissimilaridade de um objeto x a um protótipo p:

    d(x, p) = sum_{j cont.} ((x_j - p_j) / s_j)^2  +  sum_{j nominal} VDM_j(x_j, p_j)

com VDM_j(a, b) = (1/2) * sum_c |P(c | a) - P(c | b)|^q em [0, 1]. As
probabilidades P(classe | valor) são estimadas apenas no treino do fold.

O bloco nominal é multiplicado por ``nominal_weight`` (parâmetro ``peso_nominal``,
padrão 1.0): valores maiores dão mais importância aos nominais na formação dos
clusters; menores, aos numéricos/ordinais. Em cenário só nominal o peso não altera
os clusters (escala todas as distâncias por igual).
Tudo é vetorizado: cada atributo nominal vira uma tabela C x C de VDM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from mpg.vdm import NUMERIC_TYPES, build_vdm_tables

_BLOCK = 50_000


class VDMPrototypes:
    def __init__(self, n_clusters: int, types: list[str], X: pd.DataFrame, y,
                 q: int = 1, n_init: int = 10, max_iter: int = 300,
                 random_state: int = 0, nominal_weight: float = 1.0):
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.cont_idx = [i for i, t in enumerate(types) if t in NUMERIC_TYPES]
        self.nom_idx = [i for i, t in enumerate(types) if t == "nominal"]

        self.scaler_ = (StandardScaler().fit(X.iloc[:, self.cont_idx])
                        if self.cont_idx else None)
        self.categories_, self.dist_tables_ = [], []
        if self.nom_idx:
            cols = [X.columns[j] for j in self.nom_idx]
            tables = build_vdm_tables(X, y, cols)
            for col in cols:
                prob = tables[col]
                self.categories_.append(prob.index.to_numpy(dtype=float))
                p = prob.to_numpy(dtype=float)
                diff = np.abs(p[:, None, :] - p[None, :, :]) ** q
                # VDM em [0, 1], multiplicado pelo peso do bloco nominal
                self.dist_tables_.append(diff.sum(axis=2) / 2.0 * float(nominal_weight))

    # ---- codificação ----
    def _encode(self, values: np.ndarray):
        z = ((values[:, self.cont_idx] - self.scaler_.mean_) / self.scaler_.scale_
             if self.cont_idx else np.empty((len(values), 0)))
        # índice da categoria; valores ausentes do treino ficam na categoria mais próxima
        idx = [np.clip(np.searchsorted(cats, values[:, j]), 0, len(cats) - 1)
               for j, cats in zip(self.nom_idx, self.categories_)]
        return np.asarray(z, dtype=float), idx

    # ---- dissimilaridades ----
    def _to_prototypes(self, z, idx, mu, modes) -> np.ndarray:
        n, k = len(z), len(mu) if len(mu) else len(modes)
        d = np.zeros((n, k))
        if self.cont_idx:
            d += ((z[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
        for j, table in enumerate(self.dist_tables_):
            d += table[:, modes[:, j]][idx[j]]
        return d

    def _to_object(self, z, idx, i) -> np.ndarray:
        d = np.zeros(len(z))
        if self.cont_idx:
            d += ((z - z[i]) ** 2).sum(axis=1)
        for j, table in enumerate(self.dist_tables_):
            d += table[idx[j], idx[j][i]]
        return d

    # ---- ajuste ----
    def _seed(self, z, idx, rng):
        """Sementes por k-means++ usando a dissimilaridade mista."""
        n = len(z)
        chosen = [int(rng.integers(n))]
        nearest = self._to_object(z, idx, chosen[0])
        for _ in range(1, self.n_clusters):
            total = nearest.sum()
            nxt = int(rng.choice(n, p=nearest / total)) if total > 0 else int(rng.integers(n))
            chosen.append(nxt)
            nearest = np.minimum(nearest, self._to_object(z, idx, nxt))
        mu = z[chosen] if self.cont_idx else np.empty((len(chosen), 0))
        modes = (np.column_stack([ix[chosen] for ix in idx]) if idx
                 else np.empty((len(chosen), 0), dtype=np.int64))
        return mu, modes

    def _update(self, z, idx, labels, mu, modes, cost_per_object):
        k = self.n_clusters
        counts = np.bincount(labels, minlength=k)
        empty = np.flatnonzero(counts == 0)
        if len(empty):  # recoloca clusters vazios nos objetos mais mal representados
            far = np.argsort(-cost_per_object)[:len(empty)]
            for c, obj in zip(empty, far):
                labels = labels.copy()
                labels[obj] = c
            counts = np.bincount(labels, minlength=k)
        new_mu = mu.copy()
        for c in range(z.shape[1]):
            new_mu[:, c] = np.bincount(labels, weights=z[:, c], minlength=k) / np.maximum(counts, 1)
        new_modes = modes.copy()
        for j, table in enumerate(self.dist_tables_):
            size = table.shape[0]
            freq = np.bincount(labels * size + idx[j], minlength=k * size).reshape(k, size)
            new_modes[:, j] = freq.argmax(axis=1)
        return new_mu, new_modes

    def fit_predict(self, values: np.ndarray) -> np.ndarray:
        z, idx = self._encode(values)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            mu, modes = self._seed(z, idx, rng)
            labels = None
            for _ in range(self.max_iter):
                d = self._to_prototypes(z, idx, mu, modes)
                new_labels = d.argmin(axis=1)
                if labels is not None and np.array_equal(new_labels, labels):
                    break
                labels = new_labels
                own = d[np.arange(len(z)), labels]
                mu, modes = self._update(z, idx, labels, mu, modes, own)
            d = self._to_prototypes(z, idx, mu, modes)
            labels = d.argmin(axis=1)
            cost = float(d[np.arange(len(z)), labels].sum())
            if best is None or cost < best[0]:
                best = (cost, labels, mu, modes)
        self.cost_, labels, self.mu_, self.modes_ = best
        return labels

    def predict(self, values: np.ndarray) -> np.ndarray:
        out = np.empty(len(values), dtype=np.int64)
        for start in range(0, len(values), _BLOCK):
            z, idx = self._encode(values[start:start + _BLOCK])
            out[start:start + _BLOCK] = self._to_prototypes(
                z, idx, self.mu_, self.modes_).argmin(axis=1)
        return out
