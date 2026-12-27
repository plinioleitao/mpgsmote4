from __future__ import annotations

import logging
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from mpg.classifiers import build_classifier, get_positive_scores
from mpg.metrics import calculate_metrics, CLASS_METRICS, SCORE_METRICS
from mpg.resampling import apply_strategy


def run_configuration(df, features, config, scenario, feature_types=None):
    X = df[features].copy()
    types_list = ([feature_types[f] for f in features]
                  if scenario == "misto" and feature_types else None)
    if scenario == "misto" and types_list is None:
        raise ValueError("O cenário 'misto' exige feature_types (tipos dos atributos).")
    y = df["target"].astype(int).copy()
    n_splits = int(config["validation"]["n_splits"])
    if int(y.value_counts().min()) < n_splits:
        raise ValueError("A classe minoritária tem menos registros que n_splits.")

    shuffle = bool(config["validation"].get("shuffle", True))
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=int(config["random_state"]) if shuffle else None,
    )
    # Materializa os índices uma única vez. Todas as estratégias e classificadores
    # usam exatamente as mesmas partições externas.
    split_indices = list(cv.split(X, y))
    folds, summaries = [], []

    for strategy in config["strategies"][scenario]:
        logging.info("Cenário=%s | Estratégia=%s", scenario, strategy)
        rows_by_classifier = {name: [] for name in config["classifiers"]}

        for fold, (train_idx, test_idx) in enumerate(split_indices, start=1):
            X_train = X.iloc[train_idx].copy()
            y_train = y.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()
            y_test = y.iloc[test_idx].copy()
            seed = int(config["random_state"]) + fold

            # O pré-processamento e a reamostragem são feitos uma única vez por
            # estratégia/fold. Todos os classificadores recebem os mesmos dados.
            if scenario == "ordinal":
                scaler = StandardScaler().fit(X_train)
                X_train_scaled = pd.DataFrame(
                    scaler.transform(X_train), columns=features, index=X_train.index
                )
                X_test_model = pd.DataFrame(
                    scaler.transform(X_test), columns=features, index=X_test.index
                )
                if strategy == "mpg_smote":
                    X_res, y_res, res_info = apply_strategy(
                        X_train, y_train, strategy, scenario, seed,
                        config["mpg"], distance_scaler=scaler
                    )
                    X_res = pd.DataFrame(scaler.transform(X_res), columns=features)
                else:
                    X_res, y_res, res_info = apply_strategy(
                        X_train_scaled, y_train, strategy, scenario, seed,
                        config["mpg"]
                    )
            else:
                X_test_model = X_test
                extra = {"feature_types": feature_types} if scenario == "misto" else {}
                X_res, y_res, res_info = apply_strategy(
                    X_train, y_train, strategy, scenario, seed, config["mpg"], **extra
                )

            for clf_name in config["classifiers"]:
                logging.info(
                    "Cenário=%s | Estratégia=%s | Classificador=%s | Fold=%d/%d",
                    scenario, strategy, clf_name, fold, n_splits
                )
                model = build_classifier(
                    clf_name, scenario, seed, n_features=len(features),
                    feature_types=types_list,
                )
                model.fit(X_res, y_res)
                predictions = model.predict(X_test_model)
                scores = get_positive_scores(model, X_test_model)
                metrics = calculate_metrics(y_test, predictions, scores)
                row = {
                    "configuracao": config["id_configuracao"],
                    "cenario": scenario,
                    "estrategia": strategy,
                    "classificador": clf_name,
                    "fold": fold,
                    **metrics,
                    **res_info,
                }
                folds.append(row)
                rows_by_classifier[clf_name].append(row)

        for clf_name in config["classifiers"]:
            clf_folds = rows_by_classifier[clf_name]
            summary = {
                "configuracao": config["id_configuracao"],
                "cenario": scenario,
                "estrategia": strategy,
                "classificador": clf_name,
                "folds_executados": len(clf_folds),
            }
            for metric in CLASS_METRICS + SCORE_METRICS:
                values = np.asarray([r[metric] for r in clf_folds], dtype=float)
                summary[f"{metric}_media"] = float(np.nanmean(values))
                summary[f"{metric}_dp"] = (
                    float(np.nanstd(values, ddof=1))
                    if np.isfinite(values).sum() > 1 else 0.0
                )
                # Melhor fold: todas as métricas são do tipo "quanto maior, melhor".
                summary[f"{metric}_best"] = (
                    float(np.nanmax(values)) if np.isfinite(values).any() else float("nan")
                )
            summaries.append(summary)

    return folds, summaries
