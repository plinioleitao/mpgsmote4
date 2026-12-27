from __future__ import annotations

import logging
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from mpg.vdm import VDMEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

CLASSIFIERS = ["LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "XGB", "CAT"]


class CatBoostAdapter(ClassifierMixin, BaseEstimator):
    """Adaptador para compatibilidade com versões recentes do scikit-learn."""
    def __init__(self, iterations=250, depth=6, learning_rate=0.05,
                 random_state=42):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("Instale catboost para executar o classificador CAT.") from exc
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, depth=self.depth,
            learning_rate=self.learning_rate, verbose=False,
            random_seed=self.random_state, allow_writing_files=False,
        )
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X).reshape(-1).astype(int)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def _base_estimator(name: str, random_state: int):
    if name == "LR":
        return LogisticRegression(max_iter=3000, class_weight="balanced")
    if name == "SGD":
        return SGDClassifier(loss="hinge", max_iter=3000, tol=1e-3,
                             class_weight="balanced", random_state=random_state)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, weights="uniform")
    if name == "SVM":
        return LinearSVC(class_weight="balanced", max_iter=10000,
                         random_state=random_state)
    if name == "DT":
        return DecisionTreeClassifier(random_state=random_state,
                                      class_weight="balanced")
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                      random_state=random_state,
                                      class_weight="balanced")
    if name == "ET":
        return ExtraTreesClassifier(n_estimators=300, n_jobs=-1,
                                    random_state=random_state,
                                    class_weight="balanced")
    if name == "XGB":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Instale xgboost para executar o classificador XGB.") from exc
        return XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9,
                             eval_metric="logloss", random_state=random_state,
                             n_jobs=-1)
    if name == "CAT":
        try:
            import catboost  # noqa: F401
        except ImportError as exc:
            raise ImportError("Instale catboost para executar o classificador CAT.") from exc
        return CatBoostAdapter(random_state=random_state)
    raise ValueError(f"Classificador não reconhecido: {name}")


def build_classifier(name: str, scenario: str, random_state: int, n_features: int,
                     feature_types: list[str] | None = None):
    """Cria o estimador. No cenário ordinal, recebe features já padronizadas no fold.

    Atributos nominais: o KNN (único modelo baseado em distância) usa VDM, via
    VDMEncoder ajustado no treino do fold + distância de Manhattan. Os demais
    recebem One-Hot; LR/SGD/LinearSVC recebem também padronização dos indicadores.
    """
    name = name.upper()
    if name not in CLASSIFIERS:
        raise ValueError(f"Classificador não reconhecido: {name}")
    estimator = _base_estimator(name, random_state)

    if scenario == "ordinal":
        if name == "KNN":
            estimator.set_params(metric="euclidean")
        return estimator
    if scenario == "misto":
        # Numéricos/ordinais: padronização. Nominais: One-Hot. Ajustados no fold.
        if feature_types is None or len(feature_types) != n_features:
            raise ValueError("O cenário misto exige o tipo de cada atributo.")
        cont = [i for i, t in enumerate(feature_types) if t in ("numerico", "ordinal")]
        nom = [i for i, t in enumerate(feature_types) if t == "nominal"]
        parts = []
        if cont:
            parts.append(("continuous", StandardScaler(), cont))
        if nom:
            parts.append(("categorical", OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, dtype=float), nom))
        if name == "KNN":
            # VDM nos nominais (normalizado em [0, 1]) + min-max nos numéricos/ordinais.
            estimator.set_params(metric="manhattan")
            knn_parts = []
            if cont:
                knn_parts.append(("continuous", MinMaxScaler(), cont))
            if nom:
                knn_parts.append(("vdm", VDMEncoder(), nom))
            return Pipeline([("encoding", ColumnTransformer(
                knn_parts, remainder="drop", sparse_threshold=0.0)),
                ("model", estimator)])
        steps = [("encoding", ColumnTransformer(
            parts, remainder="drop", sparse_threshold=0.0))]
        if name in {"LR", "SGD", "SVM"}:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        return Pipeline(steps)
    if scenario != "nominal":
        raise ValueError("scenario deve ser 'ordinal', 'nominal' ou 'misto'.")

    if name == "KNN":
        estimator.set_params(metric="manhattan")
        return Pipeline([("vdm", VDMEncoder()), ("model", estimator)])

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                             dtype=float)
    steps = [("encoding", ColumnTransformer(
        [("categorical", encoder, list(range(n_features)))],
        remainder="drop", sparse_threshold=0.0))]
    if name in {"LR", "SGD", "SVM"}:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def get_positive_scores(model, X):
    """Obtém escore contínuo orientado à classe positiva 1."""
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Classe positiva 1 ausente em classes_: {classes}")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        return probabilities[:, classes.index(1)]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        if len(classes) == 2 and classes.index(1) == 0:
            scores = -scores
        return scores
    raise TypeError(f"{type(model).__name__} não fornece predict_proba nem decision_function.")
