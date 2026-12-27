import numpy as np
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from mpg.classifiers import build_classifier, CLASSIFIERS, get_positive_scores


def test_nine_classifier_set_and_linear_svc():
    assert CLASSIFIERS == ["LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "XGB", "CAT"]
    model = build_classifier("SVM", "ordinal", 7, 3)
    assert isinstance(model, LinearSVC)


def test_nominal_knn_uses_vdm():
    from sklearn.pipeline import Pipeline
    from mpg.vdm import VDMEncoder
    model = build_classifier("KNN", "nominal", 7, 2)
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["vdm"], VDMEncoder)
    knn = model.named_steps["model"]
    assert isinstance(knn, KNeighborsClassifier)
    assert knn.get_params()["metric"] == "manhattan"  # Manhattan sobre P(classe|valor) = VDM q=1


def test_score_extraction_linear_svc():
    X = np.array([[0., 0.], [0.1, 0.], [1., 1.], [0.9, 1.]])
    y = np.array([0, 0, 1, 1])
    model = build_classifier("SVM", "ordinal", 7, 2).fit(X, y)
    scores = get_positive_scores(model, X)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()


def test_all_nine_classifiers_fit_and_return_scores_in_both_scenarios():
    X_ord = np.array([[0., 0.], [.2, .1], [.8, .9], [1., 1.], [.1, .2], [.9, .8]])
    X_nom = np.array([[0., 1.], [0., 2.], [1., 1.], [1., 2.], [0., 1.], [1., 2.]])
    y = np.array([0, 0, 1, 1, 0, 1])
    for scenario, X in [("ordinal", X_ord), ("nominal", X_nom)]:
        for name in CLASSIFIERS:
            model = build_classifier(name, scenario, 19, X.shape[1])
            model.fit(X, y)
            assert model.predict(X).shape == (len(y),)
            scores = get_positive_scores(model, X)
            assert scores.shape == (len(y),)
            assert np.isfinite(scores).all()
