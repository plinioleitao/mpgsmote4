from __future__ import annotations

import importlib.util
from pathlib import Path

from mpg.classifiers import CLASSIFIERS


def load_config(path: Path) -> dict:
    """Carrega um arquivo .py confiável que define CONFIG."""
    spec = importlib.util.spec_from_file_location("mpg_user_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "CONFIG"):
        raise AttributeError(f"{path.name} deve definir CONFIG.")
    return module.CONFIG


def validate_config(c: dict) -> None:
    required = {
        "id_configuracao", "scenarios", "strategies", "classifiers",
        "mpg", "validation", "random_state"
    }
    missing = required - set(c)
    if missing:
        raise ValueError(f"Chaves ausentes na configuração: {sorted(missing)}")
    if not c["scenarios"] or any(x not in {"ordinal", "nominal", "misto"} for x in c["scenarios"]):
        raise ValueError("scenarios deve conter 'ordinal', 'nominal' e/ou 'misto'.")
    valid = {
        "ordinal": {"original", "smote", "borderline_smote", "kmeans_smote", "mpg_smote"},
        "nominal": {"original", "smoten", "mpg_smoten"},
        "misto": {"original", "smotenc", "mpg_smotenc"},
    }
    for scenario in c["scenarios"]:
        bad = set(c["strategies"].get(scenario, [])) - valid[scenario]
        if bad:
            raise ValueError(f"Estratégias inválidas para {scenario}: {sorted(bad)}")
        if not c["strategies"].get(scenario):
            raise ValueError(f"Nenhuma estratégia definida para {scenario}.")
    p = c["mpg"]
    if not 0 <= p["alpha"] <= 1:
        raise ValueError("alpha deve estar entre 0 e 1.")
    if p["gamma_V"] > p["gamma_A"]:
        raise ValueError("gamma_V deve ser menor ou igual a gamma_A.")
    if p["K"] < 1 or p["k_neighbors"] < 1:
        raise ValueError("K e k_neighbors devem ser positivos.")
    if p["peso_verde"] < 0 or p["peso_amarelo"] < 0:
        raise ValueError("Pesos não podem ser negativos.")
    if p["peso_verde"] + p["peso_amarelo"] <= 0:
        raise ValueError("Pelo menos um peso deve ser positivo.")
    if not 0 <= p["percentil_p"] <= 100:
        raise ValueError("percentil_p deve estar entre 0 e 100.")
    if p["rho"] < 0 or p["beta"] < 1:
        raise ValueError("rho deve ser >= 0 e beta >= 1.")
    if int(p.get("vdm_q", 1)) not in (1, 2):
        raise ValueError("vdm_q deve ser 1 ou 2.")
    if str(p.get("distancia_categorica", "vdm")).lower() != "vdm":
        raise ValueError(
            "Atributos nominais usam sempre VDM; 'distancia_categorica' só aceita 'vdm'."
        )
    if not float(p.get("peso_nominal", 1.0)) > 0:
        raise ValueError("peso_nominal deve ser maior que zero.")
    if not 0 < float(p.get("kmeans_smote_threshold", 0.1)) <= 1:
        raise ValueError("kmeans_smote_threshold deve estar em (0, 1].")
    if c["validation"]["n_splits"] < 2:
        raise ValueError("n_splits deve ser >= 2.")
    if not c["classifiers"]:
        raise ValueError("A lista de classificadores não pode estar vazia.")
    unknown = set(c["classifiers"]) - set(CLASSIFIERS)
    if unknown:
        raise ValueError(f"Classificadores não suportados: {sorted(unknown)}")
