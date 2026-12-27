from pathlib import Path

import pytest

from mpg.config import load_config, validate_config

EXPECTED = {
    "ordinal": {"original", "smote", "borderline_smote", "kmeans_smote", "mpg_smote"},
    "nominal": {"original", "smoten", "mpg_smoten"},
    "misto": {"original", "smotenc", "mpg_smotenc"},
}


def test_configuracoes_de_todos_os_cenarios_validas():
    root = Path(__file__).parents[1]
    for scenario, expected in EXPECTED.items():
        files = sorted((root / "parametros" / scenario).glob("*.py"))
        assert files, scenario
        for path in files:
            config = load_config(path)
            validate_config(config)
            assert config["scenarios"] == [scenario]
            assert set(config["strategies"][scenario]) == expected
            assert config["id_configuracao"].endswith(scenario)


def test_estrategia_invalida_para_o_cenario():
    root = Path(__file__).parents[1]
    config = load_config(root / "parametros" / "nominal" / "param_01_referencia.py")
    config["strategies"]["nominal"] = ["original", "borderline_smote"]
    with pytest.raises(ValueError):
        validate_config(config)


def test_listas_apontam_para_arquivos_existentes():
    root = Path(__file__).parents[1]
    for lista in (root / "listas").glob("*/*.txt"):
        for line in lista.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                assert (lista.parent / line.strip()).exists(), (lista, line)
