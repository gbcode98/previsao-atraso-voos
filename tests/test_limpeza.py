import pandas as pd
import pytest
from conftest import AERODROMOS, gravar_vra, linha_vra

from voos import limpeza


@pytest.fixture
def limpar(tmp_path):
    def _limpar(linhas: list[str], mes: str = "2024-01") -> tuple[pd.DataFrame, dict]:
        gravar_vra(tmp_path / "vra", mes, linhas)
        aerodromos = tmp_path / "aerodromos.csv"
        aerodromos.write_text(AERODROMOS, encoding="latin-1")
        con = limpeza.conectar()
        limpeza.carregar_aerodromos(con, aerodromos)
        contagem = limpeza.preparar_voos(con, tmp_path / "vra", tmp_path / "voos.parquet")
        return pd.read_parquet(tmp_path / "voos.parquet"), contagem

    return _limpar


@pytest.mark.parametrize(("minutos", "atrasou"), [(-10, 0), (0, 0), (30, 0), (31, 1), (300, 1)])
def test_atraso_e_acima_de_30_minutos_como_na_anac(limpar, minutos, atrasou):
    voos, _ = limpar([linha_vra(atraso=minutos)])
    assert voos["atraso_min"].tolist() == [minutos]
    assert voos["atrasou"].tolist() == [atrasou]


@pytest.mark.parametrize(
    "fora",
    [
        {"atraso": None},
        {"tipo": "I"},
        {"assentos": 0},
        {"destino": "KMIA"},
        {"atraso": 2000},
        {"atraso": -500},
        {"partida": "2024-02-01T00:10"},
    ],
    ids=["cancelado", "internacional", "carga", "sem cadastro", "erro+", "erro-", "outro mês"],
)
def test_o_que_fica_de_fora(limpar, fora):
    voos, _ = limpar([linha_vra(numero="1"), linha_vra(numero="2", **fora)])
    assert voos["numero"].tolist() == ["1"]


def test_voo_repetido_entra_uma_vez(limpar):
    voos, contagem = limpar([linha_vra(), linha_vra()])
    assert len(voos) == 1
    assert contagem["linhas no VRA"] == 2
    assert contagem["voos usados"] == 1


def test_fuso_da_origem(limpar):
    voos, _ = limpar([linha_vra(origem="SBEG", numero="1"), linha_vra(numero="2")])
    assert voos.set_index("origem")["origem_fuso"].to_dict() == {"SBEG": -1, "SBGR": 0}
