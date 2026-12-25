import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from voos import avaliacao, modelo, monitoramento


def _metricas(log_loss: float = 0.25, prevista: float = 0.08, real: float = 0.08) -> dict:
    return {"log_loss": log_loss, "taxa_prevista": prevista, "taxa_real": real, "roc_auc": 0.65}


@pytest.mark.parametrize(
    ("medida", "motivos"),
    [
        (_metricas(), []),
        (_metricas(log_loss=0.27), ["Errou mais do que a consulta"]),
        (_metricas(prevista=0.111), []),
        (
            _metricas(prevista=0.115),
            ["Exagerou o risco: previu 11,5% de atrasos e aconteceram 8,0%"],
        ),
        (_metricas(prevista=0.058), []),
        (_metricas(prevista=0.055), ["Subestimou o risco"]),
        (_metricas(log_loss=0.27, prevista=0.2), ["Errou mais", "Exagerou"]),
    ],
)
def test_alertas(medida, motivos):
    encontrados = monitoramento.alertas(medida, _metricas(log_loss=0.26))
    assert len(encontrados) == len(motivos)
    for encontrado, motivo in zip(encontrados, motivos, strict=True):
        assert encontrado.startswith(motivo)


def test_medir_um_mes(dados_prontos):
    mes = avaliacao.recorte(dados_prontos, "2024-09", "2024-09")
    certo = monitoramento.medir(mes, np.where(mes["atrasou"] == 1, 0.9, 0.05), "publicado")
    assert (certo["mes"], certo["voos"], certo["origem"]) == ("2024-09", len(mes), "publicado")
    assert certo["modelo"]["roc_auc"] == 1
    errado = monitoramento.medir(mes, np.full(len(mes), 0.9), "publicado")
    assert len(errado["alertas"]) == 2
    assert errado["alertas"][0] in monitoramento.texto(errado)
    assert "Sem alertas" in monitoramento.texto({**certo, "alertas": []})


def test_reconstruir_nao_treina_com_o_que_nao_estava_publicado(dados_prontos, monkeypatch):
    vistos = []

    def espiao(voos, parametros, arvores):
        vistos.append(str(voos["mes"].max())[:7])
        return modelo.treinar(voos, parametros, arvores)

    monkeypatch.setattr(monitoramento, "treinar", espiao)
    monkeypatch.setattr(monitoramento, "PRIMEIRO_MES", "2024-08")
    registros = monitoramento.reconstruir(dados_prontos, {"num_leaves": 7}, 5)
    assert [r["mes"] for r in registros] == ["2024-08", "2024-09", "2024-10"]
    assert sorted(vistos) == ["2024-06", "2024-07", "2024-08"]


def test_mes_medido_de_novo_substitui_o_anterior():
    antigos = [{"mes": "2026-09", "v": 1}, {"mes": "2026-10", "v": 1}]
    juntos = monitoramento.atualizar(
        antigos, [{"mes": "2026-11", "v": 2}, {"mes": "2026-10", "v": 2}]
    )
    assert [(r["mes"], r["v"]) for r in juntos] == [("2026-09", 1), ("2026-10", 2), ("2026-11", 2)]


def test_meses_publicados_batem_com_o_teste_do_modelo():
    """O acompanhamento e a avaliação que estão no repositório contam a mesma história."""
    pasta = Path(__file__).resolve().parents[1] / "modelos"
    meses = json.loads((pasta / "monitoramento.json").read_text(encoding="utf-8"))["meses"]
    assert [m["mes"] for m in meses] == [
        str(m) for m in pd.period_range(meses[0]["mes"], meses[-1]["mes"], freq="M")
    ]
    reconstruidos = {m["mes"]: m for m in meses if m["origem"] == "reconstruido"}
    teste = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))["por_mes"]
    for mes, valores in teste.items():
        if mes in reconstruidos:
            esperado = valores["modelo"]["roc_auc"]
            assert reconstruidos[mes]["modelo"]["roc_auc"] == pytest.approx(esperado, abs=1e-4)
