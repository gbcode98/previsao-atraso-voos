"""Desenha cada gráfico de verdade: o Altair aceita especificações que o navegador não desenha."""

import pandas as pd
import pytest

from voos.painel import graficos

HORAS = pd.DataFrame(
    {"hora": ["07:00", "12:00", "18:00"], "risco": [0.05, 0.1, 0.2], "escolhida": [0, 1, 0]}
).astype({"escolhida": bool})
FATORES = pd.DataFrame(
    {"grupo": ["Rota", "Horário"], "fator": [1.5, 0.8], "texto": ["1,50×", "0,80×"]}
)
FAIXAS = pd.DataFrame({"previsto": [0.03, 0.1], "real": [0.04, 0.09], "voos": [100, 100]})
MESES = pd.DataFrame(
    {
        "mes": ["05/26", "05/26", "06/26", "06/26"],
        "serie": ["Modelo", "Consulta ao histórico"] * 2,
        "valor": [0.68, 0.63, 0.7, 0.64],
    }
)


TAXAS = pd.DataFrame(
    {
        "mes": ["09/26", "09/26", "10/26", "10/26"],
        "serie": ["Previsto", "Observado"] * 2,
        "taxa": [0.08, 0.1, 0.09, 0.08],
    }
)
VANTAGENS = pd.DataFrame({"mes": ["09/26", "10/26"], "vantagem": [0.04, -0.02]})


@pytest.mark.parametrize(
    ("grafico", "textos"),
    [
        (lambda: graficos.risco_por_hora(HORAS, 0.08), ["07:00", "18:00", "10%"]),
        (lambda: graficos.motivos(FATORES), ["Rota", "Horário", "1,50×", "0,80×"]),
        (lambda: graficos.motivos(FATORES.head(1)), ["Rota", "1,50×"]),
        (lambda: graficos.calibracao(FAIXAS), ["Risco previsto", "10%"]),
        (lambda: graficos.calibracao(FAIXAS, "Previu", "Passou", 260), ["Previu", "Passou"]),
        (lambda: graficos.por_mes(MESES), ["Modelo", "05/26", "0,70"]),
        (lambda: graficos.previsto_e_real(TAXAS), ["Previsto", "Observado", "10/26"]),
        (lambda: graficos.vantagem(VANTAGENS), ["09/26", "+4%", "0%"]),
    ],
    ids=[
        "risco por hora",
        "motivos",
        "só um motivo",
        "calibração",
        "calibração com outros eixos",
        "por mês",
        "previsto e real",
        "vantagem",
    ],
)
def test_grafico_desenha(tmp_path, grafico, textos):
    arquivo = tmp_path / "grafico.svg"
    grafico().properties(width=600).save(arquivo)
    svg = arquivo.read_text(encoding="utf-8")
    for texto in textos:
        assert f">{texto}<" in svg
