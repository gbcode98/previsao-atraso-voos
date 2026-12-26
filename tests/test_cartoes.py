"""Os pedaços do painel em HTML e as contas que aparecem neles."""

import re
from datetime import date, time
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pytest

from voos.painel import cartoes
from voos.painel.cores import CLARO, ESCURO, variaveis_css
from voos.previsao import SIGLAS, nivel, sem_o_fator

VOO = {
    "empresa": "Gol",
    "origem": ("FLN", "Florianópolis"),
    "destino": ("GRU", "São Paulo, Guarulhos"),
    "dia": date(2026, 12, 27),
    "hora": time(18, 30),
    "media": 0.08,
}


def test_bilhete_mostra_o_voo_e_o_risco():
    html = cartoes.bilhete(**VOO, risco=0.124, nivel="alto")
    for texto in ("FLN", "GRU", "dom. 27/12/2026", "18:30", "12%", "Risco alto", "1,6×", "(8%)"):
        assert texto in html
    assert "<strong>12</strong> atrasam" in html


@pytest.mark.parametrize(
    ("risco", "atrasam"), [(0.002, 1), (0.014, 1), (0.126, 13), (0.515, 52)], ids=str
)
def test_avioes_pintados_sao_os_que_atrasam(risco, atrasam):
    assert cartoes.em_cada_100(risco) == atrasam
    desenho = unquote(cartoes.avioes(atrasam, ESCURO))
    assert desenho.count(ESCURO.vermelho) == atrasam
    assert desenho.count(ESCURO.apagado) == 100 - atrasam


def test_nome_estranho_nao_vira_html():
    html = cartoes.bilhete(**{**VOO, "origem": ("<b>", "<script>")}, risco=0.1, nivel="médio")
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_motivos_dizem_o_risco_sem_cada_um():
    html = cartoes.motivos([("Rota", 0.12, 0.09), ("Horário", 0.12, 0.15)])
    assert "aumenta o risco: sem isso, seria 9%" in html
    assert "diminui o risco: sem isso, seria 15%" in html
    assert "Nada pesou muito" in cartoes.motivos([])


@pytest.mark.parametrize(
    ("risco", "palavra"),
    [(0.0639, "baixo"), (0.064, "médio"), (0.1199, "médio"), (0.12, "alto")],
    ids=str,
)
def test_nivel_do_risco(risco, palavra):
    assert nivel(risco, 0.08) == palavra
    assert palavra in cartoes.SINAIS


def test_sem_o_fator_desfaz_a_multiplicacao():
    """O fator multiplica a razão entre a chance de atrasar e a de não atrasar."""
    sem = sem_o_fator(0.2, 2)
    assert 2 * sem / (1 - sem) == pytest.approx(0.2 / 0.8)
    assert sem_o_fator(0.2, 1) == pytest.approx(0.2)


def test_siglas_da_passagem():
    siglas = pd.read_csv(SIGLAS, index_col="icao")["iata"]
    assert siglas[["SBGR", "SBSP", "SBGL", "SBFL"]].tolist() == ["GRU", "CGH", "GIG", "FLN"]
    assert siglas.is_unique and siglas.index.is_unique
    assert siglas.str.fullmatch("[A-Z]{3}").all()


def test_estilo_so_usa_cores_que_existem():
    estilo = Path(cartoes.__file__).with_name("estilo.css").read_text(encoding="utf-8")
    usadas = set(re.findall(r"var\((--[\w-]+)\)", estilo))
    for cores in (CLARO, ESCURO):
        assert usadas <= set(re.findall(r"(--[\w-]+):", variaveis_css(cores)))


def _opcoes(horas: int = 2, com_tempo: tuple[bool, ...] = (True, False)) -> pd.DataFrame:
    linhas = [
        {
            "dia": date(2026, 12, 27 + i),
            "hora": time(6 + h),
            "risco": 0.05 * (1 + h + i),
            "com_tempo": c,
        }
        for i, c in enumerate(com_tempo)
        for h in range(horas)
    ]
    return pd.DataFrame(linhas)


def test_calendario_marca_o_voo_e_o_menor_risco():
    html = cartoes.calendario(_opcoes(), (date(2026, 12, 28), time(7)), media=0.05)
    assert "dom. 27/12" in html and "seg. 28/12" in html
    assert '<td class="melhor" style="--p:0.27">5%</td>' in html
    # A cor para no triplo da média: daí em diante o texto deixaria de ser legível.
    assert '<td class="escolhido" style="--p:0.80">15%</td>' in html
    assert html.count("Daqui em diante") == 1
    assert "o voo escolhido" in html and "deslize" not in html


def test_calendario_sem_o_voo_e_com_muitas_horas():
    html = cartoes.calendario(_opcoes(12, (False, False)), (date(2027, 1, 9), time(7)), 0.05)
    assert "o voo escolhido" not in html and "Daqui em diante" not in html
    assert "deslize para ver todas as horas" in html
