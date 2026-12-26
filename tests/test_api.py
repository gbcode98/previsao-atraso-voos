from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import httpx
import pandas as pd
import pytest
from conftest import previsao_sintetica
from fastapi.testclient import TestClient

from voos import api as modulo
from voos import avaliacao, cli, config, fontes, monitoramento, tamanho
from voos.previsao import DIAS_COM_PREVISAO, GRUPOS, SEM_TEMPO, Previsor, hoje


@pytest.fixture(scope="module")
def modelos(dados_prontos, tmp_path_factory):
    """Um modelo pequeno, numa pasta só deste arquivo."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(config, "MODELOS", tmp_path_factory.mktemp("modelos"))
        m.setattr(avaliacao, "FIM_TREINO_AJUSTE", "2024-06")
        m.setattr(avaliacao, "VALIDACAO", ("2024-07", "2024-08"))
        m.setattr(avaliacao, "OPCOES", {"pequeno": {"num_leaves": 7}})
        m.setattr(monitoramento, "PRIMEIRO_MES", "2024-10")
        for comando in ("ajustar", "treinar"):
            cli.main([comando])
        yield config.MODELOS


@pytest.fixture
def consultas(monkeypatch):
    """Troca o Open-Meteo por dados sintéticos e anota cada consulta."""
    feitas = []

    def previsao(*pedido):
        feitas.append(pedido)
        return previsao_sintetica(*pedido)

    monkeypatch.setattr(fontes, "previsao_do_tempo", previsao)
    modulo._clima_guardado.cache_clear()
    return feitas


@pytest.fixture
def cliente(modelos, consultas):
    with TestClient(modulo.app) as c:
        yield c


def _pedido(**mudancas) -> dict:
    voo = {"empresa": "GLO", "origem": "SBGR", "destino": "SBFL"}
    return {**voo, "partida": f"{hoje() + timedelta(days=2)}T21:15:00", **mudancas}


def test_saude(cliente):
    resposta = cliente.get("/saude")
    assert resposta.status_code == 200
    assert resposta.json() == {
        "situacao": "ok",
        "dados_ate": "2024-10",
        "modelo_ate": "2024-10",
    }


def test_previsao_e_a_mesma_do_codigo(cliente, modelos):
    corpo = cliente.post("/previsoes", json=_pedido(usar_previsao_do_tempo=False)).json()
    partida = pd.Timestamp(_pedido()["partida"]).to_pydatetime()
    direto = Previsor(modelos).prever("GLO", "SBGR", "SBFL", [partida]).iloc[0]
    assert corpo["risco"] == pytest.approx(direto["risco"], abs=1e-4)
    esperado = {nome: pytest.approx(direto[nome], abs=1e-4) for nome in tamanho.LIMITES}
    assert corpo["se_atrasar"] == esperado
    assert corpo["usou_previsao_do_tempo"] is False
    grupos = {m["grupo"] for m in corpo["motivos"]}
    assert grupos == {g for g in GRUPOS if not g.startswith("Tempo")} | {SEM_TEMPO}
    pesos = [max(m["fator"], 1 / m["fator"]) for m in corpo["motivos"]]
    assert pesos == sorted(pesos, reverse=True)


def test_tempo_e_consultado_uma_vez_por_rota(cliente, consultas):
    """Um pedido só, que serve também para os outros dias e para a volta."""
    assert cliente.post("/previsoes", json=_pedido()).json()["usou_previsao_do_tempo"] is True
    [(locais, inicio, fim)] = consultas
    # Florianópolis e os três de São Paulo.
    assert [sigla for sigla, *_ in locais] == ["SBFL", "SBGR", "SBKP", "SBSP"]
    assert (inicio, fim) == (
        hoje() - timedelta(days=1),
        hoje() + timedelta(days=DIAS_COM_PREVISAO + 1),
    )
    outro_dia = _pedido(partida=f"{hoje() + timedelta(days=5)}T21:15:00")
    volta = _pedido(origem="SBFL", destino="SBGR")
    for pedido in (_pedido(), outro_dia, volta):
        assert cliente.post("/previsoes", json=pedido).json()["usou_previsao_do_tempo"] is True
    assert len(consultas) == 1


@pytest.mark.parametrize("erro", [RuntimeError("no limite"), httpx.ConnectTimeout("lento")])
def test_sem_o_servico_de_tempo_a_api_responde(cliente, monkeypatch, erro):
    def falhar(*_):
        raise erro

    monkeypatch.setattr(fontes, "previsao_do_tempo", falhar)
    resposta = cliente.post("/previsoes", json=_pedido())
    assert resposta.status_code == 200
    assert resposta.json()["usou_previsao_do_tempo"] is False


@pytest.mark.parametrize("dias", [DIAS_COM_PREVISAO + 1, 60])
def test_voo_distante_nao_usa_o_tempo(cliente, consultas, dias):
    longe = _pedido(partida=f"{hoje() + timedelta(days=dias)}T10:00:00")
    assert cliente.post("/previsoes", json=longe).json()["usou_previsao_do_tempo"] is False
    assert not consultas


@pytest.mark.parametrize(
    ("mudanca", "codigo"),
    [
        ({"empresa": "TAM"}, 404),
        ({"destino": "SBXX"}, 404),
        ({"empresa": "gol"}, 422),
        ({"origem": "x' or 1=1 --"}, 422),
        ({"partida": "2020-01-01T10:00:00"}, 422),
        ({"partida": f"{hoje() + timedelta(days=400)}T10:00:00"}, 422),
        ({"partida": f"{hoje() + timedelta(days=2)}T10:00:00-03:00"}, 422),
        ({"partida": "amanhã"}, 422),
    ],
    ids=["rota", "aeroporto", "sigla", "texto estranho", "passado", "longe", "com fuso", "data"],
)
def test_pedidos_recusados(cliente, mudanca, codigo):
    resposta = cliente.post("/previsoes", json=_pedido(**mudanca))
    assert resposta.status_code == codigo
    assert resposta.json()["detail"]


def test_rotas(cliente):
    todas = cliente.get("/rotas").json()
    assert len(todas) == 40  # Duas empresas nos vinte pares de aeroportos.
    filtradas = cliente.get("/rotas", params={"empresa": "AZU", "origem": "SBEG"}).json()
    assert {(r["nome_empresa"], r["origem"]) for r in filtradas} == {("Azul", "SBEG")}
    assert len(filtradas) == 4


def test_pedidos_ao_mesmo_tempo_nao_se_misturam(cliente):
    pedidos = [
        _pedido(partida=f"{hoje() + timedelta(days=2)}T{hora:02d}:15:00", empresa=empresa)
        for hora in (7, 12, 18, 21)
        for empresa in ("GLO", "AZU")
    ] * 4

    def risco(pedido: dict) -> float:
        return cliente.post("/previsoes", json=pedido).raise_for_status().json()["risco"]

    um_por_vez = [risco(p) for p in pedidos]
    with ThreadPoolExecutor(8) as fila:
        juntos = list(fila.map(risco, pedidos))
    assert juntos == um_por_vez
    assert len(set(um_por_vez)) > 2


def test_exemplo_da_documentacao_funciona(cliente):
    esquema = cliente.get("/openapi.json").json()["components"]["schemas"]["Pedido"]
    exemplo = esquema["examples"][0]
    # A rota do exemplo é real; nos dados sintéticos ela também existe.
    assert cliente.post("/previsoes", json=exemplo).status_code == 200
