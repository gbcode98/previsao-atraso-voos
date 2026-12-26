"""Do treino ao painel, com dados sintéticos: os mesmos comandos que uma pessoa usaria."""

import json
import re
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from conftest import clima_sintetico, previsao_sintetica, rodadas_sinteticas
from streamlit.testing.v1 import AppTest

from voos import (
    antecedencia,
    atributos,
    avaliacao,
    cli,
    config,
    fontes,
    modelo,
    monitoramento,
    previsao,
)
from voos.painel import recarga
from voos.previsao import DIAS_COM_PREVISAO, GRUPOS, SEM_TEMPO, Previsor, hoje


@pytest.fixture(scope="module")
def treinado(dados_prontos):
    """Roda ajustar, testar e treinar nos dados sintéticos."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(avaliacao, "FIM_TREINO_AJUSTE", "2024-06")
        m.setattr(avaliacao, "VALIDACAO", ("2024-07", "2024-08"))
        m.setattr(avaliacao, "TESTE", ("2024-09", "2024-10"))
        m.setattr(avaliacao, "OPCOES", {"pequeno": {"num_leaves": 7}})
        m.setattr(monitoramento, "PRIMEIRO_MES", "2024-08")
        # Nos dados sintéticos cada empresa só tem duas horas por rota.
        m.setattr(antecedencia, "ESCOLHAS", {"dia": (["hora"], 7), "hora": (["dia"], 2)})
        m.setattr(fontes, "baixar_rodadas", rodadas_sinteticas)
        for comando in ("ajustar", "testar", "treinar", "reconstruir", "antecedencia"):
            cli.main([comando])
    return Previsor()


def test_metricas_nos_extremos():
    real = np.array([0] * 90 + [1] * 10)
    perfeito = avaliacao.metricas(real, np.where(real == 1, 0.99, 0.01))
    assert perfeito["roc_auc"] == 1
    assert perfeito["acerto_top10"] == 1
    assert avaliacao.metricas(real, np.full(100, 0.1))["brier_skill"] == pytest.approx(0)


def test_intervalo_separa_o_bom_do_sorteio():
    sorteio = np.random.default_rng(0)
    real = sorteio.integers(0, 2, 4000)
    voos = pd.DataFrame(
        {
            "partida_prevista": pd.date_range("2024-01-01", periods=4000, freq="h"),
            "atrasou": real,
            "bom": real + sorteio.normal(0, 1, 4000),
            "igual": real + sorteio.normal(0, 1, 4000),
            "sorteio": sorteio.random(4000),
        }
    )
    faixas = avaliacao.intervalos_da_diferenca(voos, "bom", ["igual", "sorteio"], 50)
    assert faixas["sorteio"][0] > 0.1
    assert faixas["igual"][0] < 0.02


def test_teste_so_treina_com_o_que_estava_publicado(dados_prontos, monkeypatch):
    vistos = {}
    original = modelo.treinar

    def espiao(voos, parametros, arvores, colunas=None, validacao=None):
        vistos[len(voos)] = voos["mes"].max()
        return original(voos, parametros, 5, colunas)

    monkeypatch.setattr(avaliacao, "treinar", espiao)
    monkeypatch.setattr(avaliacao, "TESTE", ("2024-09", "2024-10"))
    avaliacao.testar(dados_prontos, {"num_leaves": 7}, 5)
    assert sorted(vistos.values()) == [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-08-01")]


def test_poucos_voos_sem_tempo_nao_ensinam_nada_errado(dados_prontos):
    """Já aconteceu: a última noite do mês estava sem tempo, e quase todos ali atrasaram muito.

    O modelo concluía que "sem previsão do tempo" era atraso, e isso valia para toda data distante.
    """
    treino = dados_prontos.copy()
    ultimos = treino.index[-60:]
    treino.loc[ultimos, atributos.CLIMA] = np.nan
    treino.loc[ultimos, "atrasou"] = 1
    parametros = {"num_leaves": 15, "min_data_in_leaf": 20, "learning_rate": 0.1}
    alvo = dados_prontos.head(5000)
    treinado = modelo.treinar(treino, parametros, 60)
    com, sem = treinado.prever(alvo).mean(), treinado.prever(modelo.apagar_tempo(alvo)).mean()
    assert sem == pytest.approx(com, rel=0.15)


def test_apagar_tempo_so_mexe_no_tempo(dados_prontos):
    apagado = modelo.apagar_tempo(dados_prontos, 0.1)
    sem = apagado["cape_24h_sp"].isna() & dados_prontos["cape_24h_sp"].notna()
    assert sem.mean() == pytest.approx(0.1, abs=0.01)
    assert apagado.loc[sem, atributos.CLIMA].isna().all().all()
    pd.testing.assert_frame_equal(apagado[~sem], dados_prontos[~sem])
    resto = [c for c in dados_prontos if c not in atributos.CLIMA]
    pd.testing.assert_frame_equal(apagado[resto], dados_prontos[resto])


def test_modelo_encontra_o_padrao_plantado(treinado):
    """Nos dados sintéticos, noite e Azul atrasam mais."""
    dia = datetime(2024, 11, 20)
    cedo, noite = treinado.prever(
        "GLO", "SBGR", "SBFL", [dia.replace(hour=7, minute=15), dia.replace(hour=21, minute=15)]
    )["risco"]
    assert noite > 2 * cedo


def test_treino_e_uso_calculam_os_mesmos_atributos(dados_prontos, treinado, monkeypatch):
    """Um voo de outubro visto pelos dois caminhos tem de dar os mesmos números."""
    outubro = dados_prontos[dados_prontos["mes"] == pd.Timestamp("2024-10-01")]
    voo = outubro.query("origem == 'SBEG' and destino == 'SBSP' and hora_local == 17.25").iloc[[3]]
    # O estado salvo é o de dezembro; aqui ele é refeito para o mês do voo.
    con = atributos.duckdb.connect()
    con.execute(f"create temp table voos as from '{config.VOOS.as_posix()}'")
    atributos.calcular_historico(con, ["2024-10"])
    pasta = config.RAIZ / "estado-outubro"
    pasta.mkdir(exist_ok=True)
    for nome in ("historico", "movimento"):
        con.execute(f"copy {nome} to '{(pasta / f'{nome}.parquet').as_posix()}' (format parquet)")
    monkeypatch.setattr(treinado, "pasta", pasta)
    monkeypatch.setattr(treinado, "mes_ref", pd.Timestamp("2024-10-01"))
    local = voo["partida_prevista"].iloc[0] - pd.Timedelta(hours=1)
    usado = treinado.atributos(
        voo["empresa"].iloc[0],
        "SBEG",
        "SBSP",
        [local.to_pydatetime()],
        clima=clima_sintetico("2024-09-28", "2024-11-01"),
    )
    pd.testing.assert_frame_equal(
        usado[atributos.ATRIBUTOS].reset_index(drop=True),
        voo[atributos.ATRIBUTOS].reset_index(drop=True),
        check_dtype=False,
    )


def test_motivos_explicam_a_previsao_inteira(treinado):
    assert sorted(c for g in GRUPOS.values() for c in g) == sorted(atributos.ATRIBUTOS)
    clima = clima_sintetico("2024-11-19", "2024-11-22")
    for tempo, tem, nao_tem in (
        (clima, "Tempo em São Paulo", SEM_TEMPO),
        (None, SEM_TEMPO, "Tempo em São Paulo"),
    ):
        voos = treinado.prever("AZU", "SBGR", "SBFL", [datetime(2024, 11, 20, 18, 15)], clima=tempo)
        chance = voos["risco"] / (1 - voos["risco"])
        base = np.exp(treinado.modelo.contribuicoes(voos)["base"])
        motivos = treinado.motivos(voos)
        assert tem in motivos and nao_tem not in motivos
        assert (base * motivos.prod(axis=1)).iloc[0] == pytest.approx(chance.iloc[0])


def test_calendario_e_o_mesmo_risco_do_voo(treinado):
    """A célula do calendário e o bilhete não podem mostrar números diferentes."""
    amanha, limite = (hoje() + timedelta(days=n) for n in (1, DIAS_COM_PREVISAO))
    clima = previsao_sintetica([("SBGR",), ("SBFL",), ("SBSP",), ("SBKP",)], hoje(), limite)
    rota, horas = ("GLO", "SBGR", "SBFL"), [time(7, 15), time(21)]
    opcoes = treinado.calendario(*rota, amanha, horas, clima=clima)
    assert len(opcoes) == 14 * 2 and opcoes["dia"].nunique() == 14
    # Mesmo com dados para o dia, depois do limite o tempo fica de fora.
    assert (opcoes["com_tempo"] == (opcoes["dia"] <= limite)).all()
    for dia, tempo in ((amanha, clima), (limite + timedelta(days=1), None)):
        voos = treinado.prever(*rota, [datetime.combine(dia, h) for h in horas], clima=tempo)
        risco = opcoes.loc[opcoes["dia"] == dia, "risco"]
        assert risco.tolist() == pytest.approx(voos["risco"].tolist())


def test_antecedencia_compara_com_e_sem_o_tempo(treinado):
    resumo = json.loads((config.MODELOS / "antecedencia.json").read_text(encoding="utf-8"))
    assert [f["dias"] for f in resumo["por_antecedencia"]] == [[1, 3], [4, 7], [8, 10], [11, 14]]
    assert all(f["previsoes"] > 0 for f in resumo["por_antecedencia"])
    # O padrão plantado é o horário: escolher a hora ajuda.
    hora = resumo["escolhas"]["hora"]
    assert hora["menor_risco"] < hora["ao_acaso"] < hora["maior_risco"]


def test_rodadas_alcancam_o_teste_e_nada_depois(monkeypatch):
    monkeypatch.setattr(avaliacao, "TESTE", ("2026-05", "2026-10"))
    dias = antecedencia.rodadas()
    # A primeira ainda prevê o dia 1º de maio com 13 dias de antecedência.
    assert str(dias[0].date()) == "2026-04-18" and str(dias[-1].date()) == "2026-10-27"


def test_categoria_desconhecida_nao_quebra(dados_prontos, treinado):
    voo = dados_prontos.head(1).assign(empresa="XXX", origem="ZZZZ")
    assert 0 < treinado.modelo.prever(voo)[0] < 1


def test_rota_inexistente_tem_mensagem_clara(treinado):
    with pytest.raises(ValueError, match="não tem voos regulares"):
        treinado.prever("TAM", "SBGR", "SBFL", [datetime(2024, 11, 20, 7)])


def test_comando_prever(treinado, capsys):
    cli.main(["prever", "GLO", "SBGR", "SBFL", "2024-11-20T07:15", "--sem-clima"])
    saida = capsys.readouterr().out
    assert "Gol, SBGR para SBFL, 20/11/2024 07:15" in saida
    saida.encode("cp1252")  # O terminal do Windows não aceita qualquer caractere.
    assert "Se atrasar, chance de passar de 1 hora:" in saida
    assert "Sem previsão do tempo" in saida


def test_comando_prever_responde_sem_o_open_meteo(treinado, capsys, monkeypatch):
    def falhar(*_):
        raise RuntimeError("fora do ar")

    monkeypatch.setattr(fontes, "previsao_do_tempo", falhar)
    # As siglas também valem em minúsculas.
    cli.main(["prever", "glo", "sbgr", "sbfl", f"{hoje()}T23:15"])
    saida = capsys.readouterr().out
    assert "Chance de sair" in saida
    assert "o Open-Meteo não respondeu" in saida


@pytest.mark.parametrize(
    ("voo", "mensagem"),
    [
        (["TAM", "SBGR", "SBFL", "2024-11-20T07:15"], "não tem voos regulares"),
        (["GLO", "XXXX", "SBFL", "2024-11-20T07:15"], "não tem voos regulares"),
        (["GLO", "SBGR", "SBFL", "amanhã"], "AAAA-MM-DDTHH:MM"),
        (["GLO", "SBGR", "SBFL", "2024-11-20T07:15-03:00"], "sem fuso"),
    ],
    ids=["rota", "aeroporto", "data", "com fuso"],
)
def test_comando_prever_explica_o_pedido_errado(treinado, capsys, voo, mensagem):
    with pytest.raises(SystemExit) as saida:
        cli.main(["prever", *voo])
    assert mensagem in f"{saida.value.code} {capsys.readouterr().err}"


@pytest.fixture
def abrir_painel(treinado, monkeypatch):
    """Abre o painel, com ou sem previsão do tempo, no voo do endereço dado."""

    def abrir(com_rede: bool = True, **link: str) -> AppTest:
        def previsao(*pedido):
            if not com_rede:
                raise RuntimeError("fora do ar")
            return previsao_sintetica(*pedido)

        monkeypatch.setattr(fontes, "previsao_do_tempo", previsao)
        # Senão o painel leria os módulos de novo, sem a troca da linha acima.
        monkeypatch.setattr(recarga, "_na_memoria", recarga.assinatura())
        st.cache_data.clear()
        caminho = config.Path(cli.__file__).parent / "painel" / "app.py"
        app = AppTest.from_file(str(caminho), default_timeout=60)
        for campo, valor in link.items():
            app.query_params[campo] = valor
        app.run()
        assert not app.exception
        return app

    return abrir


def _html(app: AppTest) -> str:
    return "".join(pedaco.proto.body for pedaco in app.get("html"))


@pytest.mark.parametrize("com_rede", [True, False], ids=["com tempo", "serviço fora do ar"])
def test_painel(abrir_painel, com_rede):
    app = abrir_painel(com_rede)
    assert re.search(r'class="risco">\d+%<', _html(app))
    assert len(app.get("vega_lite_chart")) == 8
    assert "Passar de 2 horas" in _html(app)
    assert bool(app.info) != com_rede
    assert _html(app).count('<th scope="row">') == 14
    assert ("Daqui em diante, sem a previsão do tempo" in _html(app)) == com_rede
    # Trocar a empresa refaz as rotas e a previsão sem erro.
    app.selectbox[0].select("AZU").run()
    assert not app.exception
    assert app.query_params["empresa"] == "AZU"


@pytest.mark.parametrize(
    ("origem", "destino"), [("MAO", "FLN"), ("SBEG", "SBFL")], ids=["novo", "antigo"]
)
def test_link_abre_o_voo_compartilhado(abrir_painel, origem, destino):
    voo = {"empresa": "AZU", "origem": origem, "destino": destino, "hora": "17:40"}
    dia = str(hoje() + pd.Timedelta(days=3))
    app = abrir_painel(**voo, data=dia)
    assert [c.value for c in app.selectbox] == ["AZU", "SBEG", "SBFL"]
    assert str(app.date_input[0].value) == dia
    assert f"{app.time_input[0].value:%H:%M}" == "17:40"
    # O link que a página monta usa sempre as siglas da passagem.
    assert (app.query_params["origem"], app.query_params["destino"]) == ("MAO", "FLN")
    # Mudar a rota troca a hora do link por uma em que a empresa voa a rota nova.
    app.selectbox[2].select("SBGR").run()
    assert not app.exception
    assert f"{app.time_input[0].value:%H:%M}" != "17:40"


@pytest.mark.parametrize(
    ("dias", "primeiro"),
    [(0, 1), (14, 1), (15, 9), (90, 84), (180, 167)],
    ids=["hoje", "perto", "logo depois", "longe", "último dia"],
)
def test_calendario_acompanha_a_data(abrir_painel, dias, primeiro):
    """Perto, são as próximas duas semanas; longe, as duas em volta do voo."""
    app = abrir_painel(data=str(hoje() + timedelta(days=dias)))
    linhas = re.findall(r'<th scope="row">\S+ (\S+)</th>', _html(app))
    esperado = [hoje() + timedelta(days=primeiro + i) for i in range(14)]
    assert linhas == [f"{dia:%d/%m}" for dia in esperado]
    assert ('class="escolhido' in _html(app)) == (dias > 0)
    assert bool(app.info) == (dias > DIAS_COM_PREVISAO)


@pytest.mark.parametrize("data", ["2020-01-01", "9999-12-31", "31/12"])
def test_link_estragado_abre_o_painel_mesmo_assim(abrir_painel, data):
    app = abrir_painel(empresa="XXX", origem="<b>", destino="SBGR", data=data, hora="99h")
    assert app.selectbox[0].value in ("AZU", "GLO")
    assert app.date_input[0].value == hoje() + pd.Timedelta(days=1)


@pytest.mark.parametrize(("utc", "dia"), [("02:59", 24), ("03:00", 25)])
def test_hoje_e_o_dia_em_brasilia(monkeypatch, utc, dia):
    class Relogio(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(f"2026-12-25T{utc}+00:00")

    monkeypatch.setattr(previsao, "datetime", Relogio)
    assert previsao.hoje().day == dia
