from datetime import date

import httpx
import pandas as pd
import pytest

from voos import cli, config, fontes


@pytest.fixture
def rede(monkeypatch, tmp_path):
    """Troca a rede por uma função que recebe o pedido e devolve a resposta."""
    monkeypatch.setattr(fontes.time, "sleep", lambda _: None)
    monkeypatch.setattr(config, "BRUTO_VRA", tmp_path)
    original = httpx.Client

    def usar(responder):
        monkeypatch.setattr(
            fontes.httpx,
            "Client",
            lambda **k: original(transport=httpx.MockTransport(responder), **k),
        )

    return usar


def test_meses_atravessam_o_ano():
    assert fontes.meses("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_mes_nao_publicado_e_avisado_e_o_baixado_nao_se_repete(rede, tmp_path):
    pedidos = []

    def responder(pedido):
        pedidos.append(pedido.url.path)
        return httpx.Response(404 if "2026_12" in pedido.url.path else 200, content=b"dados")

    rede(responder)
    assert fontes.baixar_vra(["2026-11", "2026-12"]) == ["2026-12"]
    assert [a.name for a in tmp_path.iterdir()] == ["VRA_2026_11.csv"]
    fontes.baixar_vra(["2026-11"])
    assert len(pedidos) == 2


def test_falha_passageira_e_repetida(rede, tmp_path):
    respostas = iter([500, 503, 200])
    rede(lambda _: httpx.Response(next(respostas), content=b"dados"))
    assert fontes.baixar_vra(["2026-10"]) == []
    assert (tmp_path / "VRA_2026_10.csv").read_bytes() == b"dados"


def test_falha_permanente_nao_deixa_arquivo_pela_metade(rede, tmp_path):
    rede(lambda _: httpx.Response(500))
    with pytest.raises(httpx.HTTPStatusError):
        fontes.baixar_vra(["2026-10"])
    assert not list(tmp_path.glob("*.csv"))


@pytest.mark.parametrize("falha", ["sem conexão", "erro 500"])
def test_lista_de_aerodromos_usa_a_copia_se_a_anac_nao_responde(rede, tmp_path, monkeypatch, falha):
    monkeypatch.setattr(config, "AERODROMOS_CSV", tmp_path / "bruto" / "aerodromos.csv")
    monkeypatch.setattr(config, "AERODROMOS_COPIA", tmp_path / "copia.csv")
    config.AERODROMOS_COPIA.write_bytes(b"copia")

    def responder(pedido):
        if falha == "sem conexão":
            raise httpx.ConnectTimeout("timed out")
        return httpx.Response(500)

    rede(responder)
    fontes.baixar_aerodromos()
    assert config.AERODROMOS_CSV.read_bytes() == b"copia"


def test_lista_de_aerodromos_nova_vale_mais_que_a_copia(rede, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AERODROMOS_CSV", tmp_path / "bruto" / "aerodromos.csv")
    rede(lambda _: httpx.Response(200, content=b"nova"))
    fontes.baixar_aerodromos()
    assert config.AERODROMOS_CSV.read_bytes() == b"nova"


def test_lista_de_aerodromos_em_outro_endereco_e_um_erro(rede, tmp_path, monkeypatch):
    """Mudança definitiva precisa de alguém olhando; a cópia esconderia o problema."""
    monkeypatch.setattr(config, "AERODROMOS_CSV", tmp_path / "bruto" / "aerodromos.csv")
    rede(lambda _: httpx.Response(404))
    with pytest.raises(RuntimeError, match="mudou de endereço"):
        fontes.baixar_aerodromos()


FLORIPA = (("SBFL", -27.6, -48.5),)
DIAS = date(2026, 12, 25), date(2026, 12, 26)


def test_painel_nao_fica_esperando_o_limite_do_open_meteo(rede):
    """No download, 429 espera um minuto. Com alguém olhando a página, falha na hora."""
    pedidos = []
    rede(lambda pedido: pedidos.append(pedido) or httpx.Response(429))
    with pytest.raises(RuntimeError, match="não respondeu"):
        fontes.previsao_do_tempo(FLORIPA, *DIAS)
    assert len(pedidos) == 1


HORAS = {"time": ["2026-12-25T00:00"], **{v: [1.0] for v in config.VARIAVEIS_CLIMA}}


@pytest.mark.parametrize(
    "falha",
    [httpx.ConnectTimeout("lento"), httpx.Response(502), httpx.Response(200, text="<html>")],
    ids=["conexão", "servidor", "resposta que não é JSON"],
)
def test_uma_falha_do_open_meteo_nao_perde_o_tempo(rede, falha):
    respostas = iter([falha, httpx.Response(200, json={"hourly": HORAS})])

    def responder(_):
        resposta = next(respostas)
        if isinstance(resposta, Exception):
            raise resposta
        return resposta

    rede(responder)
    assert len(fontes.previsao_do_tempo(FLORIPA, *DIAS)) == 1


@pytest.mark.parametrize("corpo", ["<html>", "{}", "[]", '{"hourly": '])
def test_resposta_sem_os_dados_e_falha_do_servico(rede, corpo):
    """O painel e a API sabem responder sem o tempo, mas só se o erro for este."""
    rede(lambda _: httpx.Response(200, text=corpo))
    with pytest.raises(RuntimeError, match="não respondeu"):
        fontes.previsao_do_tempo(FLORIPA, *DIAS)


def test_limite_do_open_meteo_espera_e_tenta_de_novo(rede):
    respostas = iter([httpx.Response(429), httpx.Response(200, json={"hourly": HORAS})])
    rede(lambda _: next(respostas))
    with httpx.Client() as cliente:
        assert fontes._pedir_clima(cliente, "https://exemplo", {}) == [HORAS]


def test_previsao_de_varios_lugares_num_pedido_so(rede):
    """Cada lugar fica com as suas horas, na ordem em que foi pedido."""
    pedidos = []

    def responder(pedido):
        pedidos.append(pedido)
        corpo = [{"hourly": {**HORAS, "precipitation": [chuva]}} for chuva in (3.0, 7.0)]
        return httpx.Response(200, json=corpo)

    rede(responder)
    clima = fontes.previsao_do_tempo((*FLORIPA, ("SBGR", -23.4, -46.5)), *DIAS)
    [pedido] = pedidos
    assert pedido.url.params["latitude"] == "-27.6,-23.4"
    assert pedido.url.params["longitude"] == "-48.5,-46.5"
    assert dict(zip(clima["aeroporto"], clima["precipitation"], strict=True)) == {
        "SBFL": 3.0,
        "SBGR": 7.0,
    }


def test_resposta_com_lugar_faltando_e_falha_do_servico(rede):
    rede(lambda _: httpx.Response(200, json=[{"hourly": HORAS}]))
    with pytest.raises(RuntimeError, match="não respondeu"):
        fontes.previsao_do_tempo((*FLORIPA, ("SBGR", -23.4, -46.5)), *DIAS)


def test_clima_estendido_nao_repete_horas(rede, tmp_path, monkeypatch):
    """No mês seguinte, o último período é baixado de novo, maior, e substitui o anterior."""
    monkeypatch.setattr(config, "BRUTO_CLIMA", tmp_path)
    um = pd.DataFrame({"aeroporto": ["SBFL"], "lat": [-27.6], "lon": [-48.5]})
    monkeypatch.setattr(fontes, "maiores_aeroportos", lambda _: um)

    def responder(pedido):
        horas = pd.date_range(
            pedido.url.params["start_date"], f"{pedido.url.params['end_date']} 23:00", freq="h"
        )
        valores = {f"{v}_previous_day1": [1.0] * len(horas) for v in config.VARIAVEIS_CLIMA}
        tempo = horas.strftime("%Y-%m-%dT%H:%M").tolist()
        return httpx.Response(200, json={"hourly": {"time": tempo, **valores}})

    rede(responder)
    fontes.baixar_clima(date(2024, 5, 31))
    fontes.baixar_clima(date(2024, 6, 30))
    clima = pd.read_parquet(tmp_path)
    assert not clima["hora_utc"].duplicated().any()
    assert len(clima) == (date(2024, 6, 30) - fontes.INICIO_CLIMA).days * 24 + 24


def test_download_do_tempo_cobre_a_ultima_noite_do_mes(tmp_path, monkeypatch):
    """Às 21h do último dia em Brasília já é o dia seguinte em UTC."""
    monkeypatch.setattr(config, "BRUTO_VRA", tmp_path)
    (tmp_path / "VRA_2026_10.csv").touch()
    pedidos = []
    for nome in ("baixar_aerodromos", "baixar_vra"):
        monkeypatch.setattr(fontes, nome, lambda *_: None)
    monkeypatch.setattr(cli, "_limpar", lambda: None)
    monkeypatch.setattr(fontes, "baixar_clima", pedidos.append)
    cli.main(["baixar", "--ate", "2026-10"])
    assert pedidos == [date(2026, 11, 1)]


def test_rodada_antiga_e_baixada_uma_vez(rede, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRUTO_RODADAS", tmp_path)
    dois = pd.DataFrame({"aeroporto": ["SBFL", "SBGR"], "lat": [-27.6, -23.4], "lon": [-48, -46]})
    monkeypatch.setattr(fontes, "maiores_aeroportos", lambda _: dois)
    pedidos = []

    def responder(pedido):
        pedidos.append(pedido.url.params)
        return httpx.Response(200, json=[{"hourly": HORAS}] * 2)

    rede(responder)
    for _ in range(2):
        fontes.baixar_rodadas([date(2026, 5, 1), date(2026, 5, 5)])
    assert [p["run"] for p in pedidos] == ["2026-05-01T00:00", "2026-05-05T00:00"]
    assert pedidos[0]["models"] == fontes.MODELO_DE_TEMPO
    rodada = pd.read_parquet(tmp_path / "2026-05-05.parquet")
    assert rodada["aeroporto"].tolist() == ["SBFL", "SBGR"]
