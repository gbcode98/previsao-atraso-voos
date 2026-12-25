import numpy as np
import pandas as pd
import pytest
from conftest import clima_sintetico

from voos import atributos, config, limpeza

CHAVE = ["partida_prevista", "empresa", "numero", "origem"]


def _refazer(tmp_path, alterar=None, clima=None) -> pd.DataFrame:
    """Gera os atributos de novo depois de mexer nos voos."""
    voos = pd.read_parquet(config.VOOS)
    if alterar:
        voos = alterar(voos)
    voos.to_parquet(tmp_path / "voos.parquet", index=False)
    if clima is None:
        clima = pd.read_parquet(config.BRUTO_CLIMA / "todos.parquet")
    clima.to_parquet(tmp_path / "clima.parquet", index=False)
    atributos.gerar(
        limpeza.conectar(),
        tmp_path / "voos.parquet",
        (tmp_path / "clima.parquet").as_posix(),
        tmp_path / "atributos.parquet",
    )
    return pd.read_parquet(tmp_path / "atributos.parquet")


def _do_mes(voos: pd.DataFrame, mes: str) -> pd.DataFrame:
    return voos[voos["mes"] == pd.Timestamp(f"{mes}-01")].reset_index(drop=True)


def _inverter_desde(mes: str):
    def alterar(voos: pd.DataFrame) -> pd.DataFrame:
        depois = pd.to_datetime(voos["mes"]) >= pd.Timestamp(f"{mes}-01")
        return voos.assign(atrasou=np.where(depois, 1 - voos["atrasou"], voos["atrasou"]))

    return alterar


def test_atrasos_ainda_nao_publicados_nao_mudam_os_atributos(dados_prontos, tmp_path):
    """O teste contra vazamento: em agosto, a ANAC só publicou até junho."""
    mexido = _refazer(tmp_path, _inverter_desde("2024-07"))
    pd.testing.assert_frame_equal(
        _do_mes(dados_prontos, "2024-08")[atributos.ATRIBUTOS],
        _do_mes(mexido, "2024-08")[atributos.ATRIBUTOS],
    )


def test_atrasos_publicados_mudam_os_atributos(dados_prontos, tmp_path):
    """O par do teste acima: sem este, ele passaria mesmo se o histórico não funcionasse."""
    mexido = _refazer(tmp_path, _inverter_desde("2024-06"))
    antes = _do_mes(dados_prontos, "2024-08")["taxa_origem_faixa"]
    assert not np.allclose(antes, _do_mes(mexido, "2024-08")["taxa_origem_faixa"])


def test_historico_confere_com_a_conta_feita_a_mao(dados_prontos):
    voos = pd.read_parquet(config.VOOS)
    meses = pd.to_datetime(voos["mes"])
    janela = voos[(meses >= "2024-02-01") & (meses <= "2024-07-01")]
    geral = janela["atrasou"].mean()
    azul = janela[janela["empresa"] == "AZU"]["atrasou"]
    k = config.SUAVIZACAO
    esperado = (azul.sum() + k * geral) / (len(azul) + k) / geral
    setembro = _do_mes(dados_prontos, "2024-09")
    obtido = setembro[setembro["empresa"] == "AZU"]["taxa_empresa"].unique()
    assert obtido == pytest.approx([esperado], rel=1e-5)


def test_uma_linha_por_voo(dados_prontos):
    voos = pd.read_parquet(config.VOOS)
    esperados = (pd.to_datetime(voos["mes"]) >= "2024-04-01").sum()
    assert len(dados_prontos) == esperados
    assert not dados_prontos.duplicated(CHAVE).any()


def test_clima_e_o_da_hora_do_voo_em_utc(dados_prontos):
    # 07:15 em Brasília são 10 UTC; a chuva sintética é a hora mais 0,3 em Florianópolis.
    voo = dados_prontos.query("origem == 'SBFL' and destino == 'SBGR' and hora_local == 7.25")
    assert voo["chuva_origem"].unique() == pytest.approx([10.3])
    # Chega às 08:30, 11 UTC, em Guarulhos (mais 0,0).
    assert voo["chuva_destino"].unique() == pytest.approx([11.0])
    # Seis horas até a partida: de 5 a 10 UTC.
    assert voo["chuva_6h_origem"].unique() == pytest.approx([sum(range(5, 11)) + 6 * 0.3])


def test_vendaval_em_sao_paulo_pesa_ate_o_dia_seguinte(dados_prontos, tmp_path):
    clima = clima_sintetico("2024-02-01", "2024-11-01")
    # Rajada de 90 km/h só em Congonhas, às 12 UTC (9h em Brasília) de 10 de agosto.
    temporal = (clima["aeroporto"] == "SBSP") & (clima["hora_utc"] == "2024-08-10 12:00")
    clima.loc[temporal, "wind_gusts_10m"] = 90.0
    voos = _refazer(tmp_path, clima=clima).query("origem == 'SBFL' and destino == 'SBEG'")
    voos = voos.set_index(voos["partida_prevista"].dt.strftime("%d %H:%M"))

    def rajadas(coluna: str) -> list[float]:
        # Antes do vento, 3 e 9 horas depois, e na manhã seguinte (22 e 27 horas depois).
        horas = ["10 07:15", "10 12:15", "10 18:15", "11 07:15", "11 12:15"]
        return voos[voos["mes"] == "2024-08-01"].loc[horas, coluna].tolist()

    assert rajadas("rajada_6h_sp") == [20, 90, 20, 20, 20]
    assert rajadas("rajada_24h_sp") == [20, 90, 90, 90, 20]
    assert rajadas("rajada_6h_origem") == [20] * 5


def test_vento_no_destino_e_o_da_chegada(dados_prontos, tmp_path):
    clima = clima_sintetico("2024-02-01", "2024-11-01")
    # O voo das 7:15 chega a Congonhas às 8:30, 11 UTC; o vento começa nessa hora.
    vento = (clima["aeroporto"] == "SBSP") & (clima["hora_utc"] == "2024-08-10 11:00")
    clima.loc[vento, "wind_gusts_10m"] = 90.0
    voos = _refazer(tmp_path, clima=clima)
    voo = voos[(voos["partida_prevista"] == "2024-08-10 07:15") & (voos["origem"] == "SBFL")]
    por_destino = voo.set_index("destino")["rajada_6h_destino"]
    assert (por_destino["SBSP"], por_destino["SBGR"]) == (90, 20)


def test_mes_do_ano_e_o_da_partida(dados_prontos):
    assert (dados_prontos["mes_do_ano"] == dados_prontos["partida_prevista"].dt.month).all()


def test_hora_local_usa_o_fuso_da_origem(dados_prontos):
    manaus = dados_prontos[dados_prontos["origem"] == "SBEG"]
    assert set(manaus["hora_local"]) == {6.25, 11.25, 17.25, 20.25}


def test_dias_do_feriado(dados_prontos):
    por_dia = dados_prontos.assign(dia=dados_prontos["partida_prevista"].dt.strftime("%m-%d"))
    por_dia = por_dia[por_dia["origem"] != "SBEG"].groupby("dia")["dias_do_feriado"].first()
    # 7 de setembro, a véspera, o dia seguinte e uma data longe de feriados.
    assert por_dia[["09-07", "09-06", "09-08", "08-15"]].tolist() == [0, -1, 1, 7]


def test_distancia(dados_prontos):
    trecho = dados_prontos.query("origem == 'SBGR' and destino == 'SBFL'")["distancia_km"]
    assert trecho.unique() == pytest.approx([515], abs=5)


def test_aeroporto_sem_clima_fica_vazio_e_nao_some(dados_prontos, tmp_path):
    clima = clima_sintetico("2024-02-01", "2024-11-01").query("aeroporto != 'SBEG'")
    refeito = _refazer(tmp_path, clima=clima)
    assert len(refeito) == len(dados_prontos)
    assert refeito[refeito["origem"] == "SBEG"]["chuva_origem"].isna().all()
    assert refeito[refeito["origem"] == "SBGR"]["chuva_origem"].notna().all()


def test_recentes_param_dois_dias_antes(dados_prontos, tmp_path):
    saida = tmp_path / "recentes.parquet"
    atributos.gerar_recentes(limpeza.conectar(), config.VOOS, saida)
    recentes = pd.read_parquet(saida)
    voos = pd.read_parquet(config.VOOS)
    dias = voos["partida_prevista"].dt.normalize()
    alvo = pd.Timestamp("2024-06-20")
    janela = (dias >= alvo - pd.Timedelta(days=8)) & (dias <= alvo - pd.Timedelta(days=2))
    obtido = recentes[recentes["partida_prevista"].dt.normalize() == alvo]["recente_geral"]
    assert obtido.unique() == pytest.approx([voos[janela]["atrasou"].mean()], rel=1e-5)
