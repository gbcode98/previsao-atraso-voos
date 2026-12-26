"""Os modelos do tamanho do atraso, com o padrão plantado em `conftest.py`."""

import pandas as pd
import pytest

from voos import avaliacao, tamanho

LIMITES = list(tamanho.LIMITES)


@pytest.fixture(scope="module")
def treino_e_alvo(dados_prontos):
    return (
        avaliacao.recorte(dados_prontos, None, "2024-08"),
        avaliacao.recorte(dados_prontos, "2024-10", "2024-10"),
    )


@pytest.fixture(scope="module")
def treinado(treino_e_alvo):
    return tamanho.treinar(treino_e_alvo[0])


def test_limites_contam_a_partir_do_minuto_seguinte():
    voos = pd.DataFrame({"atrasou": [0, 1, 1, 1, 1, 1], "atraso_min": [30, 31, 60, 61, 120, 121]})
    marcados = tamanho.so_atrasados(voos)
    assert marcados["atraso_min"].tolist() == [31, 60, 61, 120, 121]
    assert marcados["mais_de_1h"].tolist() == [0, 0, 1, 1, 1]
    assert marcados["mais_de_2h"].tolist() == [0, 0, 0, 0, 1]


def test_encontra_o_padrao_plantado(treinado, treino_e_alvo):
    """Saindo de Manaus, quase todo atraso é longo; no resto, um em cada cinco."""
    alvo = treino_e_alvo[1]
    chances = treinado.prever(alvo).groupby(alvo["origem"] == "SBEG").mean()
    assert chances.loc[True, "mais_de_1h"] > 2 * chances.loc[False, "mais_de_1h"]
    medidas = tamanho.medir(alvo, treinado.prever(alvo), treinado.medias)
    for nome in LIMITES:
        assert medidas[nome]["log_loss"] < medidas[nome]["log_loss_media"]


def test_duas_horas_nunca_e_mais_provavel_que_uma(treinado, treino_e_alvo):
    chances = treinado.prever(treino_e_alvo[1])
    assert (chances["mais_de_2h"] <= chances["mais_de_1h"]).all()
    assert chances.min().min() > 0
    assert chances.max().max() < 1


def test_so_aprende_com_voos_atrasados(treinado, treino_e_alvo):
    """Mudar os voos pontuais não pode mudar nada."""
    treino, alvo = treino_e_alvo
    pontual = treino["atrasou"] == 0
    outro = tamanho.treinar(
        treino.assign(
            chuva_origem=treino["chuva_origem"].mask(pontual, 99.0),
            atraso_min=treino["atraso_min"].mask(pontual, 29),
        )
    )
    pd.testing.assert_frame_equal(outro.prever(alvo), treinado.prever(alvo))
    assert outro.medias == treinado.medias


def test_salvo_e_carregado_preve_o_mesmo(treinado, treino_e_alvo, tmp_path):
    treinado.salvar(tmp_path)
    voltou = tamanho.Tamanho.carregar(tmp_path)
    alvo = treino_e_alvo[1]
    pd.testing.assert_frame_equal(voltou.prever(alvo), treinado.prever(alvo))
    assert voltou.medias == pytest.approx(treinado.medias, abs=1e-5)


def test_mes_em_que_todos_passaram_do_limite(treinado, treino_e_alvo):
    """Sem os dois resultados não há o que ordenar, mas o erro ainda pode ser medido."""
    alvo = treino_e_alvo[1].assign(atraso_min=200)
    medida = tamanho.medir(alvo, treinado.prever(alvo), treinado.medias)["mais_de_2h"]
    assert medida["taxa_real"] == 1
    assert medida["roc_auc"] is None
    assert medida["log_loss"] > 0
