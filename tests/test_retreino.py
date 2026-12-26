import json

import httpx
import numpy as np
import pandas as pd
import pytest

from voos import avaliacao, cli, config, fontes, modelo, retreino, tamanho

PARAMETROS = {"num_leaves": 7}
LIMITES = tamanho.LIMITES


@pytest.fixture(scope="module")
def ate_setembro(dados_prontos):
    return modelo.treinar(avaliacao.recorte(dados_prontos, None, "2024-09"), PARAMETROS, 30)


@pytest.fixture(scope="module")
def tamanho_ate_setembro(dados_prontos):
    return tamanho.treinar(avaliacao.recorte(dados_prontos, None, "2024-09"))


def _sem_os_ultimos_dias(voos: pd.DataFrame) -> pd.DataFrame:
    return voos[voos["partida_prevista"] < "2024-10-22"]


def test_nenhum_dos_dois_viu_os_voos_da_prova(
    dados_prontos, ate_setembro, tamanho_ate_setembro, monkeypatch
):
    treinos = []
    original = modelo.treinar

    def espiao(voos, *args):
        treinos.append(voos["partida_prevista"].max())
        return original(voos, *args)

    treinar_tamanho = tamanho.treinar
    monkeypatch.setattr(retreino, "treinar", espiao)
    monkeypatch.setattr(
        tamanho,
        "treinar",
        lambda voos: treinos.append(voos["partida_prevista"].max()) or treinar_tamanho(voos),
    )
    resultado = retreino.comparar(
        dados_prontos, ate_setembro, tamanho_ate_setembro, "2024-09", PARAMETROS, 30
    )
    assert resultado.mes == "2024-10"
    assert resultado.prova["inicio"] == "2024-10-22"
    assert resultado.prova["fim"] == "2024-10-31"
    assert resultado.prova["voos"] == len(dados_prontos) - len(_sem_os_ultimos_dias(dados_prontos))
    assert [t.date().isoformat() for t in treinos] == ["2024-10-21"] * 2


def test_recusa_modelo_que_ja_viu_o_mes(dados_prontos, ate_setembro, tamanho_ate_setembro):
    with pytest.raises(ValueError, match="já foi treinado"):
        retreino.comparar(
            dados_prontos, ate_setembro, tamanho_ate_setembro, "2024-10", PARAMETROS, 30
        )


@pytest.mark.parametrize(("atual_e_pior", "trocar"), [(True, True), (False, False)])
def test_so_troca_se_o_candidato_errar_menos(
    dados_prontos, tamanho_ate_setembro, monkeypatch, atual_e_pior, trocar
):
    class Fixo:
        def __init__(self, bom):
            self.bom = bom

        def prever(self, voos):
            return np.where(voos["atrasou"] == 1, 0.6, 0.1) if self.bom else np.full(len(voos), 0.5)

    monkeypatch.setattr(retreino, "treinar", lambda *_: Fixo(atual_e_pior))
    resultado = retreino.comparar(
        dados_prontos, Fixo(not atual_e_pior), tamanho_ate_setembro, "2024-09", PARAMETROS, 30
    )
    assert resultado.trocar is trocar
    minimo, maximo = resultado.diferenca_log_loss_ic95
    assert (maximo < 0) if trocar else (minimo > 0)
    texto = retreino.relatorio(resultado)
    assert ("**Trocar o modelo.**" in texto) is trocar
    assert "| Log loss, passar de 2 h (só os atrasados) |" in texto
    assert ("a melhora é clara" if trocar else "a piora é clara") in texto


OUTUBRO = pd.Timestamp("2024-10-01")


@pytest.mark.parametrize(
    ("estragar", "motivo"),
    [
        (lambda v: v[v["partida_prevista"] < "2024-10-20"], "Dias com voos: 19 de 31"),
        (lambda v: v[(v["mes"] < OUTUBRO) | (v.index % 2 == 0)], "Voos por dia"),
        (lambda v: v.assign(atrasou=v["atrasou"].where(v["mes"] < OUTUBRO, 0)), "atrasados: 0.0%"),
        (
            lambda v: v.assign(chuva_origem=v["chuva_origem"].where(v["mes"] < OUTUBRO)),
            "previsão do tempo na origem: 0.0%",
        ),
    ],
    ids=["mês incompleto", "metade dos voos", "sem atrasos", "sem clima"],
)
def test_dados_suspeitos_param_o_retreino(dados_prontos, estragar, motivo):
    with pytest.raises(retreino.DadosSuspeitos, match=motivo):
        retreino.conferir_dados(estragar(dados_prontos), "2024-10")


@pytest.mark.parametrize("trocar", [True, False])
def test_comando_guarda_a_decisao(dados_prontos, tmp_path, monkeypatch, trocar):
    """Trocando ou não, o histórico é atualizado; o modelo, só quando troca."""
    pasta = tmp_path / "modelos"
    pasta.mkdir()
    ajuste = {"escolhido": {"parametros": PARAMETROS, "arvores": 30}}
    (pasta / "ajuste.json").write_text(json.dumps(ajuste), encoding="utf-8")
    monkeypatch.setattr(config, "MODELOS", pasta)
    cli.main(["treinar", "--ate", "2024-09"])
    treino = json.loads((pasta / "treino.json").read_text(encoding="utf-8"))
    assert (treino["ultimo_mes"], treino["modelo_ate"]) == ("2024-09", "2024-09")
    assert str(pd.read_parquet(pasta / "historico.parquet")["mes_ref"][0])[:7] == "2024-11"
    modelos = [pasta / "modelo.txt", *(pasta / "tamanho" / n / "modelo.txt" for n in LIMITES)]
    antes = [m.read_text(encoding="utf-8") for m in modelos]

    original = retreino.comparar

    def decidir(*args):
        resultado = original(*args)
        resultado.trocar = trocar
        return resultado

    monkeypatch.setattr(retreino, "comparar", decidir)
    arquivos = [
        "--relatorio",
        str(tmp_path / "relatorio.md"),
        "--aviso",
        str(tmp_path / "aviso.md"),
    ]
    cli.main(["retreinar", *arquivos])
    treino = json.loads((pasta / "treino.json").read_text(encoding="utf-8"))
    assert treino["ultimo_mes"] == "2024-10"
    assert treino["modelo_ate"] == ("2024-10" if trocar else "2024-09")
    assert str(pd.read_parquet(pasta / "historico.parquet")["mes_ref"][0])[:7] == "2024-12"
    # Os três modelos são trocados juntos, ou nenhum.
    trocados = [m.read_text(encoding="utf-8") != a for m, a in zip(modelos, antes, strict=True)]
    assert trocados == [trocar] * 3
    retreinos = json.loads((pasta / "retreinos.json").read_text(encoding="utf-8"))["retreinos"]
    assert [(r["mes"], r["trocou"]) for r in retreinos] == [("2024-10", trocar)]
    relatorio = (tmp_path / "relatorio.md").read_text(encoding="utf-8")
    assert "A ANAC publicou os dados de 2024-10" in relatorio
    assert "Como o modelo publicado se saiu em out/2024" in relatorio
    meses = json.loads((pasta / "monitoramento.json").read_text(encoding="utf-8"))["meses"]
    assert [(m["mes"], m["origem"]) for m in meses] == [("2024-10", "publicado")]
    aviso = (tmp_path / "aviso.md").read_text(encoding="utf-8")
    assert bool(aviso) == bool(meses[0]["alertas"])


@pytest.mark.parametrize(
    ("publicados", "esperado"),
    [([], None), (["2026_11"], "2026-11"), (["2026_11", "2026_12", "2027_01"], "2027-01")],
)
def test_mes_novo_da_anac(monkeypatch, publicados, esperado):
    def responder(pedido):
        existe = any(mes in pedido.url.path for mes in publicados)
        return httpx.Response(200 if existe else 404)

    original = httpx.Client
    monkeypatch.setattr(
        fontes.httpx, "Client", lambda **k: original(transport=httpx.MockTransport(responder), **k)
    )
    assert fontes.ultimo_mes_publicado("2026-10") == esperado


def test_anac_fora_do_ar_nao_parece_mes_sem_novidade(monkeypatch):
    original = httpx.Client
    fora = httpx.MockTransport(lambda _: httpx.Response(503))
    monkeypatch.setattr(fontes.httpx, "Client", lambda **k: original(transport=fora, **k))
    with pytest.raises(httpx.HTTPStatusError):
        fontes.ultimo_mes_publicado("2026-10")
