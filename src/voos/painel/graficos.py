"""Gráficos do painel (Altair)."""

import altair as alt
import numpy as np
import pandas as pd

AZUL, AZUL_CLARO, VERMELHO, VERDE = "#257de0", "#b6d5f8", "#ec4647", "#00b894"
TEXTO, TEXTO_2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _acabamento(grafico: alt.LayerChart, altura: int) -> alt.LayerChart:
    return (
        grafico.properties(height=altura)
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRADE,
            domainColor=EIXO,
            tickColor=EIXO,
            labelColor=TEXTO_2,
            titleColor=TEXTO_2,
            titleFontWeight="normal",
        )
    )


def _largura(barras: int) -> float | alt.RelativeBandSize:
    """Fixa com poucas barras; com muitas, parte do espaço, para não se tocarem no celular."""
    return 22 if barras <= 10 else alt.RelativeBandSize(0.65)


def risco_por_hora(horas: pd.DataFrame, media: float) -> alt.LayerChart:
    """Colunas com o risco em cada hora em que a empresa voa; a escolhida fica em destaque.

    `horas`: colunas `hora` (texto, como 07:00), `risco` e `escolhida`.
    """
    eixo_x = alt.X("hora:N", sort=None, title="Horário de partida", axis=alt.Axis(labelAngle=0))
    eixo_y = alt.Y("risco:Q", title=None, axis=alt.Axis(format=".0%", tickCount=4))
    dica = [alt.Tooltip("hora:N", title="Partida"), alt.Tooltip("risco:Q", format=".1%")]
    colunas = (
        alt.Chart(horas)
        .mark_bar(width=_largura(len(horas)), cornerRadiusEnd=4)
        .encode(
            eixo_x,
            eixo_y,
            color=alt.condition("datum.escolhida", alt.value(AZUL), alt.value(AZUL_CLARO)),
            tooltip=dica,
        )
    )
    rotulo = (
        alt.Chart(horas[horas["escolhida"]])
        .mark_text(dy=-9, color=TEXTO, fontWeight="bold", fontSize=13)
        .encode(eixo_x, eixo_y, text=alt.Text("risco:Q", format=".0%"))
    )
    regra = (
        alt.Chart(pd.DataFrame({"media": [media]}))
        .mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=TEXTO_2)
        .encode(y="media:Q", tooltip=alt.Tooltip("media:Q", title="Média geral", format=".1%"))
    )
    return _acabamento(colunas + regra + rotulo, 260)


def motivos(fatores: pd.DataFrame) -> alt.LayerChart:
    """Barras para os dois lados do centro: vermelho aumenta o risco, azul diminui.

    `fatores`: colunas `grupo`, `fator` e `texto`. O comprimento é o logaritmo do fator, para
    dobrar (2×) e cair à metade (0,5×) terem o mesmo tamanho.
    """
    dados = fatores.assign(efeito=np.log(fatores["fator"]))
    limite = max(dados["efeito"].abs().max(), 0.2) * 1.25
    eixo_x = alt.X("efeito:Q", scale=alt.Scale(domain=[-limite, limite], nice=False), axis=None)
    eixo_y = alt.Y(
        "grupo:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=260)
    )
    barras = (
        alt.Chart(dados)
        .mark_bar(size=16, cornerRadiusEnd=4)
        .encode(
            eixo_x,
            eixo_y,
            color=alt.condition("datum.efeito > 0", alt.value(VERMELHO), alt.value(AZUL)),
            tooltip=[
                alt.Tooltip("grupo:N", title="Motivo"),
                alt.Tooltip("texto:N", title="Efeito"),
            ],
        )
    )
    camadas = [barras]
    for lado, alinhamento, distancia in (
        (dados[dados["efeito"] >= 0], "left", 5),
        (dados[dados["efeito"] < 0], "right", -5),
    ):
        if not lado.empty:
            camadas.append(
                alt.Chart(lado)
                .mark_text(align=alinhamento, dx=distancia, color=TEXTO)
                .encode(eixo_x, eixo_y, text="texto:N")
            )
    return _acabamento(alt.layer(*camadas), 270)


def calibracao(
    faixas: pd.DataFrame,
    previsto: str = "Risco previsto",
    observado: str = "Voos que atrasaram",
    altura: int = 320,
) -> alt.LayerChart:
    """Chance prevista contra o que aconteceu; na diagonal, a previsão está certa.

    `previsto` e `observado` são os títulos dos eixos.
    """
    topo = float(faixas[["previsto", "real"]].max().max()) * 1.1
    escala = alt.Scale(domain=[0, topo], nice=False)
    eixo = alt.Axis(format=".0%", tickCount=5)
    diagonal = (
        alt.Chart(pd.DataFrame({"previsto": [0, topo], "real": [0, topo]}))
        .mark_line(strokeDash=[6, 4], strokeWidth=1.5, color=TEXTO_2)
        .encode(
            alt.X("previsto:Q", scale=escala, axis=eixo, title=previsto),
            alt.Y("real:Q", scale=escala, axis=eixo, title=observado),
        )
    )
    pontos = (
        alt.Chart(faixas)
        .mark_point(size=110, filled=True, color=AZUL, stroke="white", strokeWidth=2, opacity=1)
        .encode(
            x="previsto:Q",
            y="real:Q",
            tooltip=[
                alt.Tooltip("previsto:Q", format=".1%", title="Previsto"),
                alt.Tooltip("real:Q", format=".1%", title="Observado"),
                alt.Tooltip("voos:Q", format=",", title="Voos"),
            ],
        )
    )
    return _acabamento(diagonal + pontos, altura)


def por_mes(meses: pd.DataFrame) -> alt.LayerChart:
    """ROC AUC por mês. `meses`: colunas `mes`, `serie` e `valor`."""
    ordem = ["Modelo", "Consulta ao histórico"]
    cor = alt.Color(
        "serie:N",
        scale=alt.Scale(domain=ordem, range=[AZUL, "#f47230"]),
        legend=alt.Legend(orient="top", title=None, labelColor=TEXTO_2),
    )
    virgula = alt.Axis(labelExpr="replace(format(datum.value, '.2f'), '.', ',')")
    base = alt.Chart(meses).encode(
        x=alt.X("mes:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("valor:Q", scale=alt.Scale(domain=[0.5, 0.8]), title="ROC AUC", axis=virgula),
        color=cor,
        tooltip=[
            alt.Tooltip("mes:N", title="Mês"),
            alt.Tooltip("serie:N", title="Previsão"),
            alt.Tooltip("valor:Q", format=".3f", title="ROC AUC"),
        ],
    )
    return _acabamento(
        base.mark_line(strokeWidth=2)
        + base.mark_point(size=80, filled=True, stroke="white", strokeWidth=2, opacity=1),
        320,
    )


def _eixo_dos_meses() -> alt.X:
    return alt.X("mes:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True))


def previsto_e_real(meses: pd.DataFrame) -> alt.LayerChart:
    """Taxa de atraso por mês. `meses`: colunas `mes`, `serie` e `taxa`."""
    base = alt.Chart(meses).encode(
        x=_eixo_dos_meses(),
        y=alt.Y("taxa:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5)),
        color=alt.Color(
            "serie:N",
            scale=alt.Scale(domain=["Previsto", "Observado"], range=[AZUL, VERDE]),
            legend=alt.Legend(orient="top", title=None, labelColor=TEXTO_2),
        ),
        tooltip=[
            alt.Tooltip("mes:N", title="Mês"),
            alt.Tooltip("serie:N", title="Taxa"),
            alt.Tooltip("taxa:Q", format=".1%", title="Voos atrasados"),
        ],
    )
    return _acabamento(
        base.mark_line(strokeWidth=2)
        + base.mark_point(size=70, filled=True, stroke="white", strokeWidth=2, opacity=1),
        300,
    )


def vantagem(meses: pd.DataFrame) -> alt.LayerChart:
    """Quanto o modelo erra a menos que o histórico. `meses`: colunas `mes` e `vantagem`.

    Azul e para cima, o modelo ganhou; vermelho e para baixo, perdeu.
    """
    barras = (
        alt.Chart(meses)
        .mark_bar(width=_largura(len(meses)), cornerRadiusEnd=4)
        .encode(
            x=_eixo_dos_meses(),
            y=alt.Y("vantagem:Q", title=None, axis=alt.Axis(format="+.0%", tickCount=5)),
            color=alt.condition("datum.vantagem > 0", alt.value(AZUL), alt.value(VERMELHO)),
            tooltip=[
                alt.Tooltip("mes:N", title="Mês"),
                alt.Tooltip("vantagem:Q", format="+.1%", title="Erro a menos"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=EIXO).encode(y="y:Q")
    return _acabamento(barras + zero, 300)
