"""Os pedaços do painel feitos em HTML: o bilhete com o risco, os 100 aviões e os motivos."""

from collections.abc import Iterable
from datetime import date, time
from html import escape
from urllib.parse import quote

import pandas as pd

from voos.painel.cores import CLARO, Cores

SEMANA = ("seg.", "ter.", "qua.", "qui.", "sex.", "sáb.", "dom.")
# O sinal acompanha a cor: quem não distingue as cores lê o selo do mesmo jeito.
SINAIS = {"baixo": "✓", "médio": "!", "alto": "▲"}
AVIAO = (
    "M21 16v-2l-8-5V3.5a1.5 1.5 0 0 0-3 0V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5z"
)


# Quantas colunas do calendário cabem na tela de um celular.
HORAS_NO_CELULAR = 5


def porcento(valor: float, casas: int = 0) -> str:
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def vezes(valor: float) -> str:
    return f"{valor:.1f}×".replace(".", ",")


def _imagem(desenho: str, caixa: str, classe: str, rotulo: str = "") -> str:
    """Um SVG como imagem: o Streamlit apaga os que vêm soltos no HTML."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{caixa}">{desenho}</svg>'
    return f'<img class="{classe}" alt="{escape(rotulo)}" src="data:image/svg+xml,{quote(svg)}">'


def _arco() -> str:
    """O caminho do voo, de uma ponta à outra do bilhete."""
    return _imagem(
        '<path d="M8 84Q200 -44 392 84" fill="none" stroke="#5f8cc4" stroke-width="2" '
        'stroke-dasharray="2 8" stroke-linecap="round"/>'
        '<circle cx="8" cy="84" r="5" fill="#84b9f3"/><circle cx="392" cy="84" r="5" '
        f'fill="#84b9f3"/><path fill="#ffffff" d="{AVIAO}" '
        'transform="translate(200 20) scale(1.5) rotate(90) translate(-11.5 -12)"/>',
        "0 0 400 92",
        "arco",
    )


def _aviao(cor: str, graus: int, classe: str) -> str:
    desenho = f'<path fill="{cor}" d="{AVIAO}" transform="rotate({graus} 12 12)"/>'
    return _imagem(desenho, "0 0 24 24", classe)


def cabecalho(titulo: str, texto: str) -> str:
    return (
        f'<header class="topo"><span class="marca">{_aviao("#ffffff", 45, "")}</span>'
        f"<div><h1>{escape(titulo)}</h1><p>{texto}</p></div></header>"
    )


def em_cada_100(risco: float) -> int:
    return max(1, round(risco * 100))


def avioes(atrasam: int, cores: Cores = CLARO) -> str:
    """Cem aviões em 5 filas de 20; os que atrasam vêm juntos, no começo."""
    desenhos = "".join(
        f'<path fill="{cores.vermelho if i < atrasam else cores.apagado}" d="{AVIAO}" '
        f'transform="translate({i % 20 * 24} {i // 20 * 27}) rotate(90 11.5 12) scale(.92)"/>'
        for i in range(100)
    )
    rotulo = f"De 100 aviões, {atrasam} estão pintados: são os que atrasam."
    return _imagem(desenhos, "0 0 480 135", "avioes", rotulo)


def bilhete(
    *,
    empresa: str,
    origem: tuple[str, str],
    destino: tuple[str, str],
    dia: date,
    hora: time,
    risco: float,
    media: float,
    nivel: str,
    cores: Cores = CLARO,
) -> str:
    """O voo de um lado e o risco do outro. `origem` e `destino`: sigla e cidade."""

    def ponta(rotulo: str, local: tuple[str, str]) -> str:
        sigla, cidade = map(escape, local)
        return f"<div><small>{rotulo}</small><b>{sigla}</b><span>{cidade}</span></div>"

    def dado(rotulo: str, valor: str) -> str:
        return f"<div><small>{rotulo}</small><strong>{escape(valor)}</strong></div>"

    atrasam = em_cada_100(risco)
    classe = {"baixo": "baixo", "médio": "medio", "alto": "alto"}[nivel]
    return f"""
<section class="bilhete">
  <div class="voo">
    <div class="rota">
      {ponta("De", origem)}
      {_aviao("#84b9f3", 90, "seta")}
      {ponta("Para", destino)}
    </div>
    {_arco()}
    <div class="dados">
      {dado("Empresa", empresa)}
      {dado("Data", f"{SEMANA[dia.weekday()]} {dia:%d/%m/%Y}")}
      {dado("Partida", f"{hora:%H:%M}")}
    </div>
  </div>
  <div class="resposta">
    <div class="numero">
      <span class="risco">{porcento(risco)}</span>
      <span class="selo {classe}">{SINAIS[nivel]} Risco {nivel}</span>
    </div>
    <p>de chance de sair com <strong>mais de 30 min de atraso</strong>. É
    {vezes(risco / media)} a média recente dos voos domésticos ({porcento(media)}).</p>
    {avioes(atrasam, cores)}
    <p class="legenda"><i class="atrasa"></i>De cada 100 voos como este, cerca de
    <strong>{atrasam}</strong> {"atrasa" if atrasam == 1 else "atrasam"}</p>
  </div>
</section>"""


def se_atrasar(linhas: Iterable[tuple[str, float, float]]) -> str:
    """Uma barra por limite: nome, chance e média. O risco vertical na barra é a média."""
    barras = "".join(
        f'<div class="medida"><div><span>{escape(nome)}</span><b>{porcento(chance)}</b></div>'
        f'<div class="trilho"><i style="width:{chance * 100:.1f}%"></i>'
        f'<u style="left:{media * 100:.1f}%"></u></div>'
        f"<small>média dos voos que atrasam: {porcento(media)}</small></div>"
        for nome, chance, media in linhas
    )
    return f'<div class="medidas">{barras}</div>'


def calendario(opcoes: pd.DataFrame, escolhido: tuple[date, time], media: float) -> str:
    """Um dia por linha e uma hora por coluna; quanto mais azul, maior o risco.

    `opcoes`: colunas `dia`, `hora`, `risco` e `com_tempo`. A cor cheia é o triplo da média, para
    duas rotas diferentes poderem ser comparadas.
    """
    horas = sorted(opcoes["hora"].unique())
    melhor = opcoes["risco"].idxmin()
    titulos = "".join(f'<th scope="col">{h:%H:%M}</th>' for h in horas)
    linhas, tinha_tempo = [], False
    for dia, do_dia in opcoes.groupby("dia"):
        com_tempo = bool(do_dia["com_tempo"].iloc[0])
        if tinha_tempo and not com_tempo:
            linhas.append(
                f'<tr class="divisa"><td colspan="{len(horas) + 1}">'
                "<span>Daqui em diante, sem a previsão do tempo</span></td></tr>"
            )
        tinha_tempo = com_tempo
        celulas = []
        for opcao in do_dia.sort_values("hora").itertuples():
            classes = [
                nome
                for nome, vale in (
                    ("escolhido", (dia, opcao.hora) == escolhido),
                    ("melhor", opcao.Index == melhor),
                )
                if vale
            ]
            classe = f' class="{" ".join(classes)}"' if classes else ""
            cor = 0.8 * min(opcao.risco / (3 * media), 1)
            celulas.append(f'<td{classe} style="--p:{cor:.2f}">{porcento(opcao.risco)}</td>')
        nome = f"{SEMANA[dia.weekday()]} {dia:%d/%m}"
        linhas.append(f'<tr><th scope="row">{nome}</th>{"".join(celulas)}</tr>')
    marcas = '<span><i class="melhor"></i>menor risco</span>'
    if ((opcoes["dia"] == escolhido[0]) & (opcoes["hora"] == escolhido[1])).any():
        marcas = f'<span><i class="escolhido"></i>o voo escolhido</span>{marcas}'
    if len(horas) > HORAS_NO_CELULAR:
        marcas += '<span class="deslize">↔ deslize para ver todas as horas</span>'
    return (
        '<div class="calendario"><table><thead><tr><th scope="col">Dia</th>'
        f"{titulos}</tr></thead><tbody>{''.join(linhas)}</tbody></table></div>"
        f'<p class="marcas">{marcas}</p>'
    )


def motivos(linhas: Iterable[tuple[str, float, float]]) -> str:
    """Uma frase por motivo: nome, risco com ele e risco sem ele."""
    itens = "".join(
        f'<li><i class="{"sobe" if com > sem else "desce"}">{"▲" if com > sem else "▼"}</i>'
        f"<div><b>{escape(nome)}</b><span>{'aumenta' if com > sem else 'diminui'} o risco: "
        f"sem isso, seria {porcento(sem)}</span></div></li>"
        for nome, com, sem in linhas
    )
    if not itens:
        return "<p>Nada pesou muito: o risco deste voo é parecido com o do voo médio.</p>"
    return f'<ul class="motivos">{itens}</ul>'
