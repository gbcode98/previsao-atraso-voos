"""Painel: o risco de um voo e a prova de que o modelo funciona (ou onde não funciona)."""

import json
from datetime import date, datetime, time, timedelta

import httpx
import pandas as pd
import streamlit as st

from voos import config
from voos.painel import graficos
from voos.previsao import DIAS_COM_PREVISAO, NOMES_EMPRESAS, Previsor

NOMES_TESTE = {
    "media": "Mesma taxa para todos",
    "historico": "Consulta ao histórico",
    "logistica": "Regressão logística",
    "modelo": "Modelo (LightGBM)",
    "sem_clima": "Modelo sem previsão do tempo",
    "sem_historico": "Modelo sem histórico de atrasos",
    "com_dados_diarios": "Modelo com atrasos de dias antes*",
}

# Onde o município do cadastro não basta para reconhecer o aeroporto.
CIDADES = {
    "SBGR": "São Paulo, Guarulhos",
    "SBSP": "São Paulo, Congonhas",
    "SBKP": "Campinas, Viracopos",
    "SBGL": "Rio de Janeiro, Galeão",
    "SBRJ": "Rio de Janeiro, Santos Dumont",
    "SBCF": "Belo Horizonte, Confins",
    "SBBH": "Belo Horizonte, Pampulha",
}


def porcento(valor: float, casas: int = 0) -> str:
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def vezes(valor: float) -> str:
    return f"{valor:.1f}×".replace(".", ",")


@st.cache_resource
def previsor() -> Previsor:
    return Previsor()


@st.cache_data(ttl=3600, show_spinner="Consultando a previsão do tempo...")
def clima(origem: str, destino: str, dia: date) -> pd.DataFrame | None:
    return previsor().buscar_clima(origem, destino, dia)


def meu_voo() -> None:
    p = previsor()

    def aeroporto(sigla: str) -> str:
        return f"{CIDADES.get(sigla) or p.aerodromos.loc[sigla, 'municipio']} ({sigla})"

    def opcoes(coluna: str, rotas: pd.DataFrame) -> list[str]:
        """Do que tem mais voos para o que tem menos."""
        return list(rotas.groupby(coluna)["voos"].sum().sort_values(ascending=False).index)

    c1, c2, c3, c4, c5 = st.columns([1.1, 2, 2, 1.2, 1])
    empresa = c1.selectbox(
        "Empresa",
        opcoes("empresa", p.rotas),
        format_func=lambda s: NOMES_EMPRESAS.get(s, s),
    )
    rotas = p.rotas[p.rotas["empresa"] == empresa]
    origem = c2.selectbox("De", opcoes("origem", rotas), format_func=aeroporto)
    rotas = rotas[rotas["origem"] == origem]
    destino = c3.selectbox("Para", opcoes("destino", rotas), format_func=aeroporto)
    horas = list(rotas[rotas["destino"] == destino]["horas"].iloc[0])
    dia = c4.date_input(
        "Data", date.today() + timedelta(days=1), min_value=date.today(), format="DD/MM/YYYY"
    )
    hora = c5.time_input("Partida", time(horas[len(horas) // 2]), help="Hora local, da passagem.")

    aviso = None
    try:
        tempo = clima(origem, destino, dia)
        if tempo is None:
            aviso = (
                f"Sem previsão do tempo para esta data (ela só alcança {DIAS_COM_PREVISAO} dias). "
                "O risco abaixo usa só a rota, o horário e o histórico."
            )
    except (httpx.HTTPError, RuntimeError):
        tempo = None
        aviso = (
            "O serviço de previsão do tempo não respondeu. O risco abaixo não considera o tempo."
        )
    if aviso:
        st.info(aviso)

    # A hora escolhida entra com os minutos; as outras, na hora cheia.
    horarios = sorted({time(h) for h in horas if h != hora.hour} | {hora})
    voos = p.prever(
        empresa, origem, destino, [datetime.combine(dia, h) for h in horarios], clima=tempo
    )
    escolhido = horarios.index(hora)
    risco = float(voos["risco"].iloc[escolhido])

    esquerda, direita = st.columns([1, 2], gap="large")
    with esquerda:
        st.metric("Chance de sair com mais de 30 min de atraso", porcento(risco))
        st.write(
            f"É **{vezes(risco / p.taxa_geral)}** a média recente dos voos domésticos "
            f"({porcento(p.taxa_geral)}). De cada 100 voos como este, "
            f"cerca de **{max(1, round(risco * 100))}** atrasam."
        )
        melhor = voos["risco"].idxmin()
        if voos["risco"].iloc[melhor] < risco * 0.8:
            st.write(
                f"O horário de menor risco nesta rota é **{horarios[melhor]:%H:%M}**, "
                f"com {porcento(voos['risco'].iloc[melhor])}."
            )
    with direita:
        st.markdown("**Risco por horário, nas horas em que a empresa voa esta rota**")
        st.caption(f"Linha tracejada: média recente dos voos domésticos, {porcento(p.taxa_geral)}.")
        tabela_horas = pd.DataFrame(
            {
                "hora": [f"{h:%H:%M}" for h in horarios],
                "risco": voos["risco"],
                "escolhida": [h == hora for h in horarios],
            }
        )
        st.altair_chart(graficos.risco_por_hora(tabela_horas, p.taxa_geral), width="stretch")

    st.markdown("**O que pesou nesta previsão**")
    st.caption(
        "Quanto cada grupo de informações multiplica a chance de atraso, em relação ao voo médio. "
        "É como o modelo fez a conta, não uma prova de causa."
    )
    fatores = p.motivos(voos.iloc[[escolhido]]).iloc[0]
    fatores = fatores.reindex(fatores.sub(1).abs().sort_values(ascending=False).index)
    tabela = pd.DataFrame({"grupo": fatores.index, "fator": fatores.to_numpy()})
    tabela["texto"] = tabela["fator"].map(lambda f: f"{f:.2f}×".replace(".", ","))
    st.altair_chart(graficos.motivos(tabela), width="stretch")

    with st.expander("Ver os números em tabela"):
        a, b = st.columns(2)
        a.dataframe(
            tabela_horas[["hora", "risco"]].assign(
                risco=lambda t: t["risco"].map(lambda r: porcento(r, 1))
            ),
            hide_index=True,
        )
        b.dataframe(tabela[["grupo", "texto"]], hide_index=True)


def confianca() -> None:
    resumo = json.loads((config.MODELOS / "avaliacao.json").read_text(encoding="utf-8"))
    modelo, historico = resumo["geral"]["modelo"], resumo["geral"]["historico"]
    inicio, fim = (f"{mes[5:]}/{mes[:4]}" for mes in resumo["periodo"])
    voos = f"{resumo['voos']:,}".replace(",", ".")
    st.write(
        f"O teste usa **{voos}** voos de {inicio} a {fim}, que o modelo não viu. A cada mês ele "
        "foi treinado de novo só com o que a ANAC já tinha publicado até ali."
    )
    a, b, c = st.columns(3)
    a.metric(
        "Atrasos entre os 10% de maior risco",
        porcento(modelo["acerto_top10"]),
        help=f"Na consulta ao histórico: {porcento(historico['acerto_top10'])}.",
    )
    b.metric("Atrasos em todos os voos", porcento(modelo["taxa_real"]))
    c.metric(
        "ROC AUC",
        f"{modelo['roc_auc']:.3f}".replace(".", ","),
        help="0,5 é sorteio; 1 é acertar sempre a ordem dos riscos.",
    )

    esquerda, direita = st.columns(2, gap="large")
    with esquerda:
        st.markdown("**Quando ele diz 20%, atrasa 20%?**")
        st.caption("Cada ponto é um décimo dos voos. Sobre a linha tracejada, a resposta é sim.")
        st.altair_chart(graficos.calibracao(pd.DataFrame(resumo["calibracao"])), width="stretch")
    with direita:
        st.markdown("**Ele ganha da consulta ao histórico todo mês?**")
        st.caption("Capacidade de separar os voos que atrasam dos que não atrasam.")
        meses = pd.DataFrame(
            [
                {"mes": f"{mes[5:]}/{mes[2:4]}", "serie": serie, "valor": valores[nome]["roc_auc"]}
                for mes, valores in resumo["por_mes"].items()
                for nome, serie in (("modelo", "Modelo"), ("historico", "Consulta ao histórico"))
            ]
        )
        st.altair_chart(graficos.por_mes(meses), width="stretch")

    st.markdown("**Todas as comparações**")
    linhas = [
        {
            "Previsão": NOMES_TESTE[nome],
            # A taxa única não ordena os voos; o ROC AUC dela não quer dizer nada.
            "ROC AUC": "–" if nome == "media" else f"{v['roc_auc']:.3f}".replace(".", ","),
            "Log loss": f"{v['log_loss']:.4f}".replace(".", ","),
            "Atrasos nos 10% de maior risco": "–"
            if nome == "media"
            else porcento(v["acerto_top10"], 1),
        }
        for nome, v in resumo["geral"].items()
    ]
    st.dataframe(pd.DataFrame(linhas), hide_index=True)
    st.caption(
        "* Experimento com os atrasos de 8 a 2 dias antes do voo. A ANAC só publica os dados cerca "
        "de um mês depois, então esta versão não poderia ser usada na prática. A diferença para o "
        "modelo é praticamente zero: esperar a publicação não custa desempenho."
    )


def main() -> None:
    st.set_page_config(page_title="Meu voo vai atrasar?", page_icon="✈️", layout="wide")
    st.title("Meu voo vai atrasar?")
    treino = json.loads((config.MODELOS / "treino.json").read_text(encoding="utf-8"))
    ano, mes = treino["ultimo_mes"].split("-")
    st.caption(
        f"Voos domésticos no Brasil. Dados da ANAC até {mes}/{ano} e previsão do tempo do "
        "Open-Meteo."
    )
    voo, prova = st.tabs(["Meu voo", "Dá para confiar?"])
    with voo:
        meu_voo()
    with prova:
        confianca()


main()
