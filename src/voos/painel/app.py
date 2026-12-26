"""Painel: o risco de um voo e a prova de que o modelo funciona (ou onde não funciona)."""

import contextlib
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st

from voos.painel import recarga

# Antes dos outros módulos do projeto, para eles virem dos arquivos atuais.
recarga.conferir()

from voos import config, fontes, monitoramento  # noqa: E402
from voos.painel import cartoes, graficos  # noqa: E402
from voos.painel.cartoes import porcento  # noqa: E402
from voos.painel.cores import CLARO, ESCURO, Cores, variaveis_css  # noqa: E402
from voos.previsao import (  # noqa: E402
    DIAS_A_FRENTE,
    DIAS_COM_PREVISAO,
    DIAS_DO_CALENDARIO,
    NOMES_EMPRESAS,
    RISCO_ALTO,
    RISCO_MEDIO,
    Previsor,
    hoje,
    nivel,
    sem_o_fator,
)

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
    "SBIP": "Ipatinga",
    "SBZM": "Juiz de Fora",
    "SBJE": "Jericoacoara",
}


def cores() -> Cores:
    """As do tema que a pessoa está usando; se o navegador não disser, o claro."""
    return ESCURO if st.context.theme.type == "dark" else CLARO


@st.cache_resource
def previsor() -> Previsor:
    return Previsor()


@st.cache_data(ttl=3600, max_entries=200, show_spinner="Consultando a previsão do tempo...")
def clima_da_rota(locais: fontes.Locais, inicio: date, fim: date) -> pd.DataFrame:
    return fontes.previsao_do_tempo(locais, inicio, fim)


def ler_link(p: Previsor) -> None:
    """Na primeira execução, preenche os campos com o voo que veio no endereço da página."""
    estado, link = st.session_state, st.query_params
    if "pronto" in estado:
        return
    estado["pronto"] = True
    if "empresa" in link:
        estado["empresa"] = link["empresa"]
    # Os links antigos trazem a sigla da ANAC; os novos, a da passagem.
    icao = {iata: icao for icao, iata in p.aerodromos["iata"].items()}
    for campo in ("origem", "destino"):
        if campo in link:
            estado[campo] = icao.get(link[campo], link[campo])
    # Um link antigo ou editado à mão não pode quebrar a página: o que não serve é ignorado.
    with contextlib.suppress(ValueError):
        dia = date.fromisoformat(link.get("data", ""))
        if hoje() <= dia <= hoje() + timedelta(days=DIAS_A_FRENTE):
            estado["dia"] = dia
    with contextlib.suppress(ValueError):
        estado["hora_do_link"] = time.fromisoformat(link.get("hora", "")).replace(
            second=0, microsecond=0, tzinfo=None
        )


def escolher(coluna, rotulo: str, campo: str, opcoes: list[str], formato) -> str:
    """Caixa de escolha que volta à primeira opção quando a atual deixa de existir."""
    if st.session_state.get(campo) not in opcoes:
        st.session_state[campo] = opcoes[0]
    return coluna.selectbox(rotulo, opcoes, key=campo, format_func=formato)


def inicio_do_calendario(dia: date) -> date:
    """As próximas duas semanas ou, se o voo for depois delas, as duas em volta dele."""
    if dia <= hoje() + timedelta(days=DIAS_DO_CALENDARIO):
        return hoje() + timedelta(days=1)
    ultimo = hoje() + timedelta(days=DIAS_A_FRENTE - DIAS_DO_CALENDARIO + 1)
    return min(dia - timedelta(days=DIAS_DO_CALENDARIO // 2 - 1), ultimo)


def melhor_dia(opcoes: pd.DataFrame, hora: time, risco: float) -> str:
    """O que a pessoa ganha trocando só o dia, e trocando o dia e a hora."""

    def nome(dia: date) -> str:
        return f"{cartoes.SEMANA[dia.weekday()]} {dia:%d/%m}"

    na_hora = opcoes[opcoes["hora"] == hora]
    so_o_dia = opcoes.loc[na_hora["risco"].idxmin()]
    os_dois = opcoes.loc[opcoes["risco"].idxmin()]
    if porcento(so_o_dia["risco"]) != porcento(risco) and so_o_dia["risco"] < risco:
        texto = (
            f"Sem mudar a hora, o menor risco é **{nome(so_o_dia['dia'])}**: "
            f"{porcento(so_o_dia['risco'])}, contra {porcento(risco)} do voo escolhido."
        )
    else:
        texto = f"Para sair às {hora:%H:%M}, nenhum destes dias tem risco menor que o escolhido."
    menor = min(risco, so_o_dia["risco"])
    if porcento(os_dois["risco"]) != porcento(menor) and os_dois["risco"] < menor:
        texto += (
            f" Mudando também a hora, é **{nome(os_dois['dia'])} às {os_dois['hora']:%H:%M}**: "
            f"{porcento(os_dois['risco'])}."
        )
    return texto


def licao_das_escolhas() -> str:
    """O que aconteceu, no teste, com quem seguiria a sugestão do calendário."""
    escolhas = json.loads((config.MODELOS / "antecedencia.json").read_text(encoding="utf-8"))[
        "escolhas"
    ]

    def queda(troca: str) -> str:
        e = escolhas[troca]
        return f"de {porcento(e['ao_acaso'], 1)} para {porcento(e['menor_risco'], 1)}"

    return (
        f"Nos voos do teste, ficar com o melhor dia sem mudar a hora baixou os atrasos "
        f"{queda('dia')}; ficar com a melhor hora do mesmo dia, {queda('hora')}. "
        "As horas são as que a empresa voou nesta rota nos últimos meses: confira se há voo no dia."
    )


def meu_voo() -> None:
    p, tema = previsor(), cores()
    estado = st.session_state
    ler_link(p)
    iata = p.aerodromos["iata"]

    def cidade(sigla: str) -> str:
        return CIDADES.get(sigla) or p.aerodromos.loc[sigla, "municipio"]

    def opcoes(coluna: str, rotas: pd.DataFrame) -> list[str]:
        """Do que tem mais voos para o que tem menos."""
        return list(rotas.groupby(coluna)["voos"].sum().sort_values(ascending=False).index)

    def aeroporto(sigla: str) -> str:
        return f"{iata[sigla]} · {cidade(sigla)}"

    with st.container(key="cartao-campos"):
        c1, c2, c3, c4, c5 = st.columns([1.1, 1.8, 1.8, 1.4, 1])
        empresa = escolher(
            c1, "Empresa", "empresa", opcoes("empresa", p.rotas), lambda s: NOMES_EMPRESAS.get(s, s)
        )
        rotas = p.rotas[p.rotas["empresa"] == empresa]
        origem = escolher(c2, "De", "origem", opcoes("origem", rotas), aeroporto)
        rotas = rotas[rotas["origem"] == origem]
        destino = escolher(c3, "Para", "destino", opcoes("destino", rotas), aeroporto)
        horas = list(rotas[rotas["destino"] == destino]["horas"].iloc[0])

        estado.setdefault("dia", hoje() + timedelta(days=1))
        # A página pode ficar aberta de um dia para o outro.
        estado["dia"] = max(estado["dia"], hoje())
        ultimo_dia = hoje() + timedelta(days=DIAS_A_FRENTE)
        dia = c4.date_input(
            "Data", key="dia", min_value=hoje(), max_value=ultimo_dia, format="DD/MM/YYYY"
        )
        if estado.get("rota_da_hora") != (empresa, origem, destino):
            estado["rota_da_hora"] = (empresa, origem, destino)
            estado["hora"] = estado.pop("hora_do_link", time(horas[len(horas) // 2]))
        hora = c5.time_input("Partida", key="hora", help="Hora local, da passagem.")
    if dia is None or hora is None:
        st.info("Escolha a data e a hora da partida.")
        return
    st.query_params.from_dict(
        {
            "empresa": empresa,
            "origem": iata[origem],
            "destino": iata[destino],
            "data": dia.isoformat(),
            "hora": f"{hora:%H:%M}",
        }
    )

    distante = dia > hoje() + timedelta(days=DIAS_COM_PREVISAO)
    comeco = inicio_do_calendario(dia)
    previsao_do_tempo, falhou = None, False
    try:
        # A mesma consulta serve para o voo e para o calendário.
        previsao_do_tempo = p.buscar_clima(origem, destino, min(dia, comeco), obter=clima_da_rota)
    except (httpx.HTTPError, RuntimeError):
        falhou = True
    tempo = None if distante else previsao_do_tempo
    if distante:
        st.info(
            f"Faltam mais de {DIAS_COM_PREVISAO} dias: a previsão do tempo ainda erra demais e "
            "fica fora da conta."
        )
    elif falhou:
        st.info(
            "O serviço de previsão do tempo não respondeu. O risco abaixo não considera o tempo."
        )

    # A hora escolhida entra com os minutos; as outras, na hora cheia.
    horarios = sorted({time(h) for h in horas if h != hora.hour} | {hora})
    voos = p.prever(
        empresa, origem, destino, [datetime.combine(dia, h) for h in horarios], clima=tempo
    )
    escolhido = horarios.index(hora)
    risco = float(voos["risco"].iloc[escolhido])

    st.html(
        cartoes.bilhete(
            empresa=NOMES_EMPRESAS.get(empresa, empresa),
            origem=(iata[origem], cidade(origem)),
            destino=(iata[destino], cidade(destino)),
            dia=dia,
            hora=hora,
            risco=risco,
            media=p.taxa_geral,
            nivel=nivel(risco, p.taxa_geral),
            cores=tema,
        )
    )

    esquerda, direita = st.columns([1.9, 1])
    with esquerda.container(key="cartao-horas", height="stretch"):
        st.subheader("Risco por horário")
        melhor = voos["risco"].idxmin()
        if voos["risco"].iloc[melhor] < risco * 0.8:
            st.write(
                f"Nesta rota, o horário de menor risco é **{horarios[melhor]:%H:%M}**, "
                f"com {porcento(voos['risco'].iloc[melhor])}."
            )
        tabela_horas = pd.DataFrame(
            {
                "hora": [f"{h:%H:%M}" for h in horarios],
                "risco": voos["risco"],
                "escolhida": [h == hora for h in horarios],
            }
        )
        st.altair_chart(graficos.risco_por_hora(tabela_horas, p.taxa_geral, tema), width="stretch")
        st.caption(
            "Só as horas em que a empresa voa esta rota. Linha tracejada: média recente dos voos "
            f"domésticos, {porcento(p.taxa_geral)}."
        )
    with direita.container(key="cartao-tamanho", height="stretch"):
        st.subheader("Se atrasar, será muito?")
        chances, medias = voos.iloc[escolhido], p.tamanho.medias
        st.html(
            cartoes.se_atrasar(
                (f"Passar de {nome}", float(chances[limite]), medias[limite])
                for nome, limite in (("1 hora", "mais_de_1h"), ("2 horas", "mais_de_2h"))
            )
        )
        st.caption(
            "Só vale se o voo sair com mais de 30 minutos de atraso. "
            "A média é a dos voos que atrasaram desde abril de 2024."
        )

    opcoes_de_voo = p.calendario(
        empresa, origem, destino, comeco, horarios, clima=previsao_do_tempo
    )
    with st.container(key="cartao-calendario"):
        st.subheader("Qual o melhor dia para voar?")
        st.write(melhor_dia(opcoes_de_voo, hora, risco))
        st.html(cartoes.calendario(opcoes_de_voo, (dia, hora), p.taxa_geral))
        st.caption(licao_das_escolhas())

    fatores = p.motivos(voos.iloc[[escolhido]]).iloc[0]
    # Dobrar (2×) e cair à metade (0,5×) pesam o mesmo, como no tamanho das barras.
    fatores = fatores.reindex(np.log(fatores).abs().sort_values(ascending=False).index)
    tabela = pd.DataFrame({"grupo": fatores.index, "fator": fatores.to_numpy()})
    tabela["texto"] = tabela["fator"].map(lambda f: f"{f:.2f}×".replace(".", ","))
    with st.container(key="cartao-motivos"):
        st.subheader("O que pesou nesta previsão")
        esquerda, direita = st.columns([1, 1.5], gap="large")
        # Só os que mudam o número que está na tela.
        principais = [
            (grupo, risco, sem)
            for grupo, fator in fatores.items()
            if porcento(sem := sem_o_fator(risco, fator)) != porcento(risco)
        ]
        esquerda.html(cartoes.motivos(principais[:4]))
        direita.altair_chart(graficos.motivos(tabela, tema), width="stretch")
        st.caption(
            "O gráfico mostra quanto cada grupo de informações multiplica a chance de atraso, em "
            "relação ao voo médio. É como o modelo fez a conta, não uma prova de causa."
        )

    with st.expander("Ver os números em tabela"):
        a, b = st.columns(2)
        a.dataframe(
            tabela_horas[["hora", "risco"]].assign(
                risco=lambda t: t["risco"].map(lambda r: porcento(r, 1))
            ),
            hide_index=True,
        )
        b.dataframe(tabela[["grupo", "texto"]], hide_index=True)
    st.caption(
        f"Risco baixo é menos de {cartoes.vezes(RISCO_MEDIO)} a média, e alto, "
        f"{cartoes.vezes(RISCO_ALTO)} ou mais. O endereço desta página guarda o voo escolhido: "
        "copie para compartilhar."
    )


def confianca() -> None:
    tema = cores()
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
        border=True,
        label="Atrasos entre os 10% de maior risco",
        value=porcento(modelo["acerto_top10"]),
        help=f"Na consulta ao histórico: {porcento(historico['acerto_top10'])}.",
    )
    b.metric("Atrasos em todos os voos", porcento(modelo["taxa_real"]), border=True)
    c.metric(
        border=True,
        label="ROC AUC",
        value=f"{modelo['roc_auc']:.3f}".replace(".", ","),
        help="0,5 é sorteio; 1 é acertar sempre a ordem dos riscos.",
    )

    esquerda, direita = st.columns(2)
    with esquerda.container(key="cartao-calibracao", height="stretch"):
        st.markdown("**Quando ele diz 20%, atrasa 20%?**")
        st.caption("Cada ponto é um décimo dos voos. Sobre a linha tracejada, a resposta é sim.")
        st.altair_chart(
            graficos.calibracao(pd.DataFrame(resumo["calibracao"]), cores=tema), width="stretch"
        )
    with direita.container(key="cartao-meses", height="stretch"):
        st.markdown("**Ele ganha da consulta ao histórico todo mês?**")
        st.caption("Capacidade de separar os voos que atrasam dos que não atrasam.")
        meses = pd.DataFrame(
            [
                {"mes": f"{mes[5:]}/{mes[2:4]}", "serie": serie, "valor": valores[nome]["roc_auc"]}
                for mes, valores in resumo["por_mes"].items()
                for nome, serie in (("modelo", "Modelo"), ("historico", "Consulta ao histórico"))
            ]
        )
        st.altair_chart(graficos.por_mes(meses, tema), width="stretch")

    with st.container(key="cartao-muito"):
        st.markdown("**Quando atrasa, ele sabe se será muito?**")
        um, dois = resumo["tamanho"]["mais_de_1h"], resumo["tamanho"]["mais_de_2h"]
        atrasados = f"{um['voos']:,}".replace(",", ".")
        st.caption(
            f"Só os {atrasados} voos do teste que atrasaram. Cada ponto é um décimo deles. "
            "Ele errou menos do que dizer sempre a média em "
            f"{um['meses_em_que_ganha_da_media']} de {um['meses']} meses para 1 hora e em "
            f"{dois['meses_em_que_ganha_da_media']} de {dois['meses']} para 2 horas."
        )
        for coluna, medida, limite in zip(
            st.columns(2, gap="large"), (um, dois), ("1 hora", "2 horas"), strict=True
        ):
            faixas = pd.DataFrame(medida["calibracao"])
            titulos = f"Chance prevista de passar de {limite}", f"Passaram de {limite}"
            grafico = graficos.calibracao(faixas, *titulos, altura=260, cores=tema)
            coluna.altair_chart(grafico, width="stretch")

    st.markdown("**E com mais dias de antecedência?**")
    st.caption(
        "ROC AUC dos mesmos voos, previstos com o tempo que se anunciava dias antes. Depois de "
        f"{DIAS_COM_PREVISAO} dias ele atrapalha, e o painel deixa de usar."
    )
    antes = json.loads((config.MODELOS / "antecedencia.json").read_text(encoding="utf-8"))
    linhas = [
        {
            "Dias antes do voo": "{} a {}".format(*faixa["dias"]),
            "Com a previsão do tempo": f"{faixa['com_tempo']['roc_auc']:.3f}".replace(".", ","),
            "Sem ela": f"{faixa['sem_tempo']['roc_auc']:.3f}".replace(".", ","),
        }
        for faixa in antes["por_antecedencia"]
    ]
    st.dataframe(pd.DataFrame(linhas), hide_index=True)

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
        "\\* Experimento com os atrasos de 8 a 2 dias antes do voo. A ANAC só publica os dados "
        "cerca de um mês depois, então esta versão não poderia ser usada na prática. A diferença "
        "para o modelo é praticamente zero: esperar a publicação não custa desempenho."
    )


def acompanhamento() -> None:
    tema = cores()
    meses = json.loads((config.MODELOS / "monitoramento.json").read_text(encoding="utf-8"))["meses"]
    ultimo = meses[-1]
    nome = monitoramento.nome_do_mes(ultimo["mes"])
    if ultimo["alertas"]:
        st.warning(f"**{nome}: atenção.** " + " ".join(ultimo["alertas"]), icon="⚠️")
    else:
        st.success(f"**{nome}: sem alertas.** O modelo ficou dentro do esperado.", icon="✅")
    ganhou = sum(m["modelo"]["log_loss"] < m["historico"]["log_loss"] for m in meses)
    st.write(
        f"Cada mês foi previsto por um modelo que não o viu. Em **{ganhou} de {len(meses)}** meses "
        "ele errou menos do que uma consulta simples ao histórico."
    )

    def rotulo(mes: dict) -> str:
        return f"{mes['mes'][5:]}/{mes['mes'][2:4]}"

    esquerda, direita = st.columns(2)
    with esquerda.container(key="cartao-previsto", height="stretch"):
        st.markdown("**Voos atrasados: previsto e observado**")
        st.caption("Em meses fora do padrão, o modelo demora a perceber que o nível mudou.")
        taxas = pd.DataFrame(
            [
                {"mes": rotulo(m), "serie": serie, "taxa": m["modelo"][campo]}
                for m in meses
                for serie, campo in (("Previsto", "taxa_prevista"), ("Observado", "taxa_real"))
            ]
        )
        st.altair_chart(graficos.previsto_e_real(taxas, tema), width="stretch")
    with direita.container(key="cartao-vantagem", height="stretch"):
        st.markdown("**Quanto ele erra a menos que o histórico**")
        st.caption("Diferença de log loss. Abaixo de zero, a consulta simples teria sido melhor.")
        ganhos = pd.DataFrame(
            [
                {
                    "mes": rotulo(m),
                    "vantagem": 1 - m["modelo"]["log_loss"] / m["historico"]["log_loss"],
                }
                for m in meses
            ]
        )
        st.altair_chart(graficos.vantagem(ganhos, tema), width="stretch")

    st.markdown("**Mês a mês**")
    st.caption("As colunas de 1 hora contam só os voos que atrasaram.")
    linhas = [
        {
            "Mês": monitoramento.nome_do_mes(m["mes"]),
            "Previsto": porcento(m["modelo"]["taxa_prevista"], 1),
            "Observado": porcento(m["modelo"]["taxa_real"], 1),
            "ROC AUC": f"{m['modelo']['roc_auc']:.3f}".replace(".", ","),
            "Passaram de 1 h (previsto)": porcento(m["tamanho"]["mais_de_1h"]["taxa_prevista"], 1),
            "Passaram de 1 h (observado)": porcento(m["tamanho"]["mais_de_1h"]["taxa_real"], 1),
            "Alertas": " ".join(m["alertas"]) or "–",
        }
        for m in reversed(meses)
    ]
    st.dataframe(pd.DataFrame(linhas), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Meu voo vai atrasar?", page_icon="✈️", layout="wide")
    estilo = Path(__file__).with_name("estilo.css").read_text(encoding="utf-8")
    st.html(f"<style>{variaveis_css(cores())}\n{estilo}</style>")
    treino = json.loads((config.MODELOS / "treino.json").read_text(encoding="utf-8"))
    ano, mes = treino["ultimo_mes"].split("-")
    st.html(
        cartoes.cabecalho(
            "Meu voo vai atrasar?",
            f"Voos domésticos no Brasil. Dados da ANAC até {mes}/{ano} e previsão do tempo do "
            '<a href="https://open-meteo.com/" target="_blank">Open-Meteo</a>. '
            '<a href="https://github.com/gbcode98/previsao-atraso-voos" target="_blank">'
            "Código e metodologia</a>.",
        )
    )
    voo, prova, meses = st.tabs(["Meu voo", "Dá para confiar?", "Como ele está indo?"])
    with voo:
        meu_voo()
    with prova:
        confianca()
    with meses:
        acompanhamento()


main()
