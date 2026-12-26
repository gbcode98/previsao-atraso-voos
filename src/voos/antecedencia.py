"""Até quantos dias antes a previsão do tempo ajuda, e se vale trocar o dia ou a hora do voo.

O modelo aprende com a previsão da véspera, mas o painel também responde sobre a semana que vem.
Aqui os voos do teste são previstos com o que o Open-Meteo dizia de 1 a 14 dias antes, a partir das
rodadas antigas do mesmo modelo de tempo que o painel recebe.
"""

import numpy as np
import pandas as pd

from voos import atributos, avaliacao, config, limpeza
from voos.modelo import apagar_tempo, treinar
from voos.previsao import DIAS_COM_PREVISAO

DIAS = 14
# Uma rodada a cada 4 dias: com todas, o download passaria do limite diário do serviço gratuito.
ENTRE_RODADAS = 4
FAIXAS = ((1, 3), (4, 7), (8, 10), (11, 14))
# O que a pessoa pode trocar, o que fica igual e o mínimo de opções para haver escolha.
ESCOLHAS = {
    "dia": (["hora"], 7),
    "hora": (["dia"], 4),
    "dia_e_hora": ([], 20),
}


def rodadas() -> pd.DatetimeIndex:
    """Os dias das rodadas que alcançam os meses do teste."""
    inicio, fim = (pd.Period(mes, "M") for mes in avaliacao.TESTE)
    primeira = inicio.start_time - pd.Timedelta(days=DIAS - 1)
    ultima = fim.end_time.normalize() - pd.Timedelta(days=1)
    return pd.date_range(primeira, ultima, freq=f"{ENTRE_RODADAS}D")


def medir(parametros: dict, arvores: int) -> pd.DataFrame:
    """Cada voo do teste, uma vez por rodada que o alcança, previsto com e sem o tempo dela.

    Os modelos são os do teste: para cada mês, um treinado só com o que já estava publicado.
    """
    voos = pd.read_parquet(config.ATRIBUTOS)
    meses = pd.period_range(*avaliacao.TESTE, freq="M")
    modelos = {
        mes.start_time: treinar(
            avaliacao.recorte(voos, None, str(mes - config.MESES_ATE_PUBLICAR)), parametros, arvores
        )
        for mes in meses
    }
    con = limpeza.conectar()
    con.execute(f"create temp table voos as from '{config.VOOS.as_posix()}'")
    atributos.calcular_historico(con, [str(mes) for mes in meses])
    partes = []
    for rodada in rodadas():
        atributos.carregar_clima(
            con, (config.BRUTO_RODADAS / f"{rodada:%Y-%m-%d}.parquet").as_posix()
        )
        con.execute(
            f"""
            create or replace temp view alvo as select * from voos
            where partida_prevista::date - date '{rodada:%Y-%m-%d}' between 1 and {DIAS}
                and mes between date '{meses[0]}-01' and date '{meses[-1]}-01'
            """
        )
        alvo = con.execute(atributos.montar(con, "alvo")).df()
        for mes, do_mes in alvo.groupby("mes"):
            local = do_mes["partida_prevista"] + pd.to_timedelta(do_mes["origem_fuso"], unit="h")
            partes.append(
                do_mes[["partida_prevista", "empresa", "origem", "destino", "atrasou"]].assign(
                    rodada=rodada,
                    dias=(do_mes["partida_prevista"].dt.normalize() - rodada).dt.days,
                    dia=local.dt.normalize(),
                    hora=local.dt.hour,
                    com_tempo=modelos[mes].prever(do_mes),
                    sem_tempo=modelos[mes].prever(apagar_tempo(do_mes)),
                )
            )
    con.close()
    return pd.concat(partes, ignore_index=True)


def _por_faixa(previsoes: pd.DataFrame) -> list[dict]:
    linhas = []
    for primeiro, ultimo in FAIXAS:
        voos = previsoes[previsoes["dias"].between(primeiro, ultimo)]
        real = voos["atrasou"].to_numpy()
        com, sem = voos["com_tempo"].to_numpy(), voos["sem_tempo"].to_numpy()
        linhas.append(
            {
                "dias": [primeiro, ultimo],
                "previsoes": len(voos),
                "com_tempo": avaliacao.metricas(real, com),
                "sem_tempo": avaliacao.metricas(real, sem),
                "diferenca_log_loss_ic95": avaliacao.intervalo_do_log_loss(
                    voos["partida_prevista"], real, com, sem
                ),
            }
        )
    return linhas


def _escolhas(previsoes: pd.DataFrame) -> dict[str, dict]:
    """Quanto atrasa quem segue a sugestão, e quanto atrasa quem escolhe ao acaso.

    Cada rodada é uma pessoa consultando as duas semanas seguintes de uma rota, como no painel: com
    o tempo até `DIAS_COM_PREVISAO` e sem ele depois.
    """
    # Só as rodadas com as duas semanas inteiras dentro do teste.
    inteiras = previsoes.groupby("rodada")["dias"].transform("nunique") == DIAS
    voos = previsoes[inteiras]
    perto = voos["dias"] <= DIAS_COM_PREVISAO
    rota = ["rodada", "empresa", "origem", "destino"]
    opcoes = (
        voos.assign(risco=np.where(perto, voos["com_tempo"], voos["sem_tempo"]))
        .groupby([*rota, "dia", "hora"], as_index=False)
        .agg(risco=("risco", "mean"), atrasou=("atrasou", "mean"))
    )
    resumo = {}
    for nome, (igual, minimo) in ESCOLHAS.items():
        chave = [*rota, *igual]
        grupos = opcoes[opcoes.groupby(chave)["risco"].transform("size") >= minimo].groupby(chave)
        resumo[nome] = {
            "escolhas": grupos.ngroups,
            "ao_acaso": grupos["atrasou"].mean().mean(),
            "menor_risco": opcoes.loc[grupos["risco"].idxmin(), "atrasou"].mean(),
            "maior_risco": opcoes.loc[grupos["risco"].idxmax(), "atrasou"].mean(),
        }
    return resumo


def resumir(previsoes: pd.DataFrame) -> dict:
    """O que o README e o painel mostram."""
    return {
        "periodo": list(avaliacao.TESTE),
        "rodadas": previsoes["rodada"].nunique(),
        "por_antecedencia": _por_faixa(previsoes),
        "escolhas": _escolhas(previsoes),
    }
