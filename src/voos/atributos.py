"""Atributos de cada voo, só com o que se sabe cerca de um dia antes da partida.

Regra que vale para o arquivo inteiro: um voo do mês M só enxerga
- o calendário e a própria passagem (empresa, rota, horário);
- o histórico até o mês M-2, o último que a ANAC garantidamente já publicou;
- a previsão do tempo emitida um dia antes de cada hora (nunca o tempo que fez de fato).

O treino e o painel passam pela mesma função, `montar`, para não haver duas versões da conta.
"""

from pathlib import Path

import duckdb
import holidays
import pandas as pd

from voos import config

CATEGORICOS = ["empresa", "origem", "destino"]

# Grupos em que o histórico de atraso é medido.
NIVEIS = {
    "empresa": "empresa",
    "origem": "origem",
    "destino": "destino",
    "empresa_origem": "concat_ws('|', empresa, origem)",
    "origem_faixa": "concat_ws('|', origem, faixa)",
    "empresa_faixa": "concat_ws('|', empresa, faixa)",
    "rota_empresa": "concat_ws('|', empresa, origem, destino)",
    "rota_empresa_faixa": "concat_ws('|', empresa, origem, destino, faixa)",
}

PASSAGEM = [
    "hora_local",
    "dia_semana",
    "mes_do_ano",
    "dias_do_feriado",
    "distancia_km",
    "duracao_min",
]
HISTORICO = [f"taxa_{n}" for n in NIVEIS] + [
    "voos_rota_empresa_faixa",
    "movimento_origem",
    "movimento_destino",
]
CLIMA = [
    "chuva_origem",
    "rajada_origem",
    "cape_origem",
    "nuvens_origem",
    "neblina_origem",
    "chuva_6h_origem",
    "rajada_6h_origem",
    "chuva_destino",
    "rajada_destino",
    "cape_destino",
    "neblina_destino",
    "rajada_6h_destino",
    "chuva_6h_sp",
    "cape_6h_sp",
    "neblina_6h_sp",
    "rajada_6h_sp",
    # Um vendaval bagunça a malha até o dia seguinte.
    "rajada_24h_sp",
    "chuva_24h_sp",
    "cape_24h_sp",
]
ATRIBUTOS = CATEGORICOS + PASSAGEM + HISTORICO + CLIMA


def _preparar_base(con: duckdb.DuckDBPyConnection) -> None:
    """`voos_base`: a tabela `voos` com hora local e faixa de 3 horas."""
    con.execute(
        """
        create or replace temp table voos_base as
        select *,
            partida_prevista + to_hours(origem_fuso) as partida_local,
            hour(partida_prevista + to_hours(origem_fuso)) // 3 as faixa,
            isodow(partida_prevista) as dia_semana_brt,
            hour(partida_prevista) as hora_brt
        from voos
        """
    )


def calcular_historico(con: duckdb.DuckDBPyConnection, meses_do_voo: list[str]) -> None:
    """Cria `historico` e `movimento`, com uma versão por mês de voo (`mes_ref`).

    Cada versão usa os `JANELA_MESES` meses que terminam em M-2.
    """
    _preparar_base(con)
    con.execute("create or replace temp table referencia (mes_ref date)")
    con.executemany("insert into referencia values (?)", [(f"{m}-01",) for m in meses_do_voo])
    ultimo = config.MESES_ATE_PUBLICAR
    primeiro = ultimo + config.JANELA_MESES - 1
    janela = f"m.mes between r.mes_ref - to_months({primeiro}) and r.mes_ref - to_months({ultimo})"
    por_nivel = " union all ".join(
        f"select '{nivel}' as nivel, {chave} as chave, mes, count(*) as voos, "
        f"sum(atrasou) as atrasos from voos_base group by all"
        for nivel, chave in {"geral": "'todos'", **NIVEIS}.items()
    )
    con.execute(
        f"""
        create or replace temp table historico as
        with mensal as ({por_nivel}),
        somado as (
            select r.mes_ref, m.nivel, m.chave, sum(m.voos) as voos, sum(m.atrasos) as atrasos
            from referencia r join mensal m on {janela}
            group by all
        ),
        geral as (
            select mes_ref, atrasos / voos as taxa_geral from somado where nivel = 'geral'
        )
        select s.mes_ref, s.nivel, s.chave, s.voos::integer as voos,
            -- Taxa em relação à média do período: 1 é a média, 2 é o dobro.
            ((s.atrasos + {config.SUAVIZACAO} * g.taxa_geral) / (s.voos + {config.SUAVIZACAO})
                / g.taxa_geral)::float as taxa,
            g.taxa_geral::float as taxa_geral
        from somado s join geral g using (mes_ref)
        """
    )
    # Partidas mais chegadas por aeroporto, dia da semana e hora: quanto a pista está cheia.
    con.execute(
        f"""
        create or replace temp table movimento as
        with mensal as (
            select aeroporto, mes, dia_semana_brt, hora_brt, count(*) as voos
            from (
                select origem as aeroporto, mes, dia_semana_brt, hora_brt from voos_base
                union all
                select destino, date_trunc('month', chegada_prevista)::date,
                    isodow(chegada_prevista), hour(chegada_prevista) from voos_base
            ) group by all
        ),
        semanas as (
            select r.mes_ref, count(*) / 7.0 as semanas
            from referencia r
            join (select distinct mes, partida_prevista::date as dia from voos_base) m on {janela}
            group by 1
        )
        select r.mes_ref, m.aeroporto, m.dia_semana_brt, m.hora_brt,
            (sum(m.voos) / any_value(s.semanas))::float as movimento
        from referencia r join mensal m on {janela} join semanas s using (mes_ref)
        group by all
        """
    )


def carregar_clima(con: duckdb.DuckDBPyConnection, tabela: pd.DataFrame | str) -> None:
    """Cria `clima` (hora em UTC) a partir de um DataFrame ou de um padrão de Parquet."""
    if isinstance(tabela, str):
        origem = f"read_parquet('{tabela}')"
    else:
        con.register("clima_entrada", tabela)
        origem = "clima_entrada"
    con.execute(
        f"""
        create or replace temp table clima as
        with horas as (
            select aeroporto, hora_utc::timestamp as hora_utc,
                precipitation::float as chuva, wind_gusts_10m::float as rajada,
                cape::float as cape, cloud_cover::float as nuvens,
                -- Ar quase saturado (temperatura perto do ponto de orvalho) é sinal de neblina.
                (temperature_2m - dew_point_2m)::float as neblina
            from {origem}
        )
        select *,
            sum(chuva) over w6 as chuva_6h, max(cape) over w6 as cape_6h,
            min(neblina) over w6 as neblina_6h, max(rajada) over w6 as rajada_6h,
            sum(chuva) over w24 as chuva_24h, max(cape) over w24 as cape_24h,
            max(rajada) over w24 as rajada_24h
        from horas
        window
            w6 as (partition by aeroporto order by hora_utc
                   range between interval 5 hours preceding and current row),
            w24 as (partition by aeroporto order by hora_utc
                    range between interval 23 hours preceding and current row)
        """
    )
    siglas = ", ".join(f"'{a}'" for a in config.AEROPORTOS_SP)
    con.execute(
        f"""
        create or replace temp table clima_sp as
        select hora_utc, avg(chuva_6h)::float as chuva_6h_sp, avg(cape_6h)::float as cape_6h_sp,
            avg(neblina_6h)::float as neblina_6h_sp, avg(chuva_24h)::float as chuva_24h_sp,
            avg(cape_24h)::float as cape_24h_sp,
            -- No vento vale o pior dos três: um aeroporto parado já atrasa os outros.
            max(rajada_6h) as rajada_6h_sp, max(rajada_24h) as rajada_24h_sp
        from clima where aeroporto in ({siglas}) group by 1
        """
    )


def _feriados(con: duckdb.DuckDBPyConnection, anos: list[int]) -> None:
    """Distância de cada dia até o feriado nacional mais próximo, limitada a 7 dias."""
    dias = sorted(holidays.country_holidays("BR", years=range(min(anos) - 1, max(anos) + 2)))
    con.register("feriados", pd.DataFrame({"feriado": pd.to_datetime(dias)}))
    con.execute(
        f"""
        create or replace temp table calendario as
        with dias as (
            select unnest(generate_series(date '{min(anos)}-01-01', date '{max(anos)}-12-31',
                                          interval 1 day))::date as dia
        ),
        distancias as (
            select dia, date_diff('day', feriado::date, dia) as distancia
            from dias cross join feriados where abs(date_diff('day', feriado::date, dia)) <= 7
        )
        -- Negativo é antes do feriado, positivo é depois, e 7 quer dizer longe.
        select d.dia, coalesce(arg_min(x.distancia, abs(x.distancia) * 2 + (x.distancia > 0)::int),
                               7)::integer as dias_do_feriado
        from dias d left join distancias x using (dia) group by 1
        """
    )


def montar(con: duckdb.DuckDBPyConnection, alvo: str) -> str:
    """Devolve o SELECT com os atributos dos voos da tabela `alvo`.

    `alvo` precisa de: empresa, origem, destino, mes, partida_prevista e chegada_prevista (no
    horário de Brasília), duracao_min, origem_fuso, latitudes e longitudes. As tabelas
    `historico`, `movimento` e `clima` já devem existir.
    """
    anos = con.execute(
        f"select min(year(partida_prevista)), max(year(partida_prevista)) from {alvo}"
    ).fetchall()[0]
    _feriados(con, list(anos))
    juncoes = "\n".join(
        f"left join historico h_{n} on h_{n}.mes_ref = v.mes and h_{n}.nivel = '{n}' "
        f"and h_{n}.chave = {
            chave.replace('empresa', 'v.empresa')
            .replace('origem', 'v.origem')
            .replace('destino', 'v.destino')
            .replace('faixa', 'v.faixa')
        }"
        for n, chave in NIVEIS.items()
    )
    taxas = ",\n".join(f"coalesce(h_{n}.taxa, 1)::float as taxa_{n}" for n in NIVEIS)
    return f"""
        with v as (
            select *, partida_prevista + to_hours(origem_fuso) as local_,
                hour(partida_prevista + to_hours(origem_fuso)) // 3 as faixa,
                -- Brasília é UTC-3 o ano todo desde 2019.
                date_trunc('hour', partida_prevista) + interval 3 hours as partida_utc,
                date_trunc('hour', chegada_prevista) + interval 3 hours as chegada_utc
            from {alvo}
        )
        select v.* exclude (local_, faixa, partida_utc, chegada_utc, mes),
            v.mes::timestamp as mes,
            (hour(local_) + minute(local_) / 60)::float as hora_local,
            isodow(local_)::integer as dia_semana,
            month(local_)::integer as mes_do_ano,
            cal.dias_do_feriado,
            (2 * 6371 * asin(sqrt(
                pow(sin(radians(destino_lat - origem_lat) / 2), 2)
                + cos(radians(origem_lat)) * cos(radians(destino_lat))
                * pow(sin(radians(destino_lon - origem_lon) / 2), 2))))::float as distancia_km,
            {taxas},
            hg.taxa_geral,
            coalesce(h_rota_empresa_faixa.voos, 0) as voos_rota_empresa_faixa,
            coalesce(mo.movimento, 0) as movimento_origem,
            coalesce(md.movimento, 0) as movimento_destino,
            co.chuva as chuva_origem, co.rajada as rajada_origem, co.cape as cape_origem,
            co.nuvens as nuvens_origem, co.neblina as neblina_origem,
            co.chuva_6h as chuva_6h_origem, co.rajada_6h as rajada_6h_origem,
            cd.chuva as chuva_destino, cd.rajada as rajada_destino, cd.cape as cape_destino,
            cd.neblina as neblina_destino, cd.rajada_6h as rajada_6h_destino,
            sp.chuva_6h_sp, sp.cape_6h_sp, sp.neblina_6h_sp, sp.rajada_6h_sp,
            sp.rajada_24h_sp, sp.chuva_24h_sp, sp.cape_24h_sp
        from v
        {juncoes}
        left join historico hg on hg.mes_ref = v.mes and hg.nivel = 'geral'
        left join calendario cal on cal.dia = local_::date
        left join movimento mo on mo.mes_ref = v.mes and mo.aeroporto = v.origem
            and mo.dia_semana_brt = isodow(v.partida_prevista)
            and mo.hora_brt = hour(v.partida_prevista)
        left join movimento md on md.mes_ref = v.mes and md.aeroporto = v.destino
            and md.dia_semana_brt = isodow(v.chegada_prevista)
            and md.hora_brt = hour(v.chegada_prevista)
        left join clima co on co.aeroporto = v.origem and co.hora_utc = v.partida_utc
        left join clima cd on cd.aeroporto = v.destino and cd.hora_utc = v.chegada_utc
        left join clima_sp sp on sp.hora_utc = v.partida_utc
    """


def gerar(con: duckdb.DuckDBPyConnection, voos: Path, clima: str, saida: Path) -> int:
    """Grava os atributos de todos os voos que já têm histórico e clima."""
    con.execute(f"create or replace temp table voos as from '{voos.as_posix()}'")
    meses = [
        str(m)[:7] for (m,) in con.execute("select distinct mes from voos order by 1").fetchall()
    ]
    # Os três primeiros meses só servem de histórico para os seguintes.
    uteis = meses[config.MESES_ATE_PUBLICAR + 1 :]
    calcular_historico(con, uteis)
    carregar_clima(con, clima)
    con.execute(
        f"create or replace temp view alvo as select * from voos where mes >= date '{uteis[0]}-01'"
    )
    con.execute(
        f"copy (select * from ({montar(con, 'alvo')}) order by partida_prevista, empresa, numero, "
        f"origem) to '{saida.as_posix()}' (format parquet)"
    )
    return con.execute(f"select count(*) from '{saida.as_posix()}'").fetchall()[0][0]


RECENTES = ["recente_origem", "recente_empresa", "recente_geral"]


def gerar_recentes(con: duckdb.DuckDBPyConnection, voos: Path, saida: Path) -> None:
    """Taxas de atraso entre 8 e 2 dias antes do voo. Só para o experimento de `avaliacao`.

    A ANAC não publica dados diários, então estes atributos não entram no modelo final: servem
    para medir quanto ele melhoraria se esses dados existissem.
    """
    por_dia = {
        "origem": ("origem", "v.origem"),
        "empresa": ("empresa", "v.empresa"),
        "geral": ("'todos'", "'todos'"),
    }
    partes, juncoes, colunas = [], [], []
    for nome, (chave, no_voo) in por_dia.items():
        partes.append(
            f"""{nome} as (
                select chave, dia + 1 as dia, sum(atrasos) over w / sum(voos) over w as taxa
                from (select {chave} as chave, partida_prevista::date + 1 as dia,
                             count(*) as voos, sum(atrasou) as atrasos
                      from '{voos.as_posix()}' group by all)
                window w as (partition by chave order by dia
                             range between 6 preceding and current row)
            )"""
        )
        juncoes.append(
            f"left join {nome} on {nome}.chave = {no_voo} and {nome}.dia = v.partida_prevista::date"
        )
        colunas.append(f"{nome}.taxa::float as recente_{nome}")
    con.execute(
        f"""
        copy (
            with {", ".join(partes)}
            select v.empresa, v.numero, v.origem, v.partida_prevista, {", ".join(colunas)}
            from '{voos.as_posix()}' v {" ".join(juncoes)}
            order by partida_prevista, empresa, numero, origem
        ) to '{saida.as_posix()}' (format parquet)
        """
    )
