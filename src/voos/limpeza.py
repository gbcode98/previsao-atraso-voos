"""Do CSV da ANAC para uma linha por voo doméstico de passageiros realizado."""

from pathlib import Path

import duckdb

from voos import config

# Diferença para o horário de Brasília por estado. O VRA traz tudo no horário de Brasília.
FUSO_POR_UF = {
    "Acre": -2,
    "Amazonas": -1,
    "Mato Grosso": -1,
    "Mato Grosso do Sul": -1,
    "Rondônia": -1,
    "Roraima": -1,
}
# Exceções dentro do estado: Fernando de Noronha e o oeste do Amazonas.
FUSO_POR_AEROPORTO = {"SBFN": 1, "SBTT": -2, "SWEI": -2, "SWBC": -1}


def conectar() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("set threads = 6")
    con.execute("set enable_progress_bar = false")
    return con


def carregar_aerodromos(con: duckdb.DuckDBPyConnection, caminho: Path) -> None:
    linhas = caminho.read_text(encoding="latin-1").splitlines()
    cabecalho = linhas[1].split(";")
    posicao = {nome: cabecalho.index(nome) for nome in cabecalho}
    con.execute(
        "create or replace table aerodromos (aeroporto varchar primary key, nome varchar, "
        "municipio varchar, uf varchar, lat double, lon double, fuso integer)"
    )
    registros = {}
    for linha in linhas[2:]:
        campos = linha.split(";")
        sigla, uf = campos[posicao["Código OACI"]].strip(), campos[posicao["UF"]].strip()
        if not sigla or not campos[posicao["LATGEOPOINT"]]:
            continue
        registros[sigla] = (
            sigla,
            campos[posicao["Nome"]].strip(),
            # O município servido é o que o passageiro conhece (o Galeão serve o Rio).
            campos[posicao["Município Servido"]].strip() or campos[posicao["Município"]].title(),
            uf,
            float(campos[posicao["LATGEOPOINT"]].replace(",", ".")),
            float(campos[posicao["LONGEOPOINT"]].replace(",", ".")),
            FUSO_POR_AEROPORTO.get(sigla, FUSO_POR_UF.get(uf, 0)),
        )
    con.executemany("insert into aerodromos values (?, ?, ?, ?, ?, ?, ?)", list(registros.values()))


def preparar_voos(con: duckdb.DuckDBPyConnection, pasta_vra: Path, saida: Path) -> dict[str, int]:
    """Grava `saida` e devolve quantas linhas sobraram em cada filtro."""
    con.execute(
        f"""
        create or replace temp table bruto as
        select
            "Sigla ICAO Empresa Aérea" as empresa,
            "Número Voo" as numero,
            "Código Tipo Linha" as tipo_linha,
            "Situação Voo" as situacao,
            try_cast("Número de Assentos" as integer) as assentos,
            "Sigla ICAO Aeroporto Origem" as origem,
            "Sigla ICAO Aeroporto Destino" as destino,
            try_strptime("Partida Prevista", '%d/%m/%Y %H:%M') as partida_prevista,
            try_strptime("Partida Real", '%d/%m/%Y %H:%M') as partida_real,
            try_strptime("Chegada Prevista", '%d/%m/%Y %H:%M') as chegada_prevista,
            regexp_extract(filename, 'VRA_(\\d{{4}}_\\d{{2}})', 1) as mes_arquivo
        from read_csv('{pasta_vra.as_posix()}/VRA_*.csv', delim=';', header=true,
                      all_varchar=true, union_by_name=true, filename=true)
        """
    )
    con.execute(
        """
        create or replace temp table domesticos as
        select * from bruto where tipo_linha = 'N' and coalesce(assentos, 0) > 0
        """
    )
    con.execute(
        f"""
        create or replace temp table voos as
        select
            b.empresa, b.numero, b.origem, b.destino,
            b.partida_prevista, b.partida_real, b.chegada_prevista,
            date_trunc('month', b.partida_prevista)::date as mes,
            date_diff('minute', b.partida_prevista, b.partida_real) as atraso_min,
            (date_diff('minute', b.partida_prevista, b.partida_real)
                > {config.ATRASO_MIN})::integer as atrasou,
            date_diff('minute', b.partida_prevista, b.chegada_prevista) as duracao_min,
            o.lat as origem_lat, o.lon as origem_lon, o.fuso as origem_fuso,
            d.lat as destino_lat, d.lon as destino_lon
        from domesticos b
        join aerodromos o on o.aeroporto = b.origem
        join aerodromos d on d.aeroporto = b.destino
        where b.situacao = 'REALIZADO' and b.origem <> b.destino
          -- O arquivo de um mês traz um ou outro voo do mês seguinte, ainda não publicado.
          and strftime(b.partida_prevista, '%Y_%m') = b.mes_arquivo
          -- Fora destes limites é erro de digitação, não atraso.
          and date_diff('minute', b.partida_prevista, b.partida_real) between -120 and 1440
          and date_diff('minute', b.partida_prevista, b.chegada_prevista) between 15 and 600
        qualify row_number() over (
            partition by b.empresa, b.numero, b.origem, b.partida_prevista
            order by b.partida_real, b.destino
        ) = 1
        """
    )
    saida.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"copy (select * from voos order by partida_prevista, empresa, numero, origem) "
        f"to '{saida.as_posix()}' (format parquet)"
    )

    def contar(sql: str) -> int:
        return con.execute(sql).fetchall()[0][0]

    return {
        "linhas no VRA": contar("select count(*) from bruto"),
        "domésticos de passageiros": contar("select count(*) from domesticos"),
        "cancelados": contar("select count(*) from domesticos where situacao = 'CANCELADO'"),
        "voos usados": contar("select count(*) from voos"),
    }
