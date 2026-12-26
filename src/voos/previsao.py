"""Previsão para um voo que ainda não aconteceu, com o que está salvo em `modelos/`.

Usa a mesma função de atributos do treino. Não precisa dos dados brutos: só do modelo, do
histórico agregado e, se houver internet e o voo for nos próximos dias, da previsão do tempo.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from voos import atributos, config, fontes, limpeza
from voos.modelo import Modelo
from voos.tamanho import Tamanho

# O Open-Meteo prevê 16 dias, mas de 11 em diante o tempo mais atrapalha do que ajuda: no teste, o
# modelo errou menos sem ele (`voos antecedencia`).
DIAS_COM_PREVISAO = 10
# Quantos dias o calendário do painel compara.
DIAS_DO_CALENDARIO = 14
# Até onde faz sentido prever: a malha das empresas muda, e o histórico envelhece.
DIAS_A_FRENTE = 180
# Em relação à média recente. No teste, atrasaram 4% dos voos de risco baixo, 9% dos de risco médio
# e 18% dos de risco alto.
RISCO_MEDIO, RISCO_ALTO = 0.8, 1.5
# Sigla ICAO, a da ANAC, para a IATA, a da passagem. Fonte: OurAirports, domínio público.
SIGLAS = Path(__file__).with_name("siglas.csv")


def hoje() -> date:
    """O dia de hoje em Brasília (UTC-3), mesmo que o servidor esteja em outro fuso."""
    return (datetime.now(UTC) - timedelta(hours=3)).date()


def nivel(risco: float, media: float) -> str:
    """O risco em uma palavra, comparado à média: baixo, médio ou alto."""
    if risco < RISCO_MEDIO * media:
        return "baixo"
    return "médio" if risco < RISCO_ALTO * media else "alto"


def sem_o_fator(risco: float, fator: float) -> float:
    """O risco que o voo teria se um dos motivos pesasse como no voo médio."""
    chance = risco / (1 - risco) / fator
    return chance / (1 + chance)


NOMES_EMPRESAS = {
    "AZU": "Azul",
    "TAM": "LATAM",
    "GLO": "Gol",
    "ACN": "Azul Conecta",
    "PTB": "Voepass",
    "PAM": "MAP",
}

GRUPOS = {
    "Empresa": ["empresa", "taxa_empresa", "taxa_empresa_origem"],
    "Horário": ["hora_local", "taxa_empresa_faixa", "taxa_origem_faixa"],
    "Dia da semana e feriados": ["dia_semana", "dias_do_feriado"],
    "Época do ano": ["mes_do_ano"],
    "Rota": [
        "distancia_km",
        "duracao_min",
        "taxa_rota_empresa",
        "taxa_rota_empresa_faixa",
        "voos_rota_empresa_faixa",
    ],
    "Aeroportos": [
        "origem",
        "destino",
        "taxa_origem",
        "taxa_destino",
        "movimento_origem",
        "movimento_destino",
    ],
    "Tempo na origem": [c for c in atributos.CLIMA if c.endswith("_origem")],
    "Tempo no destino": [c for c in atributos.CLIMA if c.endswith("_destino")],
    "Tempo em São Paulo": [c for c in atributos.CLIMA if c.endswith("_sp")],
}
# Toma o lugar dos três grupos do tempo quando não há previsão nenhuma.
SEM_TEMPO = "Falta da previsão do tempo"


def salvar_estado(voos: Path, pasta: Path, ate: str | None = None) -> str:
    """Agrega o histórico até o mês `ate` (ou o último) e devolve o último mês de dados."""
    con = limpeza.conectar()
    filtro = f" where mes <= date '{ate}-01'" if ate else ""
    con.execute(f"create or replace temp table voos as from '{voos.as_posix()}'{filtro}")
    limpeza.carregar_aerodromos(con, config.AERODROMOS_CSV)
    ultimo = con.execute("select max(mes) from voos").fetchall()[0][0]
    referencia = str(pd.Period(str(ultimo)[:7], "M") + config.MESES_ATE_PUBLICAR)
    atributos.calcular_historico(con, [referencia])
    con.register("com_clima", fontes.maiores_aeroportos(config.AEROPORTOS_COM_CLIMA))
    pasta.mkdir(parents=True, exist_ok=True)
    consultas = {
        "historico": "select * from historico order by nivel, chave",
        "movimento": "select * from movimento order by all",
        # Rotas com pelo menos um voo por semana no último trimestre.
        "rotas": f"""
            select empresa, origem, destino, count(*)::integer as voos,
                median(duracao_min)::integer as duracao_min,
                list_sort(list(distinct hour(partida_prevista + to_hours(origem_fuso))))::integer[]
                    as horas
            from voos where mes > date '{ultimo}' - to_months(3)
            group by all having count(*) >= 12 order by all""",
        "aerodromos": """
            select a.*, a.aeroporto in (select aeroporto from com_clima) as com_clima
            from aerodromos a
            where aeroporto in (select origem from voos union select destino from voos)
            order by aeroporto""",
    }
    for nome, sql in consultas.items():
        con.execute(f"copy ({sql}) to '{(pasta / f'{nome}.parquet').as_posix()}' (format parquet)")
    return str(ultimo)[:7]


class Previsor:
    """Carrega `modelos/` uma vez e prevê quantos voos forem pedidos."""

    def __init__(self, pasta: Path | None = None):
        pasta = pasta or config.MODELOS
        self.modelo = Modelo.carregar(pasta)
        self.tamanho = Tamanho.carregar(pasta)
        self.rotas = pd.read_parquet(pasta / "rotas.parquet")
        self.aerodromos = pd.read_parquet(pasta / "aerodromos.parquet").set_index("aeroporto")
        siglas = pd.read_csv(SIGLAS, index_col="icao")["iata"]
        # Aeroporto novo, que ainda não está na lista, aparece com a sigla da ANAC.
        self.aerodromos["iata"] = siglas.reindex(self.aerodromos.index).fillna(
            self.aerodromos.index.to_series()
        )
        self.pasta = pasta
        historico = pd.read_parquet(pasta / "historico.parquet")
        self.mes_ref = historico["mes_ref"].iloc[0]
        self.taxa_geral = float(historico["taxa_geral"].iloc[0])

    def buscar_clima(
        self,
        origem: str,
        destino: str,
        dia: date,
        obter: Callable[[fontes.Locais, date, date], pd.DataFrame] | None = None,
    ) -> pd.DataFrame | None:
        """Previsão atual da origem, do destino e de São Paulo; None se o dia estiver longe.

        Vêm todos os dias da previsão, e não só o do voo: com cache, trocar a data não consulta de
        novo. `obter` troca a consulta direta por outra (o painel e a API passam uma com cache).
        """
        obter = obter or fontes.previsao_do_tempo
        if not 0 <= (dia - hoje()).days <= DIAS_COM_PREVISAO:
            return None
        siglas = sorted({origem, destino, *config.AEROPORTOS_SP})
        # No treino, os aeroportos menores não têm clima; aqui precisa ser igual.
        locais = tuple(
            (a.Index, float(a.lat), float(a.lon))
            for a in self.aerodromos.loc[siglas].itertuples()
            if a.com_clima
        )
        # Um dia de folga de cada lado: a conta olha as 24 horas anteriores ao voo, e ele pode
        # chegar no dia seguinte.
        return obter(
            locais, hoje() - timedelta(days=1), hoje() + timedelta(days=DIAS_COM_PREVISAO + 1)
        )

    def voa(self, empresa: str, origem: str, destino: str) -> bool:
        """A empresa tem voos regulares recentes nesta rota?"""
        r = self.rotas
        rota = (r["empresa"] == empresa) & (r["origem"] == origem) & (r["destino"] == destino)
        return bool(rota.any())

    def atributos(
        self,
        empresa: str,
        origem: str,
        destino: str,
        partidas_locais: list[datetime],
        clima: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Uma linha por horário de partida (hora local da origem, como na passagem)."""
        rota = self.rotas.query("empresa == @empresa and origem == @origem and destino == @destino")
        if rota.empty:
            raise ValueError(f"{empresa} não tem voos regulares recentes de {origem} a {destino}.")
        duracao = int(rota["duracao_min"].iloc[0])
        o, d = self.aerodromos.loc[origem], self.aerodromos.loc[destino]
        brasilia = [p - timedelta(hours=int(o["fuso"])) for p in partidas_locais]
        alvo = pd.DataFrame(
            {
                "ordem": range(len(brasilia)),
                "empresa": empresa,
                "origem": origem,
                "destino": destino,
                "mes": pd.Timestamp(self.mes_ref),
                "partida_prevista": pd.to_datetime(brasilia),
                "chegada_prevista": pd.to_datetime(brasilia) + timedelta(minutes=duracao),
                "duracao_min": duracao,
                "origem_fuso": int(o["fuso"]),
                "origem_lat": o["lat"],
                "origem_lon": o["lon"],
                "destino_lat": d["lat"],
                "destino_lon": d["lon"],
            }
        )
        con = limpeza.conectar()
        con.register("alvo", alvo)
        for nome in ("historico", "movimento"):
            con.execute(
                f"create temp table {nome} as from '{(self.pasta / f'{nome}.parquet').as_posix()}'"
            )
        if clima is None:
            clima = pd.DataFrame(
                {
                    "aeroporto": pd.Series(dtype="str"),
                    "hora_utc": pd.Series(dtype="datetime64[us]"),
                    **{v: pd.Series(dtype="float") for v in config.VARIAVEIS_CLIMA},
                }
            )
        atributos.carregar_clima(con, clima)
        pronto = con.execute(f"select * from ({atributos.montar(con, 'alvo')}) order by ordem").df()
        con.close()
        return pronto

    def prever(self, *args, **kwargs) -> pd.DataFrame:
        """Os atributos de cada horário, mais `risco`, `mais_de_1h` e `mais_de_2h`.

        As duas últimas valem para o caso de o voo atrasar: são a chance de passar de cada limite.
        """
        voos = self.atributos(*args, **kwargs)
        return voos.assign(risco=self.modelo.prever(voos)).join(self.tamanho.prever(voos))

    def calendario(
        self,
        empresa: str,
        origem: str,
        destino: str,
        inicio: date,
        horarios: list[time],
        clima: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """O risco em cada dia e hora das duas semanas que começam em `inicio`.

        Colunas `dia`, `hora`, `risco` e `com_tempo`: os dias depois de `DIAS_COM_PREVISAO` não usam
        a previsão do tempo, mesmo que ela venha em `clima`.
        """
        limite = hoje() + timedelta(days=DIAS_COM_PREVISAO)
        dias = [inicio + timedelta(days=i) for i in range(DIAS_DO_CALENDARIO)]
        partes = []
        for usa_tempo in (True, False):
            opcoes = [
                (dia, hora)
                for dia in dias
                if (clima is not None and dia <= limite) == usa_tempo
                for hora in horarios
            ]
            if not opcoes:
                continue
            partidas = [datetime.combine(dia, hora) for dia, hora in opcoes]
            voos = self.atributos(
                empresa, origem, destino, partidas, clima=clima if usa_tempo else None
            )
            partes.append(
                pd.DataFrame(opcoes, columns=["dia", "hora"]).assign(
                    risco=self.modelo.prever(voos), com_tempo=usa_tempo
                )
            )
        return pd.concat(partes, ignore_index=True)

    def motivos(self, voos: pd.DataFrame) -> pd.DataFrame:
        """Quanto cada grupo multiplica a chance de atraso (1 = não muda nada)."""
        contribuicoes = self.modelo.contribuicoes(voos)
        grupos = GRUPOS
        if voos[atributos.CLIMA].isna().all(axis=None):
            grupos = {g: c for g, c in GRUPOS.items() if not g.startswith("Tempo")}
            grupos[SEM_TEMPO] = atributos.CLIMA
        somas = pd.DataFrame({g: contribuicoes[c].sum(axis=1) for g, c in grupos.items()})
        return np.exp(somas)
