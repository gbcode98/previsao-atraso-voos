"""O modelo como serviço HTTP. A documentação interativa fica em `/docs`.

A previsão é a mesma do painel e do comando `voos prever`: os três usam `Previsor`.
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, timedelta
from functools import lru_cache
from typing import Annotated

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, NaiveDatetime

from voos import config, fontes
from voos.previsao import NOMES_EMPRESAS, Previsor, hoje

registro = logging.getLogger("voos.api")

# Até onde faz sentido prever: a malha das empresas muda, e o histórico envelhece.
DIAS_A_FRENTE = 180
SEGUNDOS_DE_CACHE = 3600

Sigla = Annotated[str, Field(pattern=r"^[A-Z]{3}$", description="Sigla ICAO da empresa")]
Aeroporto = Annotated[str, Field(pattern=r"^[A-Z0-9]{4}$", description="Sigla ICAO")]


class Pedido(BaseModel):
    empresa: Sigla
    origem: Aeroporto
    destino: Aeroporto
    partida: NaiveDatetime = Field(
        description="Data e hora local da origem, como na passagem, sem fuso"
    )
    usar_previsao_do_tempo: bool = True

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "empresa": "GLO",
                    "origem": "SBFL",
                    "destino": "SBGR",
                    # Com folga: a data é fixada quando o serviço sobe.
                    "partida": f"{hoje() + timedelta(days=60)}T18:30:00",
                }
            ]
        }
    }


class Motivo(BaseModel):
    grupo: str
    fator: float = Field(description="Quanto multiplica a chance de atraso; 1 não muda nada")


class SeAtrasar(BaseModel):
    mais_de_1h: float = Field(description="Chance de o atraso passar de 1 hora, de 0 a 1")
    mais_de_2h: float = Field(description="Chance de o atraso passar de 2 horas, de 0 a 1")


class Previsao(BaseModel):
    risco: float = Field(description="Chance de sair com mais de 30 minutos de atraso, de 0 a 1")
    se_atrasar: SeAtrasar = Field(
        description="Vale só para o caso de o voo atrasar mais de 30 minutos"
    )
    media_recente: float = Field(description="Taxa de atraso recente dos voos domésticos")
    usou_previsao_do_tempo: bool
    motivos: list[Motivo] = Field(description="Do que mais pesou para o que menos pesou")
    dados_ate: str = Field(description="Último mês da ANAC que o modelo conhece")


class Rota(BaseModel):
    empresa: str
    nome_empresa: str
    origem: str
    destino: str
    voos: int = Field(description="Voos nos últimos três meses de dados")


class Saude(BaseModel):
    situacao: str
    dados_ate: str
    modelo_ate: str


@lru_cache(maxsize=500)
def _clima_guardado(lat: float, lon: float, dia: date, periodo: int) -> pd.DataFrame:
    """`periodo` muda a cada hora e aposenta a consulta antiga."""
    return fontes.previsao_do_tempo(lat, lon, dia)


def _obter_clima(lat: float, lon: float, dia: date) -> pd.DataFrame:
    return _clima_guardado(lat, lon, dia, int(time.time() // SEGUNDOS_DE_CACHE))


@asynccontextmanager
async def _iniciar(app: FastAPI) -> AsyncIterator[None]:
    app.state.previsor = Previsor()
    treino = json.loads((config.MODELOS / "treino.json").read_text(encoding="utf-8"))
    app.state.dados_ate = treino["ultimo_mes"]
    app.state.modelo_ate = treino["modelo_ate"]
    yield


app = FastAPI(
    title="Meu voo vai atrasar?",
    description="Chance de um voo doméstico no Brasil sair com mais de 30 minutos de atraso.",
    version="1",
    lifespan=_iniciar,
)


@app.get("/saude", summary="O serviço está de pé?")
def saude(requisicao: Request) -> Saude:
    estado = requisicao.app.state
    return Saude(situacao="ok", dados_ate=estado.dados_ate, modelo_ate=estado.modelo_ate)


@app.get("/rotas", summary="Rotas que podem ser consultadas")
def rotas(
    requisicao: Request,
    empresa: Annotated[str | None, Query(pattern=r"^[A-Z]{3}$")] = None,
    origem: Annotated[str | None, Query(pattern=r"^[A-Z0-9]{4}$")] = None,
) -> list[Rota]:
    tabela = requisicao.app.state.previsor.rotas
    if empresa:
        tabela = tabela[tabela["empresa"] == empresa]
    if origem:
        tabela = tabela[tabela["origem"] == origem]
    return [
        Rota(
            empresa=r.empresa,
            nome_empresa=NOMES_EMPRESAS.get(r.empresa, r.empresa),
            origem=r.origem,
            destino=r.destino,
            voos=r.voos,
        )
        for r in tabela.sort_values("voos", ascending=False).itertuples()
    ]


@app.post(
    "/previsoes",
    summary="Risco de atraso de um voo",
    responses={404: {"description": "A empresa não voa esta rota"}},
)
def prever(pedido: Pedido, requisicao: Request) -> Previsao:
    dia = pedido.partida.date()
    if not hoje() <= dia <= hoje() + timedelta(days=DIAS_A_FRENTE):
        raise HTTPException(422, f"A partida deve ser entre hoje e {DIAS_A_FRENTE} dias à frente.")
    previsor: Previsor = requisicao.app.state.previsor
    voo = (pedido.empresa, pedido.origem, pedido.destino)
    if not previsor.voa(*voo):
        raise HTTPException(
            404,
            f"{pedido.empresa} não tem voos regulares recentes de {pedido.origem} a "
            f"{pedido.destino}. Veja as opções em /rotas.",
        )
    clima = None
    if pedido.usar_previsao_do_tempo:
        try:
            clima = previsor.buscar_clima(pedido.origem, pedido.destino, dia, obter=_obter_clima)
        except (httpx.HTTPError, RuntimeError) as erro:
            # Sem o tempo a previsão ainda vale; quem chamou fica sabendo pela resposta.
            registro.warning("previsão do tempo indisponível: %s", erro)
    previsto = previsor.prever(*voo, [pedido.partida], clima=clima)
    fatores = previsor.motivos(previsto).iloc[0]
    ordem = fatores.map(lambda fator: max(fator, 1 / fator)).sort_values(ascending=False).index
    linha = previsto.iloc[0]
    return Previsao(
        risco=round(float(linha["risco"]), 4),
        se_atrasar=SeAtrasar(
            mais_de_1h=round(float(linha["mais_de_1h"]), 4),
            mais_de_2h=round(float(linha["mais_de_2h"]), 4),
        ),
        media_recente=round(previsor.taxa_geral, 4),
        usou_previsao_do_tempo=clima is not None,
        motivos=[Motivo(grupo=g, fator=round(float(fatores[g]), 3)) for g in ordem],
        dados_ate=requisicao.app.state.dados_ate,
    )
