"""Caminhos e escolhas do projeto, num lugar só."""

import os
from pathlib import Path

RAIZ = Path(os.environ.get("VOOS_RAIZ", Path(__file__).resolve().parents[2]))
DADOS = RAIZ / "dados"
BRUTO_VRA = DADOS / "bruto" / "vra"
BRUTO_CLIMA = DADOS / "bruto" / "clima"
BRUTO_RODADAS = DADOS / "bruto" / "rodadas"
AERODROMOS_CSV = DADOS / "bruto" / "aerodromos.csv"
# Cópia da lista da ANAC, que quase não muda, para quando o site não responder.
AERODROMOS_COPIA = RAIZ / "referencia" / "aerodromos.csv"
VOOS = DADOS / "voos.parquet"
ATRIBUTOS = DADOS / "atributos.parquet"
MODELOS = RAIZ / "modelos"

PRIMEIRO_MES = "2024-01"

# Atraso como a ANAC classifica no próprio VRA: partida mais de 30 minutos depois do previsto.
ATRASO_MIN = 30

# A ANAC publica o mês M por volta do dia 27 do mês M+1. Em qualquer dia do mês M,
# o último mês garantidamente publicado é M-2, e o histórico para nele.
MESES_ATE_PUBLICAR = 2
# Tamanho da janela do histórico, em meses.
JANELA_MESES = 6
# Peso da média geral nas taxas históricas: grupos com poucos voos ficam perto dela.
SUAVIZACAO = 50

# Aeroportos com previsão do tempo (os maiores em voos domésticos). Os demais ficam sem clima.
AEROPORTOS_COM_CLIMA = 40
# Aeroportos de São Paulo: um temporal ali atrasa a malha do país inteiro.
AEROPORTOS_SP = ("SBGR", "SBSP", "SBKP")

VARIAVEIS_CLIMA = (
    "precipitation",
    "wind_gusts_10m",
    "cape",
    "cloud_cover",
    "temperature_2m",
    "dew_point_2m",
)
