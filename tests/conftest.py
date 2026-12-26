"""Dados sintéticos no formato exato da ANAC, numa pasta temporária.

A pasta é escolhida antes de importar `voos`, para nenhum teste tocar nos dados de verdade.
"""

import os
import tempfile

os.environ["VOOS_RAIZ"] = tempfile.mkdtemp(prefix="voos-testes-")

from datetime import datetime, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from voos import atributos, config, limpeza  # noqa: E402

CABECALHO = (
    "Sigla ICAO Empresa Aérea;Empresa Aérea;Número Voo;Código DI;Código Tipo Linha;"
    "Modelo Equipamento;Número de Assentos;Sigla ICAO Aeroporto Origem;"
    "Descrição Aeroporto Origem;Partida Prevista;Partida Real;Sigla ICAO Aeroporto Destino;"
    "Descrição Aeroporto Destino;Chegada Prevista;Chegada Real;Situação Voo;Justificativa;"
    "Referência;Situação Partida;Situação Chegada;Codeshare"
)
AERODROMOS = """Atualizado em: 2026-12-15
Código OACI;CIAD;Nome;Município;UF;Município Servido;UF Servido;LATGEOPOINT;LONGEOPOINT;Latitude
SBGR;SP0002;Guarulhos;GUARULHOS;São Paulo;Guarulhos;São Paulo;-23.435556;-46.473056;x
SBSP;SP0001;Congonhas;SÃO PAULO;São Paulo;São Paulo;São Paulo;-23.626111;-46.656389;x
SBKP;SP0003;Viracopos;CAMPINAS;São Paulo;Campinas;São Paulo;-23.006944;-47.134444;x
SBFL;SC0001;Hercílio Luz;FLORIANÓPOLIS;Santa Catarina;Florianópolis;Santa Catarina;-27.67;-48.55;x
SBEG;AM0001;Eduardo Gomes;MANAUS;Amazonas;Manaus;Amazonas;-3.038611;-60.049722;x
"""
AEROPORTOS = ["SBGR", "SBSP", "SBKP", "SBFL", "SBEG"]
MESES = [str(m) for m in pd.period_range("2024-01", "2024-10", freq="M")]


def linha_vra(
    empresa: str = "GLO",
    numero: str = "1000",
    origem: str = "SBGR",
    destino: str = "SBFL",
    partida: str = "2024-01-10T12:00",
    atraso: int | None = 0,
    tipo: str = "N",
    assentos: int = 180,
    duracao: int = 75,
) -> str:
    """Uma linha do VRA; `atraso=None` é um voo cancelado."""

    def texto(quando: datetime) -> str:
        return quando.strftime("%d/%m/%Y %H:%M")

    prevista = datetime.fromisoformat(partida)
    chegada = prevista + timedelta(minutes=duracao)
    real = real_chegada = ""
    if atraso is not None:
        real = texto(prevista + timedelta(minutes=atraso))
        real_chegada = texto(chegada + timedelta(minutes=atraso))
    situacao = "CANCELADO" if atraso is None else "REALIZADO"
    return (
        f"{empresa};NOME;{numero};0;{tipo};B738;{assentos};{origem};ORIGEM;{texto(prevista)};"
        f"{real};{destino};DESTINO;{texto(chegada)};{real_chegada};{situacao};;"
        f"{texto(prevista)}:00;;;"
    )


def gravar_vra(pasta, mes: str, linhas: list[str]) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / f"VRA_{mes.replace('-', '_')}.csv").write_text(
        "\n".join([CABECALHO, *linhas]) + "\n", encoding="utf-8"
    )


def _voos_sinteticos(mes: str, sorteio: np.random.Generator) -> list[str]:
    """Quatro voos por par de aeroportos e dia; à noite e na Azul o atraso é mais comum.

    Saindo de Manaus (SBEG), o atraso é mais longo: 90 ou 150 minutos em vez de 45.
    """
    linhas, numero = [], 1000
    for dia in pd.period_range(f"{mes}-01", pd.Period(mes, "M").end_time.date(), freq="D"):
        for origem in AEROPORTOS:
            for destino in AEROPORTOS:
                if origem == destino:
                    continue
                for hora, empresa in ((7, "GLO"), (12, "AZU"), (18, "AZU"), (21, "GLO")):
                    numero += 1
                    chance = 0.03 + 0.25 * (hora >= 18) + 0.12 * (empresa == "AZU")
                    longo = numero % 10 < (8 if origem == "SBEG" else 2)
                    tamanho = (90 if numero % 3 else 150) if longo else 45
                    atraso = tamanho if sorteio.random() < chance else 5
                    linhas.append(
                        linha_vra(empresa, str(numero), origem, destino, f"{dia}T{hora:02d}:15",
                                  atraso)
                    )  # fmt: skip
    return linhas


def clima_sintetico(inicio: str, fim: str) -> pd.DataFrame:
    horas = pd.date_range(inicio, fim, freq="h", unit="us")
    partes = []
    for i, aeroporto in enumerate(AEROPORTOS):
        # A chuva identifica a hora e o aeroporto, para os testes conferirem a junção.
        chuva = horas.hour + i / 10
        partes.append(
            pd.DataFrame(
                {
                    "aeroporto": aeroporto,
                    "hora_utc": horas,
                    "precipitation": chuva,
                    "wind_gusts_10m": 20.0,
                    "cape": 100.0,
                    "cloud_cover": 50.0,
                    "temperature_2m": 22.0,
                    "dew_point_2m": 18.0,
                }
            )
        )
    return pd.concat(partes, ignore_index=True)


def previsao_sintetica(locais, inicio, fim) -> pd.DataFrame:
    """No lugar da consulta ao Open-Meteo: as mesmas colunas, para os locais e dias pedidos."""
    clima = clima_sintetico(str(inicio), f"{fim} 23:00")
    return clima[clima["aeroporto"].isin([sigla for sigla, *_ in locais])]


def rodadas_sinteticas(dias) -> None:
    """No lugar do download das rodadas antigas: 16 dias de previsão a partir de cada uma."""
    config.BRUTO_RODADAS.mkdir(parents=True, exist_ok=True)
    for dia in dias:
        clima = clima_sintetico(str(dia.date()), f"{(dia + timedelta(days=15)).date()} 23:00")
        clima.to_parquet(config.BRUTO_RODADAS / f"{dia:%Y-%m-%d}.parquet", index=False)


@pytest.fixture(scope="session")
def dados_prontos():
    """Dez meses de dados sintéticos, já limpos e com atributos."""
    config.AERODROMOS_CSV.parent.mkdir(parents=True, exist_ok=True)
    config.AERODROMOS_CSV.write_text(AERODROMOS, encoding="latin-1")
    sorteio = np.random.default_rng(7)
    for mes in MESES:
        gravar_vra(config.BRUTO_VRA, mes, _voos_sinteticos(mes, sorteio))
    config.BRUTO_CLIMA.mkdir(parents=True, exist_ok=True)
    clima_sintetico("2024-02-01", "2024-11-01").to_parquet(
        config.BRUTO_CLIMA / "todos.parquet", index=False
    )
    con = limpeza.conectar()
    limpeza.carregar_aerodromos(con, config.AERODROMOS_CSV)
    limpeza.preparar_voos(con, config.BRUTO_VRA, config.VOOS)
    clima = f"{config.BRUTO_CLIMA.as_posix()}/*.parquet"
    atributos.gerar(con, config.VOOS, clima, config.ATRIBUTOS)
    return pd.read_parquet(config.ATRIBUTOS)
