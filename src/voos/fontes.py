"""Download das fontes: VRA e aeródromos (ANAC) e previsão do tempo da véspera (Open-Meteo).

Tudo é público e sem chave. O que já foi baixado não é baixado de novo.
"""

import shutil
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd

from voos import config

URL_VRA = "https://siros.anac.gov.br/siros/registros/diversos/vra/{ano}/VRA_{ano}_{mes:02d}.csv"
URL_AERODROMOS = (
    "https://sistemas.anac.gov.br/dadosabertos/Aerodromos/"
    "Aer%C3%B3dromos%20P%C3%BAblicos/Lista%20de%20aer%C3%B3dromos%20p%C3%BAblicos/"
    "AerodromosPublicos.csv"
)
URL_PREVISAO_PASSADA = "https://previous-runs-api.open-meteo.com/v1/forecast"
URL_PREVISAO = "https://api.open-meteo.com/v1/forecast"
URL_RODADA = "https://single-runs-api.open-meteo.com/v1/forecast"
# O modelo de tempo que o Open-Meteo escolhe para o Brasil: o do centro europeu.
MODELO_DE_TEMPO = "ecmwf_ifs"

# O arquivo de previsões passadas do Open-Meteo começa no fim de janeiro de 2024.
INICIO_CLIMA = date(2024, 2, 1)
DIAS_POR_PEDIDO = 90
# Limite gratuito: 600 chamadas por minuto, e cada 14 dias de dados contam como uma chamada.
CHAMADAS_POR_MINUTO = 500

# Sigla, latitude e longitude de cada lugar.
Locais = tuple[tuple[str, float, float], ...]


def meses(inicio: str, fim: str) -> list[str]:
    """Meses entre `inicio` e `fim` (AAAA-MM), com os dois incluídos."""
    return [str(p) for p in pd.period_range(inicio, fim, freq="M")]


def _baixar(cliente: httpx.Client, url: str, destino: Path, tentativas: int = 4) -> bool:
    """Baixa para um arquivo temporário e só então renomeia. Devolve False em 404."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + ".parte")
    for tentativa in range(tentativas):
        try:
            with cliente.stream("GET", url) as resposta:
                if resposta.status_code == 404:
                    return False
                resposta.raise_for_status()
                with parcial.open("wb") as saida:
                    for pedaco in resposta.iter_bytes():
                        saida.write(pedaco)
            parcial.replace(destino)
            return True
        except httpx.HTTPError:
            if tentativa == tentativas - 1:
                raise
            time.sleep(3 * 2**tentativa)
    return False


def baixar_vra(lista_meses: Iterable[str]) -> list[str]:
    """Baixa os meses que faltam e devolve os que a ANAC ainda não publicou."""

    def um(mes: str) -> str | None:
        ano, numero = map(int, mes.split("-"))
        destino = config.BRUTO_VRA / f"VRA_{ano}_{numero:02d}.csv"
        if destino.exists():
            return None
        ok = _baixar(cliente, URL_VRA.format(ano=ano, mes=numero), destino)
        print(f"VRA {mes}: {'ok' if ok else 'ainda não publicado'}", flush=True)
        return None if ok else mes

    with httpx.Client(timeout=120, follow_redirects=True) as cliente, ThreadPoolExecutor(4) as fila:
        return [mes for mes in fila.map(um, lista_meses) if mes]


def ultimo_mes_publicado(depois_de: str) -> str | None:
    """O mês mais recente que a ANAC já publicou depois de `depois_de`; None se não há novo."""
    ultimo, mes = None, pd.Period(depois_de, "M") + 1
    with httpx.Client(timeout=60, follow_redirects=True) as cliente:
        while True:
            with cliente.stream("GET", URL_VRA.format(ano=mes.year, mes=mes.month)) as resposta:
                if resposta.status_code == 404:
                    return ultimo
                resposta.raise_for_status()
            ultimo, mes = str(mes), mes + 1


def baixar_aerodromos() -> None:
    """Se o site da ANAC não responder, usa a cópia do repositório: a lista quase não muda."""
    if config.AERODROMOS_CSV.exists():
        return
    try:
        with httpx.Client(timeout=30, follow_redirects=True) as cliente:
            if not _baixar(cliente, URL_AERODROMOS, config.AERODROMOS_CSV):
                raise RuntimeError("A lista de aeródromos da ANAC mudou de endereço.")
    except httpx.HTTPError as erro:
        print(f"Lista de aeródromos: a ANAC não respondeu ({erro!r}). Usando a cópia.", flush=True)
        shutil.copyfile(config.AERODROMOS_COPIA, config.AERODROMOS_CSV)


def maiores_aeroportos(quantos: int) -> pd.DataFrame:
    """Aeroportos com mais partidas domésticas na base, com latitude e longitude."""
    return duckdb.sql(
        f"""
        select origem as aeroporto, any_value(origem_lat) as lat, any_value(origem_lon) as lon
        from '{config.VOOS.as_posix()}'
        group by 1 order by count(*) desc, 1 limit {int(quantos)}
        """
    ).df()


def _periodos(inicio: date, fim: date) -> Iterable[tuple[date, date]]:
    while inicio <= fim:
        ate = min(inicio + timedelta(days=DIAS_POR_PEDIDO - 1), fim)
        yield inicio, ate
        inicio = ate + timedelta(days=1)


def _pedir_clima(
    cliente: httpx.Client,
    url: str,
    parametros: dict,
    locais: int = 1,
    tentativas: int = 5,
    com_pressa: bool = False,
) -> list[dict]:
    """As horas de cada local, na ordem do pedido.

    Repete o pedido que falha, ou que volta sem os dados. `com_pressa` não espera nada.
    """
    erro = None
    for tentativa in range(tentativas):
        espera = 3 * 2**tentativa
        try:
            resposta = cliente.get(url, params=parametros)
            if resposta.status_code == 429:
                if com_pressa:
                    break
                espera = 60
            resposta.raise_for_status()
            corpo = resposta.json()
            # Com um lugar só, vem um objeto; com vários, uma lista.
            horas = [local["hourly"] for local in (corpo if isinstance(corpo, list) else [corpo])]
            if len(horas) != locais:
                raise ValueError(f"esperava {locais} lugares e vieram {len(horas)}")
            return horas
        # Às vezes uma página de erro chega com código 200: não é JSON ou não tem as horas.
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as falha:
            erro = falha
        if not com_pressa and tentativa < tentativas - 1:
            time.sleep(espera)
    raise RuntimeError(f"O Open-Meteo não respondeu (tentativas: {tentativa + 1}).") from erro


def baixar_clima(fim: date, inicio: date = INICIO_CLIMA) -> None:
    """Previsão feita na véspera para cada hora, por aeroporto, em Parquet (horas em UTC)."""
    config.BRUTO_CLIMA.mkdir(parents=True, exist_ok=True)
    variaveis = [f"{v}_previous_day1" for v in config.VARIAVEIS_CLIMA]
    with httpx.Client(timeout=120) as cliente:
        for a in maiores_aeroportos(config.AEROPORTOS_COM_CLIMA).itertuples():
            for de, ate in _periodos(inicio, fim):
                destino = config.BRUTO_CLIMA / f"{a.aeroporto}_{de}_{ate}.parquet"
                if destino.exists():
                    continue
                comeco = time.monotonic()
                [horas] = _pedir_clima(
                    cliente,
                    URL_PREVISAO_PASSADA,
                    {
                        "latitude": a.lat,
                        "longitude": a.lon,
                        "hourly": ",".join(variaveis),
                        "start_date": str(de),
                        "end_date": str(ate),
                        "timezone": "UTC",
                    },
                )
                tabela = pd.DataFrame(horas).rename(
                    columns=dict(zip(variaveis, config.VARIAVEIS_CLIMA, strict=True))
                )
                tabela["hora_utc"] = pd.to_datetime(tabela.pop("time"))
                tabela.insert(0, "aeroporto", a.aeroporto)
                tabela.to_parquet(destino, index=False)
                # O último período cresce a cada mês; a versão curta repetiria as mesmas horas.
                for antigo in config.BRUTO_CLIMA.glob(f"{a.aeroporto}_{de}_*.parquet"):
                    if antigo != destino:
                        antigo.unlink()
                chamadas = ((ate - de).days + 1) / 14
                espera = chamadas * 60 / CHAMADAS_POR_MINUTO - (time.monotonic() - comeco)
                time.sleep(max(0, espera))
            print(f"clima {a.aeroporto}: ok", flush=True)


def baixar_rodadas(dias: Iterable[date]) -> None:
    """A previsão inteira feita em cada um dos `dias`, com 16 dias de alcance (horas em UTC)."""
    config.BRUTO_RODADAS.mkdir(parents=True, exist_ok=True)
    locais = maiores_aeroportos(config.AEROPORTOS_COM_CLIMA)
    with httpx.Client(timeout=120) as cliente:
        for dia in dias:
            destino = config.BRUTO_RODADAS / f"{dia:%Y-%m-%d}.parquet"
            if destino.exists():
                continue
            comeco = time.monotonic()
            respostas = _pedir_clima(
                cliente,
                URL_RODADA,
                {
                    "latitude": ",".join(map(str, locais["lat"])),
                    "longitude": ",".join(map(str, locais["lon"])),
                    "hourly": ",".join(config.VARIAVEIS_CLIMA),
                    "run": f"{dia:%Y-%m-%d}T00:00",
                    "forecast_days": 16,
                    "models": MODELO_DE_TEMPO,
                    "timezone": "UTC",
                },
                locais=len(locais),
            )
            _juntar(locais["aeroporto"], respostas).to_parquet(destino, index=False)
            print(f"rodada {dia:%Y-%m-%d}: ok", flush=True)
            chamadas = len(locais) * 16 / 14
            espera = chamadas * 60 / CHAMADAS_POR_MINUTO - (time.monotonic() - comeco)
            time.sleep(max(0, espera))


def _juntar(siglas: Iterable[str], respostas: list[dict]) -> pd.DataFrame:
    """As horas de cada lugar numa tabela só."""
    partes = [
        pd.DataFrame(horas).assign(aeroporto=sigla)
        for sigla, horas in zip(siglas, respostas, strict=True)
    ]
    tabela = pd.concat(partes, ignore_index=True)
    tabela["hora_utc"] = pd.to_datetime(tabela.pop("time"))
    return tabela


def previsao_do_tempo(locais: Locais, inicio: date, fim: date) -> pd.DataFrame:
    """Previsão atual de todos os `locais`, de `inicio` a `fim`, num pedido só (horas em UTC).

    Tentativas curtas: há alguém esperando a página, e o painel sabe responder sem o tempo. A
    resposta normal leva 1 ou 2 segundos; conexão que passa disso travou, e o melhor é abrir outra.
    """
    siglas, latitudes, longitudes = zip(*locais, strict=True)
    with httpx.Client(timeout=httpx.Timeout(4, connect=2.5)) as cliente:
        respostas = _pedir_clima(
            cliente,
            URL_PREVISAO,
            {
                "latitude": ",".join(map(str, latitudes)),
                "longitude": ",".join(map(str, longitudes)),
                "hourly": ",".join(config.VARIAVEIS_CLIMA),
                "start_date": str(inicio),
                "end_date": str(fim),
                "timezone": "UTC",
            },
            locais=len(siglas),
            tentativas=3,
            com_pressa=True,
        )
    return _juntar(siglas, respostas)
