"""Confere a API de pé: responde, prevê o mesmo que `voos prever` e recusa o que deve recusar.

Uso: python scripts/conferir_api.py http://127.0.0.1:8000
"""

import sys
import time
from datetime import datetime, timedelta

import httpx

from voos.previsao import Previsor, hoje


def main(endereco: str) -> None:
    api = httpx.Client(base_url=endereco, timeout=60)
    for _ in range(60):
        try:
            saude = api.get("/saude").raise_for_status().json()
            break
        except httpx.HTTPError:
            time.sleep(1)
    else:
        raise SystemExit("A API não respondeu em um minuto.")
    print("saúde:", saude)

    partida = datetime.combine(hoje() + timedelta(days=2), datetime.min.time()).replace(hour=18)
    voo = {"empresa": "GLO", "origem": "SBFL", "destino": "SBGR", "partida": partida.isoformat()}
    sem_tempo = api.post("/previsoes", json={**voo, "usar_previsao_do_tempo": False})
    risco = sem_tempo.raise_for_status().json()["risco"]
    esperado = Previsor().prever("GLO", "SBFL", "SBGR", [partida])["risco"].iloc[0]
    if abs(risco - esperado) > 1e-3:
        raise SystemExit(f"A API previu {risco} e o código, {esperado}.")
    print("mesmo risco do código:", risco)

    com_tempo = api.post("/previsoes", json=voo).raise_for_status().json()
    print("com previsão do tempo:", com_tempo)
    recusas = {
        404: {**voo, "destino": "SBXX"},
        422: {**voo, "partida": "2020-01-01T10:00:00"},
    }
    for codigo, pedido in recusas.items():
        obtido = api.post("/previsoes", json=pedido).status_code
        if obtido != codigo:
            raise SystemExit(f"Esperava {codigo} e veio {obtido}: {pedido}")
    comeco = time.perf_counter()
    for _ in range(20):
        api.post("/previsoes", json=voo).raise_for_status()
    print(f"tempo médio por previsão: {(time.perf_counter() - comeco) / 20 * 1000:.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1])
