"""Faz o painel aberto perceber que os arquivos mudaram.

Depois de um merge, a hospedagem troca os arquivos sem reiniciar o programa. A página nova
encontrava os módulos antigos na memória e quebrava; e um retreino, que só troca `modelos/`,
deixaria o painel respondendo com o modelo antigo, sem erro nenhum.
"""

import importlib
import sys
import threading
from pathlib import Path

import streamlit as st

from voos import config

PACOTE = Path(__file__).resolve().parents[1]
_tranca = threading.Lock()
_na_memoria: frozenset | None = None


def assinatura() -> frozenset:
    """Nome, data e tamanho de cada arquivo do código e do modelo."""
    arquivos = [*PACOTE.rglob("*"), *config.MODELOS.rglob("*")]
    situacao = []
    for arquivo in arquivos:
        if arquivo.suffix == ".pyc" or not arquivo.is_file():
            continue
        dados = arquivo.stat()
        situacao.append((str(arquivo), dados.st_mtime_ns, dados.st_size))
    return frozenset(situacao)


def conferir() -> bool:
    """Se algo mudou, esquece os módulos e o que está em cache. Chame antes de importar o resto.

    Também recarrega na primeira vez: não há como saber quando o que já está na memória foi lido.
    """
    global _na_memoria
    with _tranca:
        atual = assinatura()
        if atual == _na_memoria:
            return False
        for nome in list(sys.modules):
            # Este módulo fica: é ele que lembra do que já foi carregado.
            if nome.split(".")[0] == "voos" and nome != __name__:
                del sys.modules[nome]
        importlib.invalidate_caches()
        st.cache_data.clear()
        st.cache_resource.clear()
        _na_memoria = atual
        return True
