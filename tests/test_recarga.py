"""Atualizar os arquivos com o painel aberto, como a hospedagem faz depois de um merge."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import voos

MODELOS = Path(__file__).resolve().parents[1] / "modelos"

# Roda num processo à parte: trocar os módulos aqui dentro estragaria os outros testes.
ROTEIRO = """
import sys
from pathlib import Path

import httpx
import pandas as pd
from streamlit.testing.v1 import AppTest


def fora_do_ar(*_, **__):
    raise httpx.ConnectError("sem rede no teste")


def abrir():
    app = AppTest.from_file(str(pacote / "painel" / "app.py"), default_timeout=60).run()
    assert not app.exception, app.exception[0].value
    return "".join(pedaco.proto.body for pedaco in app.get("html"))


httpx.Client.get = fora_do_ar
raiz = Path(sys.argv[1])
pacote = raiz / "src" / "voos"
assert "(50%)" not in abrir()

# Código novo: um nome que os módulos em memória não têm.
for arquivo in (pacote / "previsao.py", pacote / "painel" / "app.py"):
    texto = arquivo.read_text(encoding="utf-8")
    assert "DIAS_DO_CALENDARIO" in texto
    arquivo.write_text(texto.replace("DIAS_DO_CALENDARIO", "DIAS_LADO_A_LADO"), encoding="utf-8")
abrir()

# Só o modelo novo, como no retreino mensal.
historico = raiz / "modelos" / "historico.parquet"
pd.read_parquet(historico).assign(taxa_geral=0.5).to_parquet(historico)
assert "(50%)" in abrir(), "o painel continuou com o modelo antigo"
"""


def test_painel_aberto_percebe_codigo_e_modelo_novos(tmp_path):
    ignorar = shutil.ignore_patterns("__pycache__")
    shutil.copytree(Path(voos.__file__).parent, tmp_path / "src" / "voos", ignore=ignorar)
    shutil.copytree(MODELOS, tmp_path / "modelos")
    ambiente = {
        **os.environ,
        "VOOS_RAIZ": str(tmp_path),
        "PYTHONPATH": str(tmp_path / "src"),
        "PYTHONUTF8": "1",
    }
    resultado = subprocess.run(
        [sys.executable, "-c", ROTEIRO, str(tmp_path)],
        env=ambiente,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert resultado.returncode == 0, resultado.stderr[-1500:]
