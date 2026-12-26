"""Abre o painel com o modelo publicado, como a hospedagem faz, e confere as três abas.

Usa a previsão do tempo de verdade; se ela não responder, o painel tem de funcionar sem ela.
"""

import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "voos" / "painel" / "app.py"


def main() -> None:
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.query_params["empresa"] = "GLO"
    app.query_params["origem"] = "SBFL"
    app.query_params["destino"] = "SBGR"
    app.run()
    if app.exception:
        raise SystemExit(f"O painel quebrou: {app.exception[0].value}")
    graficos = len(app.get("vega_lite_chart"))
    if graficos != 8 or [c.value for c in app.selectbox] != ["GLO", "SBFL", "SBGR"]:
        raise SystemExit(f"Painel incompleto: {graficos} gráficos, {app.selectbox}")
    html = "".join(pedaco.proto.body for pedaco in app.get("html"))
    risco = re.search(r'class="risco">(\d+%)<', html)
    if not risco:
        raise SystemExit("O painel abriu sem o risco do voo.")
    dias = html.count('<th scope="row">')
    if dias != 14:
        raise SystemExit(f"O calendário veio com {dias} dias, e não 14.")
    print(f"Painel ok. Risco: {risco[1]}. Avisos: {[a.value for a in app.info]}")


if __name__ == "__main__":
    main()
