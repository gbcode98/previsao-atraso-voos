"""Comandos do projeto: `voos baixar`, `preparar`, `ajustar`, `testar`, `treinar`, `prever`."""

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from voos import atributos, avaliacao, config, fontes, limpeza, modelo
from voos.previsao import NOMES_EMPRESAS, Previsor, salvar_estado


def _gravar_json(caminho: Path, conteudo: dict) -> None:
    def arredondar(valor):
        if isinstance(valor, dict):
            return {k: arredondar(v) for k, v in valor.items()}
        if isinstance(valor, list | tuple):
            return [arredondar(v) for v in valor]
        return round(float(valor), 5) if isinstance(valor, float) else valor

    caminho.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(arredondar(conteudo), ensure_ascii=False, indent=2)
    caminho.write_text(texto + "\n", encoding="utf-8", newline="\n")


def _ler_ajuste() -> dict:
    return json.loads((config.MODELOS / "ajuste.json").read_text(encoding="utf-8"))["escolhido"]


def _limpar() -> None:
    con = limpeza.conectar()
    limpeza.carregar_aerodromos(con, config.AERODROMOS_CSV)
    for etapa, linhas in limpeza.preparar_voos(con, config.BRUTO_VRA, config.VOOS).items():
        print(f"{etapa}: {linhas:,}".replace(",", "."))


def baixar(args: argparse.Namespace) -> None:
    lista = fontes.meses(config.PRIMEIRO_MES, args.ate)
    fontes.baixar_aerodromos()
    fontes.baixar_vra(lista)
    # O clima precisa saber quais são os maiores aeroportos, e isso sai dos voos limpos.
    _limpar()
    ultimo = max(config.BRUTO_VRA.glob("VRA_*.csv")).stem.removeprefix("VRA_").replace("_", "-")
    fontes.baixar_clima(pd.Period(ultimo, "M").end_time.date())


def preparar(args: argparse.Namespace) -> None:
    _limpar()
    clima = f"{config.BRUTO_CLIMA.as_posix()}/*.parquet"
    linhas = atributos.gerar(limpeza.conectar(), config.VOOS, clima, config.ATRIBUTOS)
    print(f"atributos: {linhas:,} voos".replace(",", "."))


def ajustar(args: argparse.Namespace) -> None:
    resultado = avaliacao.ajustar(pd.read_parquet(config.ATRIBUTOS))
    _gravar_json(config.MODELOS / "ajuste.json", resultado)
    print("escolhido:", resultado["escolhido"]["nome"])


def testar(args: argparse.Namespace) -> None:
    recentes = config.DADOS / "recentes.parquet"
    atributos.gerar_recentes(limpeza.conectar(), config.VOOS, recentes)
    chave = ["empresa", "numero", "origem", "partida_prevista"]
    voos = pd.read_parquet(config.ATRIBUTOS).merge(
        pd.read_parquet(recentes), on=chave, how="left", validate="one_to_one"
    )
    ajuste = _ler_ajuste()
    previsoes = avaliacao.testar(voos, ajuste["parametros"], ajuste["arvores"])
    previsoes.to_parquet(config.DADOS / "previsoes_teste.parquet", index=False)
    resumo = avaliacao.resumir(previsoes)
    _gravar_json(config.MODELOS / "avaliacao.json", resumo)
    print(pd.DataFrame(resumo["geral"]).T.round(4).to_string())


def treinar(args: argparse.Namespace) -> None:
    ajuste = _ler_ajuste()
    voos = pd.read_parquet(config.ATRIBUTOS)
    final = modelo.treinar(voos, ajuste["parametros"], ajuste["arvores"])
    final.salvar(config.MODELOS)
    ultimo = salvar_estado(config.VOOS, config.MODELOS)
    _gravar_json(config.MODELOS / "treino.json", {"ultimo_mes": ultimo, "voos": len(voos)})
    print(f"modelo salvo em {config.MODELOS}, com dados até {ultimo}")


def prever(args: argparse.Namespace) -> None:
    previsor = Previsor()
    clima = None
    if not args.sem_clima:
        clima = previsor.buscar_clima(args.origem, args.destino, args.partida.date())
    voo = previsor.prever(args.empresa, args.origem, args.destino, [args.partida], clima=clima)
    risco = voo["risco"].iloc[0]
    empresa = NOMES_EMPRESAS.get(args.empresa, args.empresa)
    print(f"{empresa}, {args.origem} para {args.destino}, {args.partida:%d/%m/%Y %H:%M}")
    print(f"Chance de sair com mais de {config.ATRASO_MIN} min de atraso: {risco:.0%}")
    print(f"Média recente dos voos domésticos: {previsor.taxa_geral:.0%}")
    if clima is None:
        print("Sem previsão do tempo: o voo está longe demais ou ela foi desligada.")


def painel(args: argparse.Namespace) -> None:
    app = Path(__file__).parent / "painel" / "app.py"
    # Só nesta máquina. Na hospedagem quem abre o painel é o próprio serviço, sem este comando.
    comando = [sys.executable, "-m", "streamlit", "run", str(app), "--server.address", "localhost"]
    sys.exit(subprocess.call(comando))


def main(argumentos: list[str] | None = None) -> None:
    analisador = argparse.ArgumentParser(prog="voos", description=__doc__)
    comandos = analisador.add_subparsers(dest="comando", required=True)
    p = comandos.add_parser("baixar", help="baixa ANAC e Open-Meteo (cerca de 900 MB)")
    mes_passado = (date.today().replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    p.add_argument("--ate", default=mes_passado, help="último mês, AAAA-MM")
    p.set_defaults(funcao=baixar)
    for nome, funcao, ajuda in [
        ("preparar", preparar, "limpa os voos e calcula os atributos"),
        ("ajustar", ajustar, "escolhe os parâmetros nos meses de validação"),
        ("testar", testar, "mede o modelo mês a mês no período de teste"),
        ("treinar", treinar, "treina o modelo final com todos os dados"),
        ("painel", painel, "abre o painel no navegador"),
    ]:
        comandos.add_parser(nome, help=ajuda).set_defaults(funcao=funcao)
    p = comandos.add_parser("prever", help="risco de um voo, com o modelo salvo")
    p.add_argument("empresa", help="sigla da empresa: AZU, GLO, TAM...")
    p.add_argument("origem", help="sigla do aeroporto: SBFL, SBSP...")
    p.add_argument("destino")
    p.add_argument("partida", type=datetime.fromisoformat, help="hora local, AAAA-MM-DDTHH:MM")
    p.add_argument("--sem-clima", action="store_true", help="não consulta a previsão do tempo")
    p.set_defaults(funcao=prever)
    args = analisador.parse_args(argumentos)
    args.funcao(args)


if __name__ == "__main__":
    main()
