"""Comandos do projeto, do download ao painel. `voos <comando> --help` mostra as opções."""

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from voos import (
    antecedencia,
    atributos,
    avaliacao,
    config,
    fontes,
    limpeza,
    modelo,
    monitoramento,
    retreino,
    tamanho,
)
from voos.previsao import DIAS_COM_PREVISAO, NOMES_EMPRESAS, Previsor, salvar_estado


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


def _ler_json(nome: str) -> dict:
    return json.loads((config.MODELOS / nome).read_text(encoding="utf-8"))


def _ler_ajuste() -> dict:
    return _ler_json("ajuste.json")["escolhido"]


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
    # Com o dia seguinte: a última noite do mês em Brasília já é o outro dia em UTC.
    fontes.baixar_clima(pd.Period(ultimo, "M").end_time.date() + timedelta(days=1))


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
    for nome, valores in resumo["tamanho"].items():
        print(f"\n{nome}, entre {valores['voos']} voos atrasados")
        print(pd.DataFrame(valores["geral"]).T.round(4).to_string())


def medir_antecedencia(args: argparse.Namespace) -> None:
    fontes.baixar_rodadas(antecedencia.rodadas())
    ajuste = _ler_ajuste()
    resumo = antecedencia.resumir(antecedencia.medir(ajuste["parametros"], ajuste["arvores"]))
    _gravar_json(config.MODELOS / "antecedencia.json", resumo)
    for faixa in resumo["por_antecedencia"]:
        com, sem = faixa["com_tempo"]["roc_auc"], faixa["sem_tempo"]["roc_auc"]
        print("{} a {} dias antes: ".format(*faixa["dias"]), end="")
        print(f"ROC AUC {com:.3f} com o tempo e {sem:.3f} sem")
    for troca, e in resumo["escolhas"].items():
        print(f"{troca}: {e['ao_acaso']:.1%} ao acaso, {e['menor_risco']:.1%} no menor risco")


def _treinar_e_salvar(voos: pd.DataFrame, ate: str | None = None) -> None:
    ajuste = _ler_ajuste()
    final = modelo.treinar(voos, ajuste["parametros"], ajuste["arvores"])
    final.salvar(config.MODELOS)
    tamanho.treinar(voos).salvar(config.MODELOS)
    ultimo = salvar_estado(config.VOOS, config.MODELOS, ate)
    # `ultimo_mes` é o do histórico; `modelo_ate`, o do treino. Só diferem se um retreino
    # mantiver o modelo antigo.
    treino = {"ultimo_mes": ultimo, "modelo_ate": ultimo, "voos": len(voos)}
    _gravar_json(config.MODELOS / "treino.json", treino)
    print(f"modelo salvo em {config.MODELOS}, com dados até {ultimo}")


def treinar(args: argparse.Namespace) -> None:
    voos = pd.read_parquet(config.ATRIBUTOS)
    if args.ate:
        voos = avaliacao.recorte(voos, None, args.ate)
    _treinar_e_salvar(voos, args.ate)


def novidade(args: argparse.Namespace) -> None:
    """Escreve só o mês, ou nada, para o resultado ser lido por outro programa."""
    print(fontes.ultimo_mes_publicado(_ler_json("treino.json")["ultimo_mes"]) or "")


def _guardar_meses(novos: list[dict]) -> None:
    caminho = config.MODELOS / "monitoramento.json"
    antigos = _ler_json(caminho.name)["meses"] if caminho.exists() else []
    _gravar_json(caminho, {"meses": monitoramento.atualizar(antigos, novos)})


def reconstruir(args: argparse.Namespace) -> None:
    ajuste = _ler_ajuste()
    voos = pd.read_parquet(config.ATRIBUTOS)
    _guardar_meses(monitoramento.reconstruir(voos, ajuste["parametros"], ajuste["arvores"]))


def retreinar(args: argparse.Namespace) -> None:
    voos = pd.read_parquet(config.ATRIBUTOS)
    treino, ajuste = _ler_json("treino.json"), _ler_ajuste()
    atual = modelo.Modelo.carregar(config.MODELOS)
    tamanho_atual = tamanho.Tamanho.carregar(config.MODELOS)
    resultado = retreino.comparar(
        voos,
        atual,
        tamanho_atual,
        treino.get("modelo_ate", treino["ultimo_mes"]),
        ajuste["parametros"],
        ajuste["arvores"],
    )
    # Antes de qualquer troca: como o modelo publicado se saiu nos meses que chegaram agora.
    chegaram = voos[voos["mes"] > pd.Timestamp(f"{treino['ultimo_mes']}-01")]
    medidos = [
        monitoramento.medir(mes, atual, tamanho_atual, "publicado")
        for _, mes in chegaram.groupby("mes")
    ]
    _guardar_meses(medidos)
    if resultado.trocar:
        _treinar_e_salvar(voos)
    else:
        treino["ultimo_mes"] = salvar_estado(config.VOOS, config.MODELOS)
        _gravar_json(config.MODELOS / "treino.json", treino)
    caminho = config.MODELOS / "retreinos.json"
    anteriores = _ler_json(caminho.name)["retreinos"] if caminho.exists() else []
    _gravar_json(caminho, {"retreinos": [*anteriores, resultado.registro()]})
    acompanhamento = "\n".join(monitoramento.texto(m) for m in medidos)
    texto = f"{retreino.relatorio(resultado)}\n{acompanhamento}"
    args.relatorio.write_text(texto, encoding="utf-8", newline="\n")
    # O aviso vale para o mês mais recente; vazio quer dizer que está tudo bem.
    aviso = monitoramento.texto(medidos[-1]) if medidos[-1]["alertas"] else ""
    args.aviso.write_text(aviso, encoding="utf-8", newline="\n")
    print(texto)


def _partida(texto: str) -> datetime:
    try:
        partida = datetime.fromisoformat(texto)
    except ValueError:
        raise argparse.ArgumentTypeError(f"use AAAA-MM-DDTHH:MM, e não {texto!r}") from None
    if partida.tzinfo:
        raise argparse.ArgumentTypeError("use a hora local da origem, sem fuso")
    return partida


def prever(args: argparse.Namespace) -> None:
    previsor = Previsor()
    if not previsor.voa(args.empresa, args.origem, args.destino):
        sys.exit(
            f"{args.empresa} não tem voos regulares recentes de {args.origem} a {args.destino}. "
            "Use as siglas ICAO, como em: voos prever GLO SBFL SBGR 2027-05-14T18:30"
        )
    clima, sem_clima = None, "ela foi desligada."
    if not args.sem_clima:
        sem_clima = f"ela só ajuda de hoje até {DIAS_COM_PREVISAO} dias à frente."
        try:
            clima = previsor.buscar_clima(args.origem, args.destino, args.partida.date())
        except RuntimeError:
            sem_clima = "o Open-Meteo não respondeu."
    voo = previsor.prever(args.empresa, args.origem, args.destino, [args.partida], clima=clima)
    risco = voo["risco"].iloc[0]
    empresa = NOMES_EMPRESAS.get(args.empresa, args.empresa)
    print(f"{empresa}, {args.origem} para {args.destino}, {args.partida:%d/%m/%Y %H:%M}")
    print(f"Chance de sair com mais de {config.ATRASO_MIN} min de atraso: {risco:.0%}")
    uma, duas = voo["mais_de_1h"].iloc[0], voo["mais_de_2h"].iloc[0]
    print(f"Se atrasar, chance de passar de 1 hora: {uma:.0%}; de 2 horas: {duas:.0%}")
    print(f"Média recente dos voos domésticos: {previsor.taxa_geral:.0%}")
    if clima is None:
        print(f"Sem previsão do tempo: {sem_clima}")


def painel(args: argparse.Namespace) -> None:
    app = Path(__file__).parent / "painel" / "app.py"
    # Só nesta máquina. Na hospedagem quem abre o painel é o próprio serviço, sem este comando.
    comando = [sys.executable, "-m", "streamlit", "run", str(app), "--server.address", "localhost"]
    sys.exit(subprocess.call(comando))


def api(args: argparse.Namespace) -> None:
    # Só este comando precisa do servidor, que vem no extra `api`.
    import uvicorn

    uvicorn.run("voos.api:app", host=args.host, port=args.porta)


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
        ("antecedencia", medir_antecedencia, "mede o modelo de 1 a 14 dias antes do voo"),
        ("reconstruir", reconstruir, "refaz o acompanhamento dos meses passados"),
        ("novidade", novidade, "mostra o mês novo da ANAC, se houver"),
        ("painel", painel, "abre o painel no navegador"),
    ]:
        comandos.add_parser(nome, help=ajuda).set_defaults(funcao=funcao)
    p = comandos.add_parser("treinar", help="treina o modelo final com todos os dados")
    p.add_argument("--ate", help="ignora os dados depois deste mês, AAAA-MM")
    p.set_defaults(funcao=treinar)
    p = comandos.add_parser("retreinar", help="troca o modelo se o mês novo o melhorar")
    p.add_argument("--relatorio", type=Path, default=config.DADOS / "relatorio.md")
    p.add_argument("--aviso", type=Path, default=config.DADOS / "aviso.md")
    p.set_defaults(funcao=retreinar)
    p = comandos.add_parser("api", help="abre a API; documentação em /docs")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 aceita outras máquinas")
    p.add_argument("--porta", type=int, default=8000)
    p.set_defaults(funcao=api)
    p = comandos.add_parser("prever", help="risco de um voo, com o modelo salvo")
    p.add_argument("empresa", type=str.upper, help="sigla da empresa: AZU, GLO, TAM...")
    p.add_argument("origem", type=str.upper, help="sigla do aeroporto: SBFL, SBSP...")
    p.add_argument("destino", type=str.upper)
    p.add_argument("partida", type=_partida, help="hora local, AAAA-MM-DDTHH:MM")
    p.add_argument("--sem-clima", action="store_true", help="não consulta a previsão do tempo")
    p.set_defaults(funcao=prever)
    args = analisador.parse_args(argumentos)
    args.funcao(args)


if __name__ == "__main__":
    main()
