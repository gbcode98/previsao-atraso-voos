"""Acompanhamento: o que o modelo previu para cada mês contra o que aconteceu.

Cada mês é previsto por um modelo que não o viu. Os meses anteriores à publicação do projeto foram
reconstruídos do mesmo jeito (`reconstruir`); os seguintes são medidos no retreino, com o modelo
que estava publicado.
"""

import pandas as pd

from voos import avaliacao, config, tamanho
from voos.modelo import Modelo, referencia_historica, treinar
from voos.tamanho import Tamanho

# Antes disso o treino teria menos de um ano de dados.
PRIMEIRO_MES = "2025-04"

# Escolhido olhando os 19 meses reconstruídos: separa os meses atípicos da variação comum.
LIMITE_DO_NIVEL = 1.4

MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def nome_do_mes(mes: str) -> str:
    """2026-10 vira out/2026."""
    ano, numero = mes.split("-")
    return f"{MESES[int(numero) - 1]}/{ano}"


def alertas(modelo: dict[str, float], historico: dict[str, float]) -> list[str]:
    """Motivos para olhar o modelo com cuidado neste mês; lista vazia quando está tudo bem."""

    def porcento(valor: float) -> str:
        return f"{valor:.1%}".replace(".", ",")

    motivos = []
    if modelo["log_loss"] >= historico["log_loss"]:
        motivos.append("Errou mais do que a consulta simples ao histórico.")
    razao = modelo["taxa_prevista"] / modelo["taxa_real"]
    if not 1 / LIMITE_DO_NIVEL <= razao <= LIMITE_DO_NIVEL:
        sentido = "Exagerou" if razao > 1 else "Subestimou"
        motivos.append(
            f"{sentido} o risco: previu {porcento(modelo['taxa_prevista'])} de atrasos e "
            f"aconteceram {porcento(modelo['taxa_real'])}."
        )
    return motivos


def medir(voos: pd.DataFrame, risco: Modelo, do_tamanho: Tamanho, origem: str) -> dict:
    """O registro de um mês. `origem` é "publicado" ou "reconstruido"."""
    real = voos["atrasou"].to_numpy()
    modelo = avaliacao.metricas(real, risco.prever(voos))
    historico = avaliacao.metricas(real, referencia_historica(voos))
    return {
        "mes": str(voos["mes"].iloc[0])[:7],
        "origem": origem,
        "voos": len(voos),
        "modelo": modelo,
        "historico": historico,
        "tamanho": tamanho.medir(voos, do_tamanho.prever(voos), do_tamanho.medias),
        "alertas": alertas(modelo, historico),
    }


def reconstruir(voos: pd.DataFrame, parametros: dict, arvores: int) -> list[dict]:
    """Refaz o passado: para cada mês, treina só com o que estava publicado e mede."""

    def um_mes(mes: pd.Period) -> dict:
        treino = avaliacao.recorte(voos, None, str(mes - config.MESES_ATE_PUBLICAR))
        alvo = avaliacao.recorte(voos, str(mes), str(mes))
        modelos = treinar(treino, parametros, arvores), tamanho.treinar(treino)
        registro = medir(alvo, *modelos, "reconstruido")
        print(f"{mes}: {registro['alertas'] or 'ok'}", flush=True)
        return registro

    periodo = pd.period_range(PRIMEIRO_MES, str(voos["mes"].max())[:7], freq="M")
    return [um_mes(mes) for mes in periodo]


def atualizar(registros: list[dict], novos: list[dict]) -> list[dict]:
    """Junta os meses novos aos antigos, em ordem; o mês repetido fica com a medida nova."""
    por_mes = {r["mes"]: r for r in [*registros, *novos]}
    return [por_mes[mes] for mes in sorted(por_mes)]


def texto(registro: dict) -> str:
    """Um mês em Markdown, para o PR do retreino e para o aviso."""

    def numero(valor: float, casas: int) -> str:
        return f"{valor:.{casas}f}".replace(".", ",")

    modelo, historico = registro["modelo"], registro["historico"]
    do_tamanho = "\n".join(
        f"| Passaram de {minutos // 60} h "
        f"| {numero(registro['tamanho'][nome]['taxa_prevista'] * 100, 1)}% "
        f"| {numero(registro['tamanho'][nome]['taxa_real'] * 100, 1)}% |"
        for nome, minutos in tamanho.LIMITES.items()
    )
    situacao = "\n".join(f"- ⚠️ {motivo}" for motivo in registro["alertas"]) or "Sem alertas."
    return f"""## Como o modelo publicado se saiu em {nome_do_mes(registro["mes"])}

{situacao}

| | Modelo | Consulta ao histórico |
|---|---|---|
| Log loss (menor é melhor) | {numero(modelo["log_loss"], 4)} | \
{numero(historico["log_loss"], 4)} |
| ROC AUC | {numero(modelo["roc_auc"], 3)} | {numero(historico["roc_auc"], 3)} |
| Atrasos previstos | {numero(modelo["taxa_prevista"] * 100, 1)}% | \
{numero(historico["taxa_prevista"] * 100, 1)}% |

Atrasos observados: {numero(modelo["taxa_real"] * 100, 1)}%.

| Entre os voos que atrasaram | Previsto | Observado |
|---|---|---|
{do_tamanho}
"""
