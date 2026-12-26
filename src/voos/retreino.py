"""Retreino mensal: confere os dados novos, compara os modelos e decide se troca.

O modelo atual nunca viu o mês novo; o candidato treina com ele. Para a comparação ser justa, os
últimos `DIAS_DE_PROVA` dias do mês ficam fora do treino do candidato e só neles os dois são
comparados. Se o candidato ganhar, a mesma receita é treinada de novo com todos os dados.

Quem decide é o modelo de risco. Os de tamanho do atraso são trocados junto com ele, e a comparação
deles vai no relatório: em dez dias há poucos voos atrasados para uma decisão separada.
"""

from dataclasses import dataclass, field

import pandas as pd

from voos import avaliacao, tamanho
from voos.modelo import Modelo, treinar
from voos.tamanho import Tamanho

DIAS_DE_PROVA = 10

# Limites folgados: servem para pegar arquivo incompleto ou formato trocado, não um mês ruim.
VARIACAO_DE_VOOS = 0.25
TAXA_DE_ATRASO = (0.02, 0.35)
COBERTURA_DO_CLIMA = 0.85


@dataclass
class Resultado:
    mes: str
    trocar: bool
    prova: dict
    metricas: dict[str, dict[str, float]]
    diferenca_log_loss_ic95: list[float]
    tamanho: dict[str, dict]
    conferencias: list[str] = field(default_factory=list)

    def registro(self) -> dict:
        """O que fica guardado em `modelos/retreinos.json`."""
        return {
            "mes": self.mes,
            "trocou": self.trocar,
            "prova": self.prova,
            "metricas": self.metricas,
            "diferenca_log_loss_ic95": self.diferenca_log_loss_ic95,
            "tamanho": self.tamanho,
        }


class DadosSuspeitos(Exception):
    """Os dados do mês novo não parecem completos; nada deve ser treinado com eles."""


def conferir_dados(voos: pd.DataFrame, mes: str) -> list[str]:
    """Confere o mês novo contra os três anteriores. Devolve o que foi conferido ou falha."""
    novo = avaliacao.recorte(voos, mes, mes)
    if novo.empty:
        raise DadosSuspeitos(f"Não há voos de {mes}.")
    referencia = pd.Period(mes, "M")
    anteriores = avaliacao.recorte(voos, str(referencia - 3), str(referencia - 1))
    dias = novo["partida_prevista"].dt.date.nunique()
    por_dia = len(novo) / dias
    por_dia_antes = len(anteriores) / anteriores["partida_prevista"].dt.date.nunique()
    variacao = por_dia / por_dia_antes - 1
    taxa = novo["atrasou"].mean()
    clima = novo["chuva_origem"].notna().mean()
    minimo, maximo = TAXA_DE_ATRASO
    conferencias = [
        (
            dias == referencia.days_in_month,
            f"Dias com voos: {dias} de {referencia.days_in_month}",
        ),
        (
            abs(variacao) <= VARIACAO_DE_VOOS,
            f"Voos por dia: {por_dia:.0f} ({variacao:+.1%} sobre os três meses anteriores)",
        ),
        (minimo <= taxa <= maximo, f"Voos atrasados: {taxa:.1%}"),
        (clima >= COBERTURA_DO_CLIMA, f"Voos com previsão do tempo na origem: {clima:.1%}"),
    ]
    falhas = [texto for passou, texto in conferencias if not passou]
    if falhas:
        raise DadosSuspeitos(f"Dados de {mes} fora do esperado. " + "; ".join(falhas))
    return [texto for _, texto in conferencias]


def comparar(
    voos: pd.DataFrame,
    atual: Modelo,
    tamanho_atual: Tamanho,
    atual_ate: str,
    parametros: dict,
    arvores: int,
) -> Resultado:
    """Põe o modelo atual e o candidato para prever os mesmos voos, que nenhum dos dois viu."""
    mes = str(voos["mes"].max())[:7]
    if atual_ate >= mes:
        raise ValueError(f"O modelo atual já foi treinado com dados de {mes}.")
    conferencias = conferir_dados(voos, mes)
    fim = pd.Period(mes, "M").end_time.normalize()
    inicio = fim - pd.Timedelta(days=DIAS_DE_PROVA - 1)
    na_prova = voos["partida_prevista"] >= inicio
    prova = voos[na_prova]
    candidato = treinar(voos[~na_prova], parametros, arvores)
    previsoes = {"atual": atual.prever(prova), "candidato": candidato.prever(prova)}
    real = prova["atrasou"].to_numpy()
    metricas = {nome: avaliacao.metricas(real, p) for nome, p in previsoes.items()}
    dos_tamanhos = {"atual": tamanho_atual, "candidato": tamanho.treinar(voos[~na_prova])}
    return Resultado(
        mes=mes,
        trocar=metricas["candidato"]["log_loss"] < metricas["atual"]["log_loss"],
        prova={"inicio": str(inicio.date()), "fim": str(fim.date()), "voos": len(prova)},
        metricas=metricas,
        diferenca_log_loss_ic95=avaliacao.intervalo_do_log_loss(
            prova["partida_prevista"], real, previsoes["candidato"], previsoes["atual"]
        ),
        tamanho={
            nome: tamanho.medir(prova, t.prever(prova), t.medias)
            for nome, t in dos_tamanhos.items()
        },
        conferencias=conferencias,
    )


def relatorio(resultado: Resultado) -> str:
    """O texto do PR."""

    def numero(valor: float, casas: int) -> str:
        return f"{valor:.{casas}f}".replace(".", ",")

    atual, candidato = resultado.metricas["atual"], resultado.metricas["candidato"]
    linhas = [
        ("Log loss (menor é melhor)", "log_loss", 4),
        ("ROC AUC", "roc_auc", 3),
        ("Atrasos entre os 10% de maior risco", "acerto_top10", 3),
        ("Taxa de atraso prevista", "taxa_prevista", 3),
    ]
    tabela = "\n".join(
        f"| {nome} | {numero(atual[chave], casas)} | {numero(candidato[chave], casas)} |"
        for nome, chave, casas in linhas
    )
    tabela += "".join(
        f"\n| Log loss, passar de {minutos // 60} h (só os atrasados) "
        f"| {numero(resultado.tamanho['atual'][nome]['log_loss'], 4)} "
        f"| {numero(resultado.tamanho['candidato'][nome]['log_loss'], 4)} |"
        for nome, minutos in tamanho.LIMITES.items()
    )
    minimo, maximo = resultado.diferenca_log_loss_ic95
    if maximo < 0:
        certeza = "O intervalo fica todo abaixo de zero: a melhora é clara."
    elif minimo > 0:
        certeza = "O intervalo fica todo acima de zero: a piora é clara."
    else:
        certeza = "O intervalo passa pelo zero: a diferença pode ser acaso."
    decisao = (
        "**Trocar o modelo.** O candidato errou menos e foi treinado de novo com todos os dados."
        if resultado.trocar
        else "**Manter o modelo atual.** O candidato não errou menos. Só o histórico de atrasos, "
        "que alimenta os dois, foi atualizado."
    )
    conferencias = "\n".join(f"- {c}".replace(".", ",") for c in resultado.conferencias)
    voos = f"{resultado.prova['voos']:,}".replace(",", ".")
    return f"""A ANAC publicou os dados de {resultado.mes}.

{decisao}

## Comparação

{voos} voos de {resultado.prova["inicio"]} a {resultado.prova["fim"]}, que nenhum dos dois viu:

| | Atual | Candidato |
|---|---|---|
{tabela}

Quem decide é a primeira linha. Taxa de atraso observada: {numero(atual["taxa_real"], 3)}.
Diferença de log loss (candidato menos atual), IC de 95% com sorteio por dia: \
de {numero(minimo, 5)} a {numero(maximo, 5)}. {certeza}

## Dados novos conferidos

{conferencias}
"""
