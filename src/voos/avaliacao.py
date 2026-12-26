"""Escolha dos parâmetros e teste, sempre separando passado e futuro.

- Ajuste: treina até `FIM_TREINO_AJUSTE` e compara as opções nos meses de `VALIDACAO`.
- Teste: para cada mês M de `TESTE`, treina de novo só com o que já estava publicado (até M-2)
  e prevê M inteiro. É o que aconteceria com um modelo refeito todo mês.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from voos import config
from voos.atributos import ATRIBUTOS, CLIMA, HISTORICO, RECENTES
from voos.modelo import apagar_tempo, referencia_historica, referencia_logistica, treinar

FIM_TREINO_AJUSTE = "2025-11"
VALIDACAO = ("2026-01", "2026-04")
TESTE = ("2026-05", "2026-10")

OPCOES = {
    "31 folhas": {"num_leaves": 31, "min_data_in_leaf": 500},
    "63 folhas": {"num_leaves": 63, "min_data_in_leaf": 500},
    "63 folhas, mais contido": {"num_leaves": 63, "min_data_in_leaf": 2000, "lambda_l2": 20},
    "127 folhas, mais contido": {"num_leaves": 127, "min_data_in_leaf": 2000, "lambda_l2": 20},
}
COMUNS = {
    "learning_rate": 0.05,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    # Os códigos de aeroporto são muitos; estes dois evitam que o modelo os decore.
    "cat_smooth": 100,
    "min_data_per_group": 1000,
}


def recorte(voos: pd.DataFrame, inicio: str | None, fim: str) -> pd.DataFrame:
    """Voos com mês entre `inicio` e `fim` (AAAA-MM), com os dois incluídos."""
    dentro = voos["mes"] <= pd.Timestamp(f"{fim}-01")
    if inicio:
        dentro &= voos["mes"] >= pd.Timestamp(f"{inicio}-01")
    return voos[dentro]


def metricas(real: np.ndarray, previsto: np.ndarray) -> dict[str, float]:
    """`acerto_top10`: parte dos voos que atrasaram, entre os 10% de maior risco."""
    taxa = real.mean()
    topo = np.argsort(-previsto, kind="stable")[: max(1, len(previsto) // 10)]
    valores = {
        "roc_auc": roc_auc_score(real, previsto),
        "pr_auc": average_precision_score(real, previsto),
        "log_loss": log_loss(real, previsto),
        # Ganho sobre dizer a mesma taxa média para todos; a taxa é a do próprio período.
        "brier_skill": 1 - np.mean((previsto - real) ** 2) / (taxa * (1 - taxa)),
        "acerto_top10": real[topo].mean(),
        "taxa_real": taxa,
        "taxa_prevista": previsto.mean(),
    }
    return {nome: float(valor) for nome, valor in valores.items()}


def intervalos_da_diferenca(
    voos: pd.DataFrame, modelo: str, outros: list[str], repeticoes: int = 300
) -> dict[str, list[float]]:
    """Intervalo de 95% para o ROC AUC de `modelo` menos o de cada um dos `outros`.

    O sorteio é por dia, não por voo: num dia de temporal os atrasos vêm juntos, e tratar cada
    voo como independente daria um intervalo estreito demais.
    """
    colunas = ["atrasou", modelo, *outros]
    dias = [
        grupo.to_numpy(dtype="float32")
        for _, grupo in voos.groupby(voos["partida_prevista"].dt.date)[colunas]
    ]

    def uma(indices: np.ndarray) -> list[float]:
        amostra = np.concatenate([dias[i] for i in indices])
        areas = [roc_auc_score(amostra[:, 0], amostra[:, i]) for i in range(1, len(colunas))]
        return [areas[0] - outra for outra in areas[1:]]

    sorteios = np.random.default_rng(42).integers(0, len(dias), (repeticoes, len(dias)))
    with ThreadPoolExecutor(6) as fila:
        diferencas = np.array(list(fila.map(uma, sorteios)))
    limites = np.quantile(diferencas, [0.025, 0.975], axis=0)
    return {nome: [float(x) for x in limites[:, i]] for i, nome in enumerate(outros)}


def ajustar(voos: pd.DataFrame) -> dict:
    """Compara `OPCOES` na validação. O teste não é olhado aqui."""
    treino, validacao = recorte(voos, None, FIM_TREINO_AJUSTE), recorte(voos, *VALIDACAO)

    def uma(nome: str, opcao: dict) -> dict:
        modelo = treinar(treino, {**COMUNS, **opcao}, 1500, validacao=validacao)
        valores = metricas(validacao["atrasou"].to_numpy(), modelo.prever(validacao))
        print(f"{nome}: {modelo.booster.best_iteration} árvores, {valores}", flush=True)
        return {
            "nome": nome,
            "parametros": {**COMUNS, **opcao},
            "arvores": modelo.booster.best_iteration,
            **valores,
        }

    resultados = [uma(nome, opcao) for nome, opcao in OPCOES.items()]
    melhor = min(resultados, key=lambda r: r["log_loss"])
    return {"escolhido": melhor, "opcoes": resultados}


def variantes(com_recentes: bool) -> dict[str, list[str]]:
    """O modelo e os experimentos que tiram (ou põem) um grupo de atributos."""
    lista = {
        "modelo": ATRIBUTOS,
        "sem_clima": [c for c in ATRIBUTOS if c not in CLIMA],
        "sem_historico": [c for c in ATRIBUTOS if c not in HISTORICO],
    }
    if com_recentes:
        lista["com_dados_diarios"] = ATRIBUTOS + RECENTES
    return lista


def testar(voos: pd.DataFrame, parametros: dict, arvores: int) -> pd.DataFrame:
    """Previsões de todos os voos dos meses de teste, uma coluna por variante e referência."""
    colunas = variantes(set(RECENTES) <= set(voos.columns))

    def um_mes(mes: pd.Period) -> pd.DataFrame:
        treino = recorte(voos, None, str(mes - config.MESES_ATE_PUBLICAR))
        alvo = recorte(voos, str(mes), str(mes))
        saida = alvo[["partida_prevista", "mes", "empresa", "origem", "destino", "atrasou"]].copy()
        saida["media"] = treino["atrasou"].mean()
        saida["historico"] = referencia_historica(alvo)
        saida["logistica"] = referencia_logistica(treino, alvo)
        for nome, lista in colunas.items():
            treinado = treinar(treino, parametros, arvores, lista)
            saida[nome] = treinado.prever(alvo)
            if nome == "modelo":
                saida["voo_distante"] = treinado.prever(apagar_tempo(alvo))
        print(f"teste {mes}: ok", flush=True)
        return saida

    partes = [um_mes(mes) for mes in pd.period_range(*TESTE, freq="M")]
    return pd.concat(partes, ignore_index=True)


def resumir(previsoes: pd.DataFrame) -> dict:
    """Tudo o que o README e o painel mostram sobre o teste."""
    real = previsoes["atrasou"].to_numpy()
    nomes = [
        c for c in ("media", "historico", "logistica", *variantes(True)) if c in previsoes.columns
    ]
    faixas = pd.qcut(previsoes["modelo"], 10, labels=False, duplicates="drop")
    por_mes = {
        str(mes.date())[:7]: {
            n: metricas(g["atrasou"].to_numpy(), g[n].to_numpy()) for n in ("historico", "modelo")
        }
        for mes, g in previsoes.groupby("mes")
    }
    outros = [n for n in nomes if n not in ("media", "modelo")]
    calibracao = (
        previsoes.groupby(faixas)
        .agg(previsto=("modelo", "mean"), real=("atrasou", "mean"), voos=("atrasou", "size"))
        .reset_index(drop=True)
    )
    return {
        "periodo": list(TESTE),
        "voos": len(previsoes),
        "geral": {n: metricas(real, previsoes[n].to_numpy()) for n in nomes},
        # O mesmo modelo quando a data está longe demais para haver previsão do tempo.
        "voo_distante": metricas(real, previsoes["voo_distante"].to_numpy()),
        "por_mes": por_mes,
        "ganho_roc_auc_ic95": intervalos_da_diferenca(previsoes, "modelo", outros),
        "calibracao": calibracao.to_dict("records"),
    }
