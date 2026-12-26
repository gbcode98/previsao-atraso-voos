"""Escolha dos parâmetros e teste, sempre separando passado e futuro.

- Ajuste: treina até `FIM_TREINO_AJUSTE` e compara as opções nos meses de `VALIDACAO`.
- Teste: para cada mês M de `TESTE`, treina de novo só com o que já estava publicado (até M-2)
  e prevê M inteiro. É o que aconteceria com um modelo refeito todo mês.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from voos import config, tamanho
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


def _perda(real: np.ndarray, previsto: np.ndarray) -> np.ndarray:
    previsto = np.clip(previsto, 1e-6, 1 - 1e-6)
    return -(real * np.log(previsto) + (1 - real) * np.log(1 - previsto))


def intervalo_do_log_loss(
    partidas: pd.Series, real: np.ndarray, um: np.ndarray, outro: np.ndarray
) -> list[float]:
    """Intervalo de 95% do log loss de `um` menos o de `outro`, também com sorteio por dia."""
    por_dia = (
        pd.DataFrame(
            {
                "dia": partidas.dt.date.to_numpy(),
                "diferenca": _perda(real, um) - _perda(real, outro),
            }
        )
        .groupby("dia")["diferenca"]
        .agg(["sum", "size"])
        .to_numpy()
    )
    sorteios = np.random.default_rng(42).integers(0, len(por_dia), (2000, len(por_dia)))
    somas = por_dia[sorteios].sum(axis=1)
    return [float(x) for x in np.quantile(somas[:, 0] / somas[:, 1], [0.025, 0.975])]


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
        identificacao = ["partida_prevista", "mes", "empresa", "origem", "destino"]
        saida = alvo[[*identificacao, "atrasou", "atraso_min"]].copy()
        saida["media"] = treino["atrasou"].mean()
        saida["historico"] = referencia_historica(alvo)
        saida["logistica"] = referencia_logistica(treino, alvo)
        for nome, lista in colunas.items():
            treinado = treinar(treino, parametros, arvores, lista)
            saida[nome] = treinado.prever(alvo)
            if nome == "modelo":
                saida["voo_distante"] = treinado.prever(apagar_tempo(alvo))
        do_tamanho = tamanho.treinar(treino)
        saida = saida.join(do_tamanho.prever(alvo))
        atrasados = tamanho.so_atrasados(treino)
        for nome in tamanho.LIMITES:
            saida[f"{nome}_media"] = do_tamanho.medias[nome]
            saida[f"{nome}_logistica"] = referencia_logistica(atrasados, alvo, nome)
        print(f"teste {mes}: ok", flush=True)
        return saida

    partes = [um_mes(mes) for mes in pd.period_range(*TESTE, freq="M")]
    return pd.concat(partes, ignore_index=True)


def _calibracao(previsto: pd.Series, real: pd.Series) -> list[dict]:
    """Previsto e observado em cada décimo dos voos, do menor risco para o maior."""
    faixas = pd.qcut(previsto, 10, labels=False, duplicates="drop")
    tabela = pd.DataFrame({"previsto": previsto, "real": real, "voos": 1}).groupby(faixas)
    return (
        tabela.agg({"previsto": "mean", "real": "mean", "voos": "size"})
        .reset_index(drop=True)
        .to_dict("records")
    )


def resumir_tamanho(previsoes: pd.DataFrame) -> dict:
    """Entre os voos que atrasaram, como foi a previsão de passar de cada limite."""
    atrasados = previsoes[previsoes["atrasou"] == 1]
    resumo = {}
    for nome, minutos in tamanho.LIMITES.items():
        passou = (atrasados["atraso_min"] > minutos).astype(int)
        real = passou.to_numpy()
        colunas = {"media": f"{nome}_media", "logistica": f"{nome}_logistica", "modelo": nome}
        previsto = {n: atrasados[c].to_numpy() for n, c in colunas.items()}
        por_mes = [
            tuple(
                float(_perda(passou.loc[mes.index].to_numpy(), mes[c].to_numpy()).mean())
                for c in (nome, f"{nome}_media")
            )
            for _, mes in atrasados.groupby("mes")
        ]
        resumo[nome] = {
            "voos": len(real),
            "geral": {n: metricas(real, p) for n, p in previsto.items()},
            "meses": len(por_mes),
            "meses_em_que_ganha_da_media": sum(m < media for m, media in por_mes),
            "diferenca_log_loss_ic95": {
                n: intervalo_do_log_loss(
                    atrasados["partida_prevista"], real, previsto["modelo"], previsto[n]
                )
                for n in ("media", "logistica")
            },
            "calibracao": _calibracao(atrasados[nome], passou),
        }
    return resumo


def resumir(previsoes: pd.DataFrame) -> dict:
    """Tudo o que o README e o painel mostram sobre o teste."""
    real = previsoes["atrasou"].to_numpy()
    nomes = [
        c for c in ("media", "historico", "logistica", *variantes(True)) if c in previsoes.columns
    ]
    por_mes = {
        str(mes.date())[:7]: {
            n: metricas(g["atrasou"].to_numpy(), g[n].to_numpy()) for n in ("historico", "modelo")
        }
        for mes, g in previsoes.groupby("mes")
    }
    outros = [n for n in nomes if n not in ("media", "modelo")]
    return {
        "periodo": list(TESTE),
        "voos": len(previsoes),
        "geral": {n: metricas(real, previsoes[n].to_numpy()) for n in nomes},
        # O mesmo modelo quando a data está longe demais para haver previsão do tempo.
        "voo_distante": metricas(real, previsoes["voo_distante"].to_numpy()),
        "por_mes": por_mes,
        "ganho_roc_auc_ic95": intervalos_da_diferenca(previsoes, "modelo", outros),
        "calibracao": _calibracao(previsoes["modelo"], previsoes["atrasou"]),
        "tamanho": resumir_tamanho(previsoes),
    }
