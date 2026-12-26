"""Se atrasar, será muito? A chance de passar de 1 hora e de 2 horas, só entre voos atrasados.

São dois modelos em cadeia: o primeiro diz se o atraso passa de 1 hora, e o segundo, se um que
passou de 1 hora passa também de 2. Como as chances se multiplicam, a de 2 horas nunca é maior que
a de 1 hora. Prever os minutos não deu certo: quase não ganhava de responder sempre a mediana.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from voos import modelo
from voos.modelo import Modelo

# Nome da coluna e limite em minutos, do menor para o maior.
LIMITES = {"mais_de_1h": 60, "mais_de_2h": 120}

# Escolhidos nos meses de abril de 2025 a abril de 2026. Só um voo em cada doze atrasa, então são
# árvores bem menores que as do modelo de risco.
ARVORES = 150
PARAMETROS = {
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 500,
    "lambda_l2": 20,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "cat_smooth": 100,
    "min_data_per_group": 300,
}


@dataclass
class Tamanho:
    """Um modelo por limite e a parte dos atrasos do treino que passou de cada um."""

    modelos: dict[str, Modelo]
    medias: dict[str, float]

    def prever(self, voos: pd.DataFrame) -> pd.DataFrame:
        """Uma coluna por limite: a chance de passar dele, se o voo atrasar."""
        etapas = {nome: m.prever(voos) for nome, m in self.modelos.items()}
        return pd.DataFrame(etapas, index=voos.index).cumprod(axis=1)

    def salvar(self, pasta: Path) -> None:
        for nome, m in self.modelos.items():
            m.salvar(pasta / "tamanho" / nome)
        texto = json.dumps({nome: round(v, 5) for nome, v in self.medias.items()}, indent=2)
        (pasta / "tamanho" / "medias.json").write_text(texto + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def carregar(cls, pasta: Path) -> "Tamanho":
        medias = json.loads((pasta / "tamanho" / "medias.json").read_text(encoding="utf-8"))
        return cls({n: Modelo.carregar(pasta / "tamanho" / n) for n in LIMITES}, medias)


def so_atrasados(voos: pd.DataFrame) -> pd.DataFrame:
    """Os voos atrasados, com uma coluna 0 ou 1 para cada limite."""
    atrasados = voos[voos["atrasou"] == 1]
    return atrasados.assign(
        **{nome: (atrasados["atraso_min"] > m).astype(int) for nome, m in LIMITES.items()}
    )


def treinar(voos: pd.DataFrame) -> Tamanho:
    restantes = atrasados = so_atrasados(voos)
    modelos = {}
    for nome in LIMITES:
        modelos[nome] = modelo.treinar(restantes, PARAMETROS, ARVORES, alvo=nome)
        restantes = restantes[restantes[nome] == 1]
    return Tamanho(modelos, {nome: float(atrasados[nome].mean()) for nome in LIMITES})


def medir(voos: pd.DataFrame, previsto: pd.DataFrame, medias: dict[str, float]) -> dict:
    """Por limite, o erro do modelo e o de dizer sempre a média. Só contam os voos atrasados."""
    atrasados = so_atrasados(voos)
    medidas = {}
    for nome in LIMITES:
        real, chance = atrasados[nome].to_numpy(), previsto.loc[atrasados.index, nome].to_numpy()
        medidas[nome] = {
            "voos": len(real),
            "taxa_real": float(real.mean()),
            "taxa_prevista": float(chance.mean()),
            "log_loss": float(log_loss(real, chance, labels=[0, 1])),
            "log_loss_media": float(log_loss(real, [medias[nome]] * len(real), labels=[0, 1])),
            "roc_auc": float(roc_auc_score(real, chance)) if 0 < real.mean() < 1 else None,
        }
    return medidas
