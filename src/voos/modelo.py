"""O modelo (LightGBM) e as duas referências que ele precisa superar."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from voos.atributos import ATRIBUTOS, CATEGORICOS

FIXOS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "num_threads": 5,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
    "bagging_freq": 1,
}


@dataclass
class Modelo:
    """LightGBM junto com os códigos das categorias vistas no treino."""

    booster: lgb.Booster
    categorias: dict[str, list[str]]
    colunas: list[str]

    def prever(self, voos: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(codificar(voos, self.categorias, self.colunas))

    def contribuicoes(self, voos: pd.DataFrame) -> pd.DataFrame:
        """Valores SHAP (em log da chance); a coluna `base` é o ponto de partida."""
        valores = self.booster.predict(
            codificar(voos, self.categorias, self.colunas), pred_contrib=True
        )
        return pd.DataFrame(valores, columns=[*self.colunas, "base"], index=voos.index)

    def salvar(self, pasta: Path) -> None:
        pasta.mkdir(parents=True, exist_ok=True)
        # Escrito pelo Python para sair em LF também no Windows.
        (pasta / "modelo.txt").write_text(
            self.booster.model_to_string(), encoding="utf-8", newline="\n"
        )
        texto = json.dumps(
            {"colunas": self.colunas, "categorias": self.categorias}, ensure_ascii=False, indent=1
        )
        (pasta / "colunas.json").write_text(texto + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def carregar(cls, pasta: Path) -> "Modelo":
        extra = json.loads((pasta / "colunas.json").read_text(encoding="utf-8"))
        booster = lgb.Booster(model_str=(pasta / "modelo.txt").read_text(encoding="utf-8"))
        return cls(booster, extra["categorias"], extra["colunas"])


def codificar(
    voos: pd.DataFrame, categorias: dict[str, list[str]], colunas: list[str]
) -> pd.DataFrame:
    """Categorias viram números; o que não apareceu no treino vira ausente."""
    pronto = {}
    for coluna in colunas:
        if coluna in categorias:
            codigos = {valor: i for i, valor in enumerate(categorias[coluna])}
            pronto[coluna] = voos[coluna].map(codigos).astype("float32")
        else:
            pronto[coluna] = voos[coluna].astype("float32")
    return pd.DataFrame(pronto, index=voos.index)


def treinar(
    voos: pd.DataFrame,
    parametros: dict,
    arvores: int,
    colunas: list[str] | None = None,
    validacao: pd.DataFrame | None = None,
) -> Modelo:
    """Treina com `arvores` árvores ou, se houver `validacao`, para quando ela deixa de melhorar."""
    colunas = colunas or ATRIBUTOS
    categorias = {c: sorted(voos[c].unique()) for c in CATEGORICOS if c in colunas}
    conjunto = lgb.Dataset(
        codificar(voos, categorias, colunas),
        voos["atrasou"].to_numpy(),
        categorical_feature=list(categorias),
    )
    extras = {}
    if validacao is not None:
        extras = {
            "valid_sets": [
                conjunto.create_valid(
                    codificar(validacao, categorias, colunas), validacao["atrasou"].to_numpy()
                )
            ],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
        }
    booster = lgb.train({**FIXOS, **parametros}, conjunto, num_boost_round=arvores, **extras)
    return Modelo(booster, categorias, colunas)


def referencia_historica(voos: pd.DataFrame) -> np.ndarray:
    """O que uma consulta simples daria: a taxa passada da mesma empresa, rota e faixa de hora."""
    return (voos["taxa_rota_empresa_faixa"] * voos["taxa_geral"]).clip(0.001, 0.999).to_numpy()


def referencia_logistica(treino: pd.DataFrame, voos: pd.DataFrame) -> np.ndarray:
    """Regressão logística com os mesmos atributos, para saber se as árvores se pagam."""
    numericos = [c for c in ATRIBUTOS if c not in CATEGORICOS]
    amostra = treino.sample(min(len(treino), 400_000), random_state=42)
    modelo = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numericos),
            (OneHotEncoder(handle_unknown="ignore", min_frequency=200), CATEGORICOS),
        ),
        LogisticRegression(max_iter=300),
    )
    modelo.fit(amostra, amostra["atrasou"])
    return modelo.predict_proba(voos)[:, 1]
