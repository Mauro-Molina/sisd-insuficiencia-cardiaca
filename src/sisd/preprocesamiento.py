"""Preprocesamiento del Módulo 1: variables derivadas, faltantes, atípicos,
transformación, escalado y codificación.

Todo forma parte del ``Pipeline`` del modelo. Así, cada paso aprende sus
parámetros (medianas, cuantiles, lambdas de Yeo-Johnson, medias y
desviaciones) solo con los datos de entrenamiento de cada partición de la
validación cruzada, sin fuga de información.

Se ofrecen dos versiones para poder medir cuánto aporta el preprocesamiento:

* ``"basico"`` (versión anterior): imputación por la mediana, log(1 + x) de las
  variables asimétricas, winsorización 1–99 %, estandarización y one-hot.
* ``"completo"`` (versión final): además crea dos variables clínicas
  derivadas y sustituye el logaritmo por la transformación de Yeo-Johnson,
  que estima para cada variable la potencia que mejor la simetriza.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, PowerTransformer,
                                   StandardScaler)

from .datos import BINARIAS, CANDIDATAS, CARACTERISTICAS

# Variables muy asimétricas (solo para la versión «básica», que usa log1p)
ASIMETRICAS = ["creatinine_phosphokinase", "serum_creatinine", "platelets"]


class IngenieriaVariables(BaseEstimator, TransformerMixin):
    """Añade las variables clínicas derivadas a partir de las 11 originales.

    * ``creatinine_ef_ratio`` = creatinina sérica / fracción de eyección: sube
      cuando empeoran a la vez el riñón y el corazón (síndrome cardiorrenal).
    * ``sodium_deviation`` = |sodio − 140|: distancia a la natremia normal.

    No aprende parámetros, así que no introduce fuga. Si falta un dato, la
    variable derivada queda ausente y la imputa el paso siguiente.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["creatinine_ef_ratio"] = X["serum_creatinine"] / X["ejection_fraction"]
        X["sodium_deviation"] = (X["serum_sodium"] - 140).abs()
        return X


class Winsorizador(BaseEstimator, TransformerMixin):
    """Recorta los valores anómalos a los cuantiles [q_inf, q_sup].

    Los extremos de CPK, creatinina o plaquetas son clínicamente posibles,
    así que no se eliminan pacientes: solo se limita su influencia.
    """

    def __init__(self, q_inf=0.01, q_sup=0.99):
        self.q_inf = q_inf
        self.q_sup = q_sup

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.limites_inf_ = np.nanquantile(X, self.q_inf, axis=0)
        self.limites_sup_ = np.nanquantile(X, self.q_sup, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.limites_inf_, self.limites_sup_)

    def get_feature_names_out(self, nombres=None):
        return np.asarray(nombres, dtype=object)


def _rama_binaria():
    return Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("codificar", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])


def construir_preprocesador(variables=None, version="completo"):
    """``ColumnTransformer`` para el subconjunto de variables dado.

    Con ``version="completo"`` las variables numéricas siguen
    imputación (mediana) → winsorización (1–99 %) → Yeo-Johnson con
    estandarización. Con ``version="basico"`` siguen imputación → log1p (solo
    las asimétricas) → winsorización → estandarización.
    """
    por_defecto = CANDIDATAS if version == "completo" else CARACTERISTICAS
    variables = list(variables or por_defecto)
    numericas = [c for c in variables if c not in BINARIAS]
    binarias = [c for c in variables if c in BINARIAS]
    transformadores = []
    if version == "completo":
        if numericas:
            transformadores.append(("numericas", Pipeline([
                ("imputar", SimpleImputer(strategy="median")),
                ("winsorizar", Winsorizador()),
                ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=True)),
            ]), numericas))
    elif version == "basico":
        asim = [c for c in numericas if c in ASIMETRICAS]
        sim = [c for c in numericas if c not in asim]
        for nombre, cols, log in (("asimetricas", asim, True), ("continuas", sim, False)):
            if cols:
                pasos = [("imputar", SimpleImputer(strategy="median"))]
                if log:
                    pasos.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
                pasos += [("winsorizar", Winsorizador()), ("escalar", StandardScaler())]
                transformadores.append((nombre, Pipeline(pasos), cols))
    else:
        raise ValueError(f"Versión de preprocesamiento desconocida: {version}")
    if binarias:
        transformadores.append(("binarias", _rama_binaria(), binarias))
    return ColumnTransformer(transformadores, remainder="drop", verbose_feature_names_out=False)
