"""Preprocesamiento del Módulo 1: faltantes, atípicos, codificación y escalado.

Todo se encapsula en un ``ColumnTransformer`` que forma parte del ``Pipeline``
del modelo. Así, cada paso aprende sus parámetros (medianas, cuantiles,
medias y desviaciones) solo con los datos de entrenamiento de cada partición
de la validación cruzada, sin fuga de información.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .datos import ASIMETRICAS, BINARIAS, CONTINUAS


class Winsorizador(BaseEstimator, TransformerMixin):
    """Recorta los valores anómalos a los cuantiles [q_inf, q_sup].

    Los extremos de CPK, creatinina o plaquetas son clínicamente posibles,
    así que no se eliminan pacientes: solo se limita su influencia en los
    modelos sensibles a la escala (regresión logística, SVM).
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


def construir_preprocesador(caracteristicas=None):
    """Crea el ``ColumnTransformer`` para el subconjunto de columnas dado."""
    caracteristicas = list(caracteristicas or CONTINUAS + BINARIAS)
    asim = [c for c in ASIMETRICAS if c in caracteristicas]
    simetricas = [c for c in CONTINUAS if c in caracteristicas and c not in asim]
    binarias = [c for c in BINARIAS if c in caracteristicas]

    def rama_numerica(log):
        pasos = [("imputar", SimpleImputer(strategy="median"))]
        if log:
            pasos.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        pasos += [("winsorizar", Winsorizador()), ("escalar", StandardScaler())]
        return Pipeline(pasos)

    transformadores = []
    if asim:
        transformadores.append(("asimetricas", rama_numerica(True), asim))
    if simetricas:
        transformadores.append(("continuas", rama_numerica(False), simetricas))
    if binarias:
        transformadores.append(("binarias", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
        ]), binarias))
    return ColumnTransformer(transformadores, remainder="drop", verbose_feature_names_out=False)
