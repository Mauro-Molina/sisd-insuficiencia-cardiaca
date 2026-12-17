"""Módulo 1 · Núcleo predictivo: modelos supervisados y su evaluación.

Se comparan cinco clasificadores con el mismo preprocesamiento:

* Regresión logística: línea base lineal e interpretable.
* SVM con kernel RBF: frontera no lineal basada en márgenes.
* Random Forest: ensamble de árboles por *bagging*.
* Extra Trees: ensamble de árboles con cortes aleatorios (más varianza reducida).
* Gradient Boosting: ensamble secuencial (*boosting*) de árboles poco profundos.

Las clases están desbalanceadas (32 % de fallecimientos). Por eso se usa
``class_weight="balanced"`` donde existe y se reportan F1, recall, precisión,
exactitud balanceada y ROC-AUC. El modelo final se elige **automáticamente**
por la métrica principal (F1 medio en la validación cruzada); en caso de
empate a tres decimales decide el ROC-AUC (``seleccionar_mejor``).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .datos import SEMILLA
from .preprocesamiento import IngenieriaVariables, construir_preprocesador

METRICAS_CV = {
    "f1": "f1", "recall": "recall", "precision": "precision",
    "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
}


def crear_clasificador(nombre, **hiper):
    """Instancia uno de los cinco clasificadores con sus valores por defecto."""
    if nombre == "Regresión logística":
        return LogisticRegression(class_weight="balanced", max_iter=2000, **hiper)
    if nombre == "SVM (RBF)":
        return SVC(kernel="rbf", class_weight="balanced", probability=True,
                   random_state=SEMILLA, **hiper)
    if nombre == "Random Forest":
        base = dict(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                    random_state=SEMILLA, n_jobs=1)
        base.update(hiper)
        return RandomForestClassifier(**base)
    if nombre == "Extra Trees":
        base = dict(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                    random_state=SEMILLA, n_jobs=1)
        base.update(hiper)
        return ExtraTreesClassifier(**base)
    if nombre == "Gradient Boosting":
        base = dict(n_estimators=150, learning_rate=0.05, max_depth=2,
                    subsample=0.8, random_state=SEMILLA)
        base.update(hiper)
        return GradientBoostingClassifier(**base)
    raise ValueError(f"Modelo desconocido: {nombre}")


NOMBRES_MODELOS = ["Regresión logística", "SVM (RBF)", "Random Forest", "Extra Trees",
                   "Gradient Boosting"]


def construir_pipeline(nombre, variables=None, version="completo", **hiper):
    """Pipeline: variables derivadas + preprocesamiento + clasificador.

    La entrada son siempre las 11 variables clínicas originales; ``variables``
    indica cuáles (originales o derivadas) llegan al modelo.
    """
    pasos = []
    if version == "completo":
        pasos.append(("derivadas", IngenieriaVariables()))
    pasos += [("preprocesar", construir_preprocesador(variables, version)),
              ("modelo", crear_clasificador(nombre, **hiper))]
    return Pipeline(pasos)


def validacion_cruzada(pipeline, X, y, repeticiones=5, particiones=5, semilla=SEMILLA):
    """Validación cruzada estratificada repetida (5 × 5 = 25 evaluaciones)."""
    cv = RepeatedStratifiedKFold(n_splits=particiones, n_repeats=repeticiones,
                                 random_state=semilla)
    res = cross_validate(pipeline, X, y, cv=cv, scoring=METRICAS_CV, n_jobs=-1)
    return {m: res[f"test_{m}"] for m in METRICAS_CV}


def comparar_modelos(X, y, nombres=NOMBRES_MODELOS, version="completo"):
    """Tabla con media ± desviación de cada métrica para cada modelo."""
    filas, crudos = [], {}
    for nombre in nombres:
        puntuaciones = validacion_cruzada(construir_pipeline(nombre, version=version), X, y)
        crudos[nombre] = puntuaciones
        fila = {"modelo": nombre}
        for m, v in puntuaciones.items():
            fila[m] = v.mean()
            fila[f"{m}_std"] = v.std()
        filas.append(fila)
    return pd.DataFrame(filas).set_index("modelo"), crudos


def seleccionar_mejor(tabla):
    """Nombre del mejor modelo: mayor F1 medio en CV; desempata el ROC-AUC."""
    orden = tabla.assign(_f1=tabla["f1"].round(3)).sort_values(["_f1", "roc_auc"], ascending=False)
    return orden.index[0]


def metricas_holdout(y_real, prob, umbral=0.5):
    """Métricas de clasificación sobre el conjunto de prueba."""
    pred = (np.asarray(prob) >= umbral).astype(int)
    return {
        "f1": f1_score(y_real, pred), "recall": recall_score(y_real, pred),
        "especificidad": recall_score(y_real, pred, pos_label=0),
        "precision": precision_score(y_real, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_real, pred),
        "accuracy": accuracy_score(y_real, pred),
        "balanced_accuracy": balanced_accuracy_score(y_real, pred),
        "roc_auc": roc_auc_score(y_real, prob), "brier": brier_score_loss(y_real, prob),
    }
