"""Carga, descripción y partición del dataset *Heart Failure Clinical Records*.

Fuente: Chicco, D. y Jurman, G. (2020). Machine learning can predict survival
of patients with heart failure from serum creatinine and ejection fraction
alone. *BMC Medical Informatics and Decision Making*, 20, 16.
Datos originales: Ahmad, T. et al. (2017), *PLoS ONE* 12(7): e0181001.
UCI Machine Learning Repository, id 519 (licencia CC BY 4.0).

299 pacientes con insuficiencia cardíaca (Faisalabad, Pakistán, 2015) y la
variable objetivo ``DEATH_EVENT`` (fallecimiento durante el seguimiento).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[2]
RUTA_DATOS = RAIZ / "data" / "heart_failure_clinical_records.csv"

SEMILLA = 42
OBJETIVO = "DEATH_EVENT"

# ``time`` (días de seguimiento) NO se usa: solo se conoce al final del
# seguimiento y está fuertemente ligado al desenlace (los pacientes que
# fallecen tienen seguimientos cortos). Usarla sería una fuga de información
# (data leakage) y haría inútil el sistema para decidir en la consulta.
VARIABLE_FUGA = "time"

CONTINUAS = ["age", "creatinine_phosphokinase", "ejection_fraction",
             "platelets", "serum_creatinine", "serum_sodium"]
BINARIAS = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]
CARACTERISTICAS = CONTINUAS + BINARIAS          # 11 predictores clínicos originales

# Variables derivadas (ingeniería de características, ver preprocesamiento.py):
# * creatinina / FE: combina la función renal y la cardíaca en un solo índice;
# * |sodio − 140|: distancia a la natremia normal (hipo- o hipernatremia).
DERIVADAS = ["creatinine_ef_ratio", "sodium_deviation"]
CANDIDATAS = CARACTERISTICAS + DERIVADAS        # 13 variables del modelo completo (Módulo 1)

NOMBRES_ES = {
    "age": "edad", "anaemia": "anemia",
    "creatinine_phosphokinase": "CPK", "diabetes": "diabetes",
    "ejection_fraction": "fracción de eyección",
    "high_blood_pressure": "hipertensión", "platelets": "plaquetas",
    "serum_creatinine": "creatinina sérica", "serum_sodium": "sodio sérico",
    "sex": "sexo (1 = hombre)", "smoking": "fumador",
    "creatinine_ef_ratio": "creatinina / FE", "sodium_deviation": "|sodio − 140|",
}


def cargar_datos(ruta=RUTA_DATOS):
    """Devuelve ``(X, y)`` con las 11 características clínicas y el objetivo."""
    df = pd.read_csv(ruta)
    faltan = set(CARACTERISTICAS + [OBJETIVO]) - set(df.columns)
    if faltan:
        raise ValueError(f"Columnas ausentes en el CSV: {sorted(faltan)}")
    return df[CARACTERISTICAS].copy(), df[OBJETIVO].astype(int).copy()


def particion(X, y, test_size=0.20, semilla=SEMILLA):
    """Hold-out estratificado 80/20 (el 20 % solo se usa al final)."""
    return train_test_split(X, y, test_size=test_size, stratify=y,
                            random_state=semilla)


def atipicos_iqr(X, columnas=CONTINUAS, k=1.5):
    """Cuenta los valores fuera de [Q1 - k·IQR, Q3 + k·IQR] por variable."""
    q1, q3 = X[columnas].quantile(0.25), X[columnas].quantile(0.75)
    iqr = q3 - q1
    fuera = (X[columnas] < q1 - k * iqr) | (X[columnas] > q3 + k * iqr)
    return fuera.sum().rename("atipicos_iqr")


def inyectar_faltantes(X, proporcion=0.10, columnas=CONTINUAS, semilla=0):
    """Simula valores faltantes completamente aleatorios (MCAR).

    El dataset publicado no tiene huecos, pero en la consulta real es
    frecuente que falte un análisis. Esta función permite comprobar que el
    pipeline sigue funcionando y cuánto se degrada.
    """
    rng = np.random.default_rng(semilla)
    Xf = X.copy().astype(float)
    for col in columnas:
        mascara = rng.random(len(Xf)) < proporcion
        Xf.loc[mascara, col] = np.nan
    return Xf
