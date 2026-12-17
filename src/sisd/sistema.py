"""Integración de los tres módulos en el Sistema de Soporte a la Decisión.

Flujo para cada paciente:

    datos clínicos ──► [Módulo 1] modelo elegido por las métricas, con las
                       variables que seleccionó el AG del Módulo 3
                   ──► probabilidad de fallecimiento
                   ──► [Módulo 2] sistema difuso (+ FE y creatinina)
                   ──► prioridad 0–100, categoría, acción y explicación
"""
import numpy as np
import pandas as pd

from .datos import CARACTERISTICAS, NOMBRES_ES
from .difuso import CATEGORIAS, SistemaDifuso, categoria
from .genetico import UMBRAL, decodificar
from .modelos import construir_pipeline


class SistemaSoporteDecision:
    """Orquesta el modelo predictivo y el sistema difuso."""

    def __init__(self, modelo="Random Forest", cromosoma=None, variables=None, umbral=UMBRAL):
        if cromosoma is not None:
            variables = decodificar(cromosoma)
        self.nombre_modelo = modelo
        self.variables = list(variables) if variables is not None else None
        self.umbral = umbral
        self.modelo = construir_pipeline(modelo, self.variables)
        self.difuso = SistemaDifuso()

    # ------------------------------------------------------------ Módulo 1
    def entrenar(self, X, y):
        X = X[CARACTERISTICAS]
        self.modelo.fit(X, y)
        # Valores de respaldo para el sistema difuso si falta un marcador
        self.medianas_ = X[["ejection_fraction", "serum_creatinine"]].median().to_dict()
        return self

    def riesgo(self, X):
        return self.modelo.predict_proba(X[CARACTERISTICAS])[:, 1]

    # ------------------------------------------------------------ Módulo 2
    def decidir(self, paciente, riesgo=None):
        """Decisión explicada para un paciente (``pd.Series`` o ``dict``)."""
        paciente = dict(paciente)
        if riesgo is None:
            fila = pd.DataFrame([paciente]).reindex(columns=CARACTERISTICAS).astype(float)
            riesgo = float(self.riesgo(fila)[0])
        entradas, imputados = {}, []
        for var in ("ejection_fraction", "serum_creatinine"):
            valor = paciente.get(var)
            if valor is None or pd.isna(valor):
                valor = self.medianas_[var]
                imputados.append(NOMBRES_ES[var])
            entradas[var] = valor
        prioridad, activaciones = self.difuso.evaluar(riesgo, entradas["ejection_fraction"],
                                                      entradas["serum_creatinine"])
        cat = categoria(prioridad)
        return {
            "riesgo_ml": riesgo, "alerta_ml": riesgo >= self.umbral,
            "prioridad": prioridad, "categoria": cat, "nombre_categoria": CATEGORIAS[cat][1],
            "accion": CATEGORIAS[cat][2], "reglas_difusas": activaciones,
            "datos_imputados": imputados,
        }

    def decidir_lote(self, X, riesgos=None):
        riesgos = self.riesgo(X) if riesgos is None else riesgos
        filas = []
        for (_, paciente), r in zip(X.iterrows(), riesgos):
            d = self.decidir(paciente, r)
            filas.append({k: d[k] for k in ("riesgo_ml", "alerta_ml", "prioridad", "categoria")})
        return pd.DataFrame(filas, index=X.index)

    # ------------------------------------------------------------ informe
    def informe_paciente(self, paciente, riesgo=None):
        """Texto explicativo para el médico."""
        d = self.decidir(paciente, riesgo)
        lineas = [
            f"Probabilidad estimada de evento (ML): {d['riesgo_ml']:.0%}",
            f"Prioridad difusa: {d['prioridad']:.1f}/100",
            "Reglas difusas más activas:",
            *[f"   {rid} ({g:.2f}): {t}" for rid, g, t in d["reglas_difusas"][:3]],
        ]
        if d["datos_imputados"]:
            lineas.append("Aviso: falta " + " y ".join(d["datos_imputados"]) +
                          "; se usó la mediana del entrenamiento. Confirme el dato.")
        lineas += [f"CATEGORÍA: {d['nombre_categoria'].upper()}",
                   f"Acción sugerida: {d['accion']}"]
        return "\n".join(lineas), d


def metricas_decision(y, positivos):
    """Sensibilidad, especificidad, VPP, F1 y carga de una regla de alerta binaria."""
    y = np.asarray(y)
    positivos = np.asarray(positivos, dtype=bool)
    vp = int((positivos & (y == 1)).sum())
    return {
        "sensibilidad": vp / max(1, (y == 1).sum()),
        "especificidad": int((~positivos & (y == 0)).sum()) / max(1, (y == 0).sum()),
        "vpp": vp / max(1, positivos.sum()),
        "f1": 2 * vp / max(1, positivos.sum() + (y == 1).sum()),
        "carga": positivos.mean(),
        "eventos_perdidos": int((~positivos & (y == 1)).sum()),
    }


def describir_variables(variables):
    return ", ".join(NOMBRES_ES.get(v, v) for v in variables)
