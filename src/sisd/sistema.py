"""Integración de los tres módulos en el Sistema de Soporte a la Decisión.

Flujo para cada paciente:

    datos clínicos ──► [Módulo 1] Random Forest (configurado por el AG del
                       Módulo 3) ──► probabilidad de fallecimiento
                   ──► [Módulo 2A] sistema difuso (+ FE y creatinina)
                       ──► prioridad 0–100 y categoría
                   ──► [Módulo 2B] reglas expertas (alarmas, calidad de datos)
                       ──► categoría final, acción sugerida y explicación
"""
import numpy as np
import pandas as pd

from .datos import CARACTERISTICAS, NOMBRES_ES
from .difuso import CATEGORIAS, SistemaDifuso, categoria
from .genetico import decodificar
from .modelos import construir_pipeline
from .reglas import motor_inferencia


class SistemaSoporteDecision:
    """Orquesta el modelo predictivo, el sistema difuso y las reglas expertas."""

    def __init__(self, cromosoma=None, variables=None, hiper=None, umbral=0.5):
        if cromosoma is not None:
            variables, hiper, umbral = decodificar(cromosoma)
        self.variables = list(variables or CARACTERISTICAS)
        self.hiper = dict(hiper or {})
        self.umbral = umbral
        self.modelo = construir_pipeline("Random Forest", self.variables, **self.hiper)
        self.difuso = SistemaDifuso()

    # ------------------------------------------------------------ Módulo 1
    def entrenar(self, X, y):
        self.modelo.fit(X[self.variables], y)
        return self

    def riesgo(self, X):
        return self.modelo.predict_proba(X[self.variables])[:, 1]

    # ----------------------------------------------------- Módulos 2A y 2B
    def decidir(self, paciente, riesgo=None):
        """Decisión explicada para un paciente (``pd.Series`` o ``dict``)."""
        paciente = dict(paciente)
        if riesgo is None:
            fila = pd.DataFrame([paciente])[CARACTERISTICAS]
            riesgo = float(self.riesgo(fila)[0])
        fe, cr = paciente["ejection_fraction"], paciente["serum_creatinine"]
        # Si falta un marcador, el difuso usa un valor neutro y la capa
        # experta marca el caso para revisión manual (regla E1).
        fe_d = 38.0 if pd.isna(fe) else fe
        cr_d = 1.1 if pd.isna(cr) else cr
        prioridad, activaciones = self.difuso.evaluar(riesgo, fe_d, cr_d)
        cat_difusa = categoria(prioridad)
        experto = motor_inferencia(paciente, cat_difusa)
        final = experto["categoria_final"]
        return {
            "riesgo_ml": riesgo, "alerta_ml": riesgo >= self.umbral,
            "prioridad": prioridad, "categoria_difusa": cat_difusa,
            "categoria_final": final, "nombre_categoria": CATEGORIAS[final][1],
            "accion": CATEGORIAS[final][2], "reglas_difusas": activaciones,
            **{k: experto[k] for k in ("alarmas", "ajustes", "revision_manual", "traza")},
        }

    def decidir_lote(self, X, riesgos=None):
        riesgos = self.riesgo(X) if riesgos is None else riesgos
        filas = []
        for (_, paciente), r in zip(X.iterrows(), riesgos):
            d = self.decidir(paciente, r)
            claves = ("riesgo_ml", "alerta_ml", "prioridad", "categoria_difusa", "categoria_final")
            filas.append({**{k: d[k] for k in claves},
                          "n_alarmas": len(d["alarmas"]), "ajustado": bool(d["ajustes"])})
        return pd.DataFrame(filas, index=X.index)

    # ------------------------------------------------------------ informe
    def informe_paciente(self, paciente, riesgo=None):
        """Texto explicativo para el médico."""
        d = self.decidir(paciente, riesgo)
        lineas = [
            f"Probabilidad estimada de evento (ML): {d['riesgo_ml']:.0%}",
            f"Prioridad difusa: {d['prioridad']:.1f}/100 → {CATEGORIAS[d['categoria_difusa']][1]}",
            "Reglas difusas más activas:",
            *[f"   {rid} ({g:.2f}): {t}" for rid, g, t in d["reglas_difusas"][:3]],
        ]
        if d["alarmas"]:
            lineas.append("Señales de alarma: " + ", ".join(d["alarmas"]))
        if d["ajustes"]:
            lineas.append("Ajustes de la capa experta: " + "; ".join(d["ajustes"]))
        lineas += [f"CATEGORÍA FINAL: {d['nombre_categoria'].upper()}",
                   f"Acción sugerida: {d['accion']}"]
        return "\n".join(lineas), d


def metricas_decision(y, positivos):
    """Sensibilidad, VPP y carga de trabajo de una regla de alerta binaria."""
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
