"""Módulo 2A · Sistema de inferencia difusa (Mamdani) con scikit-fuzzy.

Interpreta la probabilidad de fallecimiento que estima el modelo de ML junto
con dos marcadores clínicos que la literatura identifica como los más
pronósticos en insuficiencia cardíaca (Chicco y Jurman, 2020):

* **Fracción de eyección (FE, %)**: según las guías de la ESC (2021), FE ≤ 40 %
  es insuficiencia con FE reducida; 41–49 %, levemente reducida; ≥ 50 %,
  conservada. Por debajo de ~30 % la disfunción es grave.
* **Creatinina sérica (mg/dL)**: refleja la función renal; el valor de
  referencia ronda 0,6–1,2 mg/dL, y la disfunción renal empeora el pronóstico.

La salida es una **prioridad de seguimiento** en [0, 100], que se traduce en
cuatro categorías de actuación. El sistema no sustituye al médico: ordena la
lista de pacientes y explica por qué cada uno está donde está.
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

CATEGORIAS = [            # (límite inferior de prioridad, nombre, acción sugerida)
    (0, "Rutina", "Control habitual en consulta (3–6 meses)."),
    (30, "Control cercano", "Reevaluación en 4–6 semanas y ajuste del tratamiento."),
    (55, "Prioritaria", "Cita con cardiología en menos de 2 semanas."),
    (75, "Crítica", "Valoración inmediata y considerar ingreso o unidad de IC."),
]
NOMBRES_CATEGORIAS = [c[1] for c in CATEGORIAS]


def _neg(x):
    """Complemento difuso (NOT)."""
    return 1 - x


def categoria(prioridad):
    """Devuelve el índice de categoría (0–3) para una prioridad en [0, 100]."""
    indice = 0
    for i, (limite, _, _) in enumerate(CATEGORIAS):
        if prioridad >= limite:
            indice = i
    return indice


class SistemaDifuso:
    """Controlador Mamdani: riesgo ML + FE + creatinina → prioridad (0–100)."""

    def __init__(self):
        r = ctrl.Antecedent(np.round(np.arange(0, 1.001, 0.01), 2), "riesgo_ml")
        fe = ctrl.Antecedent(np.arange(10, 81, 1), "fraccion_eyeccion")
        cr = ctrl.Antecedent(np.round(np.arange(0.5, 5.01, 0.05), 2), "creatinina")
        p = ctrl.Consequent(np.arange(0, 101, 1), "prioridad")
        p.defuzzify_method = "centroid"

        r["bajo"] = fuzz.trapmf(r.universe, [0, 0, 0.20, 0.40])
        r["medio"] = fuzz.trimf(r.universe, [0.25, 0.50, 0.75])
        r["alto"] = fuzz.trapmf(r.universe, [0.60, 0.80, 1, 1])

        fe["muy_reducida"] = fuzz.trapmf(fe.universe, [10, 10, 25, 32])
        fe["reducida"] = fuzz.trimf(fe.universe, [25, 37, 49])
        fe["conservada"] = fuzz.trapmf(fe.universe, [42, 52, 80, 80])

        cr["normal"] = fuzz.trapmf(cr.universe, [0.5, 0.5, 1.1, 1.4])
        cr["elevada"] = fuzz.trimf(cr.universe, [1.2, 1.7, 2.3])
        cr["muy_elevada"] = fuzz.trapmf(cr.universe, [2.0, 2.8, 5, 5])

        p["rutina"] = fuzz.trapmf(p.universe, [0, 0, 15, 35])
        p["control"] = fuzz.trimf(p.universe, [20, 40, 60])
        p["prioritaria"] = fuzz.trimf(p.universe, [45, 65, 85])
        p["critica"] = fuzz.trapmf(p.universe, [70, 85, 100, 100])

        self.variables = {"riesgo_ml": r, "fraccion_eyeccion": fe, "creatinina": cr, "prioridad": p}
        self.reglas = self._reglas(r, fe, cr, p)
        self.sistema = ctrl.ControlSystem([regla for regla, _ in self.reglas])
        self.sim = ctrl.ControlSystemSimulation(self.sistema)

    @staticmethod
    def _reglas(r, fe, cr, p):
        """Base de 13 reglas, redactadas con criterio clínico."""
        R = ctrl.Rule
        return [
            (R(r["alto"] & (fe["muy_reducida"] | cr["muy_elevada"]), p["critica"], label="D1"),
             "Riesgo ML alto y disfunción grave (cardíaca o renal) → crítica"),
            (R(r["alto"] & fe["reducida"], p["prioritaria"], label="D2"),
             "Riesgo ML alto con FE reducida → prioritaria"),
            (R(r["alto"] & fe["conservada"] & cr["normal"], p["control"], label="D3"),
             "Riesgo ML alto, pero FE y riñón normales → control cercano (posible sobreestimación)"),
            (R(r["alto"] & cr["elevada"], p["prioritaria"], label="D4"),
             "Riesgo ML alto con creatinina elevada → prioritaria"),
            (R(r["medio"] & fe["muy_reducida"], p["prioritaria"], label="D5"),
             "Riesgo ML medio con FE muy reducida → prioritaria"),
            (R(r["medio"] & cr["muy_elevada"], p["prioritaria"], label="D6"),
             "Riesgo ML medio con creatinina muy elevada → prioritaria"),
            (R(r["medio"] & fe["reducida"] & ~cr["muy_elevada"], p["control"], label="D7"),
             "Riesgo ML medio con FE reducida → control cercano"),
            (R(r["medio"] & fe["conservada"] & cr["normal"], p["rutina"], label="D8"),
             "Riesgo ML medio con FE y riñón normales → rutina"),
            (R(r["medio"] & cr["elevada"], p["control"], label="D9"),
             "Riesgo ML medio con creatinina elevada → control cercano"),
            (R(r["bajo"] & fe["muy_reducida"] & (cr["elevada"] | cr["muy_elevada"]), p["prioritaria"], label="D10"),
             "Riesgo ML bajo, pero FE muy reducida y riñón afectado → prioritaria (posible infraestimación)"),
            (R(r["bajo"] & (fe["muy_reducida"] | cr["muy_elevada"]), p["control"], label="D11"),
             "Riesgo ML bajo con un marcador grave → control cercano"),
            (R(r["bajo"] & ~fe["muy_reducida"] & ~cr["muy_elevada"], p["rutina"], label="D12"),
             "Riesgo ML bajo sin marcadores graves → rutina"),
            (R(r["alto"] & fe["muy_reducida"] & cr["muy_elevada"], p["critica"], label="D13"),
             "Riesgo ML alto con disfunción cardíaca y renal graves → crítica"),
        ]

    def evaluar(self, riesgo_ml, fraccion_eyeccion, creatinina):
        """Devuelve la prioridad (0–100) y el grado de activación de cada regla."""
        entradas = {
            "riesgo_ml": float(np.clip(riesgo_ml, 0, 1)),
            "fraccion_eyeccion": float(np.clip(fraccion_eyeccion, 10, 80)),
            "creatinina": float(np.clip(creatinina, 0.5, 5)),
        }
        for nombre, valor in entradas.items():
            self.sim.input[nombre] = valor
        self.sim.compute()
        prioridad = float(self.sim.output["prioridad"])
        activaciones = self._activaciones(entradas)
        return prioridad, activaciones

    def _activaciones(self, e):
        """Grado de cumplimiento de cada regla (mín/máx, como en Mamdani)."""
        g = {}
        for nombre, var in (("riesgo_ml", "riesgo_ml"), ("fraccion_eyeccion", "fraccion_eyeccion"),
                            ("creatinina", "creatinina")):
            v = self.variables[var]
            g[nombre] = {t: float(fuzz.interp_membership(v.universe, v[t].mf, e[nombre]))
                         for t in v.terms}
        r, fe, cr = g["riesgo_ml"], g["fraccion_eyeccion"], g["creatinina"]
        grados = {
            "D1": min(r["alto"], max(fe["muy_reducida"], cr["muy_elevada"])),
            "D2": min(r["alto"], fe["reducida"]),
            "D3": min(r["alto"], fe["conservada"], cr["normal"]),
            "D4": min(r["alto"], cr["elevada"]),
            "D5": min(r["medio"], fe["muy_reducida"]),
            "D6": min(r["medio"], cr["muy_elevada"]),
            "D7": min(r["medio"], fe["reducida"], _neg(cr["muy_elevada"])),
            "D8": min(r["medio"], fe["conservada"], cr["normal"]),
            "D9": min(r["medio"], cr["elevada"]),
            "D10": min(r["bajo"], fe["muy_reducida"], max(cr["elevada"], cr["muy_elevada"])),
            "D11": min(r["bajo"], max(fe["muy_reducida"], cr["muy_elevada"])),
            "D12": min(r["bajo"], _neg(fe["muy_reducida"]), _neg(cr["muy_elevada"])),
            "D13": min(r["alto"], fe["muy_reducida"], cr["muy_elevada"]),
        }
        textos = {regla.label: texto for regla, texto in self.reglas}
        return sorted(((k, v, textos[k]) for k, v in grados.items() if v > 0.01),
                      key=lambda t: -t[1])
