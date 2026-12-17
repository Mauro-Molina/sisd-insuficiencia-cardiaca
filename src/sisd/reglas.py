"""Módulo 2B · Capa de validación con reglas de producción (sistema experto).

El sistema difuso combina el riesgo del ML con dos marcadores. Esta capa
añade conocimiento experto *categórico* que no conviene «promediar»: señales
de alarma que, por sí solas, impiden que un paciente quede en la categoría
más baja, y controles de calidad de los datos.

El motor aplica **encadenamiento hacia adelante** con una base de hechos y
resolución de conflictos por prioridad: en cada ciclo se dispara la regla
aplicable de mayor prioridad que todavía no se haya disparado (refracción),
hasta que no quede ninguna. Cada disparo queda registrado para explicar la
decisión.
"""
from dataclasses import dataclass, field

import pandas as pd

from .difuso import NOMBRES_CATEGORIAS


@dataclass
class Regla:
    id: str
    prioridad: int
    descripcion: str
    condicion: object          # función(hechos) -> bool
    accion: object             # función(hechos) -> None


@dataclass
class BaseHechos:
    hechos: dict
    traza: list = field(default_factory=list)

    def __getitem__(self, clave):
        return self.hechos.get(clave)

    def __setitem__(self, clave, valor):
        self.hechos[clave] = valor

    def tiene(self, clave):
        return bool(self.hechos.get(clave))


def _elevar(h, minima, motivo):
    """Sube la categoría hasta ``minima`` si estaba por debajo."""
    if h["categoria"] < minima:
        h["categoria"] = minima
        h["ajustes"].append(motivo)


def _faltante(v):
    """True si el valor está ausente (None, NaN de NumPy o ``pd.NA``)."""
    return v is None or bool(pd.isna(v))


REGLAS = [
    # --- Capa 1 · calidad de los datos (prioridad 50) -----------------------
    Regla("E1", 50, "Falta la FE o la creatinina: la decisión requiere revisión manual",
          lambda h: _faltante(h["ejection_fraction"]) or _faltante(h["serum_creatinine"]),
          lambda h: h.__setitem__("revision_manual", True)),
    # --- Capa 2 · detección de señales de alarma (prioridad 40) --------------
    Regla("E2", 40, "FE ≤ 20 %: disfunción ventricular muy grave",
          lambda h: not _faltante(h["ejection_fraction"]) and h["ejection_fraction"] <= 20,
          lambda h: h["alarmas"].append("FE ≤ 20 %")),
    Regla("E3", 40, "Sodio < 130 mEq/L: hiponatremia significativa",
          lambda h: not _faltante(h["serum_sodium"]) and h["serum_sodium"] < 130,
          lambda h: h["alarmas"].append("hiponatremia (Na < 130)")),
    Regla("E4", 40, "Creatinina ≥ 2,5 mg/dL: disfunción renal importante",
          lambda h: not _faltante(h["serum_creatinine"]) and h["serum_creatinine"] >= 2.5,
          lambda h: h["alarmas"].append("creatinina ≥ 2,5")),
    Regla("E5", 40, "Edad ≥ 75 años con anemia: paciente frágil",
          lambda h: not _faltante(h["age"]) and h["age"] >= 75 and h["anaemia"] == 1,
          lambda h: h["alarmas"].append("edad ≥ 75 con anemia")),
    # --- Capa 3 · razonamiento sobre las alarmas (prioridad 30) --------------
    Regla("E6", 30, "Dos o más alarmas: riesgo clínico compuesto",
          lambda h: len(h["alarmas"]) >= 2,
          lambda h: h.__setitem__("riesgo_compuesto", True)),
    # --- Capa 4 · validación de la recomendación (prioridad 20) --------------
    Regla("E7", 20, "Riesgo clínico compuesto: como mínimo «Prioritaria»",
          lambda h: h.tiene("riesgo_compuesto"),
          lambda h: _elevar(h, 2, "E7: ≥ 2 señales de alarma")),
    Regla("E8", 20, "Al menos una alarma: nunca «Rutina»",
          lambda h: len(h["alarmas"]) >= 1,
          lambda h: _elevar(h, 1, "E8: señal de alarma presente")),
    Regla("E9", 10, "Revisión manual: como mínimo «Control cercano» hasta completar datos",
          lambda h: h.tiene("revision_manual"),
          lambda h: _elevar(h, 1, "E9: datos clave ausentes")),
]


def motor_inferencia(paciente, categoria_difusa, reglas=REGLAS):
    """Encadenamiento hacia adelante. Devuelve la categoría final y la traza."""
    h = BaseHechos({**paciente, "categoria": categoria_difusa, "alarmas": [],
                    "ajustes": [], "revision_manual": False, "riesgo_compuesto": False})
    disparadas = set()
    while True:
        conjunto_conflicto = [r for r in reglas
                              if r.id not in disparadas and r.condicion(h)]
        if not conjunto_conflicto:
            break
        regla = max(conjunto_conflicto, key=lambda r: r.prioridad)   # resolución
        regla.accion(h)
        disparadas.add(regla.id)
        h.traza.append(f"{regla.id}: {regla.descripcion}")
    return {
        "categoria_final": h["categoria"],
        "nombre_categoria": NOMBRES_CATEGORIAS[h["categoria"]],
        "alarmas": h["alarmas"], "ajustes": h["ajustes"],
        "revision_manual": h["revision_manual"], "traza": h.traza,
    }
