"""Módulo 3 · Motor de mejora: algoritmo genético para la selección de variables.

El AG elige **qué variables** usa el modelo seleccionado en el Módulo 1. Los
hiperparámetros del modelo y el umbral de decisión (0,5) quedan fijos, de
modo que toda la mejora se debe a la selección de características.

Cromosoma = 11 genes binarios [b1 … b11]: uno por cada variable clínica
original; b_j = 1 significa «usar la variable j». Las dos variables derivadas
del preprocesamiento no son candidatas: son combinaciones de la FE, la
creatinina y el sodio, y al dejarlas elegir el AG sobreajustaba la
validación cruzada (elegía subconjuntos que empeoraban en la prueba).

La aptitud es el F1 obtenido con predicciones *fuera de la partición*
(validación cruzada estratificada de 5 particiones, repetida con 2 semillas)
sobre el conjunto de entrenamiento, menos una pequeña penalización por cada
variable usada (parsimonia). El conjunto de prueba nunca se usa durante la
evolución.

Operadores: selección por torneo (k = 3), cruce uniforme, mutación por
inversión de bit, elitismo y reparación de cromosomas vacíos.
"""
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .datos import CARACTERISTICAS, SEMILLA
from .modelos import construir_pipeline

N_BITS = len(CARACTERISTICAS)     # 11
UMBRAL = 0.5


def decodificar(cromosoma):
    """Lista de variables que activa el cromosoma."""
    return [c for c, b in zip(CARACTERISTICAS, cromosoma) if b]


def describir(cromosoma):
    return {"variables": decodificar(cromosoma), "n_variables": int(np.sum(cromosoma))}


@dataclass
class ConfigAG:
    modelo: str = "Random Forest"        # el elegido en el Módulo 1
    poblacion: int = 20
    generaciones: int = 15
    prob_cruce: float = 0.85
    prob_mut_bit: float = 1 / N_BITS
    torneo: int = 3
    elite: int = 2
    penalizacion: float = 0.003          # por cada variable usada
    repeticiones_cv: int = 2
    semilla: int = SEMILLA


@dataclass
class Evaluador:
    """Calcula la aptitud con caché (cada cromosoma se evalúa una sola vez)."""
    X: object
    y: object
    config: ConfigAG
    cache: dict = field(default_factory=dict)
    evaluaciones: int = 0

    def detalle(self, cromosoma):
        clave = tuple(int(g) for g in cromosoma)
        if clave in self.cache:
            return self.cache[clave]
        variables = decodificar(clave)
        if not variables:                       # cromosoma inválido
            res = {"aptitud": 0.0, "f1": 0.0, "f1_std": 0.0, "n_variables": 0}
        else:
            f1s = []
            for r in range(self.config.repeticiones_cv):
                cv = StratifiedKFold(5, shuffle=True, random_state=self.config.semilla + r)
                pipe = construir_pipeline(self.config.modelo, variables)
                prob = cross_val_predict(pipe, self.X[CARACTERISTICAS], self.y, cv=cv,
                                         method="predict_proba", n_jobs=-1)[:, 1]
                f1s.append(f1_score(self.y, (prob >= UMBRAL).astype(int)))
            f1 = float(np.mean(f1s))
            res = {"aptitud": f1 - self.config.penalizacion * len(variables),
                   "f1": f1, "f1_std": float(np.std(f1s)), "n_variables": len(variables)}
        self.cache[clave] = res
        self.evaluaciones += 1
        return res

    def __call__(self, cromosoma):
        return self.detalle(cromosoma)["aptitud"]


def cromosoma_aleatorio(rng):
    bits = rng.integers(0, 2, N_BITS)
    if bits.sum() == 0:
        bits[rng.integers(N_BITS)] = 1
    return bits.astype(int)


def cromosoma_por_defecto():
    """Referencia: las 11 variables clínicas."""
    return np.ones(N_BITS, dtype=int)


def torneo(poblacion, aptitudes, k, rng):
    idx = rng.choice(len(poblacion), size=k, replace=False)
    return poblacion[idx[np.argmax(aptitudes[idx])]]


def cruce_uniforme(p1, p2, rng):
    mascara = rng.random(len(p1)) < 0.5
    return np.where(mascara, p1, p2), np.where(mascara, p2, p1)


def mutar(c, cfg, rng):
    voltear = rng.random(N_BITS) < cfg.prob_mut_bit
    c = np.where(voltear, 1 - c, c).astype(int)
    if c.sum() == 0:                                  # reparación
        c[rng.integers(N_BITS)] = 1
    return c


def algoritmo_genetico(X, y, cfg=None, verbose=True):
    """Ejecuta el AG y devuelve el mejor cromosoma y la historia de la evolución."""
    cfg = cfg or ConfigAG()
    rng = np.random.default_rng(cfg.semilla)
    evaluar = Evaluador(X, y, cfg)
    poblacion = np.array([cromosoma_por_defecto()] +
                         [cromosoma_aleatorio(rng) for _ in range(cfg.poblacion - 1)])
    historia, t0 = [], time.time()
    for gen in range(cfg.generaciones + 1):
        aptitudes = np.array([evaluar(c) for c in poblacion])
        orden = np.argsort(aptitudes)[::-1]
        mejor = poblacion[orden[0]]
        historia.append({
            "generacion": gen, "mejor": float(aptitudes[orden[0]]),
            "media": float(aptitudes.mean()), "peor": float(aptitudes.min()),
            "f1_mejor": evaluar.detalle(mejor)["f1"],
            "n_variables_mejor": int(mejor.sum()),
            "evaluaciones": evaluar.evaluaciones, "segundos": round(time.time() - t0, 1),
        })
        if verbose:
            h = historia[-1]
            print(f"gen {gen:2d} | mejor {h['mejor']:.4f} (F1 {h['f1_mejor']:.4f}, "
                  f"{h['n_variables_mejor']} var.) | media {h['media']:.4f} | "
                  f"eval. {h['evaluaciones']}")
        if gen == cfg.generaciones:
            break
        nueva = [poblacion[i].copy() for i in orden[:cfg.elite]]     # elitismo
        while len(nueva) < cfg.poblacion:
            p1 = torneo(poblacion, aptitudes, cfg.torneo, rng)
            p2 = torneo(poblacion, aptitudes, cfg.torneo, rng)
            h1, h2 = cruce_uniforme(p1, p2, rng) if rng.random() < cfg.prob_cruce else (p1, p2)
            nueva += [mutar(h1, cfg, rng), mutar(h2, cfg, rng)]
        poblacion = np.array(nueva[:cfg.poblacion])
    return mejor, historia, evaluar


def busqueda_aleatoria(X, y, presupuesto, cfg=None):
    """Línea base: el mismo número de evaluaciones, pero subconjuntos al azar."""
    cfg = cfg or ConfigAG()
    rng = np.random.default_rng(cfg.semilla + 1000)
    evaluar = Evaluador(X, y, cfg)
    mejor, mejor_apt, curva = None, -np.inf, []
    candidatos = [cromosoma_por_defecto()]
    while evaluar.evaluaciones < presupuesto:
        c = candidatos.pop() if candidatos else cromosoma_aleatorio(rng)
        a = evaluar(c)
        if a > mejor_apt:
            mejor, mejor_apt = c, a
        curva.append({"evaluaciones": evaluar.evaluaciones, "mejor": float(mejor_apt)})
    return mejor, curva, evaluar
