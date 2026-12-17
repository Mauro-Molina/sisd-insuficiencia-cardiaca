"""Pruebas unitarias del sistema (ejecutar con: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sisd.datos import CARACTERISTICAS, cargar_datos, inyectar_faltantes, particion  # noqa: E402
from sisd.difuso import SistemaDifuso, categoria  # noqa: E402
from sisd.genetico import (N_BITS, ConfigAG, cromosoma_aleatorio, cromosoma_por_defecto,  # noqa: E402
                           cruce_uniforme, decodificar, mutar)
from sisd.modelos import construir_pipeline  # noqa: E402
from sisd.preprocesamiento import Winsorizador  # noqa: E402
from sisd.reglas import motor_inferencia  # noqa: E402
from sisd.sistema import SistemaSoporteDecision  # noqa: E402


@pytest.fixture(scope="module")
def datos():
    X, y = cargar_datos()
    return particion(X, y)


def test_datos_sin_fuga():
    X, y = cargar_datos()
    assert X.shape == (299, 11) and "time" not in X.columns
    assert y.sum() == 96


def test_particion_estratificada(datos):
    Xtr, Xte, ytr, yte = datos
    assert len(Xte) == 60 and abs(ytr.mean() - yte.mean()) < 0.02


def test_winsorizador_recorta():
    w = Winsorizador(0.1, 0.9).fit(np.arange(100).reshape(-1, 1))
    assert w.transform([[1000]])[0, 0] <= 90


def test_pipeline_tolera_faltantes(datos):
    Xtr, Xte, ytr, _ = datos
    pipe = construir_pipeline("Random Forest").fit(inyectar_faltantes(Xtr, 0.2), ytr)
    prob = pipe.predict_proba(inyectar_faltantes(Xte, 0.2))[:, 1]
    assert np.all((prob >= 0) & (prob <= 1))


def test_cromosomas_validos():
    rng = np.random.default_rng(0)
    cfg = ConfigAG()
    for _ in range(50):
        a, b = cromosoma_aleatorio(rng), cromosoma_aleatorio(rng)
        h1, h2 = cruce_uniforme(a, b, rng)
        for h in (mutar(h1, cfg, rng), mutar(h2, cfg, rng)):
            variables, hiper, umbral = decodificar(h)
            assert 1 <= len(variables) <= N_BITS and 0 < umbral < 1
    assert len(decodificar(cromosoma_por_defecto())[0]) == len(CARACTERISTICAS)


def test_difuso_monotono_en_riesgo():
    sd = SistemaDifuso()
    prioridades = [sd.evaluar(r, 35, 1.2)[0] for r in (0.05, 0.5, 0.95)]
    assert prioridades[0] < prioridades[1] < prioridades[2]


def test_difuso_casos_extremos():
    sd = SistemaDifuso()
    assert categoria(sd.evaluar(0.05, 60, 0.9)[0]) == 0          # rutina
    assert categoria(sd.evaluar(0.95, 15, 3.5)[0]) == 3          # crítica


def test_difuso_cobertura_completa():
    """Las 13 reglas cubren todo el espacio de entrada: en cualquier punto
    de la rejilla se activa al menos una regla con un grado apreciable."""
    sd = SistemaDifuso()
    for r in np.linspace(0, 1, 21):
        for fe in np.linspace(10, 80, 15):
            for cr in np.linspace(0.5, 5, 10):
                prioridad, activas = sd.evaluar(r, fe, cr)
                assert 0 <= prioridad <= 100
                assert activas and activas[0][1] >= 0.2


def test_reglas_elevan_y_explican():
    paciente = {"age": 80, "anaemia": 1, "ejection_fraction": 18, "serum_creatinine": 1.0,
                "serum_sodium": 135}
    r = motor_inferencia(paciente, categoria_difusa=0)
    assert r["categoria_final"] == 2                     # 2 alarmas → prioritaria
    assert any(t.startswith("E7") for t in r["traza"])


def test_reglas_revision_manual():
    paciente = {"age": 60, "anaemia": 0, "ejection_fraction": np.nan, "serum_creatinine": 1.0,
                "serum_sodium": 137}
    r = motor_inferencia(paciente, categoria_difusa=0)
    assert r["revision_manual"] and r["categoria_final"] >= 1


def test_sistema_extremo_a_extremo(datos):
    Xtr, Xte, ytr, _ = datos
    s = SistemaSoporteDecision().entrenar(Xtr, ytr)
    texto, d = s.informe_paciente(Xte.iloc[0])
    assert "CATEGORÍA FINAL" in texto and 0 <= d["prioridad"] <= 100
    lote = s.decidir_lote(Xte.head(10))
    assert isinstance(lote, pd.DataFrame) and len(lote) == 10
