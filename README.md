# Sistema Inteligente de Soporte a la Decisión para el seguimiento de pacientes con insuficiencia cardíaca

Trabajo de Curso de **Inteligencia Artificial y Aprendizaje Automático**: Universidad de las Ciencias Informáticas (UCI), curso 2026–2027.

| | |
|---|---|
| **Equipo** | Mauro Molina Mazón (líder) · Lais Gómez Mollineda · Liz Judith Laborit García · Omar Serpa Prieto |
| **Grupo** | FTE |
| **Profesor** | M.Sc. Angel Alberto Vazquez Sánchez |

El sistema estima el riesgo de fallecimiento de un paciente con insuficiencia cardíaca y lo traduce en una **prioridad de seguimiento explicada**: *Rutina*, *Control cercano*, *Prioritaria* o *Crítica*. Integra tres áreas de la IA:

| Módulo | Técnica | Archivo |
|---|---|---|
| 1 · Núcleo predictivo | Pipeline de *scikit-learn* con imputación, tratamiento de atípicos, codificación y escalado. Compara 4 modelos (regresión logística, SVM, Random Forest y Gradient Boosting) con validación cruzada estratificada 5×5. | `src/sisd/preprocesamiento.py`, `src/sisd/modelos.py` |
| 2 · Módulo explicativo | **(A)** Sistema de inferencia difusa Mamdani (*scikit-fuzzy*, 13 reglas): riesgo ML + fracción de eyección + creatinina → prioridad 0–100. **(B)** Capa de reglas de producción con encadenamiento hacia adelante: señales de alarma y calidad de los datos. | `src/sisd/difuso.py`, `src/sisd/reglas.py` |
| 3 · Motor de mejora | **Algoritmo genético desde cero.** Selecciona variables, hiperparámetros del Random Forest y umbral de decisión; la aptitud es el F1 de validación cruzada. Se compara con una búsqueda aleatoria con el mismo presupuesto. | `src/sisd/genetico.py` |
| Integración | Orquesta los tres módulos y genera el informe para cada paciente. | `src/sisd/sistema.py` |

```
datos clínicos ─► [M1] Random Forest (configurado por el AG del M3) ─► P(fallecimiento)
               ─► [M2A] sistema difuso (+ FE, creatinina) ─► prioridad 0–100
               ─► [M2B] reglas expertas (alarmas, datos faltantes) ─► categoría final + explicación
```

## Datos

`data/heart_failure_clinical_records.csv`: 299 pacientes y 13 columnas, de los cuales 96 fallecieron (32,1 %).

- **Origen:** UCI Machine Learning Repository, id 519, licencia CC BY 4.0.
- **Datos originales:** Ahmad *et al.* (2017), *PLoS ONE* 12(7): e0181001.
- **Análisis de referencia:** Chicco y Jurman (2020), *BMC Medical Informatics and Decision Making* 20:16.
- **Copia utilizada:** la del repositorio público *Rdatasets* (paquete `CardioDataSets`, tabla `cardiac_failure_df`). Al leerla se eliminó la columna `rownames`.
- **SHA-256 del CSV:** `8e73886de77e8ccab902a616352ed596ef0b1db43c37bef14db0e68af1885037`.

La columna `time` (días de seguimiento) **se excluye a propósito**: es una fuga de información. El experimento lo documenta: incluirla sube artificialmente el F1 de 0,65 a 0,76.

## Instalación y ejecución

```bash
python -m venv .venv && source .venv/bin/activate     # opcional
pip install -r requirements.txt

# 1) Reproducir todos los experimentos, tablas y figuras del informe (~25 min con 2 núcleos)
PYTHONPATH=src python -m sisd.experimentos
#    variante rápida: reutiliza resultados/ag.json en lugar de volver a ejecutar el AG
PYTHONPATH=src python -m sisd.experimentos --rapido

# 2) Pruebas unitarias
pytest -q

# 3) Recorrido guiado
jupyter notebook notebooks/TC_Sistema_Soporte_Decision.ipynb
```

En Windows, sustituye `PYTHONPATH=src python ...` por `set PYTHONPATH=src` y, en una línea aparte, `python ...`.

### Uso como biblioteca

```python
import sys; sys.path.insert(0, "src")
from sisd.datos import cargar_datos, particion
from sisd.sistema import SistemaSoporteDecision
import json

X, y = cargar_datos()
Xtr, Xte, ytr, yte = particion(X, y)
cromosoma = json.load(open("resultados/ag.json"))["mejor"]     # configuración hallada por el AG
sistema = SistemaSoporteDecision(cromosoma=cromosoma).entrenar(Xtr, ytr)

paciente = {"age": 72, "anaemia": 1, "creatinine_phosphokinase": 250, "diabetes": 0,
            "ejection_fraction": 25, "high_blood_pressure": 1, "platelets": 240000,
            "serum_creatinine": 1.9, "serum_sodium": 131, "sex": 1, "smoking": 0}
texto, detalle = sistema.informe_paciente(paciente)
print(texto)
```

## Estructura

```
├── data/heart_failure_clinical_records.csv
├── src/sisd/
│   ├── datos.py              # carga, partición, atípicos, simulación de faltantes
│   ├── preprocesamiento.py   # ColumnTransformer (imputación, log1p, winsorización, escalado, one-hot)
│   ├── modelos.py            # Módulo 1: modelos, CV 5×5, métricas
│   ├── genetico.py           # Módulo 3: algoritmo genético y búsqueda aleatoria
│   ├── difuso.py             # Módulo 2A: sistema difuso Mamdani
│   ├── reglas.py             # Módulo 2B: motor de reglas (encadenamiento hacia adelante)
│   ├── sistema.py            # integración y explicación por paciente
│   └── experimentos.py       # reproduce todos los resultados del informe
├── notebooks/TC_Sistema_Soporte_Decision.ipynb
├── resultados/               # resultados.json, ag.json y figuras/
├── tests/test_sistema.py
└── requirements.txt
```

## Resultados principales

| | F1 | Recall | ROC-AUC |
|---|---|---|---|
| Mejor modelo base, CV 5×5 (Random Forest / Regresión logística) | 0,653 / 0,654 | 0,684 / 0,725 | 0,784 / 0,786 |
| RF por defecto (11 variables), *hold-out* | 0,619 | 0,684 | 0,791 |
| **RF optimizado por el AG** (edad, FE, creatinina; umbral 0,45), *hold-out* | **0,636** | **0,737** | **0,809** |

- **Algoritmo genético frente a búsqueda aleatoria:** con 234 evaluaciones cada uno, el AG alcanza una aptitud de 0,671 y la búsqueda aleatoria de 0,641.
- **Categorías del sistema** (predicciones fuera de partición, n = 239): la mortalidad observada crece de forma monótona, 9,7 % → 39,0 % → 58,8 % → 72,5 %.

## Aviso

Es un prototipo académico, entrenado con 299 pacientes de un solo centro. **No es un dispositivo médico** y no debe usarse para decisiones clínicas reales sin validación externa.

## Uso de IA generativa

Como exigen las orientaciones del TC, el informe técnico declara qué asistentes de IA se usaron y con qué fin.
