"""Reproduce todos los experimentos del informe y guarda tablas y figuras.

Uso (desde la raíz del repositorio):
    python -m sisd.experimentos            # ejecución completa (~25 min con 2 núcleos)
    python -m sisd.experimentos --rapido   # reutiliza resultados/ag.json si existe

Salidas: ``resultados/resultados.json`` y ``resultados/figuras/*.png``.
"""
import argparse
import json
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .datos import (CANDIDATAS, CARACTERISTICAS, CONTINUAS, NOMBRES_ES, RAIZ, RUTA_DATOS,
                    SEMILLA, VARIABLE_FUGA, atipicos_iqr, cargar_datos, inyectar_faltantes,
                    particion)
from .difuso import NOMBRES_CATEGORIAS, SistemaDifuso
from .genetico import (ConfigAG, algoritmo_genetico, busqueda_aleatoria, cromosoma_por_defecto,
                       decodificar, describir)
from .modelos import (NOMBRES_MODELOS, comparar_modelos, construir_pipeline, crear_clasificador,
                      metricas_holdout, seleccionar_mejor, validacion_cruzada)
from .preprocesamiento import IngenieriaVariables, construir_preprocesador
from .sistema import SistemaSoporteDecision, metricas_decision

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
SALIDA = RAIZ / "resultados"
FIG = SALIDA / "figuras"
AZUL, ROJO, GRIS, VERDE, NARANJA = "#1F4E9A", "#C0392B", "#8C8C8C", "#2E8B57", "#E07A1F"
COLORES_CAT = ["#2E8B57", "#F1C40F", "#E67E22", "#C0392B"]
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def guardar(nombre):
    plt.savefig(FIG / nombre, dpi=200, bbox_inches="tight")
    plt.close("all")


def redondear(o, d=4):
    if isinstance(o, dict):
        return {str(k): redondear(v, d) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [redondear(v, d) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else round(float(o), d)   # NaN no es JSON válido
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# =============================================================== EDA
def exploracion(X, y):
    print("\n[1] Exploración de datos")
    res = {"n": len(X), "eventos": int(y.sum()), "prevalencia": float(y.mean()),
           "faltantes": int(X.isna().sum().sum()), "atipicos_iqr": atipicos_iqr(X).to_dict()}
    fig, ejes = plt.subplots(1, 6, figsize=(13, 2.6))
    for ax, col in zip(ejes, CONTINUAS):
        datos = [X.loc[y == 0, col], X.loc[y == 1, col]]
        caja = ax.boxplot(datos, tick_labels=["sobrevive", "fallece"], patch_artist=True,
                          widths=0.6, flierprops={"markersize": 2.5})
        for parche, c in zip(caja["boxes"], [AZUL, ROJO]):
            parche.set_facecolor(c)
            parche.set_alpha(0.45)
        ax.set_title(NOMBRES_ES[col], fontsize=9)
        if col in ("creatinine_phosphokinase", "serum_creatinine", "platelets"):
            ax.set_yscale("log")
    plt.tight_layout()
    guardar("eda_variables.png")
    print(f"    {res['n']} pacientes, {res['eventos']} fallecimientos "
          f"({res['prevalencia']:.1%}), atípicos IQR: {res['atipicos_iqr']}")
    return res


# =========================================================== Módulo 1
def modulo1(X, y, Xtr, ytr, Xte, yte):
    print("\n[2] Módulo 1: preprocesamiento y comparación de modelos (CV estratificada 5×5)")
    tabla, crudos = comparar_modelos(Xtr, ytr, version="completo")
    tabla_basico, _ = comparar_modelos(Xtr, ytr, version="basico")
    print(tabla[["f1", "f1_std", "recall", "precision", "balanced_accuracy", "roc_auc"]].round(3))
    mejor = seleccionar_mejor(tabla)
    print(f"    Modelo elegido por las métricas (mayor F1 medio): {mejor}")
    mejora = {n: {"f1_basico": tabla_basico.loc[n, "f1"], "f1_completo": tabla.loc[n, "f1"],
                  "auc_basico": tabla_basico.loc[n, "roc_auc"], "auc_completo": tabla.loc[n, "roc_auc"]}
              for n in NOMBRES_MODELOS}
    print("    Efecto del preprocesamiento (F1 básico → completo): " +
          ", ".join(f"{n} {v['f1_basico']:.3f}→{v['f1_completo']:.3f}" for n, v in mejora.items()))
    holdout = {}
    for nombre in NOMBRES_MODELOS:
        pipe = construir_pipeline(nombre).fit(Xtr, ytr)
        holdout[nombre] = metricas_holdout(yte, pipe.predict_proba(Xte)[:, 1])

    plt.figure(figsize=(6.2, 3.1))
    plt.boxplot([crudos[n]["f1"] for n in NOMBRES_MODELOS], tick_labels=NOMBRES_MODELOS,
                vert=False, patch_artist=True, boxprops={"facecolor": "#DCE6F5"},
                medianprops={"color": AZUL, "lw": 2})
    plt.xlabel("F1 en cada una de las 25 particiones de validación")
    plt.title("Módulo 1 · Distribución del F1 por modelo")
    guardar("modelos_f1.png")

    # Experimento de fuga de información: ¿qué pasa si se usa «time»?
    df = pd.read_csv(RUTA_DATOS)
    Xfuga = df.loc[Xtr.index, CARACTERISTICAS + [VARIABLE_FUGA]]
    pipe_fuga = Pipeline([
        ("derivadas", IngenieriaVariables()),
        ("preprocesar", ColumnTransformer([
            ("base", construir_preprocesador(CANDIDATAS), CANDIDATAS),
            ("tiempo", StandardScaler(), [VARIABLE_FUGA])])),
        ("modelo", crear_clasificador(mejor))])
    cv_fuga = validacion_cruzada(pipe_fuga, Xfuga, ytr)
    fuga = {"f1_con_time": cv_fuga["f1"].mean(), "auc_con_time": cv_fuga["roc_auc"].mean()}
    print(f"    Con la variable de fuga «time»: F1 = {fuga['f1_con_time']:.3f}, "
          f"AUC = {fuga['auc_con_time']:.3f} (inflado, no utilizable)")

    # Robustez ante datos faltantes simulados (MCAR en variables continuas)
    robustez = {}
    for p in (0.0, 0.10, 0.20):
        Xm = inyectar_faltantes(Xtr, p, semilla=1) if p else Xtr
        cv = validacion_cruzada(construir_pipeline(mejor), Xm, ytr)
        robustez[f"{int(p * 100)}%"] = {"f1": cv["f1"].mean(), "roc_auc": cv["roc_auc"].mean()}
    print(f"    Robustez a faltantes (F1): { {k: round(v['f1'], 3) for k, v in robustez.items()} }")

    return {"cv": tabla.reset_index().to_dict(orient="records"),
            "cv_basico": tabla_basico.reset_index().to_dict(orient="records"),
            "mejor_modelo": mejor, "efecto_preprocesamiento": mejora, "holdout": holdout,
            "fuga_time": fuga, "robustez_faltantes": robustez}


# =========================================================== Módulo 3
def modulo3(Xtr, ytr, Xte, yte, modelo, rapido):
    print(f"\n[3] Módulo 3: algoritmo genético para la selección de variables ({modelo})")
    ruta = SALIDA / "ag.json"
    guardado = json.loads(ruta.read_text()) if rapido and ruta.exists() else None
    if guardado and guardado["config"].get("modelo") == modelo:
        print("    (reutilizando resultados/ag.json)")
    else:
        cfg = ConfigAG(modelo=modelo)
        mejor, historia, ev = algoritmo_genetico(Xtr, ytr, cfg)
        rs_mejor, curva, ev_rs = busqueda_aleatoria(Xtr, ytr, ev.evaluaciones, cfg)
        top = sorted(ev.cache.items(), key=lambda kv: -kv[1]["aptitud"])[:20]
        guardado = {
            "config": cfg.__dict__, "mejor": [int(g) for g in mejor],
            "detalle_mejor": ev.detalle(mejor), "historia": historia,
            "evaluaciones": ev.evaluaciones,
            "top20": [{"cromosoma": list(map(int, c)), **v} for c, v in top],
            "aleatoria": {"mejor": [int(g) for g in rs_mejor], "detalle": ev_rs.detalle(rs_mejor),
                          "curva": curva},
            "defecto": ev.detalle(cromosoma_por_defecto()),
        }
        ruta.write_text(json.dumps(redondear(guardado), indent=1))

    mejor = np.array(guardado["mejor"])
    variables = decodificar(mejor)
    print(f"    Mejor: {variables} → F1 CV {guardado['detalle_mejor']['f1']:.3f}")

    # Evaluación final en el hold-out (nunca visto por el AG)
    comparacion = {}
    for etiqueta, crom in (("Todas las variables (11)", cromosoma_por_defecto()),
                           ("Búsqueda aleatoria", np.array(guardado["aleatoria"]["mejor"])),
                           ("Algoritmo genético", mejor)):
        v = decodificar(crom)
        pipe = construir_pipeline(modelo, v).fit(Xtr, ytr)
        comparacion[etiqueta] = {**metricas_holdout(yte, pipe.predict_proba(Xte)[:, 1]),
                                 "n_variables": len(v), "variables": v}
    for k, m in comparacion.items():
        print(f"    Hold-out · {k}: F1 {m['f1']:.3f}, recall {m['recall']:.3f}, AUC {m['roc_auc']:.3f}")

    frecuencia = {c: float(np.mean([t["cromosoma"][i] for t in guardado["top20"]]))
                  for i, c in enumerate(CARACTERISTICAS)}

    hist = pd.DataFrame(guardado["historia"])
    curva = pd.DataFrame(guardado["aleatoria"]["curva"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.plot(hist["evaluaciones"], hist["mejor"], "-o", ms=3, color=AZUL, label="AG: mejor")
    a1.plot(hist["evaluaciones"], hist["media"], "--", color=AZUL, alpha=0.6, label="AG: media de la población")
    a1.step(curva["evaluaciones"], curva["mejor"], where="post", color=NARANJA, label="Búsqueda aleatoria: mejor")
    a1.axhline(guardado["defecto"]["aptitud"], color=GRIS, ls=":", label="Todas las variables")
    a1.set_xlabel("Evaluaciones de la aptitud (mismo presupuesto)")
    a1.set_ylabel("Aptitud = F1 − 0,003·n.º variables")
    a1.set_title("Módulo 3 · Convergencia del algoritmo genético")
    a1.legend(fontsize=7.5)
    orden = sorted(frecuencia, key=frecuencia.get)
    a2.barh([NOMBRES_ES[c] for c in orden], [frecuencia[c] for c in orden],
            color=[AZUL if c in variables else "#C9D6EA" for c in orden])
    a2.set_xlabel("Frecuencia en los 20 mejores individuos")
    a2.set_title("Variables seleccionadas (oscuro = mejor individuo)")
    plt.tight_layout()
    guardar("ag_convergencia.png")
    return {"modelo": modelo, "mejor": describir(mejor), "detalle_mejor": guardado["detalle_mejor"],
            "defecto": guardado["defecto"],
            "aleatoria": {**describir(np.array(guardado["aleatoria"]["mejor"])),
                          **guardado["aleatoria"]["detalle"]},
            "evaluaciones": guardado["evaluaciones"], "historia_final": guardado["historia"][-1],
            "holdout": comparacion, "frecuencia_top20": frecuencia, "cromosoma": guardado["mejor"]}


# =========================================================== Módulo 2
def modulo2_figuras():
    print("\n[4] Módulo 2: figuras del sistema difuso")
    sd = SistemaDifuso()
    etiquetas = {"riesgo_ml": "Riesgo estimado por el ML", "fraccion_eyeccion": "Fracción de eyección (%)",
                 "creatinina": "Creatinina sérica (mg/dL)", "prioridad": "Prioridad de seguimiento"}
    fig, ejes = plt.subplots(1, 4, figsize=(13, 2.5))
    for ax, (nombre, var) in zip(ejes, sd.variables.items()):
        for termino in var.terms:
            ax.plot(var.universe, var[termino].mf, lw=1.8, label=termino.replace("_", " "))
        ax.set_title(etiquetas[nombre], fontsize=9)
        ax.set_ylim(-0.03, 1.05)
        ax.legend(fontsize=6.5, loc="center right")
    plt.tight_layout()
    guardar("difuso_membresia.png")

    riesgos = np.linspace(0, 1, 26)
    fes = np.linspace(10, 80, 29)
    crs = np.linspace(0.5, 4, 25)
    Z1 = np.array([[sd.evaluar(r, f, 1.0)[0] for r in riesgos] for f in fes])
    Z2 = np.array([[sd.evaluar(r, 38, c)[0] for r in riesgos] for c in crs])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, Z, yv, ylab, tit in ((a1, Z1, fes, "Fracción de eyección (%)", "creatinina = 1,0 mg/dL"),
                                 (a2, Z2, crs, "Creatinina (mg/dL)", "FE = 38 %")):
        m = ax.contourf(riesgos, yv, Z, levels=np.linspace(0, 100, 21), cmap="RdYlGn_r")
        cs = ax.contour(riesgos, yv, Z, levels=[30, 55, 75], colors="k", linewidths=0.8)
        ax.clabel(cs, fmt={30: "control", 55: "prioritaria", 75: "crítica"}, fontsize=7)
        ax.set_xlabel("Riesgo ML")
        ax.set_ylabel(ylab)
        ax.set_title(f"Superficie de prioridad ({tit})", fontsize=9)
        ax.grid(False)
    fig.colorbar(m, ax=[a1, a2], label="Prioridad")
    guardar("difuso_superficies.png")


# ========================================================= Integración
def integracion(X, y, Xtr, ytr, Xte, yte, modelo, cromosoma):
    print("\n[5] Sistema integrado (ML + sistema difuso)")
    sistema = SistemaSoporteDecision(modelo, cromosoma=np.array(cromosoma)).entrenar(Xtr, ytr)

    # (a) Predicciones fuera de partición sobre el entrenamiento (n = 239)
    oof = cross_val_predict(construir_pipeline(modelo, sistema.variables), Xtr[CARACTERISTICAS], ytr,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
                            method="predict_proba")[:, 1]
    resultados = {}
    for nombre, Xs, ys, riesgos in (("entrenamiento_oof", Xtr, ytr, oof),
                                    ("prueba", Xte, yte, sistema.riesgo(Xte))):
        L = sistema.decidir_lote(Xs, riesgos)
        tabla = pd.crosstab(L["categoria"], ys).reindex(range(4), fill_value=0)
        tasa = (tabla[1] / tabla.sum(axis=1)).fillna(0)
        control = L["categoria"] >= 1
        resultados[nombre] = {
            "n": len(ys),
            "pacientes_por_categoria": tabla.sum(axis=1).tolist(),
            "eventos_por_categoria": tabla[1].tolist(),
            "tasa_evento_por_categoria": tasa.tolist(),
            "auc_riesgo_ml": roc_auc_score(ys, L["riesgo_ml"]),
            "auc_prioridad_difusa": roc_auc_score(ys, L["prioridad"]),
            "ml_umbral": metricas_decision(ys, L["alerta_ml"]),
            "sistema_prioritaria_o_mas": metricas_decision(ys, L["categoria"] >= 2),
            "sistema_control_o_mas": metricas_decision(ys, control),
            # ML con un umbral que genera la MISMA carga de trabajo que «control o más»
            "ml_misma_carga_que_control": metricas_decision(
                ys, L["riesgo_ml"] >= np.quantile(L["riesgo_ml"], 1 - control.mean())),
            "vpn_rutina": float(1 - ys[L["categoria"] == 0].mean()),
        }
        if nombre == "entrenamiento_oof":
            L_oof, y_oof = L, ys
        print(f"    {nombre}: pacientes/categoría {resultados[nombre]['pacientes_por_categoria']}, "
              f"tasa de eventos {np.round(tasa.values, 3).tolist()}, "
              f"AUC ML {resultados[nombre]['auc_riesgo_ml']:.3f} vs prioridad "
              f"{resultados[nombre]['auc_prioridad_difusa']:.3f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ancho = 0.38
    xs = np.arange(4)
    for k, (nombre, color) in enumerate((("entrenamiento_oof", AZUL), ("prueba", NARANJA))):
        r = resultados[nombre]
        a1.bar(xs + (k - 0.5) * ancho, np.array(r["tasa_evento_por_categoria"]) * 100, ancho,
               color=color, alpha=0.85,
               label=f"{'Entrenamiento (fuera de partición)' if k == 0 else 'Prueba (hold-out)'}, n = {r['n']}")
        for x, t, n in zip(xs, r["tasa_evento_por_categoria"], r["pacientes_por_categoria"]):
            a1.text(x + (k - 0.5) * ancho, t * 100 + 1.5, f"n={n}", ha="center", fontsize=6.5)
    a1.axhline(y.mean() * 100, color=GRIS, ls=":", lw=1)
    a1.text(3.45, y.mean() * 100 + 1.5, "prevalencia", fontsize=7, color=GRIS, ha="right")
    a1.set_xticks(xs, NOMBRES_CATEGORIAS)
    a1.set_ylabel("% de pacientes que fallecen")
    a1.set_title("Mortalidad observada por categoría")
    a1.legend(fontsize=7, loc="upper left")
    for c in range(4):
        sel = L_oof["categoria"] == c
        a2.scatter(L_oof.loc[sel, "riesgo_ml"], L_oof.loc[sel, "prioridad"], s=14,
                   color=COLORES_CAT[c], label=NOMBRES_CATEGORIAS[c], alpha=0.8,
                   edgecolors=np.where(y_oof[sel] == 1, "k", "none"), linewidths=0.8)
    for lim in (30, 55, 75):
        a2.axhline(lim, color=GRIS, lw=0.6, ls="--")
    a2.set_xlabel("Riesgo ML (probabilidad)")
    a2.set_ylabel("Prioridad difusa")
    a2.set_title("Del riesgo ML a la prioridad (borde negro = fallece)")
    a2.legend(fontsize=7, title="Categoría", title_fontsize=7)
    plt.tight_layout()
    guardar("sistema_categorias.png")

    # Casos ilustrativos del conjunto de prueba
    casos = {}
    L = sistema.decidir_lote(Xte)
    elegidos = {
        "critico": L.index[L["categoria"] == 3].tolist()[:1],
        "discrepancia_ml_difuso": L.index[(L["riesgo_ml"] < 0.4) & (L["categoria"] >= 1)].tolist()[:1],
    }
    for etiqueta, idx in elegidos.items():
        if idx:
            texto, _ = sistema.informe_paciente(Xte.loc[idx[0]])
            casos[etiqueta] = {"paciente": Xte.loc[idx[0]].to_dict(), "fallece": int(yte.loc[idx[0]]),
                               "informe": texto}
    p = Xte.iloc[0].copy().astype(float)          # caso con la FE ausente
    p["ejection_fraction"] = np.nan
    casos["fe_ausente"] = {"paciente": p.to_dict(), "informe": sistema.informe_paciente(p)[0]}
    for k, c in casos.items():
        print(f"\n    --- Caso «{k}» ---\n" + "\n".join("    " + linea for linea in c["informe"].splitlines()))
    return {"evaluacion": resultados, "casos": casos, "modelo": modelo,
            "variables": sistema.variables, "umbral": sistema.umbral}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rapido", action="store_true", help="reutiliza resultados/ag.json")
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    X, y = cargar_datos()
    Xtr, Xte, ytr, yte = particion(X, y)
    res = {"datos": exploracion(X, y)}
    res["modulo1"] = modulo1(X, y, Xtr, ytr, Xte, yte)
    modelo = res["modulo1"]["mejor_modelo"]
    res["modulo3"] = modulo3(Xtr, ytr, Xte, yte, modelo, args.rapido)
    modulo2_figuras()
    res["integracion"] = integracion(X, y, Xtr, ytr, Xte, yte, modelo, res["modulo3"]["cromosoma"])
    (SALIDA / "resultados.json").write_text(json.dumps(redondear(res), indent=1, ensure_ascii=False))
    print(f"\nResultados guardados en {SALIDA}")


if __name__ == "__main__":
    main()
