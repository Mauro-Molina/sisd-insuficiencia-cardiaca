"""Genera las gráficas adicionales del informe a partir de resultados/resultados.json.

Uso (desde la raíz del repositorio, después de ``python -m sisd.experimentos``):
    python informe/figuras_informe.py

Salida: ``informe/fig/*.pdf``. Todas las cifras se leen del JSON, no se escriben a mano.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

AQUI = Path(__file__).resolve().parent
RES = json.loads((AQUI.parent / "resultados" / "resultados.json").read_text(encoding="utf-8"))
SALIDA = AQUI / "fig"
SALIDA.mkdir(exist_ok=True)

NAVY, TEAL, RED, GREEN = "#1B2233", "#1F6F8B", "#B3263A", "#2E7D4F"
ORANGE, GOLD, GRAY, LG = "#D2691E", "#C98A12", "#5A6475", "#E3E8EF"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.grid": True,
                     "grid.color": LG, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold"})


def coma(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def etiquetar(ax, barras, fmt=coma, dy=0.005):
    for b in barras:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt(h), ha="center", va="bottom", fontsize=7)


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(SALIDA / f"{nombre}.pdf")
    plt.close(fig)


def fig_datos():
    d = RES["datos"]
    n, ev = d["n"], d["eventos"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.4), gridspec_kw={"width_ratios": [1, 1.6]})
    barras = a.bar(["Sobrevive", "Fallece"], [n - ev, ev], color=[TEAL, RED], width=0.6)
    for bb, v in zip(barras, [n - ev, ev]):
        a.text(bb.get_x() + bb.get_width() / 2, v + 4, f"{v} ({coma(100 * v / n, 1)} %)",
               ha="center", fontsize=7.5)
    a.set_title(f"Variable objetivo (n = {n})"); a.set_ylabel("Pacientes"); a.set_ylim(0, (n - ev) * 1.18)
    nombres = {"creatinine_phosphokinase": "CPK", "serum_creatinine": "Creatinina",
               "platelets": "Plaquetas", "serum_sodium": "Sodio", "ejection_fraction": "FE"}
    at = {nombres[k]: v for k, v in d["atipicos_iqr"].items() if k in nombres and v > 0}
    orden = sorted(at, key=at.get)
    barras = b.barh(orden, [at[k] for k in orden], color=GOLD)
    for bb in barras:
        b.text(bb.get_width() + 0.5, bb.get_y() + bb.get_height() / 2, str(int(bb.get_width())),
               va="center", fontsize=7.5)
    b.set_title("Valores atípicos (criterio IQR 1,5×)"); b.set_xlabel("Pacientes"); b.grid(axis="y", visible=False)
    b.set_xlim(0, max(at.values()) * 1.18)
    guardar(fig, "figA_datos")


def fig_preprocesamiento():
    ef = RES["modulo1"]["efecto_preprocesamiento"]
    cortos = {"Regresión logística": "Reg. log.", "SVM (RBF)": "SVM", "Random Forest": "Random\nForest",
              "Extra Trees": "Extra\nTrees", "Gradient Boosting": "Gradient\nBoosting"}
    nombres = list(ef)
    fig, ax = plt.subplots(figsize=(7, 2.5))
    x, w = np.arange(len(nombres)), 0.36
    etiquetar(ax, ax.bar(x - w / 2, [ef[n]["f1_basico"] for n in nombres], w, color="#AEB6C2",
                         label="Preprocesamiento básico"))
    etiquetar(ax, ax.bar(x + w / 2, [ef[n]["f1_completo"] for n in nombres], w, color=TEAL,
                         label="Preprocesamiento completo"))
    ax.set_xticks(x, [cortos[n] for n in nombres]); ax.set_ylim(0.5, 0.72)
    ax.set_ylabel("F1 medio (CV 5×5)")
    ax.set_title("Efecto del preprocesamiento en cada modelo")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    guardar(fig, "figB_preprocesamiento")


def fig_holdout():
    ho = RES["modulo1"]["holdout"]
    cortos = {"Regresión logística": "Reg. log.", "SVM (RBF)": "SVM", "Random Forest": "RF",
              "Extra Trees": "ET", "Gradient Boosting": "GB"}
    nombres = list(ho)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.5), gridspec_kw={"width_ratios": [2, 1]})
    x, w = np.arange(len(nombres)), 0.36
    etiquetar(a, a.bar(x - w / 2, [ho[n]["f1"] for n in nombres], w, color=TEAL, label="F1"))
    etiquetar(a, a.bar(x + w / 2, [ho[n]["roc_auc"] for n in nombres], w, color=NAVY, label="ROC-AUC"))
    a.set_xticks(x, [cortos[n] for n in nombres]); a.set_ylim(0.3, 0.9)
    a.set_title("Hold-out (n = 60): discriminación"); a.legend(frameon=False, ncol=2, loc="upper left")
    brier = [ho[n]["brier"] for n in nombres]
    colores = [RED if v == min(brier) else GRAY for v in brier]
    etiquetar(b, b.bar([cortos[n] for n in nombres], brier, color=colores, width=0.6), dy=0.001)
    b.set_ylim(0.15, max(brier) * 1.05); b.set_title("Brier (menor = mejor)")
    guardar(fig, "figC_holdout")


def fig_ag():
    ho = RES["modulo3"]["holdout"]
    claves = [("Todas las variables (11)", GRAY, "Todas las variables"),
              ("Búsqueda aleatoria", GOLD, "Búsqueda aleatoria"),
              ("Algoritmo genético", GREEN, "Algoritmo genético")]
    metricas = [("f1", "F1"), ("recall", "Recall"), ("precision", "Precisión"), ("roc_auc", "ROC-AUC")]
    fig, ax = plt.subplots(figsize=(7, 2.5))
    x, w = np.arange(len(metricas)), 0.26
    for k, (clave, color, etiqueta) in enumerate(claves):
        vals = [ho[clave][m] for m, _ in metricas]
        etiquetar(ax, ax.bar(x + (k - 1) * w, vals, w, color=color,
                             label=f"{etiqueta} ({ho[clave]['n_variables']} var.)"))
    ax.set_xticks(x, [e for _, e in metricas]); ax.set_ylim(0.4, 0.9)
    ax.set_title(f"{RES['modulo3']['modelo']} en el hold-out según las variables usadas")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=7.5)
    guardar(fig, "figD_ag")


def fig_mortalidad():
    ev = RES["integracion"]["evaluacion"]
    tr, ho = ev["entrenamiento_oof"], ev["prueba"]
    cats = ["Rutina", "Control cercano", "Prioritaria", "Crítica"]
    colores = [TEAL, GOLD, ORANGE, RED]
    prev = 100 * RES["datos"]["prevalencia"]
    fig, ax = plt.subplots(figsize=(7, 2.5))
    x, w = np.arange(4), 0.36
    fmt = lambda v: f"{coma(v, 1)} %"  # noqa: E731
    etiquetar(ax, ax.bar(x - w / 2, [100 * t for t in tr["tasa_evento_por_categoria"]], w, color=colores), fmt, 1)
    etiquetar(ax, ax.bar(x + w / 2, [100 * t for t in ho["tasa_evento_por_categoria"]], w, color="white",
                         edgecolor=colores, hatch="///", linewidth=1.2), fmt, 1)
    ax.axhline(prev, color=GRAY, ls="--", lw=0.9)
    ax.text(-0.45, prev + 1.5, f"prevalencia {coma(prev, 1)} %", fontsize=7, color=GRAY)
    ax.set_xticks(x, cats); ax.set_ylim(0, 85); ax.set_ylabel("Mortalidad observada (%)")
    ax.legend([Patch(color=GRAY), Patch(facecolor="white", edgecolor=GRAY, hatch="///")],
              [f"Entrenamiento, fuera de partición (n = {tr['n']})",
               f"Hold-out (n = {ho['n']}; Crítica: n = {ho['pacientes_por_categoria'][3]})"],
              frameon=False, loc="upper left", fontsize=7.5)
    ax.set_title("Mortalidad por categoría del SSD")
    guardar(fig, "figE_mortalidad")


def fig_decision():
    tr = RES["integracion"]["evaluacion"]["entrenamiento_oof"]
    reglas = [("ml_umbral", "ML\n≥ " + coma(RES["integracion"]["umbral"], 2)), ("ml_misma_carga_que_control", "ML con\nmisma carga"),
              ("sistema_control_o_mas", "SSD:\nControl o más"), ("sistema_prioritaria_o_mas", "SSD:\nPrioritaria o más")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [2, 1]})
    x, w = np.arange(4), 0.26
    f2 = lambda v: coma(v, 2)  # noqa: E731
    for k, (m, color, et) in enumerate((("sensibilidad", RED, "Sensibilidad"),
                                         ("especificidad", TEAL, "Especificidad"), ("carga", GRAY, "Carga"))):
        etiquetar(a, a.bar(x + (k - 1) * w, [tr[c][m] for c, _ in reglas], w, color=color, label=et), f2)
    a.set_xticks(x, [e for _, e in reglas], fontsize=6.8); a.set_ylim(0, 1.12)
    a.set_title(f"Reglas de alerta (entrenamiento, n = {tr['n']})")
    a.legend(frameon=False, ncol=3, fontsize=7, loc="upper left")
    perdidos = [tr[c]["eventos_perdidos"] for c, _ in reglas][::-1]
    colores = [GREEN if v == min(perdidos) else GRAY for v in perdidos]
    barras = b.barh([e.replace("\n", " ") for _, e in reglas][::-1], perdidos, color=colores)
    for bb in barras:
        b.text(bb.get_width() + 0.4, bb.get_y() + bb.get_height() / 2, str(int(bb.get_width())),
               va="center", fontsize=7.5)
    total = sum(tr["eventos_por_categoria"])
    b.set_title(f"Fallecidos sin alerta (de {total})"); b.set_xlim(0, max(perdidos) * 1.2)
    b.grid(axis="y", visible=False); b.tick_params(axis="y", labelsize=7.5)
    guardar(fig, "figF_decision")


if __name__ == "__main__":
    for f in (fig_datos, fig_preprocesamiento, fig_holdout, fig_ag, fig_mortalidad, fig_decision):
        f()
    print(f"Gráficas guardadas en {SALIDA}")
