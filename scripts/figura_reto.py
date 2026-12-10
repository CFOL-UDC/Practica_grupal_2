"""Figura de la memoria con la accuracy de cada versión del reto (memoria/figuras/reto_versiones.png).

    python scripts/figura_reto.py

Los números son los de la Tabla 7.1 y la Tabla 7.6 de la memoria: local con el simulador
(scripts/reto_ataques.py, 20 % de atacantes, ataques mezclados) y clasificación de la web.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

AZUL, NARANJA, MORADO, GRIS = "#2a7de1", "#f07832", "#8e5bd0", "#9a9a9a"

versiones = ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v14", "v15", "v18", "v19"]
# Local: ataques solo sobre los valores en float (como hasta la v12). La v6 se retiró (regla 1).
local = [76.8, 80.4, 81.0, 82.1, 82.9, None, 83.32, 83.42, 83.47, 83.48, 83.47, 83.49, 83.49, 83.46, 83.52, 83.57]
# Local con los ataques también sobre la parte en int8 del envío (12 semillas, desde la v12).
local_int8 = {"v12": 83.24, "v14": 83.28, "v15": 83.35, "v18": 83.40, "v19": 83.41}
web = [77.31, 80.31, 82.15, 82.07, 83.02, None, 83.17, 83.33, 83.36, 83.38, 83.32, 83.43, 83.48, 83.49, 83.53, 83.57]
v6 = (85.08, 84.96)


def dibujar(ax, desde, zoom):
    idx = list(range(desde, len(versiones)))
    xs = list(range(len(idx)))
    def serie(valores):
        return [(x, valores[i]) for x, i in zip(xs, idx) if valores[i] is not None]
    for valores, color, marca, nombre in ((local, AZUL, "o", "Local (ataques en float)"), (web, NARANJA, "s", "Clasificación (test oculto)")):
        puntos = serie(valores)
        ax.plot([p[0] for p in puntos], [p[1] for p in puntos], color=color, marker=marca, lw=2.2, ms=6.5, label=nombre, zorder=3)
    pi = [(x, local_int8[versiones[i]]) for x, i in zip(xs, idx) if versiones[i] in local_int8]
    if pi:
        ax.plot([p[0] for p in pi], [p[1] for p in pi], color=MORADO, marker="D", lw=1.8, ms=5.5, ls="--",
                label="Local (ataques también en int8)", zorder=3)
    if "v6" in [versiones[i] for i in idx] and not zoom:
        x6 = [versiones[i] for i in idx].index("v6")
        ax.plot([x6 - 0.08], [v6[0]], marker="o", mfc="white", mec=GRIS, mew=2, ms=7, ls="none")
        ax.plot([x6 + 0.08], [v6[1]], marker="s", mfc="white", mec=GRIS, mew=2, ms=7, ls="none")
        ax.annotate("retirada (regla 1)", (x6, 85.3), ha="center", color="#777777", fontsize=9)
    etiquetas = [versiones[i] + ("\n(final)" if versiones[i] == "v19" else "") for i in idx]
    ax.set_xticks(xs, etiquetas)
    ax.grid(axis="y", color="#dddddd", lw=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    if zoom:
        ax.axhline(83.53, color=GRIS, lw=1, ls=":")
        ax.annotate("2.º de la clasificación: 83,53", (0.05, 83.535), color="#777777", fontsize=8.5, va="bottom")
        ax.annotate("83,57", (xs[-1], 83.57), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9, color=NARANJA)
        ax.set_ylim(83.1, 83.65)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))


fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
dibujar(a, 0, False)
a.set_ylim(76, 86)
a.set_ylabel("Accuracy (%)")
a.set_title("Todas las versiones", fontsize=10, color="#444444")
dibujar(b, 6, True)
b.set_title("Detalle desde la v7", fontsize=10, color="#444444")
a.legend(loc="lower right", frameon=False, fontsize=9)
fig.tight_layout()
salida = Path(__file__).resolve().parents[1] / "memoria" / "figuras" / "reto_versiones.png"
fig.savefig(salida, dpi=200)
print(salida)
