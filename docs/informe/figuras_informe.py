"""Figuras del informe, generadas a partir de logs/lab_3_3.

    uv run python docs/informe/figuras_informe.py        (desde la raíz del repositorio)
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_results import bootstrap_ci  # noqa: E402

LOGS = ROOT / "logs/lab_3_3"
OUT = Path(__file__).resolve().parent

# (carpeta, etiqueta, tipo de cambio, se queda)
ITS = [
    ("it00_baseline", "it00\nbase", "-", True),
    ("it01_apple_distance", "it01\ncercanía", "R", True),
    ("it02_survival", "it02\nvivir", "R", True),
    ("it03_wall_danger", "it03\npared", "O", True),
    ("it04_apple_reward", "it04\nmanz. +5", "R", True),
    ("it05_baseline", "it05\nbaseline", "A", False),
    ("it06_no_history", "it06\nsin hist.", "O", False),
    ("it07_apple_direction", "it07\ndir. manz.", "O", True),
    ("it08_body_danger", "it08\ncuerpo", "O", True),
    ("it09_baseline", "it09\nbaseline", "A", True),
    ("it10_crash_penalty", "it10\nchoque -5", "R", True),
    ("it11_entropy", "it11\nentropía", "A", True),
    ("it12_no_history", "it12\nsin hist.", "O", True),
    ("it13_lr", "it13\nlr 2e-3", "A", True),
]
COLORS = {"-": "#888888", "O": "#2a6fdb", "R": "#e07b00", "A": "#2e9e5b"}
NAMES = {"O": "observación", "R": "recompensa", "A": "algoritmo / hiperparámetro"}
ENDS = ("pared", "cuerpo", "hambre")
END_COLORS = {"pared": "#9c6b30", "cuerpo": "#c0392b", "hambre": "#7f8c8d"}


def load(tag, last=3):
    finals, ends = [], Counter()
    for sd in sorted((LOGS / tag).glob("seed_*")):
        z = np.load(sd / "evaluations.npz")
        sc = np.asarray(z["scores"], dtype=float).mean(axis=1)
        finals.append(sc[-last:].mean())
        for row in np.asarray(z["ends"])[-last:]:
            ends.update(str(e) for e in row)
    return np.array(finals), ends


def curves(tag):
    ts, sc = [], []
    for sd in sorted((LOGS / tag).glob("seed_*")):
        z = np.load(sd / "evaluations.npz")
        ts.append(z["timesteps"]); sc.append(np.asarray(z["scores"], dtype=float).mean(axis=1))
    n = min(len(s) for s in sc)
    t, s = np.mean([t[:n] for t in ts], axis=0), np.array([s[:n] for s in sc])
    keep = np.r_[np.diff(t) > 5000, True]      # SB3 repite una evaluación al acabar (200.000 y 200.704)
    return t[keep], s[:, keep]


def fig_iteraciones():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.6, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.3, 1]})
    x = np.arange(len(ITS))
    for i, (tag, _, kind, keep) in enumerate(ITS):
        f, ends = load(tag)
        lo, hi = bootstrap_ci(f[:, None])
        m = f.mean()
        ax.bar(i, m, color=COLORS[kind], alpha=1.0 if keep else 0.35,
               edgecolor="black" if not keep else COLORS[kind], hatch="//" if not keep else None, lw=0.6)
        ax.errorbar(i, m, yerr=[[m - lo[0]], [hi[0] - m]], color="black", capsize=2, lw=0.8)
        ax.text(i, hi[0] + 0.4, f"{m:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7)
        tot = sum(ends.values())
        bottom = 0
        for e in ENDS:
            v = 100 * ends[e] / tot
            bx.bar(i, v, bottom=bottom, color=END_COLORS[e], label=e if i == 0 else None, width=0.7)
            bottom += v
    ax.set_ylabel("manzanas por partida")
    ax.set_ylim(0, 27)
    ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in ("O", "R", "A")]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="//"))
    ax.legend(handles, [NAMES[k] for k in ("O", "R", "A")] + ["descartada"], fontsize=7.5,
              loc="upper left", title="cambio", title_fontsize=7.5)
    bx.set_ylabel("fin (%)")
    bx.set_ylim(0, 100)
    bx.legend(fontsize=7, loc="lower left", ncol=3, framealpha=0.9)
    bx.set_xticks(x, [lab for _, lab, _, _ in ITS], fontsize=7)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(OUT / "fig_iteraciones.png", dpi=200)


def fig_final():
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    runs = [("final_con_baseline", "REINFORCE + baseline", "#2a6fdb"),
            ("final_sin_baseline", "REINFORCE", "#7fb2ff"),
            ("final_ref_ppo", "PPO (SB3)", "#2e9e5b"),
            ("final_ref_a2c", "A2C (SB3)", "#e07b00")]
    for tag, name, c in runs:
        t, s = curves(tag)
        lo, hi = bootstrap_ci(s)
        ax.plot(t, s.mean(axis=0), color=c, label=name, lw=1.8)
        ax.fill_between(t, lo, hi, color=c, alpha=0.15)
    ax.axvline(100_000, color="gray", ls="--", lw=0.8)
    ax.text(101_500, 2, "fin de las iteraciones (100k)", fontsize=7, color="gray")
    ax.set_xlabel("pasos de entorno")
    ax.set_ylabel("manzanas por partida")
    ax.set_ylim(0, 28)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
    fig.tight_layout()
    fig.savefig(OUT / "fig_final.png", dpi=200)


if __name__ == "__main__":
    fig_iteraciones()
    fig_final()
    print("Figuras guardadas en", OUT)
