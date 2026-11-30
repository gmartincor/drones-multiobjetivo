"""Experimentos: 5 replicas por algoritmo e instancia, memoria pico,
frentes de Pareto, hipervolumen y diversidad, y graficas.

Uso:  python3 experiments/run_experiments.py [--replicas 5]
                                             [--time-limit 180]
                                             [--solo-metricas]
Cada ejecucion se lanza en un subproceso independiente (main.py).
Resultados en results/: raw/*.json, resumen.csv, frentes.csv y figuras.
"""
import argparse
import csv
import glob
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from common.instance import load                                # noqa: E402
from common.pareto import (diversity, hypervolume3d,            # noqa: E402
                           non_dominated_sort, normalizer)

DATA = os.path.join(RAIZ, "data")
RES = os.path.join(RAIZ, "results")
RAW = os.path.join(RES, "raw")
ALGOS = ("bb", "geo", "sa")
NOMBRE = {"bb": "A - B&B exacto", "geo": "B - Heur. geométrica",
          "sa": "C - Recocido simulado"}
REF = (1.1, 1.1, 1.1)


def _lanzar(args):
    inst, algo, rep, memoria, tl = args
    n = os.path.basename(inst).replace(".json", "")
    sal = os.path.join(RAW, "%s_%s_%s.json" % (n, algo,
                                               "mem" if memoria else rep))
    cmd = [sys.executable, os.path.join(RAIZ, "main.py"), inst,
           "--algo", algo, "--seed", str(rep), "--time-limit", str(tl),
           "--salida", sal]
    if memoria:
        cmd.append("--memoria")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    print("ok", os.path.basename(sal), flush=True)


def ejecutar(replicas, tl, hilos, algos=ALGOS):
    os.makedirs(RAW, exist_ok=True)
    trabajos = []
    for inst in sorted(glob.glob(os.path.join(DATA, "inst_N*.json")),
                       key=lambda p: int(p.split("_N")[1][:-5])):
        for algo in algos:
            for rep in range(replicas):
                trabajos.append((inst, algo, rep, False, tl))
            trabajos.append((inst, algo, 0, True, tl))
    # primero los mas costosos para equilibrar la carga
    trabajos.sort(key=lambda t: (t[1] != "bb", -int(t[0].split("_N")[1][:-5])))
    with ThreadPoolExecutor(max_workers=hilos) as ex:
        list(ex.map(_lanzar, trabajos))


def leer(n, algo):
    reps = []
    for f in sorted(glob.glob(os.path.join(RAW, "inst_N%d_%s_*.json"
                                           % (n, algo)))):
        with open(f) as fh:
            d = json.load(fh)["algoritmos"][algo]
        if f.endswith("_mem.json"):
            mem = d["stats"]["memoria_pico_kib"]
        else:
            reps.append(d)
    return reps, mem


def metricas():
    filas, frentes_csv = [], []
    tamanos = sorted(int(p.split("_N")[1][:-5])
                     for p in glob.glob(os.path.join(DATA, "inst_N*.json")))
    figdat = {}
    for n in tamanos:
        datos = {a: leer(n, a) for a in ALGOS}
        todos = [[tuple(s["f"]) for s in r["frente"]]
                 for a in ALGOS for r in datos[a][0]]
        union = sorted(set(p for f in todos for p in f))
        ref_front = [union[i] for i in non_dominated_sort(union)[0]]
        norm = normalizer(todos)
        hv_ref = hypervolume3d([norm(p) for p in ref_front], REF)
        exacto = all(r["stats"].get("completo", True)
                     for r in datos["bb"][0])
        figdat[n] = {"ref": ref_front, "frentes": {}}
        for a in ALGOS:
            reps, mem = datos[a]
            tiempos = [r["stats"]["tiempo_cpu"] for r in reps]
            hvs, divs, tam, cob = [], [], [], []
            for r in reps:
                pts = [tuple(s["f"]) for s in r["frente"]]
                pn = [norm(p) for p in pts]
                hvs.append(hypervolume3d(pn, REF))
                divs.append(diversity(pn))
                tam.append(len(pts))
                cob.append(sum(1 for p in pts if p in ref_front) /
                           len(ref_front))
            figdat[n]["frentes"][a] = [tuple(s["f"])
                                       for s in reps[0]["frente"]]
            for s in reps[0]["frente"]:
                frentes_csv.append([n, a] + [round(x, 3) for x in s["f"]])
            filas.append({
                "N": n, "algoritmo": a,
                "tiempo_medio_s": statistics.mean(tiempos),
                "tiempo_desv_s": statistics.pstdev(tiempos),
                "memoria_pico_kib": mem,
                "soluciones": statistics.mean(tam),
                "hv_medio": statistics.mean(hvs),
                "hv_desv": statistics.pstdev(hvs),
                "hv_ref": hv_ref,
                "diversidad_media": statistics.mean(divs),
                "diversidad_desv": statistics.pstdev(divs),
                "cobertura_ref": statistics.mean(cob),
                "bb_completo": exacto,
                "min_dist": min(p[0] for p in figdat[n]["frentes"][a]),
                "min_riesgo": min(p[1] for p in figdat[n]["frentes"][a]),
            })
    with open(os.path.join(RES, "resumen.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    with open(os.path.join(RES, "frentes.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "algoritmo", "distancia", "riesgo", "recargas"])
        w.writerows(frentes_csv)
    graficas(filas, figdat, tamanos)
    for f in filas:
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in f.items()})


def graficas(filas, figdat, tamanos):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no disponible: se omiten las graficas")
        return
    est = {"bb": ("o", "-"), "geo": ("s", "--"), "sa": ("^", ":")}
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.9))
    for a in ALGOS:
        fa = [f for f in filas if f["algoritmo"] == a]
        x = [f["N"] for f in fa]
        kw = dict(color="black", marker=est[a][0], linestyle=est[a][1],
                  markerfacecolor="white", label=NOMBRE[a], capsize=2)
        ax[0].errorbar(x, [f["tiempo_medio_s"] for f in fa],
                       yerr=[f["tiempo_desv_s"] for f in fa], **kw)
        ax[1].errorbar(x, [f["hv_medio"] / f["hv_ref"] for f in fa],
                       yerr=[f["hv_desv"] / f["hv_ref"] for f in fa], **kw)
        ax[2].errorbar(x, [f["diversidad_media"] for f in fa],
                       yerr=[f["diversidad_desv"] for f in fa], **kw)
    ax[0].set_yscale("log")
    ax[0].set_title("Tiempo medio de CPU (s, escala log)")
    ax[1].set_title("Hipervolumen relativo (HV / HV ref.)")
    ax[2].set_title("Diversidad (distancia media)")
    for e in ax:
        e.set_xlabel("N (destinos)")
        e.set_xticks(tamanos)
        e.grid(True, color="0.85", linewidth=0.5)
    ax[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "metricas.png"), dpi=220)

    sel = [n for n in (15, 25) if n in figdat] or tamanos[-2:]
    fig, ax = plt.subplots(1, len(sel), figsize=(9, 3.1))
    for e, n in zip(ax, sel):
        for a in ALGOS:
            pts = figdat[n]["frentes"][a]
            e.scatter([p[0] for p in pts], [p[1] for p in pts],
                      marker=est[a][0], facecolors="white" if a != "bb"
                      else "black", edgecolors="black", s=22,
                      label=NOMBRE[a], linewidths=0.8)
        ks = [p[2] for p in figdat[n]["ref"]]
        moda = max(set(ks), key=ks.count)
        for p in figdat[n]["ref"]:
            if p[2] != moda:
                e.annotate(str(p[2]), (p[0], p[1]), fontsize=7,
                           xytext=(3, 3), textcoords="offset points")
        e.set_title("N = %d (cifra = recargas; sin cifra = %d)" % (n, moda))
        e.set_xlabel("Distancia total")
        e.set_ylabel("Riesgo acumulado")
        e.grid(True, color="0.85", linewidth=0.5)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "frentes.png"), dpi=220)
    mapa(plt, sel[0])


def mapa(plt, n):
    """Mapa de la instancia con las rutas de minima distancia y minimo
    riesgo del frente de referencia."""
    inst = load(os.path.join(DATA, "inst_N%d.json" % n))
    reps, _ = leer(n, "bb")
    fr = reps[0]["frente"]
    fig, e = plt.subplots(figsize=(4.6, 4.6))
    for poly in inst.nofly:
        xs = [p[0] for p in poly] + [poly[0][0]]
        ys = [p[1] for p in poly] + [poly[0][1]]
        e.fill(xs, ys, facecolor="white", edgecolor="black", hatch="////",
               linewidth=0.8)
    for z in inst.risk_zones:
        e.add_patch(plt.Circle(z["center"], z["radius"], fill=False,
                               linestyle=(0, (2, 2)), color="0.4",
                               linewidth=0.7))
    for sol, ls, et in ((min(fr, key=lambda s: s["f"][0]), "-",
                         "mín. distancia"),
                        (min(fr, key=lambda s: s["f"][1]), "--",
                         "mín. riesgo")):
        sec = sol["secuencia"]
        xs, ys = [], []
        for u, v in zip(sec, sec[1:]):
            for p in inst.path[(u, v)]:
                xs.append(p[0])
                ys.append(p[1])
        e.plot(xs, ys, color="black", linestyle=ls, linewidth=1,
               label="Ruta %s %s" % (et, tuple(round(x) for x in sol["f"])))
    e.scatter(*zip(*inst.dest), s=14, color="black", zorder=3,
              label="Destinos")
    e.scatter(*zip(*inst.stations), s=30, marker="s", facecolors="white",
              edgecolors="black", zorder=3, label="Estaciones de recarga")
    e.scatter([inst.hub[0]], [inst.hub[1]], s=80, marker="*",
              color="black", zorder=4, label="Hub")
    e.set_xlim(0, 100)
    e.set_ylim(0, 100)
    e.set_aspect("equal")
    e.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.06),
             ncol=2, frameon=False)
    e.set_title("Instancia N = %d: no-fly (rayado) y zonas de riesgo "
                "(discontinuo)" % n, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "mapa.png"), dpi=220)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicas", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=180.0)
    ap.add_argument("--hilos", type=int, default=2)
    ap.add_argument("--algos", default=",".join(ALGOS),
                    help="algoritmos a ejecutar, separados por comas")
    ap.add_argument("--solo-metricas", action="store_true")
    a = ap.parse_args()
    if not a.solo_metricas:
        ejecutar(a.replicas, a.time_limit, a.hilos, a.algos.split(","))
    metricas()
