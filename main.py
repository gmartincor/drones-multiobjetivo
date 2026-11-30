"""Planificacion multiobjetivo de rutas de drones - punto de entrada.

Uso:
    python3 main.py INSTANCIA.json [--algo bb|geo|sa|all] [--seed S]
                    [--time-limit T] [--salida FICHERO.json] [--memoria]

Imprime el frente de Pareto obtenido por cada algoritmo y, si se indica
--salida, lo guarda en JSON junto con las rutas y las metricas de coste.
"""
import argparse
import json
import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.instance import load                      # noqa: E402
from common.model import evaluate                     # noqa: E402
from exact_bb import bb                               # noqa: E402
from geo_heuristic import geo                         # noqa: E402
from metaheuristic import sa                          # noqa: E402

ALGORITMOS = ("bb", "geo", "sa")


def ejecutar(inst, algo, seed=0, time_limit=180.0):
    """Ejecuta un algoritmo y devuelve (archivo de Pareto, estadisticas)."""
    if algo == "geo":
        return geo.solve(inst)
    if algo == "sa":
        return sa.solve(inst, seed=seed)
    if algo == "bb":
        t0 = time.process_time()
        semillas, _ = geo.solve(inst)             # cotas heuristicas iniciales
        arch, st = bb.solve(inst, time_limit=time_limit,
                            iniciales=semillas.items)
        st["tiempo_cpu"] = time.process_time() - t0
        return arch, st
    raise ValueError("algoritmo desconocido: " + algo)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("instancia")
    ap.add_argument("--algo", default="all", choices=ALGORITMOS + ("all",))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=180.0)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--memoria", action="store_true",
                    help="mide el pico de memoria con tracemalloc")
    a = ap.parse_args(argv)

    t0 = time.process_time()
    inst = load(a.instancia)
    t_grafo = time.process_time() - t0
    print("Instancia %s: N=%d, estaciones=%d, poligonos no-fly=%d, "
          "grafo de visibilidad con %d aristas (%.3f s)"
          % (inst.name, inst.N, inst.K, len(inst.nofly), inst.vis_edges,
             t_grafo))
    resultados = {"instancia": inst.name, "N": inst.N, "t_grafo": t_grafo,
                  "algoritmos": {}}
    algos = ALGORITMOS if a.algo == "all" else (a.algo,)
    for algo in algos:
        if a.memoria:
            tracemalloc.start()
        arch, st = ejecutar(inst, algo, a.seed, a.time_limit)
        if a.memoria:
            _, pico = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            st["memoria_pico_kib"] = pico / 1024
        frente = []
        for f, perm in sorted(arch.items):
            _, sec = evaluate(inst, perm, detalle=True)
            frente.append({"f": list(f), "perm": perm, "secuencia": sec})
        resultados["algoritmos"][algo] = {"stats": st, "frente": frente}
        print("\n[%s] %d soluciones no dominadas, %.3f s CPU %s"
              % (algo, len(frente), st["tiempo_cpu"],
                 "" if st.get("completo", True) else "(limite de tiempo)"))
        print("   distancia     riesgo  recargas")
        for s in frente:
            print("  %10.2f %10.2f %9d" % tuple(s["f"]))
    if a.salida:
        d = os.path.dirname(a.salida)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(a.salida, "w", encoding="utf-8") as fh:
            json.dump(resultados, fh)


if __name__ == "__main__":
    main()
