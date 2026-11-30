"""Generador de instancias .json reproducibles (semilla fija).

Mapa de 100 x 100 con el hub en el centro, N destinos, 4 estaciones de
recarga, 4 poligonos no-fly (>= 3 exigidos) y 5 zonas sensibles de riesgo.
Los puntos se rechazan si caen dentro de un poligono (test del rayo) o
demasiado cerca de su borde (distancia punto-segmento).
"""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.geometry import point_in_polygon, point_segment_distance  # noqa

LADO = 100.0


def _poligono(rng, cx, cy, r, lados):
    paso = 2 * math.pi / lados
    angs = [i * paso + rng.uniform(-0.3, 0.3) * paso for i in range(lados)]
    return [(round(cx + r * rng.uniform(0.7, 1.0) * math.cos(a), 2),
             round(cy + r * rng.uniform(0.7, 1.0) * math.sin(a), 2))
            for a in angs]


def _libre(p, polys, margen=3.0):
    for poly in polys:
        if point_in_polygon(p, poly):
            return False
        n = len(poly)
        if min(point_segment_distance(p, poly[i], poly[(i + 1) % n])
               for i in range(n)) < margen:
            return False
    return True


def generar(N, semilla, capacidad=170.0):
    rng = random.Random(semilla)
    centros = [(27, 27), (73, 27), (27, 73), (73, 73)]
    polys = []
    for cx, cy in centros:
        polys.append(_poligono(rng, cx + rng.uniform(-6, 6),
                               cy + rng.uniform(-6, 6),
                               rng.uniform(8, 13), rng.randint(4, 7)))
    hub = (50.0, 50.0)
    estaciones = [(50.0, 12.0), (88.0, 50.0), (50.0, 88.0), (12.0, 50.0)]
    dest = []
    while len(dest) < N:
        p = (round(rng.uniform(4, 96), 2), round(rng.uniform(4, 96), 2))
        if _libre(p, polys) and all(math.dist(p, q) > 5 for q in
                                    dest + [hub] + estaciones):
            dest.append(p)
    zonas = []
    for _ in range(5):
        zonas.append({"center": [round(rng.uniform(15, 85), 2),
                                 round(rng.uniform(15, 85), 2)],
                      "radius": round(rng.uniform(12, 20), 2),
                      "level": round(rng.uniform(1, 3), 2)})
    return {
        "name": "inst_N%d" % N,
        "hub": list(hub),
        "destinations": [list(p) for p in dest],
        "stations": [list(p) for p in estaciones],
        "nofly": [[list(v) for v in poly] for poly in polys],
        "risk_zones": zonas,
        "battery": {"capacity": capacidad, "consumption_per_unit": 1.0},
        "wind": [1.0, 0.5],
        "wind_factor": 0.2,
    }


def main(dir_salida):
    os.makedirs(dir_salida, exist_ok=True)
    for N in (10, 15, 20, 25):
        ruta = os.path.join(dir_salida, "inst_N%d.json" % N)
        with open(ruta, "w", encoding="utf-8") as fh:
            json.dump(generar(N, 100 + N), fh, indent=1)
        print("generada", ruta)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
