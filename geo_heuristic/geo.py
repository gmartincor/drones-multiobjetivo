"""Enfoque B: heuristica geometrica.

1. Los arcos factibles proceden del grafo de visibilidad (tests de
   interseccion de segmentos e inclusion punto-poligono), construido en
   common/instance.py.
2. Para cada vector de pesos lambda se construyen dos rutas:
     a) Insercion mas barata partiendo de la envolvente convexa de los
        puntos (hub + destinos), calculada con el test de giro.
     b) Vecino mas proximo (Tema 6, Entrenamiento 4).
   El coste escalar de un arco es c = l1*D/sD + l2*R/sR + l3*E/sE
   (formula ponderada, Tema 5, Entrenamiento 2).
3. Eliminacion de cruces: si dos tramos rectos de la ruta se cortan
   (test de interseccion de segmentos) se invierte el tramo intermedio
   cuando ello reduce el coste escalar (en el plano, una ruta con cruces
   siempre se puede acortar).
4. Las rutas se evaluan con el modelo de bateria y se filtran con el
   criterio de dominancia de Pareto.

Coste: O(|Lambda| * N^3) por la insercion mas barata.
"""
import time

from common.geometry import convex_hull, segments_cross_properly
from common.model import evaluate
from common.pareto import Archive


def weight_grid(paso=0.1):
    """Vectores (l1, l2, l3) del simplex con l1 + l2 + l3 = 1."""
    m = int(round(1 / paso))
    return [(i * paso, j * paso, (m - i - j) * paso)
            for i in range(m + 1) for j in range(m + 1 - i)]


def _escalas(inst):
    n = inst.N + 1
    tot = n * (n - 1)
    sD = sum(inst.D[i][j] for i in range(n) for j in range(n) if i != j) / tot
    sR = sum(inst.R[i][j] for i in range(n) for j in range(n) if i != j) / tot
    sE = sum(inst.E[i][j] for i in range(n) for j in range(n) if i != j) / tot
    return sD or 1.0, sR or 1.0, sE or 1.0


def _coste(inst, lam, esc):
    n = inst.N + 1
    l1, l2, l3 = lam
    sD, sR, sE = esc
    return [[l1 * inst.D[i][j] / sD + l2 * inst.R[i][j] / sR +
             l3 * inst.E[i][j] / sE for j in range(n)] for i in range(n)]


def hull_insertion(inst, c):
    """Insercion mas barata desde la envolvente convexa (arcos dirigidos)."""
    pts = [inst.hub] + inst.dest
    tour = convex_hull(pts)
    if 0 not in tour:                     # el hub se inserta el primero
        resto = [0] + [i for i in range(1, inst.N + 1) if i not in tour]
    else:
        resto = [i for i in range(1, inst.N + 1) if i not in tour]
    while resto:
        mejor = None
        for k in resto:
            for p in range(len(tour)):
                i, j = tour[p], tour[(p + 1) % len(tour)]
                delta = c[i][k] + c[k][j] - c[i][j]
                if mejor is None or delta < mejor[0]:
                    mejor = (delta, k, p + 1)
        _, k, pos = mejor
        tour.insert(pos, k)
        resto.remove(k)
    h = tour.index(0)
    return tour[h + 1:] + tour[:h]        # permutacion que empieza tras el hub


def nearest_neighbour(inst, c):
    u, libres, perm = 0, set(range(1, inst.N + 1)), []
    while libres:
        v = min(libres, key=lambda w: c[u][w])
        perm.append(v)
        libres.remove(v)
        u = v
    return perm


def uncross(inst, perm, c, max_pasadas=20):
    """Elimina cruces entre tramos de la ruta (0, perm..., 0)."""
    P = inst.points
    t = [0] + list(perm) + [0]
    n = len(t)
    for _ in range(max_pasadas):
        cambio = False
        for i in range(n - 3):
            for j in range(i + 2, n - 1):
                a, b, x, y = t[i], t[i + 1], t[j], t[j + 1]
                if not segments_cross_properly(P[a], P[b], P[x], P[y]):
                    continue
                nuevo = t[:i + 1] + t[i + 1:j + 1][::-1] + t[j + 1:]
                antes = sum(c[t[k]][t[k + 1]] for k in range(i, j + 1))
                despues = sum(c[nuevo[k]][nuevo[k + 1]]
                              for k in range(i, j + 1))
                if despues < antes - 1e-12:
                    t, cambio = nuevo, True
        if not cambio:
            break
    return t[1:-1]


def solve(inst, paso=0.1):
    t0 = time.process_time()
    arch = Archive()
    esc = _escalas(inst)
    rutas = 0
    for lam in weight_grid(paso):
        c = _coste(inst, lam, esc)
        for constructor in (hull_insertion, nearest_neighbour):
            perm = uncross(inst, constructor(inst, c), c)
            rutas += 1
            f = evaluate(inst, perm)
            if f is not None:
                arch.add(f, perm)
    return arch, {"tiempo_cpu": time.process_time() - t0, "rutas": rutas}
