"""Enfoque A: ramificacion y poda multiobjetivo (Tema 4).

Arbol de expansion: el nivel k fija el k-esimo destino de la permutacion.
Recorrido en profundidad (LIFO) con los hijos ordenados por cercania
(vecino mas proximo), para alcanzar pronto soluciones completas.

Poda guiada por cotas. En un nodo con destino actual u, coste parcial
(d, r, k), bateria b y conjunto U de destinos pendientes, cada destino de
U y el hub (regreso) deben recibir todavia un arco de entrada, que solo
puede venir de U, de u o de una estacion. Con
    m_X(w) = min { X[x][w] : x en U + {u} + estaciones, x != w }
se obtiene la cota inferior de cualquier hijo v:
    LB_d = d_v + sum_{w en U' + {hub}} m_D(w)      (U' = U - {v})
    LB_r = r_v + sum_{w en U' + {hub}} m_R(w)
    LB_k = k_v + max(0, ceil((sum m_E(w) - b_v) / C))
donde (d_v, r_v, k_v, b_v) es el estado tras el tramo u -> v. Toda solucion
completa de esa rama cumple f >= LB; si algun punto del archivo de Pareto
domina debilmente a LB, la rama no aporta puntos nuevos y se poda.

El archivo se inicializa con las rutas de la heuristica geometrica
(cotas heuristicas iniciales). Si se agota el limite de tiempo, la
busqueda se detiene y el frente devuelto deja de estar garantizado.
"""
import math
import sys
import time

from common.model import advance
from common.pareto import Archive

sys.setrecursionlimit(10000)


def _predecesores(inst, X):
    """Para cada nodo w, lista de (X[x][w], x) ordenada de menor a mayor."""
    n = inst.M
    return [sorted((X[x][w], x) for x in range(n) if x != w)
            for w in range(n)]


def solve(inst, time_limit=60.0, iniciales=None):
    t0 = time.process_time()
    N, C = inst.N, inst.capacity
    D = inst.D
    arch = Archive()
    for f, sol in (iniciales or []):
        arch.add(f, sol)
    pD = _predecesores(inst, inst.D)
    pR = _predecesores(inst, inst.R)
    pE = _predecesores(inst, inst.E)
    estaciones = set(inst.station_ids)
    stats = {"nodos": 0, "podas": 0, "hojas": 0, "completo": True}
    perm = []
    libres = set(range(1, N + 1))

    def minimo(lista, u):
        for c, x in lista:
            if x in libres or x == u or x in estaciones:
                return c
        return 0.0

    def rec(u, b, d, r, k):
        stats["nodos"] += 1
        if (stats["nodos"] & 1023) == 0 and \
                time.process_time() - t0 > time_limit:
            stats["completo"] = False
        if not stats["completo"]:
            return
        if not libres:                                   # cerrar el circuito
            res = advance(inst, u, 0, b)
            if res is not None:
                stats["hojas"] += 1
                arch.add((d + res[0], r + res[1], k + res[2]), perm)
            return
        # cotas de los arcos de entrada pendientes (calculadas una vez)
        mD, mR, mE = {}, {}, {}
        for w in list(libres) + [0]:
            mD[w] = minimo(pD[w], u)
            mR[w] = minimo(pR[w], u)
            mE[w] = minimo(pE[w], u)
        sD, sR, sE = sum(mD.values()), sum(mR.values()), sum(mE.values())
        for v in sorted(libres, key=lambda w: D[u][w]):
            res = advance(inst, u, v, b)
            if res is None:
                continue
            dd, rr, kk, nb, _ = res
            nd, nr, nk = d + dd, r + rr, k + kk
            falta = sE - mE[v] - nb
            lbk = nk + (math.ceil(falta / C - 1e-9) if falta > 0 else 0)
            if arch.covers((nd + sD - mD[v], nr + sR - mR[v], lbk)):
                stats["podas"] += 1
                continue
            libres.remove(v)
            perm.append(v)
            rec(v, nb, nd, nr, nk)
            perm.pop()
            libres.add(v)

    rec(0, C, 0.0, 0.0, 0)
    stats["tiempo_cpu"] = time.process_time() - t0
    return arch, stats
