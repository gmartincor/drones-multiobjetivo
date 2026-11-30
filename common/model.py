"""Modelo de la ruta: circuito hamiltoniano hub -> destinos -> hub.

Una solucion es una permutacion de los destinos 1..N. Su evaluacion
recorre los tramos y aplica la politica de recarga del modelo:

  * El dron parte del hub con la bateria llena (capacidad C).
  * Va directo de u a v si, tras llegar a v, aun le queda energia para
    alcanzar algun cargador (hub o estacion): b - E[u][v] >= reach[v].
  * Si no, se desvia por la estacion s de menor desvio que sea alcanzable
    (E[u][s] <= b) y desde la que, con la bateria llena, pueda llegar a v
    cumpliendo la misma reserva. Cada desvio cuenta como una recarga.
  * Si ninguna estacion sirve, la ruta es infactible.

Objetivos (a minimizar): f1 distancia total, f2 riesgo acumulado,
f3 numero de recargas.
"""

INFACTIBLE = None


def advance(inst, u, v, b):
    """Tramo u -> v con bateria b. Devuelve (dist, riesgo, recargas,
    bateria_final, estacion_o_None) o None si es infactible."""
    E = inst.E
    if b - E[u][v] >= inst.reach[v] - 1e-9:
        return inst.D[u][v], inst.R[u][v], 0, b - E[u][v], None
    C = inst.capacity
    for s in inst.detours[(u, v)]:
        if E[u][s] <= b + 1e-9 and C - E[s][v] >= inst.reach[v] - 1e-9:
            return (inst.D[u][s] + inst.D[s][v],
                    inst.R[u][s] + inst.R[s][v],
                    1, C - E[s][v], s)
    return INFACTIBLE


def evaluate(inst, perm, detalle=False):
    """Evalua una permutacion de destinos. Devuelve (f1, f2, f3) o None.
    Con detalle=True devuelve tambien la secuencia de nodos visitados
    (incluidas las estaciones de recarga)."""
    u, b = 0, inst.capacity
    d = r = 0.0
    k = 0
    secuencia = [0]
    for v in list(perm) + [0]:
        res = advance(inst, u, v, b)
        if res is None:
            return None
        dd, rr, kk, b, s = res
        d += dd
        r += rr
        k += kk
        if detalle and s is not None:
            secuencia.append(s)
        secuencia.append(v)
        u = v
    if detalle:
        return (d, r, k), secuencia
    return (d, r, k)


def is_valid_route(inst, perm):
    """Circuito hamiltoniano: visita cada destino exactamente una vez."""
    return sorted(perm) == list(range(1, inst.N + 1))
