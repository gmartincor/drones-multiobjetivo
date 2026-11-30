"""Dominancia de Pareto, archivo no dominado y metricas de calidad.

Todos los objetivos se minimizan (Tema 5).
"""
import math


def dominates(x, y):
    """x domina a y si f_i(x) <= f_i(y) para todo i y f_j(x) < f_j(y)
    para algun j (Tema 5, Entrenamiento 1)."""
    menor = False
    for a, b in zip(x, y):
        if a > b:
            return False
        if a < b:
            menor = True
    return menor


def weakly_dominates(x, y):
    return all(a <= b for a, b in zip(x, y))


class Archive:
    """Archivo de soluciones no dominadas: guarda (objetivos, solucion)."""

    def __init__(self):
        self.items = []

    def add(self, f, sol):
        """Inserta si no esta debilmente dominado. Devuelve True si entra."""
        for g, _ in self.items:
            if weakly_dominates(g, f):
                return False
        self.items = [(g, s) for g, s in self.items if not dominates(f, g)]
        self.items.append((tuple(f), list(sol)))
        return True

    def covers(self, lb):
        """True si algun punto del archivo domina debilmente al vector lb."""
        for g, _ in self.items:
            if g[0] <= lb[0] and g[1] <= lb[1] and g[2] <= lb[2]:
                return True
        return False

    def objectives(self):
        return [g for g, _ in self.items]

    def __len__(self):
        return len(self.items)


def non_dominated_sort(points):
    """Fase de dominancia de NSGA-II: clasifica en frentes F0, F1, ...
    Devuelve una lista de listas de indices."""
    n = len(points)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    frentes = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(points[p], points[q]):
                S[p].append(q)
            elif dominates(points[q], points[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            frentes[0].append(p)
    i = 0
    while frentes[i]:
        sig = []
        for p in frentes[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    sig.append(q)
        i += 1
        frentes.append(sig)
    return frentes[:-1]


def normalizer(fronts):
    """Limites (ideal, nadir) comunes a varios frentes, para normalizar."""
    pts = [p for f in fronts for p in f]
    m = len(pts[0])
    lo = [min(p[i] for p in pts) for i in range(m)]
    hi = [max(p[i] for p in pts) for i in range(m)]
    rng = [(hi[i] - lo[i]) if hi[i] > lo[i] else 1.0 for i in range(m)]

    def norm(p):
        return tuple((p[i] - lo[i]) / rng[i] for i in range(m))
    return norm


def _hv2d(pts, ref):
    """Area dominada en 2D (minimizacion) respecto al punto ref."""
    pts = sorted(p for p in pts if p[0] < ref[0] and p[1] < ref[1])
    area, mejor_y = 0.0, ref[1]
    for x, y in pts:
        if y < mejor_y:
            area += (ref[0] - x) * (mejor_y - y)
            mejor_y = y
    return area


def hypervolume3d(pts, ref):
    """Hipervolumen en 3D por cortes sobre el tercer objetivo: el volumen
    es la suma de areas 2D dominadas por los puntos con f3 <= corte,
    multiplicadas por el grosor de cada corte."""
    pts = [p for p in pts if all(p[i] < ref[i] for i in range(3))]
    if not pts:
        return 0.0
    zs = sorted(set(p[2] for p in pts)) + [ref[2]]
    vol = 0.0
    for i in range(len(zs) - 1):
        capa = [(p[0], p[1]) for p in pts if p[2] <= zs[i]]
        vol += _hv2d(capa, ref[:2]) * (zs[i + 1] - zs[i])
    return vol


def diversity(pts):
    """Distancia euclidea media entre todos los pares de soluciones."""
    n = len(pts)
    if n < 2:
        return 0.0
    s = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            s += math.dist(pts[i], pts[j])
    return s / (n * (n - 1) / 2)
