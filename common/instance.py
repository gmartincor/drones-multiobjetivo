"""Carga de instancias .json y construccion del grafo dirigido ponderado.

Nodos del grafo de la ruta:
    0           -> hub central
    1..N        -> destinos de entrega
    N+1..N+K    -> estaciones de recarga

Cada arco (u, v) lleva el vector de pesos w = <distancia, riesgo, bateria>
del camino factible mas corto entre ambos puntos en el grafo de
visibilidad, que esquiva los poligonos no-fly mediante los tests de
interseccion de segmentos (Tema 5, 5.5).
"""
import heapq
import json
import math

from common.geometry import (dist, offset_vertices, point_segment_distance,
                             segment_blocked)

MARGEN_VERTICE = 0.6       # separacion de los vertices de rodeo (unidades)
SIMPSON_N = 16             # subintervalos para integrar el riesgo


class Instance:
    def __init__(self, data):
        self.name = data.get("name", "instancia")
        self.hub = tuple(data["hub"])
        self.dest = [tuple(p) for p in data["destinations"]]
        self.stations = [tuple(p) for p in data["stations"]]
        self.nofly = [[tuple(p) for p in poly] for poly in data["nofly"]]
        self.risk_zones = data.get("risk_zones", [])
        bat = data["battery"]
        self.capacity = float(bat["capacity"])
        self.k_cons = float(bat.get("consumption_per_unit", 1.0))
        self.wind = tuple(data.get("wind", [0.0, 0.0]))
        self.beta = float(data.get("wind_factor", 0.0))
        self.N = len(self.dest)
        self.K = len(self.stations)
        self.points = [self.hub] + self.dest + self.stations
        self.M = len(self.points)
        self.station_ids = list(range(self.N + 1, self.M))
        self.charger_ids = [0] + self.station_ids
        self._build()

    # ------------------------------------------------------------------
    # Pesos de un segmento recto
    # ------------------------------------------------------------------
    @staticmethod
    def _density(p, zonas):
        s = 0.0
        for z in zonas:
            d = dist(p, z["center"])
            if d < z["radius"]:
                s += z["level"] * (1.0 - d / z["radius"])
        return s

    def segment_risk(self, a, b):
        """Integral del campo de riesgo a lo largo del segmento (Simpson).
        Las zonas cuya distancia punto-segmento supera su radio no
        contribuyen y se descartan antes de integrar."""
        L = dist(a, b)
        if L == 0.0:
            return 0.0
        cerca = [z for z in self.risk_zones
                 if point_segment_distance(z["center"], a, b) < z["radius"]]
        if not cerca:
            return 0.0
        n = SIMPSON_N
        s = 0.0
        for i in range(n + 1):
            t = i / n
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            w = 1 if i in (0, n) else (4 if i % 2 else 2)
            s += w * self._density(p, cerca)
        return s * L / (3 * n)

    def segment_energy(self, a, b):
        """Consumo de bateria: proporcional a la longitud y corregido por el
        viento (con viento de cara se consume mas). Hace el grafo dirigido."""
        L = dist(a, b)
        if L == 0.0:
            return 0.0
        wn = math.hypot(*self.wind)
        f = 1.0
        if wn > 0:
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            f = 1.0 - self.beta * (ux * self.wind[0] + uy * self.wind[1]) / wn
        return self.k_cons * L * f

    # ------------------------------------------------------------------
    # Grafo de visibilidad y caminos factibles
    # ------------------------------------------------------------------
    def _build(self):
        self.extra = [v for poly in self.nofly
                      for v in offset_vertices(poly, MARGEN_VERTICE)]
        V = self.points + self.extra
        nv = len(V)
        vis = [[] for _ in range(nv)]
        for i in range(nv):
            for j in range(i + 1, nv):
                if not segment_blocked(V[i], V[j], self.nofly):
                    d = dist(V[i], V[j])
                    vis[i].append((j, d))
                    vis[j].append((i, d))
        self.vis_edges = sum(len(a) for a in vis) // 2
        M = self.M
        self.D = [[0.0] * M for _ in range(M)]
        self.R = [[0.0] * M for _ in range(M)]
        self.E = [[0.0] * M for _ in range(M)]
        self.path = {}
        for s in range(M):
            dd, prev = self._dijkstra(vis, s, nv)
            for t in range(M):
                if t == s:
                    continue
                if math.isinf(dd[t]):
                    raise ValueError("Punto %d inalcanzable desde %d" % (t, s))
                camino = [t]
                while camino[-1] != s:
                    camino.append(prev[camino[-1]])
                camino.reverse()
                pts = [V[k] for k in camino]
                self.path[(s, t)] = pts
                self.D[s][t] = dd[t]
                self.R[s][t] = sum(self.segment_risk(pts[k], pts[k + 1])
                                   for k in range(len(pts) - 1))
                self.E[s][t] = sum(self.segment_energy(pts[k], pts[k + 1])
                                   for k in range(len(pts) - 1))
        # energia minima para llegar desde v a algun cargador (hub/estacion)
        self.reach = [0.0 if v in self.charger_ids else
                      min(self.E[v][c] for c in self.charger_ids)
                      for v in range(M)]
        # estaciones ordenadas por desvio para cada par (u, v)
        self.detours = {}
        for u in range(M):
            for v in range(M):
                if u != v:
                    self.detours[(u, v)] = sorted(
                        self.station_ids,
                        key=lambda s: self.D[u][s] + self.D[s][v])

    @staticmethod
    def _dijkstra(adj, s, n):
        dd = [math.inf] * n
        prev = [-1] * n
        dd[s] = 0.0
        heap = [(0.0, s)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dd[u]:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dd[v] - 1e-12:
                    dd[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        return dd, prev


def load(path):
    with open(path, encoding="utf-8") as fh:
        return Instance(json.load(fh))
