"""Juego de pruebas: geometria, dominancia, modelo y algoritmos.

Ejecutar con:  python3 -m unittest discover -s tests -v
"""
import itertools
import os
import random
import sys
import unittest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "experiments"))

from common import geometry as g                                # noqa: E402
from common.instance import Instance                            # noqa: E402
from common.model import evaluate, is_valid_route               # noqa: E402
from common.pareto import (Archive, dominates, hypervolume3d,   # noqa: E402
                           non_dominated_sort)
from exact_bb import bb                                         # noqa: E402
from generate_instances import generar                          # noqa: E402
from geo_heuristic import geo                                   # noqa: E402
from metaheuristic import sa                                    # noqa: E402


class TestGeometria(unittest.TestCase):
    def test_interseccion_entrenamiento(self):
        # Tema 7, Entrenamiento 2: AB=(0,0)-(4,4) y CD=(0,4)-(4,0) se cortan
        self.assertTrue(g.segments_intersect((0, 0), (4, 4), (0, 4), (4, 0)))
        self.assertFalse(g.segments_intersect((0, 0), (1, 1), (3, 0), (4, -1)))

    def test_caso_limite_colineal(self):
        self.assertTrue(g.segments_intersect((0, 0), (2, 0), (1, 0), (3, 0)))
        self.assertFalse(g.segments_cross_properly((0, 0), (2, 0),
                                                   (1, 0), (3, 0)))

    def test_punto_en_poligono(self):
        cuadrado = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(g.point_in_polygon((2, 2), cuadrado))   # Entrenam. 4
        self.assertFalse(g.point_in_polygon((5, 2), cuadrado))
        self.assertTrue(g.point_in_polygon((4, 2), cuadrado))   # borde

    def test_area_y_giro(self):
        cuadrado = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertAlmostEqual(g.signed_area(cuadrado), 16.0)   # antihorario
        self.assertAlmostEqual(g.signed_area(cuadrado[::-1]), -16.0)

    def test_distancia_punto_segmento(self):
        self.assertAlmostEqual(g.point_segment_distance((2, 3), (0, 0),
                                                        (4, 0)), 3.0)
        self.assertAlmostEqual(g.point_segment_distance((7, 4), (0, 0),
                                                        (4, 0)), 5.0)

    def test_envolvente(self):
        pts = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (1, 3)]
        self.assertEqual(sorted(g.convex_hull(pts)), [0, 1, 2, 3])


class TestPareto(unittest.TestCase):
    def test_entrenamiento_dominancia(self):
        # Tema 5, Entrenamiento 1: frente {B, C, D, E}; A dominada por D
        sol = {"A": (4, 5), "B": (5, 2), "C": (3, 6), "D": (4, 4),
               "E": (2, 7)}
        nombres = list(sol)
        f0 = non_dominated_sort([sol[n] for n in nombres])[0]
        self.assertEqual(sorted(nombres[i] for i in f0),
                         ["B", "C", "D", "E"])
        self.assertTrue(dominates(sol["D"], sol["A"]))

    def test_archivo(self):
        a = Archive()
        a.add((2, 2, 1), [1])
        self.assertFalse(a.add((3, 3, 1), [2]))      # dominada
        self.assertTrue(a.add((1, 3, 1), [3]))
        self.assertTrue(a.add((1, 1, 1), [4]))       # domina a todas
        self.assertEqual(a.objectives(), [(1, 1, 1)])

    def test_hipervolumen(self):
        self.assertAlmostEqual(hypervolume3d([(0, 0, 0)], (1, 1, 1)), 1.0)
        hv = hypervolume3d([(0.5, 0, 0), (0, 0.5, 0)], (1, 1, 1))
        self.assertAlmostEqual(hv, 0.75)


class TestAlgoritmos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst = Instance(generar(7, 7))

    def frente_fuerza_bruta(self):
        a = Archive()
        for p in itertools.permutations(range(1, self.inst.N + 1)):
            f = evaluate(self.inst, list(p))
            if f is not None:
                a.add(f, list(p))
        return sorted(a.objectives())

    def test_bb_igual_a_fuerza_bruta(self):
        exacto = self.frente_fuerza_bruta()
        arch, st = bb.solve(self.inst, time_limit=60)
        self.assertTrue(st["completo"])
        self.assertEqual(len(exacto), len(arch))
        for x, y in zip(exacto, sorted(arch.objectives())):
            for i in range(3):
                self.assertAlmostEqual(x[i], y[i], places=6)

    def test_heuristicas_factibles_y_no_dominan_al_exacto(self):
        exacto, _ = bb.solve(self.inst, time_limit=60)
        for arch in (geo.solve(self.inst)[0], sa.solve(self.inst, seed=3)[0]):
            for f, perm in arch.items:
                self.assertTrue(is_valid_route(self.inst, perm))
                self.assertEqual(evaluate(self.inst, perm), f)
                for e in exacto.objectives():
                    self.assertFalse(dominates(f, e))

    def test_rutas_esquivan_no_fly(self):
        inst = self.inst
        for (u, v), pts in inst.path.items():
            for k in range(len(pts) - 1):
                self.assertFalse(g.segment_blocked(pts[k], pts[k + 1],
                                                   inst.nofly))

    def test_sa_reproducible(self):
        a = sa.solve(self.inst, seed=11)[0].objectives()
        b = sa.solve(self.inst, seed=11)[0].objectives()
        self.assertEqual(sorted(a), sorted(b))

    def test_bateria_nunca_negativa(self):
        rng = random.Random(1)
        perm = list(range(1, self.inst.N + 1))
        for _ in range(50):
            rng.shuffle(perm)
            f = evaluate(self.inst, perm)
            if f is None:
                continue
            _, sec = evaluate(self.inst, perm, detalle=True)
            b = self.inst.capacity
            for u, v in zip(sec, sec[1:]):
                if u in self.inst.station_ids:
                    b = self.inst.capacity
                b -= self.inst.E[u][v]
                self.assertGreaterEqual(b, -1e-6)


if __name__ == "__main__":
    unittest.main()
