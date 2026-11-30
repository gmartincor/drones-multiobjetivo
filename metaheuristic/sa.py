"""Enfoque C: recocido simulado multiobjetivo con archivo de Pareto (Tema 8).

* Reinicio aleatorio (random restart): R reinicios; en cada uno se fija
  un vector de pesos lambda (los 6 primeros cubren los extremos y las
  parejas de objetivos; el resto se sortea en el simplex) y se parte de
  una permutacion inicial aleatoria. La permutacion se vuelve a sortear hasta que es factible
  (estrategia de tipo Las Vegas: el resultado siempre es correcto, el
  numero de intentos es aleatorio).
* Vecindario: inversion de un tramo (2-opt) o reubicacion de un destino.
* Aceptacion: para minimizar g = sum lambda_i f_i / s_i se acepta S' con
  probabilidad p = exp(-(g(S') - g(S)) / T); si mejora, p >= 1.
* Enfriamiento geometrico T <- alpha * T desde T0 hasta T0 * 1e-3.
* Cada vecino factible evaluado se ofrece al archivo de Pareto, que
  conserva solo las soluciones no dominadas en (f1, f2, f3).
"""
import math
import random
import time

from common.model import evaluate
from common.pareto import Archive


# Los primeros reinicios priorizan cada objetivo y cada pareja de objetivos,
# para que el archivo incluya los extremos del frente; el resto es aleatorio.
PESOS_FIJOS = [(0.9, 0.05, 0.05), (0.05, 0.9, 0.05), (0.05, 0.05, 0.9),
               (0.45, 0.45, 0.1), (0.45, 0.1, 0.45), (0.1, 0.45, 0.45)]


def _escalas(inst, rng, muestras=30):
    vals = []
    base = list(range(1, inst.N + 1))
    while len(vals) < muestras:
        rng.shuffle(base)
        f = evaluate(inst, base)
        if f is not None:
            vals.append(f)
    m = [sum(v[i] for v in vals) / len(vals) for i in range(3)]
    return [x if x > 0 else 1.0 for x in m]


def _vecino(perm, rng):
    n = len(perm)
    p = perm[:]
    i, j = sorted(rng.sample(range(n), 2))
    if rng.random() < 0.5:
        p[i:j + 1] = reversed(p[i:j + 1])        # 2-opt
    else:
        v = p.pop(i)                             # reubicacion
        p.insert(j, v)
    return p


def solve(inst, seed=0, reinicios=20, iteraciones=None, aceptacion0=0.5):
    """iteraciones por reinicio: por defecto 300 * N."""
    t0 = time.process_time()
    if iteraciones is None:
        iteraciones = 300 * inst.N
    rng = random.Random(seed)
    esc = _escalas(inst, rng)
    arch = Archive()
    evals = 0
    for rep in range(reinicios):
        if rep < len(PESOS_FIJOS):               # cubre los extremos del frente
            lam = PESOS_FIJOS[rep]
        else:                                    # pesos aleatorios en el simplex
            a, b = sorted((rng.random(), rng.random()))
            lam = (a, b - a, 1 - b)

        def g(f):
            return sum(lam[i] * f[i] / esc[i] for i in range(3))

        perm = list(range(1, inst.N + 1))
        f = None
        while f is None:                         # Las Vegas
            rng.shuffle(perm)
            f = evaluate(inst, perm)
            evals += 1
        arch.add(f, perm)
        # temperatura inicial: un empeoramiento medio se acepta con p = 0.5
        deltas = []
        for _ in range(20):
            fv = evaluate(inst, _vecino(perm, rng))
            evals += 1
            if fv is not None and g(fv) > g(f):
                deltas.append(g(fv) - g(f))
        T = (sum(deltas) / len(deltas) if deltas else 0.1) / \
            -math.log(aceptacion0)
        alpha = (1e-3) ** (1.0 / iteraciones)
        actual, gf = perm, g(f)
        for _ in range(iteraciones):
            cand = _vecino(actual, rng)
            fc = evaluate(inst, cand)
            evals += 1
            if fc is not None:
                arch.add(fc, cand)
                gc = g(fc)
                if gc <= gf or rng.random() < math.exp(-(gc - gf) / T):
                    actual, gf = cand, gc
            T *= alpha
    return arch, {"tiempo_cpu": time.process_time() - t0, "evaluaciones": evals}
