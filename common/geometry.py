"""Primitivas de geometria computacional 2D (Temas 5 y 7).

Todas las funciones trabajan con puntos como tuplas (x, y).
"""
import math

EPS = 1e-9


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def cross(o, a, b):
    """(a - o) x (b - o). > 0 giro antihorario, < 0 horario, 0 colineales."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def on_segment(p, q, r):
    """True si r, colineal con p-q, cae dentro del segmento p-q."""
    return (min(p[0], q[0]) - EPS <= r[0] <= max(p[0], q[0]) + EPS and
            min(p[1], q[1]) - EPS <= r[1] <= max(p[1], q[1]) + EPS)


def segments_intersect(p1, p2, p3, p4):
    """Interseccion de los segmentos p1p2 y p3p4 (Tema 5, 5.5).

    Hay interseccion si cada segmento cubre la linea del otro, o en el caso
    limite en que un extremo de un segmento cae sobre el otro segmento.
    """
    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    if ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and \
       ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)):
        return True
    if abs(d1) <= EPS and on_segment(p3, p4, p1):
        return True
    if abs(d2) <= EPS and on_segment(p3, p4, p2):
        return True
    if abs(d3) <= EPS and on_segment(p1, p2, p3):
        return True
    if abs(d4) <= EPS and on_segment(p1, p2, p4):
        return True
    return False


def segments_cross_properly(p1, p2, p3, p4):
    """Interseccion propia: cada segmento cubre estrictamente la linea del otro."""
    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    return (((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and
            ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS)))


def point_in_polygon(q, poly):
    """Inclusion de un punto en un poligono por el metodo del rayo
    (Tema 5, 5.7): numero impar de cruces -> dentro. Los puntos del borde
    se consideran dentro."""
    n = len(poly)
    dentro = False
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if abs(cross(a, b, q)) <= EPS and on_segment(a, b, q):
            return True
        if (a[1] > q[1]) != (b[1] > q[1]):
            x = a[0] + (q[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > q[0]:
                dentro = not dentro
    return dentro


def point_segment_distance(q, p0, p1):
    """Distancia punto-segmento (Tema 5, 5.4) mediante la proyeccion
    parametrica t = (q - p0)·v / (v·v), restringida a [0, 1]."""
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    vv = vx * vx + vy * vy
    if vv <= EPS:
        return dist(q, p0)
    t = ((q[0] - p0[0]) * vx + (q[1] - p0[1]) * vy) / vv
    t = max(0.0, min(1.0, t))
    return dist(q, (p0[0] + t * vx, p0[1] + t * vy))


def signed_area(poly):
    """Formula del cordon (shoelace). > 0 si los vertices van en sentido
    antihorario."""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def convex_hull(points):
    """Envolvente convexa (cadena monotona) usando el test de giro.
    Devuelve los indices de los puntos en sentido antihorario."""
    idx = sorted(range(len(points)), key=lambda i: points[i])
    if len(idx) <= 2:
        return idx

    def construir(orden):
        h = []
        for i in orden:
            while len(h) >= 2 and cross(points[h[-2]], points[h[-1]],
                                        points[i]) <= EPS:
                h.pop()
            h.append(i)
        return h

    inferior = construir(idx)
    superior = construir(reversed(idx))
    return inferior[:-1] + superior[:-1]


def offset_vertices(poly, margen):
    """Desplaza cada vertice hacia fuera del poligono a lo largo de la
    bisectriz, para que las rutas puedan rodearlo sin tocarlo."""
    if signed_area(poly) < 0:              # asegura sentido antihorario
        poly = poly[::-1]
    n = len(poly)
    res = []
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        # normales exteriores de las aristas a-b y b-c (antihorario -> derecha)
        e1 = sub(b, a)
        e2 = sub(c, b)
        n1 = (e1[1], -e1[0])
        n2 = (e2[1], -e2[0])
        l1 = math.hypot(*n1) or 1.0
        l2 = math.hypot(*n2) or 1.0
        bx = n1[0] / l1 + n2[0] / l2
        by = n1[1] / l1 + n2[1] / l2
        lb = math.hypot(bx, by) or 1.0
        res.append((b[0] + margen * bx / lb, b[1] + margen * by / lb))
    return res


def segment_blocked(p, q, polygons):
    """True si el segmento p-q atraviesa alguna zona no-fly: corta
    propiamente algun lado o algun punto interior del segmento cae dentro."""
    for poly in polygons:
        n = len(poly)
        for i in range(n):
            if segments_cross_properly(p, q, poly[i], poly[(i + 1) % n]):
                return True
        for t in (0.25, 0.5, 0.75):
            m = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
            if point_in_polygon(m, poly):
                return True
    return False
