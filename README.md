# Actividad 2 - Planificación multiobjetivo de rutas de drones

Planificación de un circuito hamiltoniano hub → destinos → hub para un dron
de reparto en un mapa urbano con zonas no-fly (polígonos), zonas sensibles de
riesgo y estaciones de recarga. Se minimizan simultáneamente:

1. la **distancia** total,
2. el **riesgo** acumulado sobre zonas sensibles,
3. el número de **paradas de recarga**.

## Estructura

| Carpeta / fichero | Contenido |
|---|---|
| `common/` | Geometría (intersección de segmentos, punto en polígono, envolvente convexa), grafo de visibilidad, modelo de batería y utilidades de Pareto (dominancia, ordenación no dominada de NSGA-II, hipervolumen, diversidad). |
| `exact_bb/` | **A. Ramificación y poda** multiobjetivo con cotas inferiores por arcos de entrada y archivo de Pareto. |
| `geo_heuristic/` | **B. Heurística geométrica**: inserción desde la envolvente convexa y vecino más próximo con pesos, eliminación de cruces por intersección de segmentos. |
| `metaheuristic/` | **C. Recocido simulado** multiobjetivo con reinicios aleatorios y archivo de Pareto. |
| `data/` | Dataset: instancias `inst_N10.json`, `inst_N15.json`, `inst_N20.json`, `inst_N25.json`. |
| `experiments/` | Generador de instancias y script de experimentos (métricas y gráficas). |
| `results/` | Resultados de los experimentos: `resumen.csv`, `frentes.csv`, `raw/` y figuras. |
| `tests/` | Juego de pruebas (`unittest`). |
| `main.py` | Punto de entrada: ejecuta los algoritmos sobre una instancia `.json`. |

## Requisitos

- Python 3.8 o superior (probado con 3.13). Sin dependencias para los algoritmos.
- `make`.
- Opcional: `matplotlib` para las gráficas (`pip install matplotlib`).

## Ejecución

```
make run INST=data/inst_N15.json            # los tres algoritmos
make run INST=data/inst_N25.json ALGO=sa SEED=3
make test                                   # pruebas
make experimentos                           # 5 réplicas, métricas y gráficas
make referencia15                           # frente exacto de N = 15 (~40 min)
```

Equivalente sin `make`: `python3 main.py data/inst_N15.json --algo all`.
El limite de tiempo del B&B se cambia con `TL=...` (por defecto 180 s de CPU).

## Formato de instancia (.json)

```json
{
  "name": "inst_N10",
  "hub": [50, 50],
  "destinations": [[x, y], ...],
  "stations": [[x, y], ...],
  "nofly": [[[x, y], [x, y], ...], ...],
  "risk_zones": [{"center": [x, y], "radius": r, "level": l}, ...],
  "battery": {"capacity": 170, "consumption_per_unit": 1.0},
  "wind": [1.0, 0.5],
  "wind_factor": 0.2
}
```

Cada arco del grafo dirigido lleva el vector de pesos
w = ⟨distancia, riesgo, consumo de batería⟩ del camino factible más corto en
el grafo de visibilidad (que rodea los polígonos no-fly). El viento hace que el
consumo dependa del sentido del tramo.

## Resultados incluidos

- `results/resumen.csv`: tiempo medio (5 réplicas), memoria pico, tamaño del
  frente, hipervolumen relativo, diversidad y cobertura por algoritmo e instancia.
- `results/frentes.csv`: frentes de Pareto (réplica 0) de cada algoritmo.
- `results/referencia_N15_bb.json`: frente exacto de N = 15 (69 puntos).

Las ejecuciones individuales (`results/raw/`) y las figuras se regeneran con
`make experimentos`.
