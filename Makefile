PYTHON ?= python3
INST   ?= data/inst_N10.json
ALGO   ?= all
SEED   ?= 0
TL     ?= 180

# Ejecuta los tres algoritmos sobre una instancia .json:
#   make run INST=data/inst_N15.json [ALGO=bb|geo|sa|all] [SEED=0] [TL=180]
run:
	$(PYTHON) main.py $(INST) --algo $(ALGO) --seed $(SEED) --time-limit $(TL)

# Juego de pruebas (geometria, dominancia, B&B frente a fuerza bruta...)
test:
	$(PYTHON) -m unittest discover -s tests -v

# Regenera las cuatro instancias (N = 10, 15, 20, 25) con semilla fija
instancias:
	$(PYTHON) experiments/generate_instances.py data

# Experimentos completos: 5 replicas, memoria, metricas y graficas
experimentos:
	$(PYTHON) experiments/run_experiments.py --replicas 5 --time-limit $(TL)

# Recalcula metricas y graficas a partir de results/raw
metricas:
	$(PYTHON) experiments/run_experiments.py --solo-metricas

# Frente exacto de N = 15 con la ramificacion y poda sin limite efectivo
# (unos 40 minutos de CPU)
referencia15:
	$(PYTHON) main.py data/inst_N15.json --algo bb --time-limit 6000 --salida results/referencia_N15_bb.json

limpiar:
	rm -rf results __pycache__ */__pycache__

.PHONY: run test instancias experimentos metricas referencia15 limpiar
