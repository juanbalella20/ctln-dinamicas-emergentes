# CTLN - Dinámicas emergentes

Código y datos de la monografía **“Diversidad de dinámicas emergentes en redes threshold-linear competitivas”**, realizada para Modelos y Simulación (FIUBA).

El proyecto estudia el artículo:

> K. Morrison, A. Degeratu, V. Itskov y C. Curto, *Diversity of Emergent Dynamics in Competitive Threshold-Linear Networks*, SIAM Journal on Applied Dynamical Systems 23(1), 855-884, 2024.

## Resultados incluidos

- Construcción de una CTLN desde un grafo dirigido.
- Ciclo límite en el ciclo dirigido de tres nodos.
- Punto fijo estable asociado a una clique `target-free`.
- Cuatro redes con el mismo perfil de grados y atractores diferentes.
- Experimento propio: agregar la arista `2 -> 1` transforma el ciclo límite en el punto fijo `(4/7, 4/7, 0)`.
- Pruebas automáticas de matrices, punto fijo, autovalores, período y cambio de atractor.

## Estructura

```text
ctln-dinamicas-emergentes/
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-lock.txt
├── configs/
│   └── experiments.json
├── ctln/
│   ├── __init__.py
│   ├── analysis.py
│   ├── config.py
│   ├── model.py
│   ├── plotting.py
│   └── simulation.py
├── scripts/
│   ├── __init__.py
│   ├── reproduce_all.py
│   ├── reproduce_paper_results.py
│   └── single_edge_transition.py
├── tests/
│   ├── test_analysis.py
│   ├── test_model.py
│   ├── test_reproducibility.py
│   └── test_single_edge_experiment.py
├── results/
│   ├── paper_results.json
│   ├── single_edge_results.json
│   └── figures/
└── docs/
    └── Monografia_CTLN_Juan_Balella.pdf
```

## Instalación

### Linux o macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

## Reproducir todo

Desde la raíz del proyecto:

```bash
python -m scripts.reproduce_all
```

Esto regenera:

- `results/paper_results.json`
- `results/single_edge_results.json`
- las diez figuras en `results/figures/`

## Ejecutar las pruebas

```bash
pytest
```

La versión entregada fue verificada con Python 3.13.5 y las versiones fijadas en `requirements-lock.txt`. El resultado esperado es:

```text
7 passed
```

## Resultados numéricos principales

- Parámetros: `epsilon = 0.25`, `delta = 0.5`, `theta = 1`.
- Orden cíclico detectado: `2, 3, 1, 2, 3, 1, ...`, equivalente al ciclo `1 -> 2 -> 3 -> 1`.
- Período estimado: aproximadamente `11.244` unidades de tiempo.
- Punto fijo teórico de la clique `{1,2}`: `(4/7, 4/7, 0)`.
- Autovalores del soporte: `-1.75` y `-0.25`.
- Las cuatro condiciones iniciales de la red modificada convergen al mismo punto fijo.

## Repositorio público

https://github.com/juanbalella20/ctln-dinamicas-emergentes
