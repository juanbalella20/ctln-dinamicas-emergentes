# Verificación de la entrega

La entrega fue comprobada desde la raíz del proyecto con:

```bash
PYTHONPATH=. python -m scripts.reproduce_all
PYTHONPATH=. pytest
```

Resultado de las pruebas: `7 passed`.

Archivos numéricos generados:

- `results/paper_results.json`
- `results/single_edge_results.json`

Figuras generadas: `01_grafo_a_matriz.png` a `10_experimento_arista_fases_convergencia.png`.
