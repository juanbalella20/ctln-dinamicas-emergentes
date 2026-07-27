"""Regenera todos los resultados numéricos y las diez figuras de la monografía."""
from __future__ import annotations

import json

from .reproduce_paper_results import run as reproduce_paper_results
from .single_edge_transition import run as reproduce_single_edge_experiment


def run() -> dict:
    paper_results = reproduce_paper_results()
    single_edge_results = reproduce_single_edge_experiment()
    return {
        "paper_results": paper_results,
        "single_edge_results": single_edge_results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
