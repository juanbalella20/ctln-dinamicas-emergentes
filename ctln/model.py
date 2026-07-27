"""Modelo matemático de una combinatorial threshold-linear network (CTLN)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CTLNParameters:
    """Parámetros globales del modelo CTLN."""

    epsilon: float
    delta: float
    theta: float

    def __post_init__(self) -> None:
        if self.epsilon <= 0.0:
            raise ValueError("epsilon debe ser positivo")
        if self.delta <= 0.0:
            raise ValueError("delta debe ser positivo")
        if self.theta <= 0.0:
            raise ValueError("theta debe ser positivo")

    def is_in_legal_range(self) -> bool:
        """Indica si epsilon < delta/(1+delta), como exige el paper."""

        return self.epsilon < self.delta / (1.0 + self.delta)


def _normalize_edges(directed_edges: Iterable[Iterable[int]]) -> tuple[tuple[int, int], ...]:
    return tuple((int(origin), int(destination)) for origin, destination in directed_edges)


def build_adjacency_matrix(
    number_of_nodes: int,
    directed_edges: Iterable[Iterable[int]],
) -> np.ndarray:
    """Construye A con la convención del paper: A[i,j]=1 si j -> i."""

    if number_of_nodes <= 0:
        raise ValueError("number_of_nodes debe ser positivo")

    edges = _normalize_edges(directed_edges)
    if len(edges) != len(set(edges)):
        raise ValueError("La lista contiene aristas repetidas")

    adjacency_matrix = np.zeros((number_of_nodes, number_of_nodes), dtype=int)
    for origin, destination in edges:
        if not 1 <= origin <= number_of_nodes:
            raise ValueError(f"Nodo de origen fuera de rango: {origin}")
        if not 1 <= destination <= number_of_nodes:
            raise ValueError(f"Nodo de destino fuera de rango: {destination}")
        if origin == destination:
            raise ValueError("Las autoaristas no están permitidas")
        adjacency_matrix[destination - 1, origin - 1] = 1
    return adjacency_matrix


def build_connectivity_matrix(
    number_of_nodes: int,
    directed_edges: Iterable[Iterable[int]],
    parameters: CTLNParameters,
) -> tuple[np.ndarray, np.ndarray]:
    """Traduce un grafo dirigido a la matriz de conectividad CTLN."""

    adjacency_matrix = build_adjacency_matrix(number_of_nodes, directed_edges)
    weak_inhibition = -1.0 + parameters.epsilon
    strong_inhibition = -1.0 - parameters.delta

    connectivity_matrix = np.full(
        (number_of_nodes, number_of_nodes),
        strong_inhibition,
        dtype=float,
    )
    np.fill_diagonal(connectivity_matrix, 0.0)
    connectivity_matrix[adjacency_matrix == 1] = weak_inhibition
    return connectivity_matrix, adjacency_matrix


def ctln_vector_field(
    time: float,
    activity: np.ndarray,
    connectivity_matrix: np.ndarray,
    external_input: np.ndarray,
) -> np.ndarray:
    """Evalúa x' = -x + [Wx + b]_+. El argumento time es requerido por solve_ivp."""

    del time
    total_input = connectivity_matrix @ activity + external_input
    rectified_input = np.maximum(total_input, 0.0)
    return -activity + rectified_input
