"""Herramientas de análisis para resultados CTLN."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .model import CTLNParameters
from .simulation import SimulationResult


def clique_fixed_point(
    clique_nodes: tuple[int, ...] | list[int],
    total_number_of_nodes: int,
    parameters: CTLNParameters,
) -> np.ndarray:
    """Calcula el equilibrio uniforme soportado por una clique target-free."""

    nodes = tuple(int(node) for node in clique_nodes)
    if not nodes:
        raise ValueError("La clique no puede ser vacía")
    if len(nodes) != len(set(nodes)):
        raise ValueError("La clique contiene nodos repetidos")
    if any(node < 1 or node > total_number_of_nodes for node in nodes):
        raise ValueError("La clique contiene nodos fuera de rango")

    activity_level = parameters.theta / (
        parameters.epsilon + (1.0 - parameters.epsilon) * len(nodes)
    )
    fixed_point = np.zeros(total_number_of_nodes, dtype=float)
    fixed_point[np.asarray(nodes) - 1] = activity_level
    return fixed_point


def clique_support_eigenvalues(
    clique_size: int,
    parameters: CTLNParameters,
) -> np.ndarray:
    """Autovalores de -I+W restringida al soporte de una clique."""

    if clique_size <= 0:
        raise ValueError("clique_size debe ser positivo")
    weak_inhibition = -1.0 + parameters.epsilon
    jacobian = np.full((clique_size, clique_size), weak_inhibition, dtype=float)
    np.fill_diagonal(jacobian, -1.0)
    return np.sort(np.linalg.eigvals(jacobian).real)


def absolute_final_error(
    result: SimulationResult,
    theoretical_state: np.ndarray,
) -> np.ndarray:
    theoretical_state = np.asarray(theoretical_state, dtype=float)
    if theoretical_state.shape != (result.activities.shape[0],):
        raise ValueError("El estado teórico tiene dimensión incompatible")
    return np.abs(result.activities[:, -1] - theoretical_state)


def classify_asymptotic_behavior(
    result: SimulationResult,
    stationarity_tolerance: float = 1e-5,
) -> str:
    """Distingue punto fijo de dinámica no estacionaria en el tramo asintótico."""

    if stationarity_tolerance <= 0.0:
        raise ValueError("stationarity_tolerance debe ser positiva")
    data = result.asymptotic_activities
    if data.shape[1] < 2:
        raise ValueError("No hay suficientes muestras asintóticas")

    tail_length = min(data.shape[1], max(200, data.shape[1] // 5))
    tail = data[:, -tail_length:]
    peak_to_peak = np.ptp(tail, axis=1)
    final_speed = np.linalg.norm(np.diff(tail[:, -20:], axis=1), axis=0).max()
    if float(np.max(peak_to_peak)) <= stationarity_tolerance and final_speed <= stationarity_tolerance:
        return "punto_fijo"
    return "dinamica_no_estacionaria"


def extract_peak_order(
    result: SimulationResult,
    minimum_peak_height: float,
    minimum_peak_separation_time: float,
    maximum_number_of_peaks: int,
) -> list[int]:
    """Ordena cronológicamente los máximos locales de todas las neuronas."""

    if maximum_number_of_peaks <= 0:
        return []
    if len(result.asymptotic_times) < 2:
        return []
    time_step = float(np.median(np.diff(result.asymptotic_times)))
    minimum_distance = max(1, int(round(minimum_peak_separation_time / time_step)))

    detected: list[tuple[float, int]] = []
    for node_index, activity in enumerate(result.asymptotic_activities):
        peak_indices, _ = find_peaks(
            activity,
            height=minimum_peak_height,
            distance=minimum_distance,
        )
        detected.extend(
            (float(result.asymptotic_times[index]), node_index + 1)
            for index in peak_indices
        )
    detected.sort(key=lambda item: item[0])
    return [node for _, node in detected[:maximum_number_of_peaks]]


def estimate_cycle_period(
    result: SimulationResult,
    node_number: int = 1,
    minimum_peak_height: float = 0.25,
    minimum_peak_separation_time: float = 2.0,
) -> float:
    """Estima el período medio usando máximos consecutivos de un mismo nodo."""

    node_index = node_number - 1
    if not 0 <= node_index < result.activities.shape[0]:
        raise ValueError("node_number fuera de rango")
    time_step = float(np.median(np.diff(result.asymptotic_times)))
    minimum_distance = max(1, int(round(minimum_peak_separation_time / time_step)))
    peak_indices, _ = find_peaks(
        result.asymptotic_activities[node_index],
        height=minimum_peak_height,
        distance=minimum_distance,
    )
    if len(peak_indices) < 2:
        raise ValueError("No se detectaron suficientes máximos para estimar el período")
    peak_times = result.asymptotic_times[peak_indices]
    return float(np.mean(np.diff(peak_times)))
