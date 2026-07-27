"""Integración numérica de experimentos CTLN."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .config import ExperimentConfiguration, SolverConfiguration
from .model import CTLNParameters, build_connectivity_matrix, ctln_vector_field


@dataclass(frozen=True)
class SimulationResult:
    times: np.ndarray
    activities: np.ndarray
    asymptotic_times: np.ndarray
    asymptotic_activities: np.ndarray
    connectivity_matrix: np.ndarray
    adjacency_matrix: np.ndarray
    transient_end_time: float


def _evaluation_times(end_time: float, step: float) -> np.ndarray:
    number_of_steps = int(round(end_time / step))
    times = np.linspace(0.0, end_time, number_of_steps + 1)
    if not np.isclose(times[-1], end_time):
        raise RuntimeError("No se pudo construir una grilla temporal consistente")
    return times


def simulate_experiment(
    experiment: ExperimentConfiguration,
    initial_state_label: str,
    parameters: CTLNParameters,
    solver: SolverConfiguration,
) -> SimulationResult:
    """Integra un experimento configurado y separa el régimen asintótico."""

    try:
        initial_state = np.asarray(
            experiment.initial_states[initial_state_label],
            dtype=float,
        )
    except KeyError as exc:
        available = ", ".join(experiment.initial_states)
        raise KeyError(
            f"Condición inicial {initial_state_label!r} inexistente. "
            f"Disponibles: {available}"
        ) from exc

    connectivity_matrix, adjacency_matrix = build_connectivity_matrix(
        experiment.number_of_nodes,
        experiment.directed_edges,
        parameters,
    )
    external_input = np.full(experiment.number_of_nodes, parameters.theta)
    evaluation_times = _evaluation_times(
        experiment.simulation_end_time,
        solver.evaluation_step,
    )

    solution = solve_ivp(
        ctln_vector_field,
        (0.0, experiment.simulation_end_time),
        initial_state,
        t_eval=evaluation_times,
        args=(connectivity_matrix, external_input),
        method=solver.method,
        rtol=solver.relative_tolerance,
        atol=solver.absolute_tolerance,
        max_step=solver.maximum_step,
    )
    if not solution.success:
        raise RuntimeError(f"La integración numérica falló: {solution.message}")

    activities = np.maximum(solution.y, 0.0)
    asymptotic_mask = solution.t >= experiment.transient_end_time
    return SimulationResult(
        times=solution.t,
        activities=activities,
        asymptotic_times=solution.t[asymptotic_mask],
        asymptotic_activities=activities[:, asymptotic_mask],
        connectivity_matrix=connectivity_matrix,
        adjacency_matrix=adjacency_matrix,
        transient_end_time=experiment.transient_end_time,
    )
