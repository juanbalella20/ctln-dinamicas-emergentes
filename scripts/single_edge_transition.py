"""Experimento propio: una arista cambia un ciclo limite por un punto fijo."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ctln import (
    absolute_final_error,
    classify_asymptotic_behavior,
    clique_fixed_point,
    clique_support_eigenvalues,
    load_project_configuration,
    simulate_experiment,
)
from ctln.plotting import draw_directed_graph, save_figure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGURATION_PATH = PROJECT_ROOT / "configs" / "experiments.json"
FIGURES_DIRECTORY = PROJECT_ROOT / "results" / "figures"
RESULTS_DIRECTORY = PROJECT_ROOT / "results"
THREE_NODE_POSITIONS = {1: (0.0, 1.0), 2: (0.9, -0.5), 3: (-0.9, -0.5)}
STATIONARITY_TOLERANCE = 1e-5
CLIQUE_NODES = (1, 2)


def _simulate_all_initial_states(configuration, experiment_name):
    experiment = configuration.experiments[experiment_name]
    return {
        label: simulate_experiment(
            experiment,
            label,
            configuration.parameters,
            configuration.solver,
        )
        for label in experiment.initial_states
    }


def _plot_graphs_and_time_series(configuration, original_result, modified_result) -> None:
    original_experiment = configuration.experiments["single_edge_original"]
    modified_experiment = configuration.experiments["single_edge_modified"]

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    draw_directed_graph(
        axes[0, 0],
        original_experiment.number_of_nodes,
        original_experiment.directed_edges,
        positions=THREE_NODE_POSITIONS,
        title="Red original: ciclo dirigido",
    )
    draw_directed_graph(
        axes[0, 1],
        modified_experiment.number_of_nodes,
        modified_experiment.directed_edges,
        positions=THREE_NODE_POSITIONS,
        title="Red modificada: se agrega 2 -> 1",
    )

    for axis, result, title in (
        (axes[1, 0], original_result, "Atractor: ciclo limite"),
        (axes[1, 1], modified_result, "Atractor: punto fijo estable"),
    ):
        display_mask = result.times >= 20.0
        for node_index in range(result.activities.shape[0]):
            axis.plot(
                result.times[display_mask],
                result.activities[node_index, display_mask],
                linewidth=1.4,
                label=rf"$x_{node_index + 1}(t)$",
            )
        axis.axvline(
            result.transient_end_time,
            linestyle="--",
            color="gray",
            linewidth=1.0,
            label="fin del transitorio",
        )
        axis.set_xlabel("tiempo")
        axis.set_ylabel("actividad")
        axis.set_title(title)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)

    figure.suptitle(
        "Experimento propio: una única arista cambia la clase de atractor",
        fontsize=13,
    )
    save_figure(
        figure,
        FIGURES_DIRECTORY / "09_experimento_arista_grafos_series.png",
    )


def _plot_phase_space_and_convergence(
    original_result,
    modified_result,
    theoretical_fixed_point,
) -> None:
    figure = plt.figure(figsize=(10, 7.4))
    grid = figure.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    original_phase_axis = figure.add_subplot(grid[0, 0], projection="3d")
    original_phase_axis.plot(
        original_result.asymptotic_activities[0],
        original_result.asymptotic_activities[1],
        original_result.asymptotic_activities[2],
        linewidth=1.0,
    )
    original_phase_axis.set_xlabel("$x_1$")
    original_phase_axis.set_ylabel("$x_2$")
    original_phase_axis.set_zlabel("$x_3$")
    original_phase_axis.set_title("Curva cerrada asintótica")

    modified_phase_axis = figure.add_subplot(grid[0, 1], projection="3d")
    modified_phase_axis.plot(
        modified_result.activities[0],
        modified_result.activities[1],
        modified_result.activities[2],
        linewidth=1.0,
    )
    modified_phase_axis.scatter(
        theoretical_fixed_point[0],
        theoretical_fixed_point[1],
        theoretical_fixed_point[2],
        marker="o",
        s=45,
        label="punto fijo teórico",
    )
    modified_phase_axis.set_xlabel("$x_1$")
    modified_phase_axis.set_ylabel("$x_2$")
    modified_phase_axis.set_zlabel("$x_3$")
    modified_phase_axis.set_title("Convergencia a un punto")
    modified_phase_axis.legend(fontsize=7)

    distance_axis = figure.add_subplot(grid[1, :])
    distances = np.linalg.norm(
        modified_result.activities - theoretical_fixed_point[:, np.newaxis],
        axis=0,
    )
    positive_distances = np.maximum(distances, np.finfo(float).tiny)
    distance_axis.semilogy(
        modified_result.times,
        positive_distances,
        linewidth=1.4,
    )
    distance_axis.axvline(
        modified_result.transient_end_time,
        linestyle="--",
        color="gray",
        linewidth=1.0,
    )
    distance_axis.set_xlabel("tiempo")
    distance_axis.set_ylabel(r"$\|x(t)-x^*\|_2$")
    distance_axis.set_title("Error respecto del equilibrio")
    distance_axis.grid(alpha=0.2)

    figure.suptitle(
        "Espacio de fases y comportamiento asintótico",
        fontsize=13,
    )
    save_figure(
        figure,
        FIGURES_DIRECTORY / "10_experimento_arista_fases_convergencia.png",
    )


def run() -> dict:
    """Ejecuta el experimento propio y guarda resultados y figuras."""
    configuration = load_project_configuration(CONFIGURATION_PATH)
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    original_results = _simulate_all_initial_states(
        configuration,
        "single_edge_original",
    )
    modified_results = _simulate_all_initial_states(
        configuration,
        "single_edge_modified",
    )
    theoretical_fixed_point = clique_fixed_point(
        CLIQUE_NODES,
        total_number_of_nodes=3,
        parameters=configuration.parameters,
    )
    support_eigenvalues = clique_support_eigenvalues(
        clique_size=len(CLIQUE_NODES),
        parameters=configuration.parameters,
    )

    _plot_graphs_and_time_series(
        configuration,
        original_results["common"],
        modified_results["common"],
    )
    _plot_phase_space_and_convergence(
        original_results["common"],
        modified_results["common"],
        theoretical_fixed_point,
    )

    original_classifications = {
        label: classify_asymptotic_behavior(result, STATIONARITY_TOLERANCE)
        for label, result in original_results.items()
    }
    modified_classifications = {
        label: classify_asymptotic_behavior(result, STATIONARITY_TOLERANCE)
        for label, result in modified_results.items()
    }
    modified_final_states = {
        label: result.activities[:, -1].tolist()
        for label, result in modified_results.items()
    }
    modified_errors = {
        label: absolute_final_error(result, theoretical_fixed_point).tolist()
        for label, result in modified_results.items()
    }

    results = {
        "question": (
            "Puede una unica arista cambiar cualitativamente el atractor de una CTLN?"
        ),
        "added_edge": [2, 1],
        "theoretical_fixed_point": theoretical_fixed_point.tolist(),
        "support_eigenvalues": support_eigenvalues.tolist(),
        "full_local_eigenvalues": [
            *support_eigenvalues.tolist(),
            -1.0,
        ],
        "original_network_classifications": original_classifications,
        "modified_network_classifications": modified_classifications,
        "modified_network_final_states": modified_final_states,
        "modified_network_absolute_errors": modified_errors,
        "stationarity_tolerance": STATIONARITY_TOLERANCE,
    }
    output_path = RESULTS_DIRECTORY / "single_edge_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
