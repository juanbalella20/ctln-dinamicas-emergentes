
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from ctln import (
    absolute_final_error,
    clique_fixed_point,
    estimate_cycle_period,
    extract_peak_order,
    load_project_configuration,
    simulate_experiment,
)
from ctln.plotting import draw_directed_graph, save_figure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGURATION_PATH = PROJECT_ROOT / "configs" / "experiments.json"
FIGURES_DIRECTORY = PROJECT_ROOT / "results" / "figures"
RESULTS_DIRECTORY = PROJECT_ROOT / "results"

THREE_NODE_POSITIONS = {1: (0.0, 1.0), 2: (0.9, -0.5), 3: (-0.9, -0.5)}
FIVE_NODE_POSITIONS = {
    1: (-1.0, 1.0),
    2: (1.0, 1.0),
    3: (1.0, -1.0),
    4: (-1.0, -1.0),
    5: (0.0, 0.0),
}
NODE_PROJECTION = np.asarray(
    [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [0.0, 0.0]]
)

PAPER_EXPERIMENT_NAMES = ("network_A", "network_B", "network_C", "network_D")
PEAK_MINIMUM_HEIGHT = 0.25
PEAK_MINIMUM_SEPARATION_TIME = 2.0
NUMBER_OF_REPORTED_PEAKS = 15

# Reproducciones disponibles, en el orden en que se explican en el oral.
# Cada clave corre solo esa figura (o grupo de figuras) via --figure.
FIGURE_CHOICES = (
    "matrix",     # 01_grafo_a_matriz.png
    "cycle",      # 02_ciclo_tres_nodos.png
    "clique",     # 03_clique_target_free.png
    "graphs",     # 04_grafos_mismo_grado.png
    "periodic",   # 05_ciclos_redes_A_B.png
    "network_c",  # 06_tres_puntos_fijos_red_C.png
    "network_d",  # 07 y 08 (atractores complejos red D)
)


def _plot_graph_to_matrix(configuration) -> None:
    experiment = configuration.experiments["cycle_three"]
    simulation_result = simulate_experiment(
        experiment,
        "common",
        configuration.parameters,
        configuration.solver,
    )

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    draw_directed_graph(
        axes[0],
        experiment.number_of_nodes,
        experiment.directed_edges,
        positions=THREE_NODE_POSITIONS,
        title="Grafo dirigido G",
    )

    axes[1].imshow(simulation_result.adjacency_matrix, cmap="Greys", vmin=0, vmax=1)
    axes[1].set_title("Matriz de adyacencia A", fontsize=10)
    axes[1].set_xticks(range(3), labels=["1", "2", "3"])
    axes[1].set_yticks(range(3), labels=["1", "2", "3"])
    axes[1].set_xlabel("nodo de origen j")
    axes[1].set_ylabel("nodo receptor i")
    for row_index in range(3):
        for column_index in range(3):
            value = simulation_result.adjacency_matrix[row_index, column_index]
            axes[1].text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                fontsize=11,
                color="white" if value else "black",
            )

    axes[2].imshow(
        simulation_result.connectivity_matrix,
        cmap="coolwarm",
        vmin=-1.5,
        vmax=0.0,
    )
    axes[2].set_title("Matriz de conectividad W", fontsize=10)
    axes[2].set_xticks(range(3), labels=["1", "2", "3"])
    axes[2].set_yticks(range(3), labels=["1", "2", "3"])
    axes[2].set_xlabel("nodo de origen j")
    axes[2].set_ylabel("nodo receptor i")
    for row_index in range(3):
        for column_index in range(3):
            axes[2].text(
                column_index,
                row_index,
                f"{simulation_result.connectivity_matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                fontsize=10,
            )

    figure.suptitle(
        "Del grafo a la matriz CTLN (epsilon = 0.25, delta = 0.5)",
        fontsize=12,
    )
    save_figure(figure, FIGURES_DIRECTORY / "01_grafo_a_matriz.png")


def _plot_three_node_cycle(configuration):
    experiment = configuration.experiments["cycle_three"]
    result = simulate_experiment(
        experiment,
        "common",
        configuration.parameters,
        configuration.solver,
    )

    figure = plt.figure(figsize=(11, 3.6))
    grid = figure.add_gridspec(1, 3, width_ratios=[0.85, 1.5, 1.2])
    graph_axis = figure.add_subplot(grid[0, 0])
    draw_directed_graph(
        graph_axis,
        experiment.number_of_nodes,
        experiment.directed_edges,
        positions=THREE_NODE_POSITIONS,
        title="Ciclo dirigido",
    )

    time_axis = figure.add_subplot(grid[0, 1])
    display_mask = result.times >= 20.0
    for node_index in range(experiment.number_of_nodes):
        time_axis.plot(
            result.times[display_mask],
            result.activities[node_index, display_mask],
            label=rf"$x_{node_index + 1}(t)$",
            linewidth=1.5,
        )
    time_axis.plot(
        result.times[display_mask],
        result.activities[:, display_mask].sum(axis=0),
        label="actividad total",
        linewidth=1.2,
        color="black",
        alpha=0.7,
    )
    time_axis.axvline(
        experiment.transient_end_time,
        linestyle="--",
        linewidth=1.0,
        color="gray",
        label="fin del transitorio",
    )
    time_axis.set_xlabel("tiempo")
    time_axis.set_ylabel("tasa de actividad")
    time_axis.set_title("Régimen periódico")
    time_axis.legend(fontsize=7, ncol=2, loc="upper right")
    time_axis.grid(alpha=0.2)

    phase_axis = figure.add_subplot(grid[0, 2], projection="3d")
    phase_axis.plot(
        result.asymptotic_activities[0],
        result.asymptotic_activities[1],
        result.asymptotic_activities[2],
        linewidth=1.0,
    )
    phase_axis.set_xlabel("$x_1$")
    phase_axis.set_ylabel("$x_2$")
    phase_axis.set_zlabel("$x_3$")
    phase_axis.set_title("Trayectoria asintótica")

    initial_state = experiment.initial_states["common"]
    figure.text(
        0.995,
        0.02,
        "x(0) = ("
        + ", ".join(f"{value:.2f}" for value in initial_state)
        + ")",
        ha="right",
        va="bottom",
        fontsize=8,
        color="gray",
    )

    save_figure(figure, FIGURES_DIRECTORY / "02_ciclo_tres_nodos.png")
    return result


def _plot_target_free_clique(configuration):
    experiment = configuration.experiments["target_free_clique"]
    result_clique_12 = simulate_experiment(
        experiment,
        "clique_12",
        configuration.parameters,
        configuration.solver,
    )
    result_clique_23 = simulate_experiment(
        experiment,
        "clique_23",
        configuration.parameters,
        configuration.solver,
    )
    theoretical_fixed_point = clique_fixed_point(
        (1, 2),
        experiment.number_of_nodes,
        configuration.parameters,
    )

    figure = plt.figure(figsize=(11, 3.7))
    grid = figure.add_gridspec(1, 3, width_ratios=[0.9, 1.3, 1.3])
    graph_axis = figure.add_subplot(grid[0, 0])
    draw_directed_graph(
        graph_axis,
        experiment.number_of_nodes,
        experiment.directed_edges,
        positions=THREE_NODE_POSITIONS,
        title="Cliques {1,2} y {2,3}",
    )

    for column_index, (result, title) in enumerate(
        (
            (result_clique_12, "Inicialización sobre {1,2}"),
            (result_clique_23, "Inicialización sobre {2,3}"),
        ),
        start=1,
    ):
        axis = figure.add_subplot(grid[0, column_index])
        for node_index in range(experiment.number_of_nodes):
            axis.plot(
                result.times,
                result.activities[node_index],
                label=rf"$x_{node_index + 1}$",
                linewidth=1.5,
            )
        axis.axhline(
            theoretical_fixed_point[0],
            linestyle="--",
            linewidth=1.0,
            color="black",
            alpha=0.6,
            label="valor teórico 4/7" if column_index == 1 else None,
        )
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("tiempo")
        axis.set_ylabel("actividad")
        axis.set_xlim(0.0, 45.0)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, loc="best")

    figure.suptitle("Clique target-free: predicción del punto fijo estable", fontsize=12)
    save_figure(figure, FIGURES_DIRECTORY / "03_clique_target_free.png")
    return result_clique_12, theoretical_fixed_point


def _simulate_degree_matched_networks(configuration):
    results = {
        "A": [
            simulate_experiment(
                configuration.experiments["network_A"],
                "node_1",
                configuration.parameters,
                configuration.solver,
            )
        ],
        "B": [
            simulate_experiment(
                configuration.experiments["network_B"],
                label,
                configuration.parameters,
                configuration.solver,
            )
            for label in ("node_1", "node_2")
        ],
        "C": [
            simulate_experiment(
                configuration.experiments["network_C"],
                label,
                configuration.parameters,
                configuration.solver,
            )
            for label in ("node_1", "node_2", "node_4")
        ],
        "D": [
            simulate_experiment(
                configuration.experiments["network_D"],
                label,
                configuration.parameters,
                configuration.solver,
            )
            for label in (
                "attractor_1",
                "attractor_2",
                "attractor_3",
                "attractor_4",
            )
        ],
    }
    return results


def _plot_degree_matched_graphs(configuration) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for axis, experiment_name in zip(axes, PAPER_EXPERIMENT_NAMES, strict=True):
        experiment = configuration.experiments[experiment_name]
        network_label = experiment_name.split("_")[-1]
        draw_directed_graph(
            axis,
            experiment.number_of_nodes,
            experiment.directed_edges,
            positions=FIVE_NODE_POSITIONS,
            title=f"Red {network_label}",
        )
    figure.suptitle("Cuatro grafos con el mismo perfil de grados", fontsize=12)
    save_figure(figure, FIGURES_DIRECTORY / "04_grafos_mismo_grado.png")


def _plot_periodic_networks(configuration, results) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(10, 8.2), sharex=False)
    initial_states = {
        **{
            f"A_{k}": v
            for k, v in configuration.experiments["network_A"].initial_states.items()
        },
        **{
            f"B_{k}": v
            for k, v in configuration.experiments["network_B"].initial_states.items()
        },
    }
    panels = (
        (results["A"][0], "Red A: un ciclo límite", (40.0, 100.0), initial_states["A_node_1"]),
        (results["B"][0], "Red B: ciclo límite 1", (40.0, 100.0), initial_states["B_node_1"]),
        (results["B"][1], "Red B: ciclo límite 2", (40.0, 100.0), initial_states["B_node_2"]),
    )
    for axis, (result, title, display_window, initial_state) in zip(axes, panels, strict=True):
        display_mask = (
            (result.times >= display_window[0])
            & (result.times <= display_window[1])
        )
        for node_index in range(result.activities.shape[0]):
            axis.plot(
                result.times[display_mask],
                result.activities[node_index, display_mask],
                linewidth=1.2,
                label=rf"$x_{node_index + 1}$",
            )
        axis.plot(
            result.times[display_mask],
            result.activities[:, display_mask].sum(axis=0),
            color="black",
            linewidth=1.0,
            alpha=0.65,
            label="total",
        )
        axis.set_ylabel("actividad")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.2)
        axis.text(
            1.01,
            0.5,
            "x(0) = ("
            + ", ".join(f"{value:.2f}" for value in initial_state)
            + ")",
            transform=axis.transAxes,
            ha="left",
            va="center",
            fontsize=7,
            color="gray",
        )
    axes[-1].set_xlabel("tiempo")
    axes[0].legend(fontsize=8, ncol=6, loc="upper right")
    figure.subplots_adjust(right=0.82)
    save_figure(figure, FIGURES_DIRECTORY / "05_ciclos_redes_A_B.png")


def _plot_network_c(results) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    labels = ("$0.5e_1$", "$0.5e_2$", "$0.5e_4$")
    theoretical_activity = 4.0 / 7.0
    for axis, result, label in zip(axes, results["C"], labels, strict=True):
        for node_index in range(result.activities.shape[0]):
            axis.plot(
                result.times,
                result.activities[node_index],
                linewidth=1.4,
                label=rf"$x_{node_index + 1}$",
            )
        axis.axhline(
            theoretical_activity,
            linestyle="--",
            color="black",
            linewidth=1.0,
            alpha=0.6,
        )
        axis.set_title(f"Condición inicial {label}", fontsize=9)
        axis.set_xlabel("tiempo")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("actividad")
    axes[0].legend(fontsize=7, ncol=2)
    figure.suptitle(
        "Red C: tres puntos fijos asociados a cliques target-free",
        fontsize=12,
    )
    save_figure(figure, FIGURES_DIRECTORY / "06_tres_puntos_fijos_red_C.png")


def _plot_network_d(results) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 8.2))
    for attractor_index, (axis, result) in enumerate(
        zip(axes.flat, results["D"], strict=True),
        start=1,
    ):
        projected_trajectory = NODE_PROJECTION.T @ result.asymptotic_activities
        axis.plot(
            projected_trajectory[0],
            projected_trajectory[1],
            linewidth=0.35,
        )
        axis.set_title(f"Atractor complejo {attractor_index}", fontsize=9)
        axis.set_xlabel("proyección 1")
        axis.set_ylabel("proyección 2")
        axis.grid(alpha=0.15)
    figure.suptitle(
        "Red D: cuatro atractores complejos seleccionados por la condición inicial",
        fontsize=12,
    )
    save_figure(figure, FIGURES_DIRECTORY / "07_cuatro_atractores_red_D.png")

    representative_result = results["D"][0]
    display_mask = (
        (representative_result.times >= 100.0)
        & (representative_result.times <= 260.0)
    )
    figure, axis = plt.subplots(figsize=(10, 3.5))
    for node_index in range(representative_result.activities.shape[0]):
        axis.plot(
            representative_result.times[display_mask],
            representative_result.activities[node_index, display_mask],
            linewidth=1.0,
            label=rf"$x_{node_index + 1}$",
        )
    axis.plot(
        representative_result.times[display_mask],
        representative_result.activities[:, display_mask].sum(axis=0),
        color="black",
        linewidth=1.0,
        alpha=0.7,
        label="actividad total",
    )
    axis.set_xlabel("tiempo")
    axis.set_ylabel("actividad")
    axis.set_title("Serie temporal de un atractor complejo de la red D")
    axis.legend(fontsize=8, ncol=6)
    axis.grid(alpha=0.2)
    save_figure(figure, FIGURES_DIRECTORY / "08_serie_atractor_complejo_D.png")


def _degree_profiles(configuration) -> dict[str, list[tuple[int, int]]]:
    profiles: dict[str, list[tuple[int, int]]] = {}
    for experiment_name in PAPER_EXPERIMENT_NAMES:
        experiment = configuration.experiments[experiment_name]
        graph = nx.DiGraph()
        graph.add_nodes_from(range(1, experiment.number_of_nodes + 1))
        graph.add_edges_from(experiment.directed_edges)
        network_label = experiment_name.split("_")[-1]
        profiles[network_label] = [
            (graph.in_degree(node), graph.out_degree(node))
            for node in range(1, experiment.number_of_nodes + 1)
        ]
    return profiles


def run(only: str | None = None) -> dict:
    """Genera las figuras del paper y guarda resultados numericos.

    Si `only` es None (default), reproduce las ocho figuras completas, igual
    que antes. Si se pasa uno de FIGURE_CHOICES, corre unicamente esa parte
    y el JSON de resultados solo incluye las claves calculadas por ella.
    """
    if only is not None and only not in FIGURE_CHOICES:
        raise ValueError(f"only debe ser uno de {FIGURE_CHOICES}, recibido: {only!r}")

    configuration = load_project_configuration(CONFIGURATION_PATH)
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "standard_parameters": {
            "epsilon": configuration.parameters.epsilon,
            "delta": configuration.parameters.delta,
            "theta": configuration.parameters.theta,
            "legal_range": configuration.parameters.is_in_legal_range(),
        },
    }

    def wants(name: str) -> bool:
        return only is None or only == name

    if wants("matrix"):
        _plot_graph_to_matrix(configuration)

    if wants("cycle"):
        cycle_result = _plot_three_node_cycle(configuration)
        results["cycle_three_peak_order"] = extract_peak_order(
            cycle_result,
            minimum_peak_height=PEAK_MINIMUM_HEIGHT,
            minimum_peak_separation_time=PEAK_MINIMUM_SEPARATION_TIME,
            maximum_number_of_peaks=NUMBER_OF_REPORTED_PEAKS,
        )
        results["cycle_three_estimated_period"] = estimate_cycle_period(
            cycle_result,
            node_number=1,
            minimum_peak_height=PEAK_MINIMUM_HEIGHT,
            minimum_peak_separation_time=PEAK_MINIMUM_SEPARATION_TIME,
        )

    if wants("clique"):
        clique_result, clique_theoretical = _plot_target_free_clique(configuration)
        results["target_free_clique"] = {
            "theoretical": clique_theoretical.tolist(),
            "simulated": clique_result.activities[:, -1].tolist(),
            "absolute_error": absolute_final_error(
                clique_result,
                clique_theoretical,
            ).tolist(),
        }

    if wants("graphs"):
        _plot_degree_matched_graphs(configuration)
        results["degree_profiles"] = _degree_profiles(configuration)

    needs_degree_matched = only is None or only in ("periodic", "network_c", "network_d")
    if needs_degree_matched:
        degree_matched_results = _simulate_degree_matched_networks(configuration)

        if wants("periodic"):
            _plot_periodic_networks(configuration, degree_matched_results)

        if wants("network_c"):
            _plot_network_c(degree_matched_results)
            results["network_C_final_states"] = [
                result.activities[:, -1].tolist()
                for result in degree_matched_results["C"]
            ]

        if wants("network_d"):
            _plot_network_d(degree_matched_results)

    output_name = "paper_results.json" if only is None else f"paper_results_{only}.json"
    output_path = RESULTS_DIRECTORY / output_name
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "")
    parser.add_argument(
        "--figure",
        choices=FIGURE_CHOICES,
        default=None,
        help=(
            "Corre solo esta reproduccion en vez de las ocho figuras completas. "
            f"Opciones: {', '.join(FIGURE_CHOICES)}."
        ),
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = _parse_args()
    print(json.dumps(run(only=arguments.figure), indent=2))
