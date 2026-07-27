"""Funciones compartidas para las visualizaciones del proyecto."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import networkx as nx


def draw_directed_graph(
    axis,
    number_of_nodes: int,
    directed_edges,
    positions: Mapping[int, tuple[float, float]] | None = None,
    title: str | None = None,
) -> None:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(1, number_of_nodes + 1))
    graph.add_edges_from(directed_edges)
    if positions is None:
        positions = nx.circular_layout(graph)

    node_colors = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:gray"]
    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=axis,
        node_size=520,
        node_color=[node_colors[(node - 1) % len(node_colors)] for node in graph.nodes],
    )
    nx.draw_networkx_labels(graph, positions, ax=axis, font_size=9)
    nx.draw_networkx_edges(
        graph,
        positions,
        ax=axis,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=13,
        width=1.2,
        connectionstyle="arc3,rad=0.04",
        node_size=520,
        min_source_margin=8,
        min_target_margin=8,
    )
    axis.set_axis_off()
    if title:
        axis.set_title(title, fontsize=10)


def save_figure(figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
