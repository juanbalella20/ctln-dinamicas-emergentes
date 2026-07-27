"""Carga y validación de la configuración reproducible del proyecto."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .model import CTLNParameters


@dataclass(frozen=True)
class SolverConfiguration:
    method: str
    relative_tolerance: float
    absolute_tolerance: float
    evaluation_step: float
    maximum_step: float


@dataclass(frozen=True)
class ExperimentConfiguration:
    number_of_nodes: int
    directed_edges: tuple[tuple[int, int], ...]
    initial_states: Mapping[str, tuple[float, ...]]
    simulation_end_time: float
    transient_end_time: float

    def __post_init__(self) -> None:
        if self.number_of_nodes <= 0:
            raise ValueError("number_of_nodes debe ser positivo")
        if not 0.0 <= self.transient_end_time < self.simulation_end_time:
            raise ValueError("El transitorio debe quedar dentro de la simulación")
        if not self.initial_states:
            raise ValueError("Cada experimento debe tener al menos una condición inicial")
        for label, state in self.initial_states.items():
            if len(state) != self.number_of_nodes:
                raise ValueError(
                    f"La condición inicial {label!r} tiene dimensión {len(state)}, "
                    f"pero se esperaban {self.number_of_nodes} componentes"
                )
            if any(value < 0.0 for value in state):
                raise ValueError("Las actividades iniciales no pueden ser negativas")


@dataclass(frozen=True)
class ProjectConfiguration:
    parameters: CTLNParameters
    solver: SolverConfiguration
    experiments: Mapping[str, ExperimentConfiguration]


def load_project_configuration(path: str | Path) -> ProjectConfiguration:
    """Lee configs/experiments.json y devuelve objetos inmutables validados."""

    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    parameters = CTLNParameters(**payload["parameters"])
    if not parameters.is_in_legal_range():
        raise ValueError("Los parámetros CTLN no se encuentran en el rango legal")

    solver = SolverConfiguration(**payload["solver"])
    experiments: dict[str, ExperimentConfiguration] = {}
    for name, data in payload["experiments"].items():
        initial_states = MappingProxyType(
            {
                label: tuple(float(value) for value in state)
                for label, state in data["initial_states"].items()
            }
        )
        experiments[name] = ExperimentConfiguration(
            number_of_nodes=int(data["number_of_nodes"]),
            directed_edges=tuple(
                (int(origin), int(destination))
                for origin, destination in data["directed_edges"]
            ),
            initial_states=initial_states,
            simulation_end_time=float(data["simulation_end_time"]),
            transient_end_time=float(data["transient_end_time"]),
        )

    return ProjectConfiguration(
        parameters=parameters,
        solver=solver,
        experiments=MappingProxyType(experiments),
    )
