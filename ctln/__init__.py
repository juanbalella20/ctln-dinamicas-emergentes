"""API pública del paquete CTLN utilizado en la monografía."""
from .analysis import (
    absolute_final_error,
    classify_asymptotic_behavior,
    clique_fixed_point,
    clique_support_eigenvalues,
    estimate_cycle_period,
    extract_peak_order,
)
from .config import (
    ExperimentConfiguration,
    ProjectConfiguration,
    SolverConfiguration,
    load_project_configuration,
)
from .model import (
    CTLNParameters,
    build_adjacency_matrix,
    build_connectivity_matrix,
    ctln_vector_field,
)
from .simulation import SimulationResult, simulate_experiment

__all__ = [
    "CTLNParameters",
    "ExperimentConfiguration",
    "ProjectConfiguration",
    "SimulationResult",
    "SolverConfiguration",
    "absolute_final_error",
    "build_adjacency_matrix",
    "build_connectivity_matrix",
    "classify_asymptotic_behavior",
    "clique_fixed_point",
    "clique_support_eigenvalues",
    "ctln_vector_field",
    "estimate_cycle_period",
    "extract_peak_order",
    "load_project_configuration",
    "simulate_experiment",
]
