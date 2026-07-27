from pathlib import Path

import numpy as np

from ctln import (
    classify_asymptotic_behavior,
    clique_fixed_point,
    load_project_configuration,
    simulate_experiment,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGURATION_PATH = PROJECT_ROOT / "configs" / "experiments.json"


def test_one_edge_changes_the_observed_attractor_class() -> None:
    configuration = load_project_configuration(CONFIGURATION_PATH)
    original = configuration.experiments["single_edge_original"]
    modified = configuration.experiments["single_edge_modified"]
    theoretical = clique_fixed_point((1, 2), 3, configuration.parameters)

    for label in original.initial_states:
        original_result = simulate_experiment(
            original,
            label,
            configuration.parameters,
            configuration.solver,
        )
        modified_result = simulate_experiment(
            modified,
            label,
            configuration.parameters,
            configuration.solver,
        )
        assert classify_asymptotic_behavior(original_result) == "dinamica_no_estacionaria"
        assert classify_asymptotic_behavior(modified_result) == "punto_fijo"
        assert np.allclose(modified_result.activities[:, -1], theoretical, atol=2e-8)
