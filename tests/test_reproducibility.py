from pathlib import Path

from ctln import estimate_cycle_period, extract_peak_order, load_project_configuration, simulate_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGURATION_PATH = PROJECT_ROOT / "configs" / "experiments.json"


def test_cycle_peak_order_and_period_are_reproducible() -> None:
    configuration = load_project_configuration(CONFIGURATION_PATH)
    experiment = configuration.experiments["cycle_three"]
    result = simulate_experiment(
        experiment,
        "common",
        configuration.parameters,
        configuration.solver,
    )
    order = extract_peak_order(result, 0.25, 2.0, 15)
    assert len(order) == 15
    assert all(order[index] != order[index + 1] for index in range(len(order) - 1))
    period = estimate_cycle_period(result, node_number=1)
    assert 10.5 < period < 12.0
