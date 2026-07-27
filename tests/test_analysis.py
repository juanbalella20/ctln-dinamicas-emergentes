import numpy as np

from ctln import CTLNParameters, clique_fixed_point, clique_support_eigenvalues


def test_target_free_clique_fixed_point() -> None:
    parameters = CTLNParameters(epsilon=0.25, delta=0.5, theta=1.0)
    fixed_point = clique_fixed_point((1, 2), 3, parameters)
    assert np.allclose(fixed_point, np.asarray([4.0 / 7.0, 4.0 / 7.0, 0.0]))


def test_clique_support_is_stable() -> None:
    parameters = CTLNParameters(epsilon=0.25, delta=0.5, theta=1.0)
    eigenvalues = np.sort(clique_support_eigenvalues(2, parameters))
    assert np.allclose(eigenvalues, np.asarray([-1.75, -0.25]))
    assert np.all(eigenvalues < 0.0)
