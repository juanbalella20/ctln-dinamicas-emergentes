import numpy as np
import pytest

from ctln import CTLNParameters, build_adjacency_matrix, build_connectivity_matrix


def test_adjacency_uses_paper_orientation() -> None:
    adjacency_matrix = build_adjacency_matrix(3, ((1, 2),))
    assert adjacency_matrix[1, 0] == 1
    assert int(adjacency_matrix.sum()) == 1


def test_connectivity_uses_weak_and_strong_inhibition() -> None:
    parameters = CTLNParameters(epsilon=0.25, delta=0.5, theta=1.0)
    connectivity_matrix, _ = build_connectivity_matrix(3, ((1, 2),), parameters)
    assert connectivity_matrix[1, 0] == pytest.approx(-0.75)
    assert connectivity_matrix[0, 1] == pytest.approx(-1.5)
    assert np.allclose(np.diag(connectivity_matrix), 0.0)


def test_invalid_edges_are_rejected() -> None:
    with pytest.raises(ValueError):
        build_adjacency_matrix(3, ((1, 1),))
    with pytest.raises(ValueError):
        build_adjacency_matrix(3, ((1, 4),))
    with pytest.raises(ValueError):
        build_adjacency_matrix(3, ((1, 2), (1, 2)))
