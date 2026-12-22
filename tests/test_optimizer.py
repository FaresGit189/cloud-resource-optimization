
import numpy as np
import pytest

from src.optimizer import (
    DEMAND,
    TOTAL_CAPACITY,
    objective,
    is_feasible,
    project_allocation,
    projected_gradient_descent,
)


def test_zero_allocation_is_feasible():
    assert is_feasible(np.zeros_like(DEMAND))


def test_full_demand_is_infeasible():
    assert not is_feasible(DEMAND)


def test_known_optimal_solution():
    allocation, history = projected_gradient_descent()

    expected = np.array([24, 22, 19, 18, 17])

    assert np.allclose(allocation, expected, atol=1e-5)
    assert np.isclose(objective(allocation), 120, atol=1e-5)
    assert is_feasible(allocation)


def test_projection_respects_constraints():
    values = np.array([100, 100, 100, 100, 100])

    projected = project_allocation(values)

    assert is_feasible(projected)
    assert projected.sum() <= TOTAL_CAPACITY + 1e-8


def test_negative_allocation_rejected():
    assert not is_feasible(np.array([-1, 20, 20, 20, 20]))


def test_capacity_violation_rejected():
    assert not is_feasible(np.array([30, 25, 25, 20, 20]))


def test_objective_nonnegative():
    allocation, _ = projected_gradient_descent()
    assert objective(allocation) >= 0


def test_convergence_improves_objective():
    _, history = projected_gradient_descent()

    assert history[-1] < history[0]


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        projected_gradient_descent(learning_rate=-0.1)


def test_invalid_projection_input():
    with pytest.raises(ValueError):
        project_allocation(np.array([1, 2, 3]))

