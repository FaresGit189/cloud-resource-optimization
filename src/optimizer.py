
import numpy as np

# Cloud computing resource allocation problem
TOTAL_CAPACITY = 100

# CPU demand from five applications
DEMAND = np.array([30, 25, 25, 20, 20], dtype=float)

# Relative importance of each application
WEIGHTS = np.array([1, 2, 1, 3, 2], dtype=float)


def objective(allocation):
    """
    Weighted squared allocation shortfall.

    Minimize:
        f(x) = sum(w_i * (d_i - x_i)^2)

    Subject to:
        0 <= x_i <= d_i
        sum(x_i) <= TOTAL_CAPACITY
    """
    shortfall = DEMAND - allocation
    return np.sum(WEIGHTS * shortfall**2)


def is_feasible(allocation):
    """Check whether an allocation satisfies all constraints."""
    allocation = np.asarray(allocation, dtype=float)

    return (
        allocation.shape == DEMAND.shape
        and np.all(np.isfinite(allocation))
        and np.all(allocation >= 0)
        and np.all(allocation <= DEMAND)
        and np.sum(allocation) <= TOTAL_CAPACITY + 1e-9
    )

def project_allocation(values, capacity=TOTAL_CAPACITY):
    """
    Project a vector onto the feasible allocation set:
        0 <= x_i <= d_i
        sum(x_i) <= capacity
    """
    values = np.asarray(values, dtype=float)

    if values.shape != DEMAND.shape:
        raise ValueError("Allocation must have five elements.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Allocation must contain finite values.")

    if capacity < 0:
        raise ValueError("Capacity cannot be negative.")

    # First, enforce individual allocation bounds.
    allocation = np.clip(values, 0, DEMAND)

    if allocation.sum() <= capacity:
        return allocation

    # Find the Euclidean projection using bisection.
    low = 0.0
    high = float(np.max(values))

    for _ in range(100):
        midpoint = (low + high) / 2
        allocation = np.clip(values - midpoint, 0, DEMAND)

        if allocation.sum() > capacity:
            low = midpoint
        else:
            high = midpoint

    return np.clip(values - high, 0, DEMAND)


def projected_gradient_descent(
    initial_allocation=None,
    learning_rate=0.1,
    max_iterations=1000,
    tolerance=1e-8,
):
    """
    Minimize the allocation objective using
    projected gradient descent.
    """
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")

    if initial_allocation is None:
        initial_allocation = np.zeros_like(DEMAND)

    allocation = project_allocation(initial_allocation)
    history = [objective(allocation)]

    for iteration in range(max_iterations):
        # Gradient of the weighted squared shortfall.
        gradient = 2 * WEIGHTS * (allocation - DEMAND)

        # Gradient step followed by projection.
        updated = project_allocation(
            allocation - learning_rate * gradient
        )

        history.append(objective(updated))

        if np.linalg.norm(updated - allocation) < tolerance:
            allocation = updated
            break

        allocation = updated

    return allocation, history

