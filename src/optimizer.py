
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

