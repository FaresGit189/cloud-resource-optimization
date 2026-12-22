
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.optimizer import (
    DEMAND,
    WEIGHTS,
    TOTAL_CAPACITY,
    objective,
    is_feasible,
    projected_gradient_descent,
)


def main():
    # Solve using our own PGD implementation
    pgd_allocation, history = projected_gradient_descent()

    # Solve independently using SciPy's SLSQP solver
    constraints = [
        {
            "type": "ineq",
            "fun": lambda x: TOTAL_CAPACITY - np.sum(x),
        }
    ]

    bounds = [(0, float(d)) for d in DEMAND]

    result = minimize(
        objective,
        x0=np.minimum(DEMAND, TOTAL_CAPACITY / len(DEMAND)),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise RuntimeError(f"SciPy optimization failed: {result.message}")

    scipy_allocation = result.x

    print("=== Independent Optimization Validation ===")
    print(f"PGD allocation:   {np.round(pgd_allocation, 6)}")
    print(f"SciPy allocation: {np.round(scipy_allocation, 6)}")

    print(f"\nPGD objective:   {objective(pgd_allocation):.8f}")
    print(f"SciPy objective: {objective(scipy_allocation):.8f}")

    difference = np.linalg.norm(
        pgd_allocation - scipy_allocation
    )

    print(f"\nAllocation difference (L2): {difference:.10f}")
    print(f"PGD feasible: {is_feasible(pgd_allocation)}")
    print(f"SciPy feasible: {is_feasible(scipy_allocation)}")

    # Verify agreement within numerical tolerance
    assert is_feasible(pgd_allocation)
    assert is_feasible(scipy_allocation)
    assert np.allclose(
        pgd_allocation,
        scipy_allocation,
        atol=1e-5,
    ), "PGD and SciPy solutions differ!"

    print("\nVALIDATION PASSED: Both methods agree.")


if __name__ == "__main__":
    main()
