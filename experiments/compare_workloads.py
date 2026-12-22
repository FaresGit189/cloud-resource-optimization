
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.optimizer import DEMAND, WEIGHTS


def objective(x):
    return np.sum(WEIGHTS * (DEMAND - x) ** 2)


def project(x, capacity):
    """Project onto box constraints and total capacity."""
    clipped = np.clip(x, 0, DEMAND)

    if clipped.sum() <= capacity:
        return clipped

    low, high = 0.0, float(np.max(x))

    for _ in range(100):
        mid = (low + high) / 2
        projected = np.clip(x - mid, 0, DEMAND)

        if projected.sum() > capacity:
            low = mid
        else:
            high = mid

    return np.clip(x - high, 0, DEMAND)


def solve_pgd(capacity, lr=0.1, max_iter=2000):
    x = np.zeros_like(DEMAND)

    for iteration in range(max_iter):
        gradient = 2 * WEIGHTS * (x - DEMAND)
        updated = project(x - lr * gradient, capacity)

        if np.linalg.norm(updated - x) < 1e-8:
            return updated, iteration + 1

        x = updated

    return x, max_iter



def solve_scipy(capacity):
    # Scale the objective to improve numerical conditioning.
    def scaled_objective(x):
        return objective(x) / 1000.0

    def scaled_gradient(x):
        return 2 * WEIGHTS * (x - DEMAND) / 1000.0

    result = minimize(
        scaled_objective,
        x0=project(DEMAND, capacity),
        jac=scaled_gradient,
        method="SLSQP",
        bounds=[(0, float(d)) for d in DEMAND],
        constraints=[{
            "type": "ineq",
            "fun": lambda x: capacity - np.sum(x),
            "jac": lambda x: -np.ones_like(x),
        }],
        options={"ftol": 1e-10, "maxiter": 2000},
    )

    if not result.success:
        raise RuntimeError(
            f"Capacity {capacity}: {result.message}"
        )

    return result.x



def main():
    capacities = [120, 110, 100, 90, 80, 60, 40]

    pgd_values = []
    scipy_values = []

    print("Capacity | PGD Objective | SciPy Objective | Iterations")
    print("-" * 60)

    for capacity in capacities:
        pgd_x, iterations = solve_pgd(capacity)
        scipy_x = solve_scipy(capacity)

        pgd_obj = objective(pgd_x)
        scipy_obj = objective(scipy_x)

        pgd_values.append(pgd_obj)
        scipy_values.append(scipy_obj)

        print(
            f"{capacity:8d} | "
            f"{pgd_obj:13.4f} | "
            f"{scipy_obj:15.4f} | "
            f"{iterations:10d}"
        )

        assert np.allclose(
            pgd_obj, scipy_obj, atol=1e-5
        ), "Optimization methods disagree!"

    plt.figure(figsize=(9, 5))
    plt.plot(capacities, pgd_values, "o-", label="PGD")
    plt.plot(capacities, scipy_values, "s--", label="SciPy SLSQP")

    plt.xlabel("Available CPU capacity")
    plt.ylabel("Weighted squared shortfall")
    plt.title("Impact of Resource Scarcity on Optimization")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = ROOT / "results" / "workload_comparison.png"
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"\nGraph saved to: {output}")


if __name__ == "__main__":
    main()
