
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

CAPACITY = 100


def objective(x, weights):
    return np.sum(weights * (DEMAND - x) ** 2)


def project(x):
    allocation = np.clip(x, 0, DEMAND)

    if allocation.sum() <= CAPACITY:
        return allocation

    low, high = 0.0, float(np.max(x))

    for _ in range(100):
        midpoint = (low + high) / 2
        allocation = np.clip(x - midpoint, 0, DEMAND)

        if allocation.sum() > CAPACITY:
            low = midpoint
        else:
            high = midpoint

    return np.clip(x - high, 0, DEMAND)


def solve_pgd(weights, learning_rate=0.05):
    x = np.zeros_like(DEMAND)

    for iteration in range(3000):
        gradient = 2 * weights * (x - DEMAND)
        updated = project(x - learning_rate * gradient)

        if np.linalg.norm(updated - x) < 1e-8:
            return updated

        x = updated

    raise RuntimeError("PGD did not converge")


def solve_scipy(weights):
    result = minimize(
        lambda x: objective(x, weights) / 1000,
        x0=project(DEMAND),
        jac=lambda x: 2 * weights * (x - DEMAND) / 1000,
        method="SLSQP",
        bounds=[(0, float(d)) for d in DEMAND],
        constraints=[{
            "type": "ineq",
            "fun": lambda x: CAPACITY - np.sum(x),
            "jac": lambda x: -np.ones_like(x),
        }],
        options={"ftol": 1e-10, "maxiter": 2000},
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x


def main():
    scenarios = {
        "Equal priorities": np.ones(5),
        "Original priorities": WEIGHTS.copy(),
        "App 1 critical": np.array([10, 1, 1, 1, 1]),
        "App 5 critical": np.array([1, 1, 1, 1, 10]),
    }

    allocations = []
    labels = []

    print("=== Application Priority Experiment ===")

    for name, weights in scenarios.items():
        pgd = solve_pgd(weights)
        scipy = solve_scipy(weights)

        assert np.allclose(pgd, scipy, atol=1e-4)
        assert np.isclose(pgd.sum(), CAPACITY, atol=1e-6)

        print(f"\n{name}")
        print(f"Weights:    {weights}")
        print(f"Allocation: {np.round(pgd, 3)}")
        print(f"Objective:  {objective(pgd, weights):.4f}")

        labels.append(name)
        allocations.append(pgd)

    allocations = np.array(allocations)

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(labels))
    width = 0.15

    for i in range(len(DEMAND)):
        ax.bar(
            x + (i - 2) * width,
            allocations[:, i],
            width,
            label=f"App {i + 1}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Allocated CPU units")
    ax.set_title("Effect of Application Priorities on CPU Allocation")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output = ROOT / "results" / "priority_comparison.png"
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"\nGraph saved to: {output}")


if __name__ == "__main__":
    main()
