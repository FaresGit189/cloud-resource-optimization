
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Allow imports from the repository root.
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
    allocation, history = projected_gradient_descent(
        learning_rate=0.1,
        max_iterations=1000,
    )

    print("=== Cloud Resource Allocation ===")
    print(f"Total CPU capacity: {TOTAL_CAPACITY}")
    print(f"Total CPU demand: {DEMAND.sum()}")
    print(f"Optimal allocation (PGD): {np.round(allocation, 3)}")
    print(f"Total allocated: {allocation.sum():.3f}")
    print(f"Objective value: {objective(allocation):.6f}")
    print(f"Feasible solution: {is_feasible(allocation)}")
    print(f"Iterations: {len(history) - 1}")

    # Plot objective value against iteration count.
    plt.figure(figsize=(8, 5))
    plt.plot(history, linewidth=2, label="Projected Gradient Descent")
    plt.xlabel("Iteration")
    plt.ylabel("Weighted squared shortfall")
    plt.title("Convergence of Projected Gradient Descent")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = ROOT / "results" / "pgd_convergence.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"Convergence plot saved to: {output}")


if __name__ == "__main__":
    main()

