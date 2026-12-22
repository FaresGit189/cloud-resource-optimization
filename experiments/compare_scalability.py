
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
SIZES = [5, 10, 25, 50, 100]
REPEATS = 10
SEED = 42


def project(values, demand, capacity):
    allocation = np.clip(values, 0, demand)

    if allocation.sum() <= capacity:
        return allocation

    low = 0.0
    high = float(np.max(values))

    for _ in range(60):
        midpoint = (low + high) / 2
        allocation = np.clip(values - midpoint, 0, demand)

        if allocation.sum() > capacity:
            low = midpoint
        else:
            high = midpoint

    return np.clip(values - high, 0, demand)


def objective(x, demand, weights):
    return float(np.sum(weights * (demand - x) ** 2))


def gradient(x, demand, weights):
    return 2 * weights * (x - demand)


def solve_pgd(demand, weights, capacity):
    x = np.zeros_like(demand)
    step = 0.9 / (2 * np.max(weights))

    for iteration in range(1, 5001):
        updated = project(
            x - step * gradient(x, demand, weights),
            demand,
            capacity,
        )

        if np.linalg.norm(updated - x) < 1e-8:
            return updated, iteration

        x = updated

    raise RuntimeError("PGD did not converge")


def solve_slsqp(demand, weights, capacity):
    result = minimize(
        lambda x: objective(x, demand, weights) / 1000,
        x0=np.zeros_like(demand),
        jac=lambda x: gradient(x, demand, weights) / 1000,
        method="SLSQP",
        bounds=[(0, float(d)) for d in demand],
        constraints=[{
            "type": "ineq",
            "fun": lambda x: capacity - np.sum(x),
            "jac": lambda x: -np.ones_like(x),
        }],
        options={"ftol": 1e-10, "maxiter": 5000},
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x, result.nit


def violation(x, demand, capacity):
    return max(
        0.0,
        float(-np.min(x)),
        float(np.max(x - demand)),
        float(np.sum(x) - capacity),
    )


def main():
    rng = np.random.default_rng(SEED)
    results = []

    print("=== Cloud Allocation Scalability Study ===")

    for n in SIZES:
        demand = rng.integers(15, 35, size=n).astype(float)
        weights = rng.integers(1, 5, size=n).astype(float)
        capacity = float(0.8 * demand.sum())

        pgd_times = []
        slsqp_times = []

        for _ in range(REPEATS):
            start = time.perf_counter()
            pgd_x, pgd_iterations = solve_pgd(
                demand, weights, capacity
            )
            pgd_times.append(
                (time.perf_counter() - start) * 1000
            )

            start = time.perf_counter()
            slsqp_x, slsqp_iterations = solve_slsqp(
                demand, weights, capacity
            )
            slsqp_times.append(
                (time.perf_counter() - start) * 1000
            )

        gap = abs(
            objective(pgd_x, demand, weights)
            - objective(slsqp_x, demand, weights)
        )

        pgd_violation = violation(pgd_x, demand, capacity)
        slsqp_violation = violation(slsqp_x, demand, capacity)

        assert gap < 1e-4, f"Objective disagreement at n={n}"
        assert pgd_violation < 1e-6
        assert slsqp_violation < 1e-6

        record = {
            "n": n,
            "pgd_ms": float(np.median(pgd_times)),
            "slsqp_ms": float(np.median(slsqp_times)),
            "pgd_iterations": pgd_iterations,
            "slsqp_iterations": slsqp_iterations,
            "gap": gap,
        }
        results.append(record)

        print(
            f"n={n:3d} | "
            f"PGD={record['pgd_ms']:.3f} ms | "
            f"SLSQP={record['slsqp_ms']:.3f} ms | "
            f"iterations={pgd_iterations}/{slsqp_iterations} | "
            f"gap={gap:.2e}"
        )

    plt.figure(figsize=(9, 5))
    plt.plot(
        [r["n"] for r in results],
        [r["pgd_ms"] for r in results],
        "o-",
        label="PGD",
    )
    plt.plot(
        [r["n"] for r in results],
        [r["slsqp_ms"] for r in results],
        "s--",
        label="SLSQP",
    )

    plt.xlabel("Number of cloud applications")
    plt.ylabel("Median execution time (ms)")
    plt.title("Scalability of Cloud Resource Optimization")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = ROOT / "results" / "scalability_comparison.png"
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"\nGraph saved to: {output}")


if __name__ == "__main__":
    main()
