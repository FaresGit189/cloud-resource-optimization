
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.optimizer import DEMAND, WEIGHTS

CAPACITIES = [120, 110, 100, 90, 80, 60, 40]
REPEATS = 30
LEARNING_RATE = 0.1
TOLERANCE = 1e-8
MAX_ITERATIONS = 2000


def objective(x):
    return float(np.sum(WEIGHTS * (DEMAND - x) ** 2))


def gradient(x):
    return 2 * WEIGHTS * (x - DEMAND)


def project(x, capacity):
    allocation = np.clip(x, 0, DEMAND)

    if allocation.sum() <= capacity:
        return allocation

    low = 0.0
    high = float(np.max(x))

    for _ in range(100):
        midpoint = (low + high) / 2
        allocation = np.clip(x - midpoint, 0, DEMAND)

        if allocation.sum() > capacity:
            low = midpoint
        else:
            high = midpoint

    return np.clip(x - high, 0, DEMAND)


def solve_pgd(capacity):
    x = np.zeros_like(DEMAND)
    history = [objective(x)]

    for iteration in range(1, MAX_ITERATIONS + 1):
        updated = project(
            x - LEARNING_RATE * gradient(x),
            capacity,
        )
        history.append(objective(updated))

        if np.linalg.norm(updated - x) < TOLERANCE:
            return updated, iteration, history

        x = updated

    raise RuntimeError(f"PGD failed at capacity {capacity}")


def solve_slsqp(capacity):
    result = minimize(
        lambda x: objective(x) / 1000.0,
        x0=project(DEMAND, capacity),
        jac=lambda x: gradient(x) / 1000.0,
        method="SLSQP",
        bounds=[(0, float(d)) for d in DEMAND],
        constraints=[{
            "type": "ineq",
            "fun": lambda x: capacity - np.sum(x),
            "jac": lambda x: -np.ones_like(x),
        }],
        options={
            "ftol": 1e-10,
            "maxiter": MAX_ITERATIONS,
        },
    )

    if not result.success:
        raise RuntimeError(
            f"SLSQP failed at capacity {capacity}: {result.message}"
        )

    return result.x, result.nit


def constraint_violation(x, capacity):
    return max(
        0.0,
        float(-np.min(x)),
        float(np.max(x - DEMAND)),
        float(np.sum(x) - capacity),
    )


def main():
    records = []

    print("=== PGD vs SLSQP Benchmark ===")
    print(f"Repeated runs per method: {REPEATS}\n")

    for capacity in CAPACITIES:
        pgd_times = []
        slsqp_times = []

        pgd_iterations = []
        slsqp_iterations = []

        for _ in range(REPEATS):
            start = time.perf_counter()
            pgd_x, pgd_nit, _ = solve_pgd(capacity)
            pgd_times.append(
                (time.perf_counter() - start) * 1000
            )
            pgd_iterations.append(pgd_nit)

            start = time.perf_counter()
            slsqp_x, slsqp_nit = solve_slsqp(capacity)
            slsqp_times.append(
                (time.perf_counter() - start) * 1000
            )
            slsqp_iterations.append(slsqp_nit)

        pgd_obj = objective(pgd_x)
        slsqp_obj = objective(slsqp_x)

        pgd_violation = constraint_violation(pgd_x, capacity)
        slsqp_violation = constraint_violation(slsqp_x, capacity)

        assert np.isclose(
            pgd_obj, slsqp_obj, atol=1e-5
        )
        assert pgd_violation < 1e-6
        assert slsqp_violation < 1e-6

        record = {
            "capacity": capacity,
            "pgd_ms": float(np.median(pgd_times)),
            "slsqp_ms": float(np.median(slsqp_times)),
            "pgd_iterations": int(np.median(pgd_iterations)),
            "slsqp_iterations": int(np.median(slsqp_iterations)),
            "objective_gap": abs(pgd_obj - slsqp_obj),
            "pgd_violation": pgd_violation,
            "slsqp_violation": slsqp_violation,
        }
        records.append(record)

        print(
            f"Capacity {capacity:3d} | "
            f"PGD {record['pgd_ms']:.3f} ms | "
            f"SLSQP {record['slsqp_ms']:.3f} ms | "
            f"Iterations {record['pgd_iterations']}/"
            f"{record['slsqp_iterations']} | "
            f"Objective gap {record['objective_gap']:.2e}"
        )

    capacities = [r["capacity"] for r in records]

    plt.figure(figsize=(9, 5))
    plt.plot(
        capacities,
        [r["pgd_ms"] for r in records],
        "o-",
        label="PGD",
    )
    plt.plot(
        capacities,
        [r["slsqp_ms"] for r in records],
        "s--",
        label="SLSQP",
    )
    plt.xlabel("Available CPU capacity")
    plt.ylabel("Median execution time (ms)")
    plt.title("PGD vs SLSQP: Execution Time")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = ROOT / "results" / "algorithm_runtime.png"
    plt.savefig(output, dpi=200)
    plt.close()

    print(f"\nRuntime graph saved to: {output}")

    print("\n=== Constraint Verification ===")
    for r in records:
        print(
            f"Capacity {r['capacity']:3d}: "
            f"PGD violation={r['pgd_violation']:.2e}, "
            f"SLSQP violation={r['slsqp_violation']:.2e}"
        )


if __name__ == "__main__":
    main()
