
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.compare_scalability import (
    solve_pgd,
    solve_slsqp,
    objective,
    violation,
)

SIZES = [5, 10, 25, 50, 100]
WORKLOADS = 10
REPEATS = 3
SEED = 2026


def timed_run(solver, demand, weights, capacity):
    start = time.perf_counter()
    solution, iterations = solver(demand, weights, capacity)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return solution, iterations, elapsed_ms


def main():
    rng = np.random.default_rng(SEED)
    records = []
    summary = []

    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)

    print("=== Robust Scalability Experiment ===")
    print(f"Independent workloads per size: {WORKLOADS}")
    print(f"Timed repetitions per workload: {REPEATS}\n")

    for n in SIZES:
        pgd_workload_medians = []
        slsqp_workload_medians = []
        gaps = []
        max_violation = 0.0

        for workload_id in range(WORKLOADS):
            demand = rng.integers(
                15, 35, size=n
            ).astype(float)

            weights = rng.integers(
                1, 5, size=n
            ).astype(float)

            capacity = float(0.8 * demand.sum())

            pgd_times = []
            slsqp_times = []

            for repeat in range(REPEATS):
                # Alternate execution order to reduce
                # systematic timing-order bias.
                if repeat % 2 == 0:
                    order = [
                        ("PGD", solve_pgd),
                        ("SLSQP", solve_slsqp),
                    ]
                else:
                    order = [
                        ("SLSQP", solve_slsqp),
                        ("PGD", solve_pgd),
                    ]

                for name, solver in order:
                    solution, iterations, elapsed = timed_run(
                        solver, demand, weights, capacity
                    )

                    constraint_error = violation(
                        solution, demand, capacity
                    )

                    max_violation = max(
                        max_violation, constraint_error
                    )

                    records.append({
                        "applications": n,
                        "workload": workload_id,
                        "repeat": repeat,
                        "algorithm": name,
                        "runtime_ms": elapsed,
                        "iterations": iterations,
                        "objective": objective(
                            solution, demand, weights
                        ),
                        "constraint_violation": constraint_error,
                    })

                    if name == "PGD":
                        pgd_times.append(elapsed)
                        pgd_solution = solution
                    else:
                        slsqp_times.append(elapsed)
                        slsqp_solution = solution

            gap = abs(
                objective(pgd_solution, demand, weights)
                - objective(slsqp_solution, demand, weights)
            )

            if gap >= 1e-4:
                raise AssertionError(
                    f"Objective disagreement: n={n}, "
                    f"workload={workload_id}, gap={gap}"
                )

            if max_violation >= 1e-6:
                raise AssertionError(
                    f"Constraint violation at n={n}"
                )

            gaps.append(gap)
            pgd_workload_medians.append(
                float(np.median(pgd_times))
            )
            slsqp_workload_medians.append(
                float(np.median(slsqp_times))
            )

        row = {
            "applications": n,
            "pgd_median_ms": float(
                np.median(pgd_workload_medians)
            ),
            "slsqp_median_ms": float(
                np.median(slsqp_workload_medians)
            ),
            "pgd_p25_ms": float(
                np.percentile(pgd_workload_medians, 25)
            ),
            "pgd_p75_ms": float(
                np.percentile(pgd_workload_medians, 75)
            ),
            "slsqp_p25_ms": float(
                np.percentile(slsqp_workload_medians, 25)
            ),
            "slsqp_p75_ms": float(
                np.percentile(slsqp_workload_medians, 75)
            ),
            "max_objective_gap": float(max(gaps)),
            "max_constraint_violation": max_violation,
        }
        summary.append(row)

        print(
            f"n={n:3d} | "
            f"PGD={row['pgd_median_ms']:.3f} ms | "
            f"SLSQP={row['slsqp_median_ms']:.3f} ms | "
            f"max gap={row['max_objective_gap']:.2e} | "
            f"max violation="
            f"{row['max_constraint_violation']:.2e}"
        )

    raw_file = output_dir / "robust_scalability_raw.csv"
    with raw_file.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    summary_file = output_dir / "robust_scalability_summary.csv"
    with summary_file.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

    sizes = [r["applications"] for r in summary]

    plt.figure(figsize=(9, 5))

    for algorithm, prefix in [
        ("PGD", "pgd"),
        ("SLSQP", "slsqp"),
    ]:
        medians = [
            r[f"{prefix}_median_ms"] for r in summary
        ]
        lower = [
            r[f"{prefix}_p25_ms"] for r in summary
        ]
        upper = [
            r[f"{prefix}_p75_ms"] for r in summary
        ]

        plt.plot(
            sizes, medians, "o-", label=algorithm
        )
        plt.fill_between(
            sizes, lower, upper, alpha=0.15
        )

    plt.xlabel("Number of cloud applications")
    plt.ylabel("Median execution time (ms)")
    plt.title("Robust Scalability Across Independent Workloads")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plot_file = output_dir / "robust_scalability.png"
    plt.savefig(plot_file, dpi=200)
    plt.close()

    print("\nFiles generated:")
    print(raw_file)
    print(summary_file)
    print(plot_file)


if __name__ == "__main__":
    main()
