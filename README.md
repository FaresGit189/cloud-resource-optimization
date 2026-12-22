
# Priority-Aware Cloud Resource Optimization

A reproducible numerical study of constrained CPU resource allocation in cloud computing environments.

## Overview

Cloud applications compete for limited computing resources. When aggregate demand exceeds available CPU capacity, a resource allocation mechanism must decide how to distribute those resources.

This project investigates a weighted quadratic optimization model that minimizes application-specific resource shortfalls while respecting capacity and demand constraints.

The implementation uses **Projected Gradient Descent (PGD)** and independently validates its results against **SciPy SLSQP**.

## Research Questions

1. Can PGD reliably solve a constrained cloud CPU allocation problem?
2. How does resource scarcity affect optimal allocation quality?
3. How do application priorities influence resource distribution?

## Mathematical Model

The optimization objective is:

$$
\min_x \sum_{i=1}^{n} w_i(d_i-x_i)^2
$$

Subject to:

$$
0 \leq x_i \leq d_i
$$

$$
\sum_{i=1}^{n}x_i \leq C
$$

Where:

- \(x_i\): CPU allocation to application \(i\)
- \(d_i\): requested CPU resources
- \(w_i\): application priority weight
- \(C\): total available CPU capacity

## Key Results

The baseline experiment considers five applications requesting a combined 120 CPU units with 100 units available.

**Optimal allocation:** `[24, 22, 19, 18, 17]`

**Optimal objective value:** `120`

The PGD solution closely agrees with the independent SciPy SLSQP solution.

### 1. Optimization Convergence

![PGD Convergence](results/pgd_convergence.png)

### 2. Resource Scarcity

![Capacity Comparison](results/workload_comparison.png)

Across seven capacity scenarios, PGD and SciPy achieved matching objective values to four decimal places.

### 3. Application Priorities

![Priority Comparison](results/priority_comparison.png)

Increasing an application's priority reduces its allocation shortfall while preserving the shared capacity constraint.

## Repository Structure

```text
cloud-resource-optimization/
├── src/
│   └── optimizer.py
├── experiments/
│   ├── run_experiments.py
│   ├── validate_optimizer.py
│   ├── compare_workloads.py
│   └── compare_priorities.py
├── tests/
│   └── test_optimizer.py
├── results/
│   ├── pgd_convergence.png
│   ├── workload_comparison.png
│   └── priority_comparison.png
├── reports/
│   └── research_report.md
├── requirements.txt
├── README.md
└── LICENSE
```

## Installation

Requires Python 3.10 or newer and compatible versions of the listed dependencies.

Clone the repository:

```bash
git clone https://github.com/FaresGit189/cloud-resource-optimization.git
cd cloud-resource-optimization
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the Experiments

Run the baseline optimization:

```bash
python experiments/run_experiments.py
```

Validate against SciPy:

```bash
python experiments/validate_optimizer.py
```

Compare CPU capacities:

```bash
python experiments/compare_workloads.py
```

Compare application priorities:

```bash
python experiments/compare_priorities.py
```

Run automated tests:

```bash
python -m pytest -v
```

## Additional Experiments

The project also includes algorithm benchmarking and scalability analysis:

```bash
python experiments/benchmark_algorithms.py
python experiments/compare_scalability.py
python experiments/robust_scalability.py
```

The robust scalability experiment evaluates 5, 10, 25, 50 and 100 applications using 10 independently generated workloads per size, with 3 timed repetitions per workload.

The raw measurements and summary statistics are available in `results/`.

![Robust scalability comparison](results/robust_scalability.png)

## Research Report

The full mathematical formulation, experimental methodology, results, discussion and limitations are available in:

[Research Report](reports/research_report.md)

## Limitations and Future Work

The current study uses synthetic, deterministic workloads and a single shared CPU resource constraint.

Potential extensions include:

- Dynamic resource demand
- Larger application populations
- Multiple resource constraints
- Distributed optimization
- Computational performance benchmarking

## License

MIT License.
