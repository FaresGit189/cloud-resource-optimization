
# Priority-Aware Cloud Resource Optimization

A computational research project investigating how limited cloud computing resources can be allocated among applications with different demands and priorities.

The project formulates resource allocation as a constrained mathematical optimization problem, implements Projected Gradient Descent (PGD), and independently validates solutions using SciPy's Sequential Least Squares Programming (SLSQP) optimizer.

A series of numerical experiments investigates resource scarcity, application priorities, algorithm performance, scalability, and robustness across synthetic workloads.

## 1. Research Objectives

The project addresses four research questions:

1. How can limited computing resources be allocated while accounting for application priorities?
2. How does resource scarcity affect the optimal allocation and overall objective value?
3. How closely do PGD solutions agree with an independent numerical optimizer?
4. How do PGD and SLSQP compare in runtime, scalability, and robustness?

The objective is to demonstrate mathematical modeling, numerical optimization, algorithm implementation, and reproducible computational research.

## 2. Mathematical Formulation

Consider a collection of applications competing for a limited amount of computing capacity.

Each application has:

- A resource demand.
- A priority weight.
- An allocated quantity of computing resources.

Let:

- `x_i` denote the resources allocated to application `i`.
- `d_i` denote its resource demand.
- `w_i` denote its priority weight.
- `C` denote the total available capacity.

The optimization problem is:

Minimize:

```text
f(x) = Σ w_i (d_i - x_i)²
```

Subject to:

```text
0 ≤ x_i ≤ d_i

Σ x_i ≤ C
```

The objective penalizes unmet demand, with larger priority weights assigning greater importance to particular applications.

The problem has a convex quadratic objective and linear constraints.

## 3. Optimization Algorithms

### Projected Gradient Descent (PGD)

PGD iteratively updates the allocation using the objective gradient and projects the result onto the feasible region.

The gradient is:

```text
∂f/∂x_i = 2w_i(x_i - d_i)
```

The update rule is:

```text
x(k+1) = Projection(x(k) - α∇f(x(k)))
```

Here, `α` is the learning rate.

Projection ensures that allocations respect individual demand bounds and total capacity constraints.

### SciPy SLSQP

SciPy's SLSQP optimizer provides an independent numerical solution to the same constrained optimization problem.

Comparing PGD with SLSQP allows the project to evaluate numerical agreement, feasibility, and computational performance.

## 4. Baseline Scenario

The baseline experiment considers five applications.

| Application | Demand | Priority Weight |
|---|---:|---:|
| 1 | 30 | 1 |
| 2 | 25 | 2 |
| 3 | 25 | 1 |
| 4 | 20 | 3 |
| 5 | 20 | 2 |

Total available capacity: **100 units**.

The optimal allocation is:

```text
[24, 22, 19, 18, 17]
```

The resulting objective value is:

```text
120.000000
```

Independent validation produced:

| Metric | Result |
|---|---:|
| PGD objective | 120.000000 |
| SLSQP objective | 120.000000 |
| Allocation difference (L2) | 2.572 × 10^-7 |
| PGD feasible | Yes |
| SLSQP feasible | Yes |

Both methods produced numerically consistent solutions.

## 5. Experimental Investigations

### 5.1 Convergence Analysis

The baseline experiment investigates how the PGD objective changes across iterations.

![PGD convergence](results/pgd_convergence.png)

### 5.2 Resource Scarcity

The available computing capacity is varied to investigate how increasing resource scarcity affects the optimal objective value.

| Capacity | Optimal Objective |
|---|---:|
| 120 | 0 |
| 110 | 30 |
| 100 | 120 |
| 90 | 270 |
| 80 | 480 |
| 60 | 1080 |
| 40 | 1920 |

As capacity decreases, unmet demand increases and the optimization objective becomes larger.

![Workload comparison](results/workload_comparison.png)

### 5.3 Application Priorities

Different priority configurations are evaluated to investigate how resource allocations respond to changes in application importance.

The scenarios include equal priorities, the original priority configuration, and cases in which individual applications receive greater priority.

![Priority comparison](results/priority_comparison.png)

### 5.4 Algorithm Runtime Benchmarking

PGD and SLSQP are compared using repeated execution-time measurements.

Both algorithms are initialized from zero allocation in the benchmarking experiment.

For the baseline capacity of 100 units:

| Metric | PGD | SLSQP |
|---|---:|---:|
| Execution time | 28.271 ms | 1.614 ms |
| Iterations | 82 | 38 |

SLSQP was approximately 17.5 times faster in this particular benchmark.

These measurements are implementation- and environment-dependent and should not be interpreted as a universal performance ranking.

![Algorithm runtime](results/algorithm_runtime.png)

### 5.5 Scalability Analysis

The scalability experiment investigates how execution time changes as the number of applications increases.

The evaluated problem sizes are:

```text
5, 10, 25, 50, 100 applications
```

Both algorithms are evaluated on synthetic workloads.

![Scalability comparison](results/scalability_comparison.png)

### 5.6 Robust Scalability Across Independent Workloads

To reduce dependence on a single synthetic workload, an additional experiment evaluates:

- Five application counts: 5, 10, 25, 50, and 100.
- Ten independently generated workloads per application count.
- Three timed repetitions per workload.
- Both PGD and SLSQP.

This produces **300 timed solver executions**.

A fixed random seed of `2026` supports reproducibility.

| Applications | PGD Median (ms) | SLSQP Median (ms) |
|---|---:|---:|
| 5 | 13.712 | 1.627 |
| 10 | 21.103 | 2.390 |
| 25 | 30.986 | 4.938 |
| 50 | 30.784 | 8.394 |
| 100 | 32.566 | 24.610 |

SLSQP remained faster across all evaluated problem sizes, although its relative runtime advantage decreased as the number of applications increased.

The largest recorded absolute objective difference was approximately `1.19 × 10^-6`.

The largest recorded constraint violation was approximately `1.36 × 10^-12`.

![Robust scalability comparison](results/robust_scalability.png)

The raw measurements and summary statistics are available in:

- `results/robust_scalability_raw.csv`
- `results/robust_scalability_summary.csv`

## 6. Key Findings

The experiments demonstrate that:

1. Priority-aware resource allocation can be represented as a convex constrained optimization problem.
2. PGD can produce feasible solutions that closely agree with an independent SLSQP implementation.
3. Increasing resource scarcity raises the weighted unmet-demand objective.
4. Priority weights influence how scarce resources are distributed.
5. SLSQP was faster than PGD in the evaluated implementations and workloads.
6. The relative runtime advantage of SLSQP decreased with increasing problem size in the robust scalability experiment.
7. Both methods maintained close numerical agreement across the evaluated synthetic workloads.

## 7. Limitations

This project is an exploratory computational study rather than a production cloud resource scheduler.

Important limitations include:

- Synthetic rather than real-world cloud workload data.
- A simplified static allocation model.
- A quadratic penalty for unmet demand.
- No modeling of network latency, workload arrivals, or resource migration costs.
- Runtime measurements dependent on the implementation and execution environment.
- A limited range of application counts and workload distributions.

The results demonstrate behavior under the evaluated assumptions and do not establish universal algorithm performance or production suitability.

## 8. Repository Structure

```text
cloud-resource-optimization/
├── .github/
│   └── workflows/
│       └── tests.yml
├── src/
│   └── optimizer.py
├── experiments/
│   ├── run_experiments.py
│   ├── validate_optimizer.py
│   ├── compare_workloads.py
│   ├── compare_priorities.py
│   ├── benchmark_algorithms.py
│   ├── compare_scalability.py
│   └── robust_scalability.py
├── tests/
│   └── test_optimizer.py
├── results/
│   ├── pgd_convergence.png
│   ├── workload_comparison.png
│   ├── priority_comparison.png
│   ├── algorithm_runtime.png
│   ├── scalability_comparison.png
│   ├── robust_scalability.png
│   ├── robust_scalability_raw.csv
│   └── robust_scalability_summary.csv
├── reports/
│   └── research_report.md
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## 9. Installation

Clone the repository:

```bash
git clone https://github.com/FaresGit189/cloud-resource-optimization.git
cd cloud-resource-optimization
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 10. Reproducing the Experiments

Run the baseline experiment:

```bash
python experiments/run_experiments.py
```

Run independent numerical validation:

```bash
python experiments/validate_optimizer.py
```

Run the resource scarcity and priority experiments:

```bash
python experiments/compare_workloads.py
python experiments/compare_priorities.py
```

Run the algorithm benchmarks:

```bash
python experiments/benchmark_algorithms.py
```

Run the scalability experiments:

```bash
python experiments/compare_scalability.py
python experiments/robust_scalability.py
```

Runtime measurements may vary between machines and Python environments.

## 11. Automated Testing

Run the test suite:

```bash
python -m pytest -v
```

The repository includes ten automated tests covering optimization correctness, feasibility, projection, convergence, and invalid inputs.

GitHub Actions runs the automated testing and experimental validation workflow when changes are pushed to the main branch.

## 12. Research Report

A more detailed description of the mathematical formulation, methodology, experiments, findings, and limitations is available here:

[Read the Research Report](reports/research_report.md)

## 13. Technologies

- Python
- NumPy
- SciPy
- Matplotlib
- pytest
- GitHub Actions

## 14. License

This project is released under the MIT License. See [LICENSE](LICENSE).
