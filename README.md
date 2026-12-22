Priority-Aware Cloud Resource Optimization
A reproducible numerical study of constrained CPU resource allocation in cloud computing environments, using Projected Gradient Descent (PGD) and independent validation with SciPy SLSQP.
Overview
Cloud applications compete for finite computing resources. When total requested CPU capacity exceeds what is available, an allocation policy must balance application demands and priorities while respecting system constraints.

This project investigates a weighted quadratic shortfall objective, implements a projected gradient method, and evaluates solution quality, priority sensitivity, execution time, and scalability on synthetic workloads. It is an exploratory numerical study, not a production cloud scheduler.
Research Questions
1. Can PGD solve the constrained CPU allocation problem accurately and feasibly, as checked against an independent numerical solver?
2. How do resource scarcity and application priorities affect allocations and the objective value?
3. How do PGD and SciPy SLSQP compare in runtime and numerical agreement across workload sizes and independently generated synthetic instances?
Mathematical Model
For application \(i\), let \(d_i\) be its requested CPU allocation, \(x_i\) its assigned CPU allocation, and \(w_i>0\) its priority weight. Given total capacity \(C\), solve:
\[
\min_x \sum_{i=1}^{n} w_i(d_i-x_i)^2
\]
subject to
\[
0 \leq x_i \leq d_i \quad \text{for each } i,
\]
\[
\sum_{i=1}^{n}x_i \leq C.
\]
The objective penalizes unmet demand more heavily for higher-priority applications. PGD uses a gradient step followed by projection onto the feasible allocation set. SciPy SLSQP provides an independent numerical comparison.
Key Findings
Baseline optimization
The baseline scenario contains five applications requesting 120 CPU units in total, with 100 CPU units available.
- PGD allocation: [24, 22, 19, 18, 17]
- Objective value: 120
- Independent validation: SLSQP agrees closely; allocation L2 difference approximately 2.57e-7.
- Feasibility: Both reported solutions satisfy the allocation constraints.

Resource scarcity and priorities
Across seven capacity scenarios, PGD and SLSQP achieve closely matching objective values. Priority-weight experiments illustrate how changing application importance changes the allocation under a shared capacity constraint.

Algorithm benchmarking
The benchmark compares PGD and SLSQP using repeated timings and the same zero-allocation initialization. At the baseline capacity of 100 CPU units, recorded median times were approximately 28.271 ms for PGD and 1.614 ms for SLSQP (about 17.5× faster for SLSQP in that benchmark). These are implementation- and environment-dependent measurements, not universal algorithm rankings.

Scalability and robustness
Scalability experiments consider 5, 10, 25, 50, and 100 applications. An initial comparison uses repeated timings per size; a follow-up robust comparison evaluates 10 independently generated synthetic workloads per size, with 3 timed repetitions per workload and solver (300 solver timings total).
Applications	PGD median (ms)	SLSQP median (ms)
5	13.712	1.627
10	21.103	2.390
25	30.986	4.938
50	30.784	8.394
100	32.566	24.610
In this experiment, SLSQP is faster at every tested size, while its relative advantage narrows as application count grows. Both methods produce closely agreeing feasible solutions across the tested workloads.

The underlying measurements are available in [robust_scalability_raw.csv](results/robust_scalability_raw.csv) and [robust_scalability_summary.csv](results/robust_scalability_summary.csv).
Repository Structure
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
│   ├── algorithm_runtime.png
│   ├── pgd_convergence.png
│   ├── workload_comparison.png
│   ├── priority_comparison.png
│   ├── scalability_comparison.png
│   ├── robust_scalability.png
│   ├── robust_scalability_raw.csv
│   ├── robust_scalability_summary.csv
│   └── README.md
├── reports/
│   ├── research_report.md
│   └── README.md
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
Installation
Use a Python environment compatible with [requirements.txt](requirements.txt). Python 3.12 is used in the GitHub Actions workflow.
git clone https://github.com/FaresGit189/cloud-resource-optimization.git
cd cloud-resource-optimization
python -m pip install -r requirements.txt
Reproducing the Study
From the repository root, run:
# Automated tests
python -m pytest -v

# Baseline optimization and independent solver validation
python experiments/run_experiments.py
python experiments/validate_optimizer.py

# Scarcity and priority sensitivity
python experiments/compare_workloads.py
python experiments/compare_priorities.py

# Runtime, scalability, and robustness comparisons
python experiments/benchmark_algorithms.py
python experiments/compare_scalability.py
python experiments/robust_scalability.py
Experiment scripts may regenerate figures or CSV files in results/. Runtime measurements can vary across machines and runs; compare methodology and numerical behavior rather than expecting identical timing values.

The repository also includes an automated GitHub Actions workflow under .github/workflows/tests.yml.
Research Report
For the mathematical formulation, experimental design, detailed interpretation, and limitations, see the [full research report](reports/research_report.md).
Limitations
The study uses synthetic workloads and a simplified single-resource CPU allocation model. Its timing results depend on the specific Python implementations, solver settings, and execution environment. The baseline optimizer and the scalability scripts serve different experimental scopes; the project does not model dynamic scheduling, network costs, multiple resource types, or production operational constraints. The results should not be interpreted as real-world deployment performance.
License
This project is released under the MIT License.
