
# Constrained Optimization for Priority-Aware Cloud Resource Allocation

## Abstract

This study investigates constrained CPU resource allocation among competing cloud applications using weighted quadratic optimization. The objective is to minimize weighted resource shortfalls while respecting application demand limits and a shared CPU capacity constraint.

A projected gradient descent (PGD) algorithm is implemented and independently validated against SciPy's Sequential Least Squares Programming (SLSQP) solver. Numerical experiments examine the effects of resource scarcity and application priority on optimal allocation.

Across seven capacity scenarios, both optimization methods achieved matching objective values to four decimal places. Four priority scenarios further demonstrated how application-specific weights influence the distribution of limited computing resources.

## 1. Introduction

Cloud computing platforms must distribute limited computational resources among applications with different demands and priorities. When aggregate demand exceeds available capacity, resource allocation becomes an optimization problem.

This project investigates whether a constrained optimization approach can produce feasible, priority-sensitive allocations and how resource scarcity affects allocation quality.

The central research questions are:

1. Can projected gradient descent reliably solve a constrained CPU allocation problem?
2. How does resource scarcity affect the minimum weighted allocation shortfall?
3. How do application priorities influence the resulting resource distribution?

## 2. Mathematical Formulation

Consider five applications competing for a shared CPU resource pool.

Let:

- \(x_i\) denote the CPU allocation to application \(i\).
- \(d_i\) denote its requested CPU resources.
- \(w_i\) denote its priority weight.
- \(C\) denote the total available CPU capacity.

The optimization problem is:

\[
\min_x \sum_{i=1}^{5} w_i(d_i-x_i)^2
\]

subject to:

\[
0 \leq x_i \leq d_i
\]

\[
\sum_{i=1}^{5}x_i \leq C
\]

The squared shortfall penalizes unmet demand, while priority weights control the relative importance of individual applications.

For strictly positive weights, the objective is strictly convex. The feasible region is convex, so the optimization problem has a unique global minimizer.

## 3. Optimization Methods

### 3.1 Projected Gradient Descent

Projected gradient descent iteratively updates resource allocations using the objective gradient, followed by projection onto the feasible set.

The gradient for each application is:

\[
\frac{\partial f}{\partial x_i}=2w_i(x_i-d_i)
\]

The algorithm updates allocations according to:

\[
x^{(k+1)}=\Pi_{\mathcal F}\left(x^{(k)}-\eta\nabla f(x^{(k)})\right)
\]

where \(\eta\) is the learning rate and \(\Pi_{\mathcal F}\) denotes projection onto the feasible allocation set.

### 3.2 Independent Numerical Validation

SciPy's SLSQP solver provides an independent numerical reference.

The two methods are compared using objective values, allocation differences and constraint satisfaction.

## 4. Experimental Design

The baseline experiment uses:

| Parameter | Value |
|---|---|
| Number of applications | 5 |
| CPU demand | [30, 25, 25, 20, 20] |
| Priority weights | [1, 2, 1, 3, 2] |
| Baseline capacity | 100 CPU units |
| Total requested CPU | 120 units |

Three experiments are conducted:

1. PGD convergence under baseline conditions.
2. CPU capacity sensitivity across seven capacity levels.
3. Priority sensitivity across four weighting scenarios.

## 5. Results

### 5.1 Baseline Optimization

The baseline PGD solution is:

\[
x^*=[24,22,19,18,17]
\]

The corresponding objective value is 120.

Both PGD and SciPy produced matching allocations to the displayed precision.


![PGD convergence](../results/pgd_convergence.png)

*Figure 1. Convergence of projected gradient descent under baseline resource allocation conditions.*


### 5.2 Resource Scarcity

| CPU capacity | Optimal objective |
|---|---:|
| 120 | 0 |
| 110 | 30 |
| 100 | 120 |
| 90 | 270 |
| 80 | 480 |
| 60 | 1080 |
| 40 | 1920 |

The objective increases as CPU capacity decreases, reflecting progressively larger unmet resource demands.

PGD and SciPy agreed to four decimal places across all seven scenarios.


![CPU capacity comparison](../results/workload_comparison.png)

*Figure 2. Optimal weighted allocation shortfall across seven CPU capacity scenarios, comparing PGD and SciPy SLSQP.*


### 5.3 Application Priorities

| Scenario | Application 1 | Application 5 |
|---|---:|---:|
| Equal priorities | 26.000 | 16.000 |
| Original priorities | 24.000 | 17.000 |
| Application 1 critical | 29.512 | 15.122 |
| Application 5 critical | 25.122 | 19.512 |

Increasing an application's priority reduces its allocation shortfall, demonstrating that the optimizer responds to application-specific importance.


![Application priority comparison](../results/priority_comparison.png)

*Figure 3. CPU allocation across four application priority scenarios.*


## 6. Limitations

The current study uses a simplified static allocation model with five applications and a single CPU resource constraint.

The model does not incorporate changing workloads over time, network latency, memory consumption, task dependencies or uncertainty in future demand.

Additionally, experiments use deterministic synthetic workloads rather than measurements from a production cloud environment.

Agreement with SLSQP provides numerical validation for the tested scenarios but does not establish universal correctness or performance superiority.

## 7. Conclusion

This study demonstrates the use of constrained quadratic optimization for priority-aware cloud CPU allocation.

Projected gradient descent produced feasible solutions that closely agreed with an independent numerical solver across the evaluated scenarios.

The experiments show that reduced computing capacity increases weighted allocation shortfalls, while application priority weights influence how limited resources are distributed.

Future work could investigate dynamic workloads, larger application populations, alternative optimization methods and distributed resource allocation.

## Reproducibility

The implementation, experimental scripts, automated tests and generated figures are maintained in the accompanying GitHub repository.

Dependencies are specified in `requirements.txt`, and automated tests can be executed using:

`python -m pytest -v`
