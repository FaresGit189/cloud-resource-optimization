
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


### 5.4 Discussion and Interpretation

**Effect of resource scarcity**

The experiments demonstrate that reducing CPU capacity increases the optimal weighted allocation shortfall. At full capacity (120 units), all applications receive their requested resources and the objective is zero.

At 100 units of capacity, the optimal objective increases to 120. At 40 units, it reaches 1920.

This behavior is consistent with the mathematical formulation: reducing available capacity restricts the feasible allocation region, preventing the optimizer from satisfying all application demands.

For the baseline demand and priority configuration, the observed optimal objective follows a quadratic relationship over the tested capacity range:

\[
f^*(C)=0.3(120-C)^2
\]

This relationship is consistent with the optimal allocation conditions for the tested scenarios. It should not be assumed to hold for arbitrary demand vectors, priority weights or capacity ranges.

**Effect of application priorities**

The priority experiments demonstrate that changing application weights influences how CPU resources are distributed.

When Application 1 receives a priority weight of 10, its allocation increases to approximately 29.512 CPU units, approaching its requested 30 units.

Similarly, increasing Application 5's weight to 10 raises its allocation to approximately 19.512 units against a demand of 20.

These results illustrate how weighted optimization can prioritize important workloads while maintaining the shared capacity constraint.

**Agreement between optimization methods**

Projected gradient descent and SciPy SLSQP achieved matching objective values to four decimal places across all tested capacity scenarios.

For the baseline configuration, the Euclidean distance between the two computed allocation vectors was approximately \(2.57 \times 10^{-7}\).

This agreement supports the numerical correctness of the implementation for the evaluated scenarios.

However, it does not establish that PGD is computationally faster than SLSQP, because execution-time benchmarks have not yet been performed.


### 5.5 Algorithm Performance Comparison

A numerical benchmark compared projected gradient descent (PGD) with SciPy's Sequential Least Squares Programming (SLSQP) solver across seven CPU capacity scenarios.

Each method was executed 30 times per scenario. Median execution time was used to summarize computational performance.

#### Execution Time and Convergence


| CPU capacity | PGD runtime (ms) | SLSQP runtime (ms) | PGD iterations | SLSQP iterations |
|---|---:|---:|---:|---:|
| 120 | 1.767 | 1.607 | 93 | 19 |
| 110 | 30.068 | 1.737 | 82 | 39 |
| 100 | 28.271 | 1.614 | 82 | 38 |
| 90 | 28.104 | 1.582 | 82 | 39 |
| 80 | 28.389 | 1.124 | 82 | 26 |
| 60 | 28.739 | 1.124 | 82 | 26 |
| 40 | 29.196 | 1.139 | 82 | 25 |


![Algorithm runtime comparison](../results/algorithm_runtime.png)

*Figure 4. Median execution time of PGD and SLSQP across seven CPU capacity scenarios, based on 30 repeated runs per method.*

SLSQP achieved lower execution times in all tested scenarios. At the baseline capacity of 100 units, SLSQP was approximately 25.7 times faster than PGD.

SLSQP also required fewer reported solver iterations. However, iteration counts are not directly comparable because the algorithms use different update procedures and stopping criteria.

#### Solution Quality

Both algorithms achieved nearly identical objective values across all seven scenarios.

The largest observed absolute objective difference was approximately \(4.55 \times 10^{-13}\), indicating close numerical agreement.

#### Constraint Satisfaction

Both algorithms produced allocations satisfying the resource constraints within numerical tolerance.

PGD exhibited zero measured constraint violation across all tested scenarios. The largest reported SLSQP violation was approximately \(2.84 \times 10^{-14}\), which is negligible relative to the problem scale.

#### Interpretation

The benchmark demonstrates that both optimization methods provide accurate and feasible solutions for the evaluated allocation problems, while SLSQP achieves substantially lower execution times in this implementation.

The performance difference should not be interpreted as universal algorithmic superiority. The benchmark uses only five decision variables, deterministic workloads, and implementation-specific numerical routines.

Furthermore, the SLSQP implementation starts from a feasible demand-based allocation, whereas PGD starts from zero allocation. This difference in initialization may affect the observed runtime and iteration counts.

Additional experiments with matched initialization, larger problem sizes, and repeated benchmark sessions would be necessary for a stronger comparison of computational efficiency.


### 5.6 Scalability Analysis

An additional experiment investigated how projected gradient descent (PGD) and Sequential Least Squares Programming (SLSQP) perform as the number of competing cloud applications increases.

Five problem sizes were evaluated: 5, 10, 25, 50 and 100 applications. Synthetic application demands and priority weights were generated using a fixed random seed of 42. Available CPU capacity was fixed at 80% of aggregate demand.

Each optimization method was executed 10 times per problem size, with median execution time reported.

| Applications | PGD runtime (ms) | SLSQP runtime (ms) | PGD iterations | SLSQP iterations |
|---|---:|---:|---:|---:|
| 5 | 16.201 | 1.251 | 75 | 26 |
| 10 | 21.049 | 3.150 | 65 | 45 |
| 25 | 38.344 | 7.190 | 76 | 60 |
| 50 | 30.728 | 9.319 | 79 | 61 |
| 100 | 29.823 | 25.655 | 80 | 62 |

![Scalability comparison](../results/scalability_comparison.png)

*Figure 5. Median execution time of PGD and SLSQP across increasing application counts.*

SLSQP achieved lower execution times across all evaluated problem sizes. However, its relative performance advantage decreased as the number of applications increased.

At five applications, SLSQP was approximately 13 times faster than PGD. At 100 applications, the difference decreased to approximately 1.16 times.

The algorithms also produced closely matching objective values. The largest absolute objective difference observed was approximately \(2.51 \times 10^{-6}\), and both algorithms satisfied the allocation constraints within the specified numerical tolerances.

These findings suggest that the relative computational performance of the two methods may depend on problem size.

However, each application count was evaluated using only one randomly generated workload. Therefore, the experiment does not establish general scaling laws or demonstrate that PGD will outperform SLSQP at larger sizes.

Further experiments across multiple independent workloads, larger application counts and additional computing environments would be necessary to establish more reliable scalability conclusions.


### 5.7 Robust Scalability Evaluation

To evaluate whether the scalability trends observed in Section 5.6 generalize across different workloads, an additional experiment was conducted using multiple independently generated synthetic cloud allocation scenarios.

#### Experimental Design

Five problem sizes were evaluated: 5, 10, 25, 50 and 100 applications.

For each problem size, 10 independent workloads were generated using a fixed random seed (2026). Application demands were sampled as integers between 15 and 34 CPU units, and priority weights were sampled between 1 and 4.

Available CPU capacity was fixed at 80% of aggregate demand.

Each workload was solved three times using PGD and three times using SLSQP, producing 300 timed optimization runs.

Both algorithms started from zero allocation. Median runtime was first calculated within each workload and then across workloads of the same size.

#### Results

| Applications | PGD median (ms) | SLSQP median (ms) | SLSQP speed advantage |
|---|---:|---:|---:|
| 5 | 13.712 | 1.627 | 8.43× |
| 10 | 21.103 | 2.390 | 8.83× |
| 25 | 30.986 | 4.938 | 6.27× |
| 50 | 30.784 | 8.394 | 3.67× |
| 100 | 32.566 | 24.610 | 1.32× |

![Robust scalability comparison](../results/robust_scalability.png)

*Figure 6. Median execution times across independent workloads. Shaded bands represent the 25th–75th percentile range of workload-level median runtimes.*

SLSQP achieved lower median execution times at every evaluated problem size. However, its relative runtime advantage narrowed considerably as the number of applications increased.

At five applications, SLSQP was approximately 8.43 times faster. At 100 applications, this advantage decreased to approximately 1.32 times.

#### Solution Quality and Constraint Satisfaction

The maximum absolute objective difference between PGD and SLSQP across all tested workloads was approximately \(1.19 \times 10^{-6}\).

The largest observed constraint violation was approximately \(1.36 \times 10^{-12}\), indicating that both methods satisfied the allocation constraints within numerical tolerance.

These results provide evidence that both algorithms can reliably solve the evaluated synthetic allocation problems.

#### Interpretation

The experiment strengthens the initial scalability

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
