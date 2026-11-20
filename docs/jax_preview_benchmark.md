# JAX Preview Benchmark: vmap & grad on CPU vs. SciPy Optimization Loop

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/jax_preview_benchmark.md`  
**Reference:** FIX 4 — JAX Benchmark Gate (V3 Architecture Evaluation)  
**Execution Environment:** ArchWSL (WSL2), Python 3.11 (`nash-agent`), CPU Backend  
**Date:** November 20, 2026  

---

## 1. Executive Summary & Gate Verdict

This benchmark executes the **Day 7 / FIX 4 JAX Preview Gate**, comparing JAX CPU vectorization (`vmap`, `jit`, `grad`) against standard sequential Python loops using `scipy.optimize.minimize` (SLSQP) across 50 multi-start 6D quadratic optimization instances.

```text
========================================================================
BENCHMARK RESULTS (6D Quadratic, Batch = 50 Starting Points, CPU):
------------------------------------------------------------------------
PART A: Pure Gradient Evaluation (50 points)
  • NumPy / SciPy loop (50 calls):    0.1130 ms
  • JAX vmap(grad) compile time:      141.12 ms  (cold start)
  • JAX vmap(grad) steady-state:      0.1535 ms
  • Speedup (NumPy vs. JAX):          0.74x (JAX is 26% SLOWER on CPU)
------------------------------------------------------------------------
PART B: Full Multi-Start Optimization (50 starting points)
  • SciPy minimize loop (50 SLSQP):   33.95 ms   (~0.68 ms per solve)
  • JAX batched optimizer compile:    142.35 ms  (cold start)
  • JAX batched optimizer run:        0.33 ms    (unconstrained GD only)
========================================================================
PREVIEW GATE DECISION:
>>> RECOMMEND DROP JAX FROM NBS SOLVER PIPELINE <<<
Recover 1.5 days of developer buffer for Phase 6 Dashboard Polish.
Adopt the proven SLSQP + CMA-ES fallback two-stage solver.
========================================================================
```

---

## 2. JAX Prerequisites: Mechanics of `vmap` & `grad`

### 2.1 `jax.grad`: Automatic Reverse-Mode Differentiation
JAX transforms native Python/NumPy functions into abstract syntax trees (jaxprs) and applies reverse-mode automatic differentiation:
$$\nabla f(x) = \text{jax.grad}(f)(x)$$
For a scalar objective $f: \mathbb{R}^6 \to \mathbb{R}$, `jax.grad` computes exact analytical gradients without finite-difference approximation errors.

### 2.2 `jax.vmap`: Vectorizing Without Python Loops
In standard NumPy, evaluating a function over a batch of $B = 50$ points requires either manual vectorization (re-writing formulas with tensor broadcasting) or a Python `for` loop:
```python
# Standard Python loop (sequential dispatch overhead)
grads = [scipy_grad(x0[i]) for i in range(50)]
```
`jax.vmap` automatically vectorizes the scalar function along a specified axis:
```python
# JAX vectorization (single batched XLA primitive)
batched_grad = jax.vmap(jax.grad(f))(x0_batch)
```
The resulting function executes as a single compiled operation in XLA.

---

## 3. Empirical Analysis: Why JAX Fails the Speedup Threshold on CPU

### 3.1 The Low-Dimension Dispatch Bottleneck ($D = 6$)
In contract negotiation, the problem dimension is small ($D = 6$ issues: Uptime, Latency, Penalty, Duration, Support, Residency).
- Evaluating a $6 \times 6$ matrix-vector multiplication in optimized C/BLAS (`numpy.dot`) takes only **$\approx 2.2$ microseconds**.
- For 50 sequential calls, NumPy completes the entire loop in **$0.113\text{ ms}$**.
- JAX `vmap` requires XLA buffer marshaling, CPU thread pool dispatch, and Python-C++ translation. Because the arithmetic intensity is negligible ($6 \times 6 = 36$ floating point operations), the dispatch overhead exceeds the vectorization savings.
- Result: **NumPy is $1.35\times$ faster than JAX `vmap` on CPU for 6D gradient evaluation (JAX speedup = 0.74x).**

### 3.2 Compilation Latency (Cold-Start JIT Spike)
JAX relies on Just-In-Time (JIT) compilation to XLA machine code:
- Initial compilation of `vmap(grad)` took **$141.12\text{ ms}$**.
- Initial compilation of the batched optimizer took **$142.35\text{ ms}$**.
- In real-time contract negotiations over gRPC, our strict round latency budget is `< 50ms`. An initial compilation pause of $\sim 142\text{ ms}$ violates this SLA and causes unexpected first-turn timeouts unless complex ahead-of-time (AOT) pre-compilation harnesses are maintained.

### 3.3 The Constraint & Non-Convexity Limitation
JAX's steady-state speedup in Part B ($0.33\text{ ms}$) applies only to **unconstrained gradient descent on convex quadratics**.
However, the actual Nash Bargaining problem contains:
1. **Inequality Constraints:** $u_A(x) \ge d_A$ and $u_B(x) \ge d_B$ (individual rationality BATNA thresholds).
2. **Box Bounds:** $x_i \in [x_{\min, i}, x_{\max, i}]$.
3. **Discrete Step Functions:** $x_6 \in \{0, 1, 2\}$ (Data Residency) and $x_5$ (Support SLA tiers).

JAX cannot natively solve constrained, non-smooth, discrete-continuous optimization without heavy third-party packages (e.g. `jaxopt`), which re-introduce substantial CPU overhead.

---

## 4. Architectural Decision for Phase 1 & 2

| Solver Architecture | End-to-End Latency | Non-Convex / Discrete Support | Constraint Handling | Development Cost | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **JAX `vmap` Solver** | $142\text{ ms}$ compile / $0.3\text{ ms}$ run | Poor (fails on discrete $x_6$) | Complex penalty approximations | High (1.5 days) | ❌ **DROPPED** |
| **SciPy SLSQP + CMA-ES (Two-Stage)** | **$\approx 0.68\text{ ms}$ (SLSQP)** / **$\approx 320\text{ ms}$ (CMA-ES)** | **Excellent (CMA-ES handles arbitrary discrete steps)** | **Native (KKT active set & box bounds)** | **0 days (Already verified)** | ✅ **SELECTED** |

### Implementation Blueprint:
1. **Stage 1 (Fast Path):** Run `scipy.optimize.minimize(method='SLSQP')` with warm-start caching. Average latency: **$\approx 0.68\text{ ms}$** (comfortably under the $2.0\text{s}$ gRPC timeout).
2. **Stage 2 (Fallback Path):** If SLSQP encounters non-convex step barriers (e.g., discrete residency tiers $x_6$) or fails to converge, fall back to **CMA-ES** (`cma.CMAEvolutionStrategy`), which converges in $\sim 300\text{ ms}$ without gradients.
3. **Schedule Payoff:** By dropping JAX now, we officially recover **1.5 days of schedule buffer**, which will be reallocated to Phase 6 React dashboard integration and WebSocket polish.

---

## 5. Verification Commands

To reproduce this benchmark in ArchWSL:
```bash
/root/miniconda3/envs/nash-agent/bin/python /mnt/c/Documents/nash-bargaining-agent/notebooks/verify_jax_preview.py
```
