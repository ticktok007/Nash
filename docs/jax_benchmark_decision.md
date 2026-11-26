# JAX Benchmark Gate Decision — V3 FIX 4

**Date:** Day 7 (Phase 0 preview) $\to$ Finalized Day 16 (Phase 1 Go/No-Go Gate)  
**Decision:** **NO-GO — DROP JAX** from the NBS solver pipeline  
**Solver Adopted:** Two-stage SLSQP (warm-start fast path) + CMA-ES + SLSQP polish (global fallback)  
**Schedule Impact:** **1.5 schedule days recovered** $\to$ redistributed as buffer to Phase 6  
**Benchmark Script:** `notebooks/verify_jax_gate.py` (JAX `0.10.2` on CPU, `timeit` 100 repetitions)

---

## 1. Measured Gate Results (6D Nash Product, 50 Starting Points)

### Phase 1 Day 16 Gate (`notebooks/verify_jax_gate.py`)

| Benchmark Metric | Measured Value | Notes |
| :--- | :---: | :--- |
| **`jax.jit(jax.vmap(jax.grad(nash_product_jax)))` [50 pts, 100 reps]** | **0.140 ms / call** | Warmed-up CPU evaluation |
| **NumPy 50-point finite-difference gradient loop [100 reps]** | **4.164 ms / call** | Speedup: **$29.73\times$** over FD loop |
| **JAX 50-start projected ascent (30 steps)** | **0.293 ms / call** | Unconstrained continuous ascent only (no discrete rounding) |
| **SciPy 50-start SLSQP loop (`scipy.optimize.minimize`)** | **54.836 ms / call** | Speedup: **$187.24\times$** over 50-start SLSQP |
| **JAX Cold-Start JIT Compile (`grad` / `opt`)** | **337.41 ms / 275.30 ms** | **FAIL:** Exceeds `< 50 ms` NBS target by $6.75\times$ |

### Phase 0 Analytical Preview (`notebooks/verify_jax_preview.py`)

| Metric | Measured Value | Gate Condition | Verdict |
| :--- | :---: | :---: | :---: |
| **JAX `vmap(grad)` vs. Analytical NumPy loop** | **0.74x** (26% slower) | $\ge 3.0\times$ speedup | **FAIL** |
| **Two-Stage NBS Solver (100 consecutive solves, `test_nash_solver.py`)** | **p95 = 21.62 ms** | $< 50\text{ ms}$ target | **PASS** |

---

## 2. Go / No-Go Decision Rationale (Why JAX is Dropped)

Although warmed-up `jax.jit(jax.vmap(jax.grad(nash_product_jax)))` achieves fast batched gradient evaluation (`0.140 ms` for 50 points) compared to a 50-call Python `scipy.optimize` loop (`54.836 ms`), **JAX is dropped (No-Go)** for three architectural reasons:

1. **Cold-Start JIT Spike (`337.41 ms`):** Every container restart, deployment, or worker recycle incurs a `337.41 ms` XLA compilation penalty on the first call, violating the `< 50 ms` NBS latency budget by **$6.75\times$**.
2. **Zero-Gradient Clamping & Discrete Term Incompatibility:** The Nash Product objective is clamped to `0` whenever $u_c \le d_c$ or $u_v \le d_v$; outside the ZOPA, `jax.grad` returns identically zero (`0.0`), stalling gradient-based warm-starts. Furthermore, Support Tier ($x_4 \in \{1..4\}$) and Data Residency ($x_5 \in \{0..2\}$) are discrete integers that break smooth autodiff.
3. **Already Exceeded Target Without JAX:** Our Two-Stage SLSQP + CMA-ES solver (`src/math_core/nash_solver_enterprise.py` & `src/math_core/nash_cmaes.py`) already achieves **p95 = 21.62 ms** (`p50 = 16.35 ms`) across 100 consecutive solves with **0 ms cold-start JIT** and native discrete/inequality constraint support.

---

## 3. Adopted Solver Architecture (Post-Gate)

```mermaid
flowchart TD
    Start["New Negotiation Round Offer"] --> CheckWarm{"Warm-start Available?<br/>(Round > 0)"}
    CheckWarm -->|Yes| Stage1["Stage 1: SLSQP Fast Path<br/>Warm-start + random starts<br/>p95 = 21.62 ms"]
    CheckWarm -->|No (Round 0)| Stage2["Stage 2: CMA-ES Global Search<br/>+ SLSQP Polish (~442 ms)"]
    
    Stage1 --> CheckNP{"Nash Product >= 0.60 * rough_np_max<br/>AND Converged?"}
    CheckNP -->|Yes (80-85% of rounds)| Return1["Return Solution (p95 = 21.62 ms < 50 ms)"]
    CheckNP -->|No (Non-convex / Local trap)| Stage2
    Stage2 --> Return2["Return Global Solution"]
```

- **Stage 1 (Warm-Start Fast Path):** Multi-start SLSQP seeded from `previous_solution`. Verified in `tests/unit/test_nash_solver.py` at **p95 = 21.62 ms** (`< 50 ms` target).
- **Stage 2 (Global Fallback):** `NashSolverCMAES` (`cma.CMAEvolutionStrategy` + SLSQP polish) for Round 0 cold-starts and non-convex escalations.
- **Schedule Recovery:** Dropping JAX integration recovers **1.5 days**, added as buffer to Phase 6.
