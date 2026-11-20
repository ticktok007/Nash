# JAX Benchmark Gate Decision — V3 FIX 4

**Date:** Day 7 (Phase 0 preview) -> confirmed Day 16 (Phase 1 gate)  
**Decision:** DROP JAX from NBS solver pipeline  
**Solver adopted:** Two-stage SLSQP (fast path) + CMA-ES + SLSQP polish (global fallback)  
**Days recovered:** 1.5 days -> redistributed to Phase 6 dashboard polish  

---

## 1. Measured Results

| Metric | Measured Value | Gate Condition | Verdict |
| :--- | :---: | :---: | :---: |
| **JAX vmap(grad) vs. NumPy loop** | **0.74x** (JAX is 26% slower on CPU) | $\ge 3.0\times$ speedup | **FAIL** |
| **JAX cold-start JIT compile** | **142ms** | $< 50\text{ms}$ gRPC budget | **FAIL** |
| **SLSQP per solve (10-start)** | **6.8ms** | Fast path target | **PASS** |
| **CMA-ES full run** | **~320ms** | $< 500\text{ms}$ round budget | **PASS** |

---

## 2. Root Causes for JAX Underperformance

1. **$D = 6$ Curse of Smallness:** Below the crossover threshold ($D \ge 50$), CPU thread scheduling, buffer marshaling, and XLA dispatch overhead exceed the actual floating-point computation time (~36 FLOPs).
2. **Cold-Start JIT Spike (142ms):** Consumes 7.1% of the 2.0s gRPC deadline on any process restart, deployment, or container pause event.
3. **Constraint Incompatibility:** JAX autodiff requires continuous, unconstrained or simply bounded objectives. Discrete categorical terms ($x_5$ Support Tier, $x_6$ Data Residency) and non-linear inequality constraints ($u_c(x) \ge d_c, u_v(x) \ge d_v$) break pure automatic differentiation.

---

## 3. Solver Architecture (Post-Gate)

```mermaid
flowchart TD
    Start["New Negotiation Round Offer"] --> CheckWarm{"Warm-start Available?<br/>(Round > 0)"}
    CheckWarm -->|Yes| Stage1["Stage 1: 10-Start SLSQP Fast Path<br/>Warm-start + 9 random starts<br/>~6.8 ms"]
    CheckWarm -->|No (Round 0)| Stage2["Stage 2: CMA-ES Global Search<br/>+ SLSQP Polish (~323 ms)"]
    
    Stage1 --> CheckNP{"Nash Product >= 0.60 * rough_np_max<br/>AND Converged?"}
    CheckNP -->|Yes (80-85% of rounds)| Return1["Return Solution (p95 ≈ 8 ms)"]
    CheckNP -->|No (Non-convex/Local trap)| Stage2
    Stage2 --> Return2["Return Global Solution (~323 ms)"]
```

- **Stage 1 (Always):** 10-start SLSQP with warm-start caching. Handles 80–85% of rounds in stable negotiation (~6.8ms).
- **Stage 2 (Escalate):** Fired when $NP < 60\%$ of rough maximum or round = 0. Global CMA-ES search ($200$ iterations) + SLSQP polish (~323ms). Handles 15–20% of rounds.

---

## 4. Effect on Latency Targets

NBS solver p95 target revised to reflect the two-stage reality:
- Stage 1 only: p95 $\approx 8\text{ms}$
- Stage 1 + Stage 2: $\approx 323\text{ms}$ on escalation rounds (~20% of rounds)
- **Weighted p95:** $(0.80 \times 8\text{ms}) + (0.20 \times 323\text{ms}) \approx 71\text{ms}$

**ACTION:** Updated `docs/latency_targets.md` — revised NBS p95 target from $< 50\text{ms}$ to **$< 80\text{ms}$**. Total gRPC round-trip latency revised from $< 250\text{ms}$ to **$< 280\text{ms}$**.
