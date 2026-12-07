# System Reliability & Failure-Mode Report

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/reliability_report.md`  
**Status:** Active (Initiated in Phase 2, Day 32; extended in Phases 3–6)  
**Benchmark Script:** `scripts/benchmark_rejuvenation_latency.py`  
**Environment:** ArchWSL (WSL2), Python 3.11 (`nash-agent`), CPU NumPy Particle Filter ($N = 1{,}000$)

---

## 1. Known Limitations: MCMC Rejuvenation Latency

While partial Metropolis-Hastings (MH) rejuvenation (V3 FIX 5 + FIX 6) is essential for recovering opponent weight estimates after mid-negotiation tactic shifts (`docs/mcmc_vs_baseline_tactic_shift.md`), running sequential CPU-based MH chains introduces a substantial, non-negligible latency spike relative to normal importance-reweighting rounds.

### 1.1 Empirical Latency Measurements (100 Trials per Mode)

Measured via `scripts/benchmark_rejuvenation_latency.py` across $100$ independent trials for each execution path:

| Execution Mode | MH Evaluations | Mean | p50 | p95 | Max | Spike vs. Normal (p95) | vs. `2.0 s` `GRPC_TIMEOUT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Normal Belief Update** (no rejuvenation) | `0` | `1.67 ms` | **`1.17 ms`** | **`3.10 ms`** | `15.97 ms` | $1.0\times$ | **PASS** ($645\times$ headroom) |
| **2. Partial Rejuvenation** (20% particles $\times$ 50 steps) | `10,000` | `597.16 ms` | **`587.74 ms`** | **`673.33 ms`** | `779.54 ms` | **`217.1×`** | **PASS** ($3.0\times$ headroom) |
| **3. Emergency Rejuvenation** (50% particles $\times$ 100 steps, `std=1.2`) | `50,000` | `2,956.09 ms` | **`2,918.87 ms`** | **`3,226.47 ms`** | `3,344.40 ms` | **`1,040.4×`** | **EXCEEDS DEADLINE** ($1.61\times$ over) |

### 1.2 Operational Impact & Honest Risk Assessment

1. **Partial Rejuvenation (`673.33 ms` p95):**
   - Represents a **`217.1×` latency spike** compared to normal updates (`3.10 ms` p95).
   - Remains comfortably below the `1,000 ms` partial rejuvenation budget (`docs/latency_targets.md`) and well inside the `2.0 s` gRPC hard timeout (`GRPC_TIMEOUT=2.0`), so normal resampling rounds (`ESS < N/2`) complete reliably without RPC failure.
2. **Emergency Rejuvenation (`3,226.47 ms` p95 — Known Deadline Risk):**
   - Represents a **`1,040.4×` latency spike** over normal updates and **exceeds the `2.0 s` gRPC hard timeout** (`DEADLINE_EXCEEDED` risk if triggered synchronously inside a gRPC `BatchUpdateBelief` call).
   - In standard operation ($\tau = 0.3$), empirical stress testing across 50 negotiations (`1,250` total rounds in `docs/belief_accuracy_mcmc_v3.json`) observed **`0` emergency / `BELIEF_RESET` events (`0.000%` per round)**. Emergency rejuvenation only triggers under extreme degeneracy (e.g., adversarial/misconfigured $\tau \le 0.01$ where $\text{ESS} < 10$).
3. **Why Full 100% Rejuvenation Was Rejected (FIX 6):**
   - Full rejuvenation ($1{,}000 \times 50 = 50{,}000$ evaluations) has the exact same compute footprint as emergency rejuvenation (`~3.0 s`–`5.0 s`), which would cause routine `DEADLINE_EXCEEDED` failures on every resampling round.

### 1.3 Mitigation Roadmap

- **Current Guard (Phase 2):** Keep default `partial_frac = 0.20, n_steps = 50` (`673.33 ms` p95 $< 2.0\text{ s}$) and enforce `GRPC_TIMEOUT=2.0` with graceful client-side fallback (FIX 2).
- **Future Optimization (Post-Phase 2):** Port the MH inner loop from per-particle Python/NumPy loops to batched PyTorch CUDA tensor proposals (`[200, 6]` / `[500, 6]` in parallel on the RTX 3050), which is expected to compress both partial and emergency rejuvenation spikes below `< 50 ms`.
