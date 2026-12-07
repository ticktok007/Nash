"""
MCMC Rejuvenation Latency Spike Benchmark (100 Trials x 3 Modes)
================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Phase 2, Day 32 — Reliability & Known Limitations Report

Measures wall-clock latency (mean, p50, p95, max) across 100 trials of:
  1. Normal belief update (no rejuvenation, ESS >= N/2)
  2. Partial rejuvenation (20% particles x 50 MH steps, Roberts-Rosenthal std)
  3. Emergency rejuvenation (50% particles x 100 MH steps, proposal_std=1.2)
"""

import time
import numpy as np

from src.math_core.mcmc import ROBERTS_ROSENTHAL_STD_6D, metropolis_hastings_rejuvenate
from src.math_core.particle_filter import BayesianBeliefUpdater


def _summarize(name: str, samples_ms: list) -> dict:
    arr = np.asarray(samples_ms, dtype=np.float64)
    stats = {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }
    print(
        f"{name:<38} | mean={stats['mean']:8.2f} ms | "
        f"p50={stats['p50']:8.2f} ms | p95={stats['p95']:8.2f} ms | max={stats['max']:8.2f} ms"
    )
    return stats


def run_benchmark(n_trials: int = 100) -> None:
    print("=" * 100)
    print(f"MCMC REJUVENATION LATENCY SPIKE BENCHMARK ({n_trials} TRIALS EACH)")
    print("=" * 100)

    offer = np.array([99.5, 220.0, 10.0, 18.0, 2.0, 1.0], dtype=np.float64)

    # Setup particle filter and pre-populate offer history
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42, use_mcmc=True)
    for _ in range(5):
        pf._offer_history.append(offer)
    log_target = pf._build_log_target_fn("vendor")
    # Pre-warm _ref_log_z cache for fair normal-update measurement
    _ = pf._get_log_z("vendor")

    # ------------------------------------------------------------------
    # Mode 1: Normal belief update (no rejuvenation, ESS >= N/2)
    # ------------------------------------------------------------------
    normal_ms = []
    for _ in range(n_trials):
        pf.weights = np.full(1000, 1.0 / 1000.0, dtype=np.float64)
        pf._ema_offer_ll = None
        pf._shift_recovery_rounds = 0
        t0 = time.perf_counter()
        info = pf.update(offer)
        normal_ms.append((time.perf_counter() - t0) * 1000.0)
        assert info["rejuvenation_triggered"] is False

    s_norm = _summarize("1. Normal Update (no rejuvenation)", normal_ms)

    # ------------------------------------------------------------------
    # Mode 2: Partial rejuvenation (20% particles x 50 MH steps)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(100)
    weights_dummy = rng.uniform(0.0, 1.0, size=1000)
    weights_dummy /= weights_dummy.sum()

    partial_ms = []
    for i in range(n_trials):
        t0 = time.perf_counter()
        res = metropolis_hastings_rejuvenate(
            particles=pf.particles,
            particle_weights=weights_dummy,
            log_target_fn=log_target,
            n_steps=50,
            partial_frac=0.20,
            proposal_std=ROBERTS_ROSENTHAL_STD_6D,
            rng=np.random.default_rng(200 + i),
        )
        partial_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res["n_rejuvenated"] == 200

    s_part = _summarize("2. Partial Rejuvenation (20%, 50st)", partial_ms)

    # ------------------------------------------------------------------
    # Mode 3: Emergency rejuvenation (50% particles x 100 MH steps, std=1.2)
    # ------------------------------------------------------------------
    emergency_ms = []
    for i in range(n_trials):
        t0 = time.perf_counter()
        res = metropolis_hastings_rejuvenate(
            particles=pf.particles,
            particle_weights=weights_dummy,
            log_target_fn=log_target,
            n_steps=100,
            partial_frac=0.50,
            proposal_std=1.2,
            rng=np.random.default_rng(500 + i),
        )
        emergency_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res["n_rejuvenated"] == 500

    s_emerg = _summarize("3. Emergency Rejuvenation (50%, 100st)", emergency_ms)

    print("-" * 100)
    print(f"Partial / Normal p95 Spike Multiplier:    {s_part['p95'] / s_norm['p95']:.1f}x")
    print(f"Emergency / Normal p95 Spike Multiplier:  {s_emerg['p95'] / s_norm['p95']:.1f}x")
    print("=" * 100)


if __name__ == "__main__":
    run_benchmark(100)
