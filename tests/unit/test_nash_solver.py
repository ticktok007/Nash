"""
NBS Solver — Nash Axioms & Latency Benchmark Tests
===================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Verification Requirements:
  - Test 1 (Symmetry): identical utility functions and disagreement points -> equal utility at solution within 1e-3.
  - Test 2 (Pareto): 10k random feasible agreements, none strictly dominates solution.
  - Test 3 (Rationality): both parties exceed disagreement points.
  - Test 4 (Warm-start speedup): warm-start vs. cold-start over 20 sequential problems — log iteration count reduction.
  - Test 5 (Latency): p95 wall-clock < 50ms for 100 consecutive solves.
"""

import time
import numpy as np
import pytest

from src.math_core.nash_cmaes import NashSolverCMAES
from src.math_core.nash_solver_enterprise import solve as solve_two_stage
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)


def _eval_customer(x: np.ndarray, cw: np.ndarray) -> float:
    return float(
        compute_utility_batch_numpy(
            x.reshape(1, 6).astype(np.float32),
            cw.reshape(1, 6).astype(np.float32),
            party="customer",
        )[0, 0]
    )


def _eval_vendor(x: np.ndarray, vw: np.ndarray) -> float:
    return float(
        compute_utility_batch_numpy(
            x.reshape(1, 6).astype(np.float32),
            vw.reshape(1, 6).astype(np.float32),
            party="vendor",
        )[0, 0]
    )


# ==============================================================================
# Test 1 (Symmetry): Identical weights & disagreement points -> equal utilities
# ==============================================================================
def test_1_symmetry_axiom():
    cw = np.full(6, 1.0 / 6.0, dtype=np.float64)
    vw = np.full(6, 1.0 / 6.0, dtype=np.float64)
    d_c = 0.20
    d_v = 0.20

    # Continuous NBS without integer discretization artifacts tests exact Nash Symmetry
    solver = NashSolverCMAES(round_discrete=False, seed=42)
    agreement, np_val, cmaes_conv, slsqp_conv = solver.solve(
        cw=cw, vw=vw, d_c=d_c, d_v=d_v
    )

    u_c = _eval_customer(agreement, cw)
    u_v = _eval_vendor(agreement, vw)
    diff = abs(u_c - u_v)

    print(f"\n[Test 1 Symmetry] u_c={u_c:.5f}, u_v={u_v:.5f}, |u_c - u_v|={diff:.2e}, np={np_val:.5f}")
    assert cmaes_conv is True
    assert slsqp_conv is True
    assert diff < 1e-3, f"Symmetry violated: |u_c - u_v| = {diff:.5f} >= 1e-3"


# ==============================================================================
# Test 2 (Pareto): 10k random feasible agreements, none strictly dominates solution
# ==============================================================================
def test_2_pareto_optimality_10k_samples():
    cw = np.array([0.35, 0.25, 0.15, 0.10, 0.10, 0.05], dtype=np.float64)
    vw = np.array([0.10, 0.20, 0.25, 0.25, 0.10, 0.10], dtype=np.float64)
    d_c, d_v = 0.20, 0.20

    solver = NashSolverCMAES(round_discrete=False, seed=42)
    agreement, np_val, _, _ = solver.solve(cw=cw, vw=vw, d_c=d_c, d_v=d_v)

    u_c_sol = _eval_customer(agreement, cw)
    u_v_sol = _eval_vendor(agreement, vw)

    # Sample 10,000 random agreements across SLA domain
    rng = np.random.default_rng(123)
    N = 10000
    rand_agreements = (
        DEFAULT_BOUNDS_LO
        + rng.random((N, 6), dtype=np.float32) * (DEFAULT_BOUNDS_HI - DEFAULT_BOUNDS_LO)
    )

    u_c_rand = compute_utility_batch_numpy(
        rand_agreements, cw.reshape(1, 6).astype(np.float32), party="customer"
    )[0]
    u_v_rand = compute_utility_batch_numpy(
        rand_agreements, vw.reshape(1, 6).astype(np.float32), party="vendor"
    )[0]

    feasible = (u_c_rand > d_c) & (u_v_rand > d_v)
    strictly_dominating = (
        feasible & (u_c_rand > u_c_sol + 1e-5) & (u_v_rand > u_v_sol + 1e-5)
    )

    n_dom = int(np.sum(strictly_dominating))
    print(
        f"\n[Test 2 Pareto] u_c_sol={u_c_sol:.4f}, u_v_sol={u_v_sol:.4f} | "
        f"feasible_samples={int(np.sum(feasible))}/10000 | dominating={n_dom}"
    )
    assert np_val > 0.0
    assert n_dom == 0, f"Found {n_dom} feasible agreements strictly dominating NBS solution"


# ==============================================================================
# Test 3 (Rationality): Both parties strictly exceed disagreement points
# ==============================================================================
def test_3_individual_rationality():
    cw = np.array([0.30, 0.20, 0.15, 0.15, 0.10, 0.10], dtype=np.float64)
    vw = np.array([0.15, 0.25, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
    d_c, d_v = 0.25, 0.30

    solver = NashSolverCMAES(round_discrete=True, seed=42)
    agreement, np_val, cmaes_conv, slsqp_conv = solver.solve(
        cw=cw, vw=vw, d_c=d_c, d_v=d_v
    )

    u_c = _eval_customer(agreement, cw)
    u_v = _eval_vendor(agreement, vw)

    print(
        f"\n[Test 3 Rationality] u_c={u_c:.4f} > d_c={d_c:.4f} | "
        f"u_v={u_v:.4f} > d_v={d_v:.4f} | NP={np_val:.4f}"
    )
    assert cmaes_conv is True
    assert slsqp_conv is True
    assert u_c > d_c, f"Customer utility {u_c:.4f} <= disagreement {d_c:.4f}"
    assert u_v > d_v, f"Vendor utility {u_v:.4f} <= disagreement {d_v:.4f}"


# ==============================================================================
# Test 4 (Warm-start speedup): 20 sequential problems — log iteration reduction
# ==============================================================================
def test_4_warm_start_iteration_reduction():
    rng = np.random.default_rng(42)
    base_cw = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10], dtype=np.float64)
    base_vw = np.array([0.15, 0.25, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
    d_c, d_v = 0.20, 0.20

    cold_iters = []
    warm_iters = []
    prev_ag = None

    for step in range(20):
        # Smooth sequential belief evolution across 20 negotiation rounds
        noise = rng.normal(0.0, 0.015, size=6)
        cw = np.clip(base_cw + noise, 0.05, 1.0)
        cw /= cw.sum()

        cold_solver = NashSolverCMAES(seed=100 + step)
        ag_cold, _, _, _ = cold_solver.solve(cw=cw, vw=base_vw, d_c=d_c, d_v=d_v)
        cold_iters.append(cold_solver.last_cmaes_iters)

        warm_solver = NashSolverCMAES(seed=100 + step)
        ag_warm, _, _, _ = warm_solver.solve(
            cw=cw, vw=base_vw, d_c=d_c, d_v=d_v, previous_solution=prev_ag
        )
        warm_iters.append(warm_solver.last_cmaes_iters)
        prev_ag = ag_warm if step > 0 else ag_cold

    avg_cold = float(np.mean(cold_iters))
    avg_warm = float(np.mean(warm_iters[1:]))  # rounds 1..19 have warm-start
    reduction_pct = ((avg_cold - avg_warm) / avg_cold) * 100.0

    print(
        f"\n[Test 4 Warm-Start] Avg Cold CMA-ES Iters={avg_cold:.1f} | "
        f"Avg Warm CMA-ES Iters={avg_warm:.1f} | Iteration Reduction={reduction_pct:.1f}%"
    )
    assert avg_warm < avg_cold, (
        f"Expected warm-start ({avg_warm:.1f} iters) < cold-start ({avg_cold:.1f} iters)"
    )


# ==============================================================================
# Test 5 (Latency): p95 wall-clock < 50ms for 100 consecutive solves
# ==============================================================================
def test_5_p95_latency_under_50ms_100_solves():
    rng = np.random.default_rng(7)
    base_cw = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10], dtype=np.float64)
    base_vw = np.array([0.15, 0.25, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
    d_c, d_v = 0.20, 0.20

    latencies_ms = []
    warm_start = None

    for round_idx in range(100):
        cw = np.clip(base_cw + rng.normal(0.0, 0.01, size=6), 0.05, 1.0)
        cw /= cw.sum()

        t0 = time.perf_counter()
        res = solve_two_stage(
            cw=cw,
            vw=base_vw,
            d_c=d_c,
            d_v=d_v,
            u_c_fn=_eval_customer,
            u_v_fn=_eval_vendor,
            warm_start=warm_start,
            rough_np_max=0.10,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        warm_start = res["agreement"]
        assert res["nash_product"] > 0.0

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    mean_ms = float(np.mean(latencies_ms))

    print(
        f"\n[Test 5 Latency (100 consecutive solves)] "
        f"mean={mean_ms:.2f} ms | p50={p50:.2f} ms | p95={p95:.2f} ms (< 50.0 ms)"
    )
    assert p95 < 50.0, f"p95 latency {p95:.2f} ms exceeded 50.0 ms target"
