"""
Unit Tests for V3 Two-Stage NBS Solver (nash_solver_enterprise.py)
"""

import numpy as np
import pytest
import time
from src.math_core.nash_solver_enterprise import (
    solve,
    stage1_slsqp,
    stage2_cmaes_then_slsqp,
    round_discrete_terms,
    BOUNDS_LO,
    BOUNDS_HI
)

# Synthetic Normalized Utility Functions for 6 Terms:
# Terms: [0: Uptime, 1: Latency, 2: Penalty, 3: Duration, 4: Support, 5: Residency]

def customer_utility(x: np.ndarray, weights: np.ndarray) -> float:
    # Customer wants: higher uptime (+), lower latency (-), higher penalty (+),
    # lower duration/flexible (-), higher support (+), higher residency (+)
    u = np.zeros(6)
    u[0] = (x[0] - 99.0) / (99.999 - 99.0)           # 99.0 to 99.999
    u[1] = (500.0 - x[1]) / (500.0 - 50.0)           # 50 to 500 ms (lower is better)
    u[2] = x[2] / 20.0                               # 0 to 20%
    u[3] = (36.0 - x[3]) / (36.0 - 6.0)              # 6 to 36 mo (shorter is better)
    u[4] = (x[4] - 1.0) / 3.0                        # 1 to 4
    u[5] = x[5] / 2.0                                # 0 to 2
    return float(np.dot(u, weights))

def vendor_utility(x: np.ndarray, weights: np.ndarray) -> float:
    # Vendor wants: lower uptime/cost (-), higher latency/cheaper (+), lower penalty (+),
    # higher duration/revenue (+), lower support tier (+), lower residency (+/shared)
    u = np.zeros(6)
    u[0] = (99.999 - x[0]) / (99.999 - 99.0)
    u[1] = (x[1] - 50.0) / (500.0 - 50.0)
    u[2] = (20.0 - x[2]) / 20.0
    u[3] = (x[3] - 6.0) / (36.0 - 6.0)
    u[4] = (4.0 - x[4]) / 3.0
    u[5] = (2.0 - x[5]) / 2.0
    return float(np.dot(u, weights))


@pytest.fixture
def negotiation_setup():
    cw = np.array([0.30, 0.20, 0.15, 0.10, 0.15, 0.10])
    vw = np.array([0.20, 0.15, 0.25, 0.20, 0.10, 0.10])
    d_c = 0.15  # Disagreement point customer
    d_v = 0.15  # Disagreement point vendor
    return cw, vw, d_c, d_v


def test_discrete_rounding():
    raw_x = np.array([99.5, 120.0, 10.0, 18.0, 2.7, 1.2])
    rounded = round_discrete_terms(raw_x)
    assert rounded[4] in [1.0, 2.0, 3.0, 4.0]
    assert rounded[4] == 3.0
    assert rounded[5] in [0.0, 1.0, 2.0]
    assert rounded[5] == 1.0


def test_stage1_slsqp_convergence(negotiation_setup):
    cw, vw, d_c, d_v = negotiation_setup
    warm_start = np.array([99.5, 150.0, 10.0, 24.0, 2.0, 1.0])
    
    t0 = time.perf_counter()
    best_x, best_np, converged = stage1_slsqp(
        cw, vw, d_c, d_v, customer_utility, vendor_utility,
        n_starts=10, warm_start=warm_start
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    
    assert converged is True
    assert best_np > 0.0
    assert np.all(best_x >= BOUNDS_LO - 1e-4)
    assert np.all(best_x <= BOUNDS_HI + 1e-4)
    assert best_x[4] in [1.0, 2.0, 3.0, 4.0]
    assert best_x[5] in [0.0, 1.0, 2.0]
    print(f"\n[Test] Stage 1 SLSQP Latency: {latency_ms:.2f} ms | Best NP: {best_np:.4f}")


def test_stage2_cmaes_then_slsqp(negotiation_setup):
    cw, vw, d_c, d_v = negotiation_setup
    
    t0 = time.perf_counter()
    best_x, best_np, converged = stage2_cmaes_then_slsqp(
        cw, vw, d_c, d_v, customer_utility, vendor_utility,
        warm_start=None
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    
    assert converged is True
    assert best_np > 0.0
    assert np.all(best_x >= BOUNDS_LO - 1e-4)
    assert np.all(best_x <= BOUNDS_HI + 1e-4)
    print(f"\n[Test] Stage 2 CMA-ES + SLSQP Latency: {latency_ms:.2f} ms | Best NP: {best_np:.4f}")


def test_solve_escalation_logic(negotiation_setup):
    cw, vw, d_c, d_v = negotiation_setup
    
    # 1. Round 0 (warm_start is None) -> MUST escalate to Stage 2
    res_r0 = solve(cw, vw, d_c, d_v, customer_utility, vendor_utility, warm_start=None)
    assert res_r0['stage_used'] == 2
    assert res_r0['converged'] is True
    assert res_r0['nash_product'] > 0
    print(f"\n[Test] Round 0 (No warm-start) -> Stage {res_r0['stage_used']} | Latency: {res_r0['latency_ms']:.2f} ms")
    
    # 2. Subsequent Round with good warm-start -> Uses Stage 1
    warm_start = res_r0['agreement']
    res_r1 = solve(cw, vw, d_c, d_v, customer_utility, vendor_utility, warm_start=warm_start, rough_np_max=res_r0['nash_product'])
    assert res_r1['stage_used'] == 1
    assert res_r1['converged'] is True
    assert res_r1['latency_ms'] < 200.0  # Stage 1 fast path (< 200ms)
    print(f"[Test] Round 1 (With warm-start) -> Stage {res_r1['stage_used']} | Latency: {res_r1['latency_ms']:.2f} ms")


if __name__ == "__main__":
    pytest.main(["-v", "-s", __file__])
