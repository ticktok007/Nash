"""
Unit Tests for NashSolverCMAES (CMA-ES Global + SLSQP Polish)
==============================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization
"""

import numpy as np
import pytest

from src.math_core.nash_cmaes import NashSolverCMAES
from src.math_core.utility_numpy import DEFAULT_BOUNDS_HI, DEFAULT_BOUNDS_LO


@pytest.fixture
def balanced_weights():
    cw = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10], dtype=np.float64)
    vw = np.array([0.15, 0.25, 0.20, 0.20, 0.10, 0.10], dtype=np.float64)
    return cw, vw


def test_cmaes_finds_feasible_nash_bargaining_solution(balanced_weights):
    cw, vw = balanced_weights
    solver = NashSolverCMAES(seed=42)

    agreement, np_val, cmaes_conv, slsqp_conv = solver.solve(
        cw=cw, vw=vw, d_c=0.25, d_v=0.25
    )

    assert agreement.shape == (6,)
    assert np.all(agreement >= DEFAULT_BOUNDS_LO - 1e-6)
    assert np.all(agreement <= DEFAULT_BOUNDS_HI + 1e-6)
    # Discrete terms rounded cleanly
    assert agreement[4] in (1.0, 2.0, 3.0, 4.0)
    assert agreement[5] in (0.0, 1.0, 2.0)
    assert np_val > 0.05
    assert cmaes_conv is True
    assert slsqp_conv is True


def test_cmaes_clamps_infeasible_disagreement_to_zero(balanced_weights):
    cw, vw = balanced_weights
    solver = NashSolverCMAES(seed=42)

    agreement, np_val, cmaes_conv, slsqp_conv = solver.solve(
        cw=cw, vw=vw, d_c=0.95, d_v=0.95
    )

    assert agreement.shape == (6,)
    assert np_val == 0.0
    assert cmaes_conv is False
    assert slsqp_conv is False


def test_cmaes_warm_start_from_previous_solution(balanced_weights):
    cw, vw = balanced_weights
    solver = NashSolverCMAES(seed=42)

    # Round 0 cold-start
    ag0, np0, conv0, _ = solver.solve(cw=cw, vw=vw, d_c=0.25, d_v=0.25)
    assert conv0 is True

    # Round 1 warm-start from ag0 with slightly shifted weights
    cw_next = np.array([0.32, 0.23, 0.15, 0.10, 0.10, 0.10], dtype=np.float64)
    ag1, np1, conv1, slsqp1 = solver.solve(
        cw=cw_next, vw=vw, d_c=0.25, d_v=0.25, previous_solution=ag0
    )

    assert conv1 is True
    assert slsqp1 is True
    assert np1 > 0.05
    assert ag1.shape == (6,)


def test_cmaes_latency_within_round_budget(balanced_weights):
    cw, vw = balanced_weights
    solver = NashSolverCMAES(seed=42)

    _, np_val, _, _ = solver.solve(cw=cw, vw=vw, d_c=0.25, d_v=0.25)
    print(f"\n[NashSolverCMAES] np={np_val:.5f}, latency={solver.last_latency_ms:.2f} ms")
    assert solver.last_latency_ms < 500.0
