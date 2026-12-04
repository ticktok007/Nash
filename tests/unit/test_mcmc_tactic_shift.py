"""
MCMC Rejuvenation — Non-Stationary Opponent Tactic Shift Test
=============================================================
Reference: V3 Phase 2, Day 28
Tests that MCMC-enabled particle filter recovers belief accuracy
within 5 rounds after an opponent switches weight vector at round 10.
"""

import numpy as np
import pytest

from src.math_core.particle_filter import BayesianBeliefUpdater
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)

WEIGHTS_PHASE_1 = np.array([0.80, 0.10, 0.05, 0.025, 0.025, 0.0])   # uptime-dominant
WEIGHTS_PHASE_2 = np.array([0.0, 0.10, 0.05, 0.80, 0.025, 0.025])   # duration-dominant
SHIFT_ROUND = 10
TOTAL_ROUNDS = 25
RECOVERY_THRESHOLD = 0.15
RECOVERY_ROUNDS_MAX = 5


def _sample_offer(weights: np.ndarray, rng: np.random.Generator, tau_gen: float = 0.03) -> np.ndarray:
    """Samples a rational vendor offer from 500 candidates under Boltzmann choice."""
    n_cand = 500
    u = rng.random((n_cand, 6), dtype=np.float32)
    cands = DEFAULT_BOUNDS_LO + u * (DEFAULT_BOUNDS_HI - DEFAULT_BOUNDS_LO)
    cands[:, 4] = np.clip(np.round(cands[:, 4]), 1.0, 4.0)
    cands[:, 5] = np.clip(np.round(cands[:, 5]), 0.0, 2.0)

    utils = compute_utility_batch_numpy(
        cands, weights.reshape(1, 6).astype(np.float32), party="vendor"
    )[0].astype(np.float64)
    logits = (utils - np.max(utils)) / tau_gen
    probs = np.exp(logits)
    probs /= np.sum(probs)
    idx = int(rng.choice(n_cand, p=probs))
    return cands[idx].astype(np.float64)


def _simulate_negotiation(use_mcmc: bool, seed: int = 42) -> int:
    """
    Simulate 25 rounds with tactic shift at round 10.
    Returns the first round >= SHIFT_ROUND where L2(est, WEIGHTS_PHASE_2) < RECOVERY_THRESHOLD,
    or TOTAL_ROUNDS + 1 if not recovered.
    """
    pf = BayesianBeliefUpdater(
        n_particles=1000,
        tau=0.3,
        party="vendor",
        seed=seed,
        use_mcmc=use_mcmc,
    )
    rng = np.random.default_rng(1000 + seed)
    recovery_round = TOTAL_ROUNDS + 1

    for r in range(TOTAL_ROUNDS):
        true_w = WEIGHTS_PHASE_1 if r < SHIFT_ROUND else WEIGHTS_PHASE_2
        offer = _sample_offer(true_w, rng)
        info = pf.update(offer)

        if r >= SHIFT_ROUND:
            l2_err = float(np.linalg.norm(info["expected_weights"] - WEIGHTS_PHASE_2))
            if l2_err < RECOVERY_THRESHOLD and recovery_round > TOTAL_ROUNDS:
                recovery_round = r

    return recovery_round


def test_mcmc_recovers_within_5_rounds_after_shift():
    """MCMC=True must recover L2 < 0.15 within 5 rounds after the shift at round 10."""
    # Verify both conditions share identical reference agreement set (no confound)
    pf_mcmc = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42, use_mcmc=True)
    pf_base = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42, use_mcmc=False)
    assert pf_mcmc._ref_agreements.shape == pf_base._ref_agreements.shape, (
        "Reference agreement sets differ between conditions — results not comparable"
    )

    recovery_round = _simulate_negotiation(use_mcmc=True, seed=42)
    print(f"\n[MCMC Tactic Shift] Recovered at round {recovery_round} (shift at {SHIFT_ROUND})")
    assert recovery_round <= SHIFT_ROUND + RECOVERY_ROUNDS_MAX, (
        f"MCMC recovery took {recovery_round - SHIFT_ROUND} rounds (> {RECOVERY_ROUNDS_MAX})"
    )


def test_baseline_does_not_recover_reliably():
    """MCMC=False should NOT reliably recover within 5 rounds (documents the gap)."""
    failures = 0
    for seed in range(5):
        recovery_round = _simulate_negotiation(use_mcmc=False, seed=seed)
        if recovery_round > SHIFT_ROUND + RECOVERY_ROUNDS_MAX:
            failures += 1
    print(f"\n[Baseline No-MCMC Tactic Shift] Failed to recover within 5 rounds in {failures}/5 seeds")
    assert failures >= 3, f"Baseline should fail recovery in most seeds, only failed {failures}/5"


def test_mcmc_acceptance_rate_in_target_range():
    """MH acceptance rate must be in [0.20, 0.50] during rejuvenation."""
    pf = BayesianBeliefUpdater(
        n_particles=1000,
        tau=0.3,
        party="vendor",
        seed=42,
        use_mcmc=True,
    )
    rng = np.random.default_rng(77)

    acceptance_rates = []
    for r in range(TOTAL_ROUNDS):
        true_w = WEIGHTS_PHASE_1 if r < SHIFT_ROUND else WEIGHTS_PHASE_2
        offer = _sample_offer(true_w, rng)
        info = pf.update(offer)
        if info["rejuvenation_triggered"] and info["mcmc_acceptance_rate"] is not None:
            acceptance_rates.append(info["mcmc_acceptance_rate"])

    assert len(acceptance_rates) > 0, "Expected at least one MCMC rejuvenation event"
    mean_acc = float(np.mean(acceptance_rates))
    print(f"\n[MCMC Acceptance Rate] events={len(acceptance_rates)}, mean={mean_acc:.3f}, rates={[round(x, 3) for x in acceptance_rates]}")
    assert 0.20 <= mean_acc <= 0.50, (
        f"Mean MH acceptance rate {mean_acc:.3f} outside target [0.20, 0.50]"
    )


def test_ess_hard_floor_guard_recovers_without_nan():
    """Force ESS < 10 and verify emergency rejuvenation triggers cleanly with finite weights."""
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42, use_mcmc=True)
    # Collapse weights onto a single particle so ESS ~= 1.0 (< 10.0)
    pf.weights = np.full(1000, 1e-9, dtype=np.float64)
    pf.weights[0] = 1.0 - 999e-9
    assert pf.effective_sample_size() < 10.0

    offer = np.array([99.5, 150.0, 10.0, 18.0, 2.0, 1.0], dtype=np.float64)
    info = pf.update(offer)

    assert info["resampled"] is True
    assert info["rejuvenation_triggered"] is True
    assert info["partial_frac_used"] == 0.50
    assert np.all(np.isfinite(pf.weights))
    assert np.isclose(pf.weights.sum(), 1.0, atol=1e-6)
    assert np.all(np.isfinite(info["expected_weights"]))
    assert info["weight_entropy"] > 0.0
    assert pf.effective_sample_size() > 100.0

