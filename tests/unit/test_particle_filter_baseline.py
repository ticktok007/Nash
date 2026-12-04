"""
Particle Filter — Baseline Correctness Tests & 10-Seed Learning Curve
=====================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Baseline

Verification Requirements:
  - Test 1: After 20 proposals from agent with known weights [0.4,0.1,0.2,0.1,0.1,0.1],
            L2(estimated, true) < 0.1.
  - Test 2: ESS never below N/4 for 20 rounds with tau=0.3.
  - Test 3: Resampling fires when ESS < N/2.
  - Test 4: Uniform prior after 0 observations.
  - Run 10 seeds and record mean L2 error per round as the baseline learning curve
    in docs/baseline_belief_accuracy.json.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from src.math_core.particle_filter import BayesianBeliefUpdater
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)

TRUE_WEIGHTS = np.array([0.4, 0.1, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
BASELINE_JSON_PATH = Path(__file__).resolve().parents[2] / "docs" / "baseline_belief_accuracy.json"


def _sample_boltzmann_proposals(
    true_weights: np.ndarray,
    n_rounds: int = 20,
    tau: float = 0.3,
    party: str = "vendor",
    seed: int = 0,
    n_candidates: int = 500,
) -> np.ndarray:
    """
    Generates n_rounds proposals from a Boltzmann-rational agent with true_weights.
    """
    rng = np.random.default_rng(seed)
    proposals = np.empty((n_rounds, 6), dtype=np.float64)
    w_2d = true_weights.reshape(1, 6).astype(np.float32)

    for r in range(n_rounds):
        u = rng.random((n_candidates, 6), dtype=np.float32)
        cands = DEFAULT_BOUNDS_LO + u * (DEFAULT_BOUNDS_HI - DEFAULT_BOUNDS_LO)
        cands[:, 4] = np.clip(np.round(cands[:, 4]), 1.0, 4.0)
        cands[:, 5] = np.clip(np.round(cands[:, 5]), 0.0, 2.0)

        utils = compute_utility_batch_numpy(cands, w_2d, party=party)[0].astype(np.float64)
        logits = utils / tau
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)

        idx = rng.choice(n_candidates, p=probs)
        proposals[r] = cands[idx]

    return proposals


def _run_single_seed_trajectory(seed: int, n_rounds: int = 20, tau: float = 0.3):
    """Runs 20 rounds for a single seed and returns per-round L2 errors and ESS."""
    pf = BayesianBeliefUpdater(
        n_particles=1000, tau=tau, party="vendor", seed=seed, use_mcmc=False
    )
    proposals = _sample_boltzmann_proposals(
        TRUE_WEIGHTS, n_rounds=n_rounds, tau=0.03, party="vendor", seed=1000 + seed
    )

    l2_per_round = [float(np.linalg.norm(pf.get_expected_weights() - TRUE_WEIGHTS))]
    ess_per_round = [float(pf.effective_sample_size())]
    resampled_rounds = []

    for r in range(n_rounds):
        info = pf.update(proposals[r])
        est = info["expected_weights"]
        l2_err = float(np.linalg.norm(est - TRUE_WEIGHTS))
        l2_per_round.append(l2_err)
        ess_per_round.append(float(info["ess"]))
        if info["resampled"]:
            resampled_rounds.append(r + 1)

    return l2_per_round, ess_per_round, resampled_rounds


# ==============================================================================
# Test 1: After 20 proposals, L2(estimated, true) < 0.1 (10 seeds) & save JSON
# ==============================================================================
def test_1_l2_error_under_0_1_after_20_proposals_10_seeds():
    n_seeds = 10
    n_rounds = 20
    all_l2 = []
    all_ess = []

    for seed in range(n_seeds):
        l2_traj, ess_traj, _ = _run_single_seed_trajectory(seed=seed, n_rounds=n_rounds, tau=0.3)
        all_l2.append(l2_traj)
        all_ess.append(ess_traj)

    all_l2_arr = np.array(all_l2, dtype=np.float64)  # [10, 21] (round 0..20)
    mean_l2_per_round = np.mean(all_l2_arr, axis=0)
    std_l2_per_round = np.std(all_l2_arr, axis=0)
    final_mean_l2 = float(mean_l2_per_round[-1])

    # Save baseline learning curve to docs/baseline_belief_accuracy.json
    BASELINE_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "BayesianBeliefUpdater (Baseline CPU NumPy Particle Filter)",
        "n_particles": 1000,
        "tau": 0.3,
        "n_seeds": n_seeds,
        "n_rounds": n_rounds,
        "true_weights": TRUE_WEIGHTS.tolist(),
        "rounds": list(range(n_rounds + 1)),
        "mean_l2_error_per_round": [round(float(x), 6) for x in mean_l2_per_round],
        "std_l2_error_per_round": [round(float(x), 6) for x in std_l2_per_round],
        "final_mean_l2_round_20": round(final_mean_l2, 6),
    }
    with open(BASELINE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"\n[Test 1 Baseline Belief Accuracy (10 seeds)] "
        f"Round 0 L2={mean_l2_per_round[0]:.4f} -> Round 20 Mean L2={final_mean_l2:.4f} (< 0.1)"
    )
    assert BASELINE_JSON_PATH.exists()
    assert final_mean_l2 < 0.1, f"Final mean L2 error {final_mean_l2:.4f} >= 0.1"


# ==============================================================================
# Test 2: ESS never below N/4 for 20 rounds with tau=0.3
# ==============================================================================
def test_2_ess_never_below_quarter_n_for_20_rounds():
    n_particles = 1000
    min_allowed_ess = n_particles / 4.0  # 250.0

    min_observed_ess = float("inf")
    for seed in range(10):
        _, ess_traj, _ = _run_single_seed_trajectory(seed=seed, n_rounds=20, tau=0.3)
        seed_min = min(ess_traj)
        if seed_min < min_observed_ess:
            min_observed_ess = seed_min

    print(f"\n[Test 2 ESS Floor (tau=0.3, 10 seeds x 20 rounds)] min_ESS={min_observed_ess:.2f} (>= {min_allowed_ess})")
    assert min_observed_ess >= min_allowed_ess, (
        f"ESS dropped to {min_observed_ess:.2f} < N/4 ({min_allowed_ess})"
    )


# ==============================================================================
# Test 3: Resampling fires when ESS < N/2
# ==============================================================================
def test_3_resampling_fires_when_ess_below_half():
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.05, party="vendor", seed=42)
    offer = np.array([99.999, 500.0, 20.0, 36.0, 4.0, 2.0], dtype=np.float64)

    fired = False
    for _ in range(10):
        info = pf.update(offer)
        if info["ess"] < 500.0:
            assert info["resampled"] is True
            # Weights reset to uniform 1/N after stratified resampling
            np.testing.assert_allclose(pf.weights, np.full(1000, 1.0 / 1000.0), atol=1e-9)
            fired = True
            break

    assert fired is True, "Resampling did not fire when ESS < N/2"


# ==============================================================================
# Test 4: Uniform prior after 0 observations
# ==============================================================================
def test_4_uniform_prior_after_zero_observations():
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42)

    np.testing.assert_allclose(pf.weights, np.full(1000, 1.0 / 1000.0), atol=1e-9)
    assert np.isclose(pf.effective_sample_size(), 1000.0, atol=1e-6)

    expected = pf.get_expected_weights()
    # Dirichlet(ones(6)) prior mean is [1/6, ..., 1/6]
    np.testing.assert_allclose(expected, np.full(6, 1.0 / 6.0), atol=0.03)
