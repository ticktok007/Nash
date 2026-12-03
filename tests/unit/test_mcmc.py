"""
Unit Tests for Metropolis-Hastings Partial Rejuvenation (src/math_core/mcmc.py)
===============================================================================
Reference: V3 Phase 2, FIX 5+6 (Roberts-Rosenthal std + 20% partial MCMC)
"""

import numpy as np

from src.math_core.mcmc import (
    ROBERTS_ROSENTHAL_STD_6D,
    metropolis_hastings_rejuvenate,
)


def test_roberts_rosenthal_default_std():
    expected = 2.38 / np.sqrt(6)
    assert np.isclose(ROBERTS_ROSENTHAL_STD_6D, expected, atol=1e-9)
    assert 0.97 <= ROBERTS_ROSENTHAL_STD_6D <= 0.98


def test_partial_rejuvenation_updates_200_and_keeps_800_unchanged():
    rng = np.random.default_rng(42)
    N = 1000
    particles = rng.dirichlet(np.ones(6), size=N)
    weights = rng.uniform(0.0, 1.0, size=N)
    weights /= weights.sum()

    target_center = np.array([0.40, 0.20, 0.15, 0.10, 0.10, 0.05])

    def log_target(w: np.ndarray) -> float:
        # Concentrated Gaussian-like log-density on the simplex around target_center
        diff = w - target_center
        return float(-35.0 * np.dot(diff, diff))

    res = metropolis_hastings_rejuvenate(
        particles=particles,
        particle_weights=weights,
        log_target_fn=log_target,
        n_steps=50,
        partial_frac=0.20,
        rng=rng,
    )

    out_particles = res["particles"]
    low_idx = res["low_indices"]
    high_mask = np.ones(N, dtype=bool)
    high_mask[low_idx] = False

    assert res["n_rejuvenated"] == 200
    assert len(low_idx) == 200
    assert out_particles.shape == (N, 6)
    # All output particles remain valid probability distributions on simplex
    np.testing.assert_allclose(out_particles.sum(axis=1), np.ones(N), atol=1e-6)
    assert np.all(out_particles >= 0.0)

    # Top 80% (800 particles) remain bit-for-bit unchanged
    np.testing.assert_array_equal(out_particles[high_mask], particles[high_mask])
    # Bottom 20% (200 particles) were mutated
    assert not np.allclose(out_particles[low_idx], particles[low_idx])

    # Acceptance rate in target [0.20, 0.50]
    acc = res["acceptance_rate"]
    print(f"\n[MH Rejuvenation] n_rejuvenated={res['n_rejuvenated']}, acceptance_rate={acc:.3f}")
    assert 0.20 <= acc <= 0.50, f"Acceptance rate {acc:.3f} outside [0.20, 0.50]"
