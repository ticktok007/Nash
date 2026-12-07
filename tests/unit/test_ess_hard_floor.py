"""
Unit Tests for ESS Hard Floor Guard (< 10) & BELIEF_RESET Event
===============================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Phase 2, Day 30

Verifies:
  1. Using tau=0.01 (very sharp Boltzmann likelihood) triggers ESS < 10.0.
  2. Emergency rejuvenation fires (partial_frac=0.50, n_steps=100, proposal_std=1.2).
  3. When post-emergency ESS remains < 10.0, entire filter resets to Dirichlet(ones(6))
     prior, sets belief_reset_triggered=True, and logs BELIEF_RESET to audit ledger.
  4. System does not crash or produce NaN weights, and negotiation continues cleanly.
"""

import numpy as np

from src.math_core.particle_filter import BayesianBeliefUpdater


def test_sharp_tau_0_01_triggers_ess_hard_floor_and_continues():
    """With tau=0.01 and MCMC enabled, ESS < 10 triggers emergency rejuvenation and continues."""
    pf = BayesianBeliefUpdater(
        n_particles=1000,
        tau=0.01,  # Very sharp Boltzmann -> forces catastrophic ESS collapse (< 10)
        party="vendor",
        seed=42,
        use_mcmc=True,
    )

    # Single-dimension extreme offers: u(offer; w) = w_j in [0, 1].
    # With tau=0.01, exp(w_j / 0.01) spans exp(0..100) and collapses ESS < 10 immediately.
    offers = [
        np.array([99.999, 500.0, 20.0, 6.0, 4.0, 2.0], dtype=np.float64),   # latency=1.0
        np.array([99.999, 50.0, 20.0, 36.0, 4.0, 2.0], dtype=np.float64),   # duration=1.0
        np.array([99.0, 50.0, 20.0, 6.0, 4.0, 2.0], dtype=np.float64),      # uptime=1.0
        np.array([99.999, 50.0, 0.0, 6.0, 4.0, 2.0], dtype=np.float64),     # penalty=1.0
        np.array([99.5, 250.0, 10.0, 24.0, 2.0, 1.0], dtype=np.float64),    # balanced
    ]

    guard_fired = False
    for r, offer in enumerate(offers):
        info = pf.update(offer)
        print(
            f"\n[tau=0.01 r={r}] pre_ESS={info['ess']:.2f} | "
            f"rejuv={info['rejuvenation_triggered']} | "
            f"partial_frac={info['partial_frac_used']:.2f} | "
            f"belief_reset={info['belief_reset_triggered']}"
        )

        # System must never crash or produce NaN/Inf weights
        assert np.all(np.isfinite(pf.weights))
        assert np.isclose(pf.weights.sum(), 1.0, atol=1e-6)
        assert np.all(np.isfinite(info["expected_weights"]))
        assert np.isclose(np.sum(info["expected_weights"]), 1.0, atol=1e-5)

        if info["ess"] < 10.0:
            guard_fired = True
            assert info["resampled"] is True
            assert info["rejuvenation_triggered"] is True
            assert info["partial_frac_used"] == 0.50

    assert guard_fired is True, "Expected tau=0.01 to trigger ESS < 10 hard-floor guard"


def test_belief_reset_fires_and_logs_audit_when_degeneracy_persists():
    """When post-emergency ESS remains < 10, reset to Dirichlet prior & log BELIEF_RESET."""
    audit_events = []

    def mock_audit_logger(event_type: str, payload: dict) -> None:
        audit_events.append((event_type, payload))

    # tau=0.01 with use_mcmc=False guarantees post-resample ESS remains < 10 on extreme offer
    pf = BayesianBeliefUpdater(
        n_particles=1000,
        tau=0.01,
        party="vendor",
        seed=42,
        use_mcmc=False,
        audit_logger=mock_audit_logger,
    )

    extreme_offer = np.array([99.999, 500.0, 20.0, 6.0, 4.0, 2.0], dtype=np.float64)
    info = pf.update(extreme_offer)

    assert info["ess"] < 10.0
    assert info["belief_reset_triggered"] is True
    assert len(audit_events) == 1
    assert audit_events[0][0] == "BELIEF_RESET"
    assert audit_events[0][1]["pre_ess"] < 10.0
    assert audit_events[0][1]["post_ess"] < 10.0

    # Prior reset: uniform weights and expected weights near [1/6]*6
    np.testing.assert_allclose(pf.weights, np.full(1000, 1.0 / 1000.0), atol=1e-9)
    np.testing.assert_allclose(info["expected_weights"], np.full(6, 1.0 / 6.0), atol=0.03)

    # Negotiation continues cleanly on subsequent round
    follow_up = pf.update(np.array([99.5, 200.0, 10.0, 18.0, 2.0, 1.0], dtype=np.float64))
    assert np.all(np.isfinite(follow_up["expected_weights"]))
    assert np.isclose(np.sum(follow_up["expected_weights"]), 1.0, atol=1e-5)
    assert follow_up["weight_entropy"] > 0.0
