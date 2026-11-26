"""
Unit Tests for Baseline BayesianBeliefUpdater (CPU NumPy Particle Filter)
=========================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Baseline
"""

import numpy as np
import pytest

from src.math_core.particle_filter import BayesianBeliefUpdater


def test_initialization_dirichlet_and_uniform_weights():
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42)

    assert pf.particles.shape == (1000, 6)
    assert pf.weights.shape == (1000,)
    # All particles lie on the 6D probability simplex
    np.testing.assert_allclose(pf.particles.sum(axis=1), np.ones(1000), atol=1e-6)
    assert np.all(pf.particles >= 0.0)
    # Uniform initial weights
    np.testing.assert_allclose(pf.weights, np.full(1000, 1.0 / 1000.0), atol=1e-9)
    assert np.isclose(pf.effective_sample_size(), 1000.0, atol=1e-6)


def test_expected_weights_and_uncertainty_shapes_and_bounds():
    pf = BayesianBeliefUpdater(n_particles=1000, seed=42)

    mean_w = pf.get_expected_weights()
    var_w = pf.get_weight_uncertainty()

    assert mean_w.shape == (6,)
    assert var_w.shape == (6,)
    assert np.isclose(mean_w.sum(), 1.0, atol=1e-6)
    # Dirichlet(ones(6)) has theoretical mean 1/6 ~ 0.1667
    np.testing.assert_allclose(mean_w, np.full(6, 1.0 / 6.0), atol=0.03)
    assert np.all(var_w > 0.0)


def test_boltzmann_update_shifts_belief_toward_offered_priorities():
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.3, party="vendor", seed=42)
    initial_mean = pf.get_expected_weights().copy()

    # Vendor offer strongly favoring high latency (500ms -> vendor u_1 = 1.0)
    # and long duration (36mo -> vendor u_3 = 1.0), while keeping uptime low (99.0 -> vendor u_0 = 1.0)
    # Specifically test an offer that gives vendor 1.0 on latency & duration, 0.0 on others:
    # Latency=500 (s1=1 -> v_u1=1), Duration=36 (s3=1 -> v_u3=1),
    # Uptime=99.999 (s0=1 -> v_u0=0), Penalty=20 (s2=1 -> v_u2=0), Support=4 (s4=1 -> v_u4=0), Residency=2 (s5=1 -> v_u5=0)
    offer = np.array([99.999, 500.0, 20.0, 36.0, 4.0, 2.0], dtype=np.float64)

    for _ in range(5):
        info = pf.update(offer)

    updated_mean = pf.get_expected_weights()
    assert np.isclose(updated_mean.sum(), 1.0, atol=1e-6)
    # Weights on latency (dim 1) and duration (dim 3) should increase relative to initial
    assert updated_mean[1] > initial_mean[1]
    assert updated_mean[3] > initial_mean[3]
    assert "ess" in info and "resampled" in info


def test_stratified_resampling_triggers_when_ess_below_half():
    # Sharp temperature tau=0.05 triggers fast weight concentration -> ESS < N/2
    pf = BayesianBeliefUpdater(n_particles=1000, tau=0.05, party="vendor", seed=42)
    offer = np.array([99.999, 500.0, 20.0, 36.0, 4.0, 2.0], dtype=np.float64)

    resampled_any = False
    for _ in range(5):
        info = pf.update(offer)
        if info["resampled"]:
            resampled_any = True
            # After stratified resampling, weights are reset to uniform
            np.testing.assert_allclose(pf.weights, np.full(1000, 1.0 / 1000.0), atol=1e-9)
            assert info["ess"] < 500.0

    assert resampled_any is True


def test_invalid_init_params():
    with pytest.raises(ValueError):
        BayesianBeliefUpdater(n_particles=0)
    with pytest.raises(ValueError):
        BayesianBeliefUpdater(tau=0.0)
