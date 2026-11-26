"""
Unit & GPU Performance Tests for Vectorized ZOPA Estimator
==========================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization
"""

import pytest
import torch

from src.math_core.zopa_torch import ZOPAEstimatorGPU


@pytest.fixture
def sample_particles():
    torch.manual_seed(42)
    K = 100
    c_raw = torch.rand(K, 6, dtype=torch.float32)
    v_raw = torch.rand(K, 6, dtype=torch.float32)
    c_particles = c_raw / c_raw.sum(dim=1, keepdim=True)
    v_particles = v_raw / v_raw.sum(dim=1, keepdim=True)
    return c_particles, v_particles


def test_zopa_exists_with_moderate_thresholds(sample_particles):
    c_particles, v_particles = sample_particles
    estimator = ZOPAEstimatorGPU(n_agreements=50000, seed=123)

    exists, frac = estimator.estimate_zopa(
        c_particles, v_particles, d_c=0.25, d_v=0.25, n_agreements=50000
    )

    assert isinstance(exists, bool)
    assert isinstance(frac, float)
    assert exists is True
    assert 0.0 < frac <= 1.0


def test_zopa_empty_with_impossible_thresholds(sample_particles):
    c_particles, v_particles = sample_particles
    estimator = ZOPAEstimatorGPU(n_agreements=50000, seed=123)

    exists, frac = estimator.estimate_zopa(
        c_particles, v_particles, d_c=0.95, d_v=0.95, n_agreements=50000
    )

    assert exists is False
    assert frac == 0.0


def test_agreements_sampled_once_and_cached(sample_particles):
    c_particles, v_particles = sample_particles
    estimator = ZOPAEstimatorGPU(n_agreements=50000, seed=123)

    tensor_ref_1 = estimator.get_agreements(50000)
    estimator.estimate_zopa(c_particles, v_particles, d_c=0.3, d_v=0.3, n_agreements=50000)
    tensor_ref_2 = estimator.get_agreements(50000)

    assert tensor_ref_1.shape == (50000, 6)
    assert tensor_ref_1 is tensor_ref_2


def test_zopa_monotonicity_wrt_disagreement_points(sample_particles):
    c_particles, v_particles = sample_particles
    estimator = ZOPAEstimatorGPU(n_agreements=50000, seed=123)

    _, frac_low = estimator.estimate_zopa(c_particles, v_particles, d_c=0.2, d_v=0.2)
    _, frac_mid = estimator.estimate_zopa(c_particles, v_particles, d_c=0.4, d_v=0.4)
    _, frac_high = estimator.estimate_zopa(c_particles, v_particles, d_c=0.6, d_v=0.6)

    assert frac_low >= frac_mid >= frac_high


def test_zopa_invalid_particle_shapes():
    estimator = ZOPAEstimatorGPU(n_agreements=1000, seed=123)
    bad_c = torch.rand(10, 5)
    good_v = torch.rand(10, 6)
    with pytest.raises(ValueError, match="customer_particles must have shape"):
        estimator.estimate_zopa(bad_c, good_v, d_c=0.3, d_v=0.3, n_agreements=1000)

    good_c = torch.rand(10, 6)
    bad_v = torch.rand(10, 7)
    with pytest.raises(ValueError, match="vendor_particles must have shape"):
        estimator.estimate_zopa(good_c, bad_v, d_c=0.3, d_v=0.3, n_agreements=1000)


def test_zopa_gpu_latency_budget(sample_particles):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; skipping GPU ZOPA latency check")

    c_particles, v_particles = sample_particles
    c_gpu = c_particles.cuda()
    v_gpu = v_particles.cuda()

    estimator = ZOPAEstimatorGPU(n_agreements=50000, device=torch.device("cuda"), seed=123)

    # Warmup
    for _ in range(3):
        estimator.estimate_zopa(c_gpu, v_gpu, d_c=0.3, d_v=0.3, n_agreements=50000)

    # Timed run
    exists, frac = estimator.estimate_zopa(c_gpu, v_gpu, d_c=0.3, d_v=0.3, n_agreements=50000)
    latency_ms = estimator.last_latency_ms

    print(
        f"\n[ZOPA GPU] Device={torch.cuda.get_device_name(0)} | "
        f"[100, 6] x [50000, 6] -> exists={exists}, frac={frac:.4f}, latency={latency_ms:.3f} ms"
    )
    assert latency_ms < 150.0, f"ZOPA latency {latency_ms:.3f}ms exceeded 150ms budget"
