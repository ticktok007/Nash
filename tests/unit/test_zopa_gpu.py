"""
ZOPA Estimator — Latency Validation and Correctness Tests
=========================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Verification Requirements:
  - Test 1: GPU output within 2% of CPU reference (allow stochastic variance).
  - Test 2: Empty ZOPA detected when d_c = d_v = 0.9 (extreme disagreement).
  - Test 3: Wall-clock < 150ms for K=100, N=50000 — use torch.cuda.synchronize() before stopping timer.
  - Test 4: Volume fraction in [0, 1].
  - Test 5: Run 3x with same seed, confirm deterministic output.
"""

import time
import pytest
import numpy as np
import torch

from src.math_core.zopa_torch import ZOPAEstimatorGPU
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_LO as NUMPY_BOUNDS_LO,
    DEFAULT_BOUNDS_HI as NUMPY_BOUNDS_HI,
    compute_utility_batch_numpy,
)


@pytest.fixture
def particles_k100():
    torch.manual_seed(42)
    K = 100
    c_raw = torch.rand(K, 6, dtype=torch.float32)
    v_raw = torch.rand(K, 6, dtype=torch.float32)
    c_particles = c_raw / c_raw.sum(dim=1, keepdim=True)
    v_particles = v_raw / v_raw.sum(dim=1, keepdim=True)
    return c_particles, v_particles


# ==============================================================================
# Test 1: GPU output within 2% of CPU reference (allowing stochastic variance)
# ==============================================================================
def test_1_gpu_within_2_percent_of_cpu_reference(particles_k100):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; skipping GPU vs CPU reference test")

    c_particles, v_particles = particles_k100
    N = 50000
    d_c, d_v = 0.30, 0.30

    # GPU evaluation
    gpu_estimator = ZOPAEstimatorGPU(
        n_agreements=N, device=torch.device("cuda"), seed=101
    )
    gpu_exists, gpu_frac = gpu_estimator.estimate_zopa(
        c_particles.cuda(), v_particles.cuda(), d_c=d_c, d_v=d_v, n_agreements=N
    )

    # Independent NumPy CPU reference with different RNG stream (stochastic Monte Carlo)
    rng = np.random.default_rng(2026)
    u = rng.random((N, 6), dtype=np.float32)
    agreements_np = NUMPY_BOUNDS_LO + u * (NUMPY_BOUNDS_HI - NUMPY_BOUNDS_LO)
    agreements_np[:, 4] = np.clip(np.round(agreements_np[:, 4]), 1.0, 4.0)
    agreements_np[:, 5] = np.clip(np.round(agreements_np[:, 5]), 0.0, 2.0)

    u_c_np = compute_utility_batch_numpy(agreements_np, c_particles.numpy(), party="customer")
    u_v_np = compute_utility_batch_numpy(agreements_np, v_particles.numpy(), party="vendor")
    mask_np = (u_c_np > d_c) & (u_v_np > d_v)
    cpu_exists = bool(mask_np.any())
    cpu_frac = float(mask_np.mean())

    diff = abs(gpu_frac - cpu_frac)
    print(
        f"\n[Test 1 Parity] GPU frac={gpu_frac:.4f} | CPU ref frac={cpu_frac:.4f} | diff={diff:.4f}"
    )
    assert gpu_exists == cpu_exists
    assert diff <= 0.02, f"GPU ZOPA fraction {gpu_frac:.4f} diverged from CPU {cpu_frac:.4f} by {diff:.4f} > 0.02"


# ==============================================================================
# Test 2: Empty ZOPA detected when d_c = d_v = 0.9 (extreme disagreement)
# ==============================================================================
def test_2_empty_zopa_extreme_disagreement(particles_k100):
    c_particles, v_particles = particles_k100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    estimator = ZOPAEstimatorGPU(n_agreements=50000, device=device, seed=42)
    exists, frac = estimator.estimate_zopa(
        c_particles.to(device), v_particles.to(device), d_c=0.9, d_v=0.9, n_agreements=50000
    )

    assert exists is False, f"Expected empty ZOPA for d_c=d_v=0.9, got exists={exists} (frac={frac})"
    assert frac == 0.0, f"Expected 0.0 ZOPA fraction for d_c=d_v=0.9, got {frac}"


# ==============================================================================
# Test 3: Wall-clock < 150ms for K=100, N=50000 with torch.cuda.synchronize()
# ==============================================================================
def test_3_wallclock_under_150ms_k100_n50000(particles_k100):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available; skipping GPU wall-clock latency test")

    c_particles, v_particles = particles_k100
    c_gpu = c_particles.cuda()
    v_gpu = v_particles.cuda()

    estimator = ZOPAEstimatorGPU(n_agreements=50000, device=torch.device("cuda"), seed=42)

    # Warmup GPU kernels & allocator
    for _ in range(5):
        _ = estimator.estimate_zopa(c_gpu, v_gpu, d_c=0.30, d_v=0.30, n_agreements=50000)

    # Timed benchmark (10 runs averaged) with explicit torch.cuda.synchronize()
    n_runs = 10
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        exists, frac = estimator.estimate_zopa(
            c_gpu, v_gpu, d_c=0.30, d_v=0.30, n_agreements=50000
        )
    torch.cuda.synchronize()
    avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    print(
        f"\n[Test 3 Latency] Device={torch.cuda.get_device_name(0)} | "
        f"K=100, N=50000 | Avg Wall-Clock={avg_ms:.3f} ms (< 150.0 ms) | frac={frac:.4f}"
    )
    assert avg_ms < 150.0, f"ZOPA GPU wall-clock {avg_ms:.3f} ms exceeded 150.0 ms target"


# ==============================================================================
# Test 4: Volume fraction in [0, 1]
# ==============================================================================
@pytest.mark.parametrize("d_c,d_v", [(0.0, 0.0), (0.2, 0.2), (0.5, 0.5), (0.7, 0.7), (0.95, 0.95)])
def test_4_volume_fraction_in_unit_interval(particles_k100, d_c, d_v):
    c_particles, v_particles = particles_k100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    estimator = ZOPAEstimatorGPU(n_agreements=50000, device=device, seed=42)
    exists, frac = estimator.estimate_zopa(
        c_particles.to(device), v_particles.to(device), d_c=d_c, d_v=d_v, n_agreements=50000
    )

    assert isinstance(frac, float)
    assert 0.0 <= frac <= 1.0, f"ZOPA volume fraction {frac} out of [0, 1]"
    assert exists == (frac > 0.0)


# ==============================================================================
# Test 5: Run 3x with same seed, confirm deterministic output
# ==============================================================================
def test_5_deterministic_output_same_seed(particles_k100):
    c_particles, v_particles = particles_k100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_dev = c_particles.to(device)
    v_dev = v_particles.to(device)

    results = []
    for _ in range(3):
        estimator = ZOPAEstimatorGPU(n_agreements=50000, device=device, seed=777)
        exists, frac = estimator.estimate_zopa(
            c_dev, v_dev, d_c=0.35, d_v=0.35, n_agreements=50000
        )
        results.append((exists, frac))

    assert results[0] == results[1] == results[2], (
        f"Non-deterministic output across 3 seeded runs: {results}"
    )
