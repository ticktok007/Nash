"""
Unit and GPU Performance Tests for PyTorch Batch Utility Functions
===================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Verification Requirements:
  - Test 1: Torch output matches numpy reference within 1e-5 tolerance for 1000 random agreements.
  - Test 2: Monotonicity per term (increasing uptime increases customer utility monotonically across 1000 samples).
  - Test 3: Batch shape correctness — input [5000,6] x [100,6] -> output [100,5000].
  - Test 4: GPU vs CPU wall-clock on [50000,6] x [100,6] — log speedup ratio.
  - Test 5: Both parties' utilities are in [0,1] for all normalized inputs.
"""

import time
import logging
import pytest
import numpy as np
import torch

from src.math_core.utility_torch import (
    compute_utility_batch,
    compute_component_utilities,
    normalize_agreements,
    DEFAULT_BOUNDS_LO as TORCH_BOUNDS_LO,
    DEFAULT_BOUNDS_HI as TORCH_BOUNDS_HI,
)
from src.math_core.utility_numpy import (
    compute_utility_batch_numpy,
    compute_component_utilities_numpy,
    normalize_agreements_numpy,
    DEFAULT_BOUNDS_LO as NUMPY_BOUNDS_LO,
    DEFAULT_BOUNDS_HI as NUMPY_BOUNDS_HI,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# Test 1: Torch output matches numpy reference within 1e-5 for 1000 agreements
# ==============================================================================
def test_torch_numpy_parity_1000_samples():
    """
    Test 1: Torch output matches numpy reference within 1e-5 tolerance for 1000 random agreements.
    Tests both 'customer'/'client' and 'vendor' parties across multiple weight vectors.
    """
    np.random.seed(42)
    N = 1000
    M = 50

    lo = NUMPY_BOUNDS_LO
    hi = NUMPY_BOUNDS_HI

    # 1000 random agreements within realistic SLA domain bounds
    agreements_np = lo + np.random.rand(N, 6).astype(np.float32) * (hi - lo)

    # 50 random party preference weight vectors (Dirichlet-like simplex)
    raw_weights = np.random.rand(M, 6).astype(np.float32)
    weights_np = raw_weights / raw_weights.sum(axis=1, keepdims=True)

    # Convert to PyTorch tensors
    agreements_torch = torch.from_numpy(agreements_np)
    weights_torch = torch.from_numpy(weights_np)

    # 1. Customer / Client Parity
    u_torch_customer = compute_utility_batch(agreements_torch, weights_torch, party='customer').cpu().numpy()
    u_numpy_customer = compute_utility_batch_numpy(agreements_np, weights_np, party='customer')

    max_diff_customer = np.max(np.abs(u_torch_customer - u_numpy_customer))
    assert max_diff_customer < 1e-5, f"Customer utility parity failed: max diff = {max_diff_customer:.2e} >= 1e-5"
    np.testing.assert_allclose(u_torch_customer, u_numpy_customer, rtol=1e-5, atol=1e-5)

    # 2. Vendor Parity
    u_torch_vendor = compute_utility_batch(agreements_torch, weights_torch, party='vendor').cpu().numpy()
    u_numpy_vendor = compute_utility_batch_numpy(agreements_np, weights_np, party='vendor')

    max_diff_vendor = np.max(np.abs(u_torch_vendor - u_numpy_vendor))
    assert max_diff_vendor < 1e-5, f"Vendor utility parity failed: max diff = {max_diff_vendor:.2e} >= 1e-5"
    np.testing.assert_allclose(u_torch_vendor, u_numpy_vendor, rtol=1e-5, atol=1e-5)


# ==============================================================================
# Test 2: Monotonicity per term across 1000 samples
# ==============================================================================
def test_monotonicity_per_term_1000_samples():
    """
    Test 2: Monotonicity per term.
    Specifically confirms increasing uptime increases customer utility monotonically across 1000 samples.
    Also validates all other 5 terms for customer and vendor economic consistency.
    """
    N = 1000
    # Linearly increasing values from 0.0 to 1.0 (1000 points)
    steps = torch.linspace(0.0, 1.0, N, dtype=torch.float32)

    # Base baseline with mid-points (0.5) for other dimensions
    base = torch.full((N, 6), 0.5, dtype=torch.float32)

    # --- Term 0: Availability / Uptime (Key Requirement) ---
    agreements_uptime = base.clone()
    agreements_uptime[:, 0] = steps  # Uptime increasing monotonically from 0 to 1

    # Equal weights or focused uptime weight
    weights_uptime = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    u_customer_uptime = compute_component_utilities(agreements_uptime, party='customer')[:, 0]
    diffs_uptime = u_customer_uptime[1:] - u_customer_uptime[:-1]

    # Must be strictly positive for all 999 intervals
    assert torch.all(diffs_uptime > 0), "Increasing uptime must increase customer utility strictly monotonically"

    # Also test batch utility under uniform weights: [1, 6] x [1000, 6] -> [1, 1000]
    uniform_weights = torch.full((1, 6), 1.0 / 6.0, dtype=torch.float32)
    u_batch_uptime = compute_utility_batch(
        agreements_uptime, uniform_weights, party='customer',
        bounds_lo=torch.zeros(6), bounds_hi=torch.ones(6)
    )
    diffs_batch = u_batch_uptime[0, 1:] - u_batch_uptime[0, :-1]
    assert torch.all(diffs_batch > 0), "Batch utility must increase monotonically with uptime"

    # --- Validate remaining terms for economic monotonicity ---
    # Customer: Uptime (+), Latency (-), Penalty (+), Duration (-), Support (+), Residency (+)
    expected_customer_direction = [+1, -1, +1, -1, +1, +1]
    for dim in range(6):
        test_agreements = base.clone()
        test_agreements[:, dim] = steps
        comp_u = compute_component_utilities(test_agreements, party='customer')[:, dim]
        diffs = comp_u[1:] - comp_u[:-1]
        if expected_customer_direction[dim] == +1:
            assert torch.all(diffs > 0), f"Customer utility for dim {dim} must be monotonically increasing"
        else:
            assert torch.all(diffs < 0), f"Customer utility for dim {dim} must be monotonically decreasing"

    # Vendor: Exact opposite preferences
    for dim in range(6):
        test_agreements = base.clone()
        test_agreements[:, dim] = steps
        comp_u = compute_component_utilities(test_agreements, party='vendor')[:, dim]
        diffs = comp_u[1:] - comp_u[:-1]
        if expected_customer_direction[dim] == +1:
            assert torch.all(diffs < 0), f"Vendor utility for dim {dim} must be monotonically decreasing"
        else:
            assert torch.all(diffs > 0), f"Vendor utility for dim {dim} must be monotonically increasing"


# ==============================================================================
# Test 3: Batch shape correctness: [5000, 6] x [100, 6] -> [100, 5000]
# ==============================================================================
def test_batch_shape_correctness():
    """
    Test 3: Batch shape correctness — input [5000,6] x [100,6] -> output [100,5000].
    """
    N = 5000
    M = 100

    agreements = torch.randn(N, 6, dtype=torch.float32)
    weights = torch.randn(M, 6, dtype=torch.float32)

    # Execute customer batch
    u_customer = compute_utility_batch(agreements, weights, party='customer')
    assert u_customer.shape == (M, N), f"Expected shape ({M}, {N}), got {list(u_customer.shape)}"

    # Execute vendor batch
    u_vendor = compute_utility_batch(agreements, weights, party='vendor')
    assert u_vendor.shape == (M, N), f"Expected shape ({M}, {N}), got {list(u_vendor.shape)}"


# ==============================================================================
# Test 4: GPU vs CPU wall-clock on [50000, 6] x [100, 6] — log speedup ratio
# ==============================================================================
def test_gpu_vs_cpu_wallclock_benchmark():
    """
    Test 4: GPU vs CPU wall-clock on [50000,6] x [100,6] — log speedup ratio.
    Measures and logs wall-clock execution time and confirms GPU acceleration.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available; skipping GPU benchmark")

    N = 50000
    M = 100
    n_iters = 20

    # Initialize CPU tensors
    agreements_cpu = torch.randn(N, 6, dtype=torch.float32, device='cpu')
    weights_cpu = torch.rand(M, 6, dtype=torch.float32, device='cpu')
    weights_cpu = weights_cpu / weights_cpu.sum(dim=1, keepdim=True)

    # Initialize GPU tensors
    agreements_gpu = agreements_cpu.cuda()
    weights_gpu = weights_cpu.cuda()

    # --- Warmup ---
    for _ in range(5):
        _ = compute_utility_batch(agreements_cpu, weights_cpu, party='customer')
        _ = compute_utility_batch(agreements_gpu, weights_gpu, party='customer')
    torch.cuda.synchronize()

    # --- Benchmark CPU ---
    t_cpu_start = time.perf_counter()
    for _ in range(n_iters):
        _ = compute_utility_batch(agreements_cpu, weights_cpu, party='customer')
    t_cpu_total = time.perf_counter() - t_cpu_start
    t_cpu_avg_ms = (t_cpu_total / n_iters) * 1000.0

    # --- Benchmark GPU ---
    torch.cuda.synchronize()
    t_gpu_start = time.perf_counter()
    for _ in range(n_iters):
        _ = compute_utility_batch(agreements_gpu, weights_gpu, party='customer')
    torch.cuda.synchronize()
    t_gpu_total = time.perf_counter() - t_gpu_start
    t_gpu_avg_ms = (t_gpu_total / n_iters) * 1000.0

    # Calculate speedup ratio
    speedup_ratio = t_cpu_avg_ms / t_gpu_avg_ms

    # Log and print results
    gpu_name = torch.cuda.get_device_name(0)
    summary_msg = (
        f"\n{'='*70}\n"
        f"GPU vs CPU Batch Utility Benchmark [50,000 agreements x 100 weights]\n"
        f"Device:       {gpu_name}\n"
        f"CPU Latency:  {t_cpu_avg_ms:.3f} ms / solve\n"
        f"GPU Latency:  {t_gpu_avg_ms:.3f} ms / solve\n"
        f"Speedup:      {speedup_ratio:.2f}x\n"
        f"{'='*70}"
    )
    print(summary_msg)
    logger.info(summary_msg)

    # Confirm GPU speedup
    assert speedup_ratio > 1.0, f"GPU speedup ratio ({speedup_ratio:.2f}x) must exceed 1.0x"
    assert t_gpu_avg_ms < 5.0, f"GPU latency ({t_gpu_avg_ms:.3f}ms) must be well within real-time budget (<5ms)"


# ==============================================================================
# Test 5: Both parties' utilities are in [0, 1] for all normalized inputs
# ==============================================================================
def test_utilities_bounded_in_unit_interval():
    """
    Test 5: Both parties' utilities are in [0,1] for all normalized inputs.
    Tests interior points, extremes (0.0, 1.0), and arbitrary out-of-bound inputs.
    """
    torch.manual_seed(42)
    N = 2000
    M = 30

    # 1. Interior points within [0, 1]
    s_interior = torch.rand(N, 6, dtype=torch.float32)
    weights = torch.rand(M, 6, dtype=torch.float32)
    weights = weights / weights.sum(dim=1, keepdim=True)

    u_comp_c = compute_component_utilities(s_interior, party='customer')
    u_comp_v = compute_component_utilities(s_interior, party='vendor')

    assert torch.all(u_comp_c >= 0.0) and torch.all(u_comp_c <= 1.0), "Customer component utilities out of [0, 1]"
    assert torch.all(u_comp_v >= 0.0) and torch.all(u_comp_v <= 1.0), "Vendor component utilities out of [0, 1]"

    u_batch_c = compute_utility_batch(s_interior, weights, party='customer', bounds_lo=torch.zeros(6), bounds_hi=torch.ones(6))
    u_batch_v = compute_utility_batch(s_interior, weights, party='vendor', bounds_lo=torch.zeros(6), bounds_hi=torch.ones(6))

    assert torch.all(u_batch_c >= 0.0) and torch.all(u_batch_c <= 1.0), "Customer batch utility out of [0, 1]"
    assert torch.all(u_batch_v >= 0.0) and torch.all(u_batch_v <= 1.0), "Vendor batch utility out of [0, 1]"

    # 2. Extreme boundary points: all zeros and all ones
    s_extremes = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    ], dtype=torch.float32)

    u_ext_c = compute_component_utilities(s_extremes, party='customer')
    u_ext_v = compute_component_utilities(s_extremes, party='vendor')

    assert torch.all(u_ext_c >= 0.0) and torch.all(u_ext_c <= 1.0), "Customer extremes out of [0, 1]"
    assert torch.all(u_ext_v >= 0.0) and torch.all(u_ext_v <= 1.0), "Vendor extremes out of [0, 1]"

    # 3. Out-of-bounds inputs: clamped cleanly to [0, 1]
    s_oob = torch.tensor([
        [-10.0, 50.0, -5.0, 100.0, -1.0, 10.0],
        [999.0, -100.0, 50.0, -10.0, 8.0, -4.0]
    ], dtype=torch.float32)

    norm_oob = normalize_agreements(s_oob, bounds_lo=torch.zeros(6), bounds_hi=torch.ones(6))
    assert torch.all(norm_oob >= 0.0) and torch.all(norm_oob <= 1.0), "Normalized OOB inputs not clamped to [0, 1]"

    u_oob_c = compute_component_utilities(norm_oob, party='customer')
    u_oob_v = compute_component_utilities(norm_oob, party='vendor')

    assert torch.all(u_oob_c >= 0.0) and torch.all(u_oob_c <= 1.0), "Customer OOB utility out of [0, 1]"
    assert torch.all(u_oob_v >= 0.0) and torch.all(u_oob_v <= 1.0), "Vendor OOB utility out of [0, 1]"
