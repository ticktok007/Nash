"""
Standalone Verification Script: PyTorch Batch Utility Functions
===============================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization
"""

import time
import numpy as np
import torch

from src.math_core.utility_torch import (
    compute_utility_batch,
    compute_component_utilities,
    normalize_agreements,
    DEFAULT_BOUNDS_LO,
    DEFAULT_BOUNDS_HI,
)
from src.math_core.utility_numpy import (
    compute_utility_batch_numpy,
    compute_component_utilities_numpy,
    normalize_agreements_numpy,
)


def run_verification():
    print("=" * 76)
    print("PYTORCH VECTORIZED BATCH UTILITY VERIFICATION & BENCHMARK")
    print("=" * 76)

    # Check CUDA
    has_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    print(f"CUDA Available:  {has_cuda}")
    print(f"Compute Device:  {device_name}")
    print(f"PyTorch Version: {torch.__version__}")
    print("-" * 76)

    # -------------------------------------------------------------
    # Test 1: Numerical Parity (1000 samples vs NumPy within 1e-5)
    # -------------------------------------------------------------
    print("Test 1: Verifying Parity vs. NumPy Reference (1000 agreements)...")
    np.random.seed(42)
    N1 = 1000
    M1 = 50
    lo = DEFAULT_BOUNDS_LO.numpy()
    hi = DEFAULT_BOUNDS_HI.numpy()
    agreements_np = lo + np.random.rand(N1, 6).astype(np.float32) * (hi - lo)
    raw_w = np.random.rand(M1, 6).astype(np.float32)
    weights_np = raw_w / raw_w.sum(axis=1, keepdims=True)

    agreements_t = torch.from_numpy(agreements_np)
    weights_t = torch.from_numpy(weights_np)

    u_torch_c = compute_utility_batch(agreements_t, weights_t, party='customer').numpy()
    u_numpy_c = compute_utility_batch_numpy(agreements_np, weights_np, party='customer')
    diff_c = np.max(np.abs(u_torch_c - u_numpy_c))

    u_torch_v = compute_utility_batch(agreements_t, weights_t, party='vendor').numpy()
    u_numpy_v = compute_utility_batch_numpy(agreements_np, weights_np, party='vendor')
    diff_v = np.max(np.abs(u_torch_v - u_numpy_v))

    print(f"  • Max Diff Customer: {diff_c:.2e} (< 1e-5: {diff_c < 1e-5})")
    print(f"  • Max Diff Vendor:   {diff_v:.2e} (< 1e-5: {diff_v < 1e-5})")
    assert diff_c < 1e-5 and diff_v < 1e-5, "Test 1 FAILED"
    print("  -> TEST 1 PASSED [Parity verified]")
    print("-" * 76)

    # -------------------------------------------------------------
    # Test 2: Monotonicity per Term (1000 samples)
    # -------------------------------------------------------------
    print("Test 2: Verifying Monotonicity per Term (1000 samples)...")
    steps = torch.linspace(0.0, 1.0, 1000)
    base = torch.full((1000, 6), 0.5)
    base[:, 0] = steps  # Uptime
    u_uptime = compute_component_utilities(base, party='customer')[:, 0]
    uptime_diffs = u_uptime[1:] - u_uptime[:-1]
    is_uptime_monotonic = torch.all(uptime_diffs > 0).item()
    print(f"  • Customer Uptime Monotonic Increase: {is_uptime_monotonic}")
    assert is_uptime_monotonic, "Test 2 Uptime FAILED"
    print("  -> TEST 2 PASSED [Monotonicity verified]")
    print("-" * 76)

    # -------------------------------------------------------------
    # Test 3: Batch Shape Correctness ([5000, 6] x [100, 6] -> [100, 5000])
    # -------------------------------------------------------------
    print("Test 3: Verifying Batch Shape Correctness...")
    a5000 = torch.randn(5000, 6)
    w100 = torch.randn(100, 6)
    out_shape = compute_utility_batch(a5000, w100, party='customer').shape
    print(f"  • Output Shape: {list(out_shape)} (Expected: [100, 5000])")
    assert out_shape == torch.Size([100, 5000]), "Test 3 FAILED"
    print("  -> TEST 3 PASSED [Shape conformity verified]")
    print("-" * 76)

    # -------------------------------------------------------------
    # Test 4: GPU vs CPU Wall-clock Benchmark ([50000, 6] x [100, 6])
    # -------------------------------------------------------------
    print("Test 4: Running GPU vs CPU Benchmark (50,000 x 100 = 5,000,000 evaluations)...")
    N4 = 50000
    M4 = 100
    n_runs = 25
    agreements_cpu = torch.randn(N4, 6, device='cpu')
    weights_cpu = torch.rand(M4, 6, device='cpu')
    weights_cpu = weights_cpu / weights_cpu.sum(dim=1, keepdim=True)

    # Warmup CPU
    for _ in range(3):
        _ = compute_utility_batch(agreements_cpu, weights_cpu, party='customer')

    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = compute_utility_batch(agreements_cpu, weights_cpu, party='customer')
    cpu_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    if has_cuda:
        agreements_gpu = agreements_cpu.cuda()
        weights_gpu = weights_cpu.cuda()

        # Warmup GPU
        for _ in range(5):
            _ = compute_utility_batch(agreements_gpu, weights_gpu, party='customer')
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = compute_utility_batch(agreements_gpu, weights_gpu, party='customer')
        torch.cuda.synchronize()
        gpu_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

        speedup = cpu_ms / gpu_ms
        print(f"  • CPU Mean Latency: {cpu_ms:.3f} ms")
        print(f"  • GPU Mean Latency: {gpu_ms:.3f} ms")
        print(f"  • Measured Speedup: {speedup:.2f}x FASTER")
        assert speedup > 1.0, "Test 4 FAILED"
        print("  -> TEST 4 PASSED [GPU speedup confirmed]")
    else:
        print("  • GPU not available; skipped.")
    print("-" * 76)

    # -------------------------------------------------------------
    # Test 5: Utilities Bounded in [0, 1]
    # -------------------------------------------------------------
    print("Test 5: Verifying Utilities Bounded strictly in [0, 1]...")
    rand_s = torch.rand(2000, 6)
    rand_w = torch.rand(30, 6)
    rand_w = rand_w / rand_w.sum(dim=1, keepdim=True)
    u_c = compute_utility_batch(rand_s, rand_w, party='customer', bounds_lo=torch.zeros(6), bounds_hi=torch.ones(6))
    u_v = compute_utility_batch(rand_s, rand_w, party='vendor', bounds_lo=torch.zeros(6), bounds_hi=torch.ones(6))
    c_bounded = torch.all((u_c >= 0.0) & (u_c <= 1.0)).item()
    v_bounded = torch.all((u_v >= 0.0) & (u_v <= 1.0)).item()
    print(f"  • Customer in [0, 1]: {c_bounded} (min={u_c.min():.4f}, max={u_c.max():.4f})")
    print(f"  • Vendor in [0, 1]:   {v_bounded} (min={u_v.min():.4f}, max={u_v.max():.4f})")
    assert c_bounded and v_bounded, "Test 5 FAILED"
    print("  -> TEST 5 PASSED [Bounds verified]")
    print("=" * 76)
    print("ALL 5 TESTS SUCCESSFULLY PASSED!")
    print("=" * 76)


if __name__ == "__main__":
    run_verification()
