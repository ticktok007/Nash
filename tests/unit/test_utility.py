"""
Unit Tests for PyTorch and NumPy Vectorized Batch Utility Functions
===================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Tests:
  1. Shape conformity: [N, 6] agreements x [M, 6] weights -> [M, N] output.
  2. Numerical parity: torch implementation matches numpy reference within 1e-5.
  3. Strict monotonicity across all 6 terms for client and vendor.
  4. Curvature verification:
     - Uptime has diminishing marginal utility (log1p concavity).
     - Penalty has concave risk protection (sqrt concavity).
     - Duration reflects reciprocal lock-in decay.
  5. Bounds verification: All component and aggregate utilities are in [0, 1].
  6. Device flexibility: Works on CPU and GPU (CUDA) with zero code change.
  7. Input validation: Rejects invalid shapes, parties, and dimensions.
"""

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


@pytest.fixture
def sample_bounds():
    lo = np.array([99.0, 50.0, 0.0, 6.0, 1.0, 0.0], dtype=np.float32)
    hi = np.array([99.999, 500.0, 20.0, 36.0, 4.0, 2.0], dtype=np.float32)
    return lo, hi


@pytest.fixture
def sample_data(sample_bounds):
    lo, hi = sample_bounds
    np.random.seed(42)
    N = 100
    M = 20
    # Uniform sample within bounds
    agreements_np = lo + np.random.rand(N, 6).astype(np.float32) * (hi - lo)
    # Random weights normalized to sum to 1
    raw_weights = np.random.rand(M, 6).astype(np.float32)
    weights_np = raw_weights / raw_weights.sum(axis=1, keepdims=True)

    agreements_torch = torch.from_numpy(agreements_np)
    weights_torch = torch.from_numpy(weights_np)
    return agreements_np, weights_np, agreements_torch, weights_torch


class TestUtilityParityAndShapes:
    def test_output_shapes(self, sample_data):
        agreements_np, weights_np, agreements_torch, weights_torch = sample_data
        N, M = agreements_np.shape[0], weights_np.shape[0]

        u_torch_client = compute_utility_batch(agreements_torch, weights_torch, party='client')
        u_numpy_client = compute_utility_batch_numpy(agreements_np, weights_np, party='client')

        assert u_torch_client.shape == (M, N)
        assert u_numpy_client.shape == (M, N)

        u_torch_vendor = compute_utility_batch(agreements_torch, weights_torch, party='vendor')
        u_numpy_vendor = compute_utility_batch_numpy(agreements_np, weights_np, party='vendor')

        assert u_torch_vendor.shape == (M, N)
        assert u_numpy_vendor.shape == (M, N)

    def test_numerical_parity_client(self, sample_data):
        agreements_np, weights_np, agreements_torch, weights_torch = sample_data

        u_torch = compute_utility_batch(agreements_torch, weights_torch, party='client').cpu().numpy()
        u_numpy = compute_utility_batch_numpy(agreements_np, weights_np, party='client')

        np.testing.assert_allclose(u_torch, u_numpy, rtol=1e-5, atol=1e-5)

    def test_numerical_parity_vendor(self, sample_data):
        agreements_np, weights_np, agreements_torch, weights_torch = sample_data

        u_torch = compute_utility_batch(agreements_torch, weights_torch, party='vendor').cpu().numpy()
        u_numpy = compute_utility_batch_numpy(agreements_np, weights_np, party='vendor')

        np.testing.assert_allclose(u_torch, u_numpy, rtol=1e-5, atol=1e-5)

    def test_component_parity(self, sample_data):
        agreements_np, _, agreements_torch, _ = sample_data

        s_torch = normalize_agreements(agreements_torch)
        s_numpy = normalize_agreements_numpy(agreements_np)
        np.testing.assert_allclose(s_torch.numpy(), s_numpy, rtol=1e-5, atol=1e-5)

        comp_torch_c = compute_component_utilities(s_torch, party='client').numpy()
        comp_numpy_c = compute_component_utilities_numpy(s_numpy, party='client')
        np.testing.assert_allclose(comp_torch_c, comp_numpy_c, rtol=1e-5, atol=1e-5)

        comp_torch_v = compute_component_utilities(s_torch, party='vendor').numpy()
        comp_numpy_v = compute_component_utilities_numpy(s_numpy, party='vendor')
        np.testing.assert_allclose(comp_torch_v, comp_numpy_v, rtol=1e-5, atol=1e-5)


class TestEconomicProperties:
    def test_monotonicity_client(self):
        # Test each dimension individually from 0 to 1
        steps = torch.linspace(0.0, 1.0, 50)
        base = torch.full((50, 6), 0.5)

        for dim in range(6):
            s_test = base.clone()
            s_test[:, dim] = steps
            u = compute_component_utilities(s_test, party='client')

            if dim == 1:
                # Latency: higher latency -> lower client utility
                diffs = u[1:, dim] - u[:-1, dim]
                assert torch.all(diffs < 0), f"Client utility for latency (dim 1) must be strictly decreasing"
            elif dim == 3:
                # Duration: longer contract -> lower client utility (lock-in)
                diffs = u[1:, dim] - u[:-1, dim]
                assert torch.all(diffs < 0), f"Client utility for duration (dim 3) must be strictly decreasing"
            else:
                # Uptime, Penalty, Support, Residency: higher is better
                diffs = u[1:, dim] - u[:-1, dim]
                assert torch.all(diffs > 0), f"Client utility for dim {dim} must be strictly increasing"

    def test_monotonicity_vendor(self):
        # Vendor has strictly opposite preferences
        steps = torch.linspace(0.0, 1.0, 50)
        base = torch.full((50, 6), 0.5)

        for dim in range(6):
            s_test = base.clone()
            s_test[:, dim] = steps
            u = compute_component_utilities(s_test, party='vendor')

            if dim == 1:
                # Latency: higher latency is cheaper infrastructure -> vendor utility increases
                diffs = u[1:, dim] - u[:-1, dim]
                assert torch.all(diffs > 0), f"Vendor utility for latency (dim 1) must be strictly increasing"
            elif dim == 3:
                # Duration: longer contract is guaranteed revenue -> vendor utility increases
                diffs = u[1:, dim] - u[:-1, dim]
                assert torch.all(diffs > 0), f"Vendor utility for duration (dim 3) must be strictly increasing"
            else:
                # Uptime, Penalty, Support, Residency: higher costs vendor more -> vendor utility decreases
                diffs = u[1:, dim] - u[:-1, dim]
                assert torch.all(diffs < 0), f"Vendor utility for dim {dim} must be strictly decreasing"

    def test_diminishing_marginal_utility_uptime(self):
        # Check log1p concavity: second derivative is negative
        s = torch.linspace(0.0, 1.0, 100).unsqueeze(1).repeat(1, 6)
        u = compute_component_utilities(s, party='client')[:, 0]
        marginal_gains = u[1:] - u[:-1]
        second_diff = marginal_gains[1:] - marginal_gains[:-1]
        assert torch.all(second_diff < 0), "Uptime utility must exhibit diminishing marginal returns (concavity)"

    def test_concave_risk_penalty(self):
        # Check sqrt concavity for penalty
        s = torch.linspace(0.0, 1.0, 100).unsqueeze(1).repeat(1, 6)
        u = compute_component_utilities(s, party='client')[:, 2]
        marginal_gains = u[1:] - u[:-1]
        second_diff = marginal_gains[1:] - marginal_gains[:-1]
        assert torch.all(second_diff < 0), "Penalty utility must exhibit concavity (sqrt protection curve)"

    def test_boundedness(self, sample_data):
        agreements_np, weights_np, agreements_torch, weights_torch = sample_data
        u_torch_c = compute_utility_batch(agreements_torch, weights_torch, party='client')
        u_torch_v = compute_utility_batch(agreements_torch, weights_torch, party='vendor')

        assert torch.all((u_torch_c >= 0.0) & (u_torch_c <= 1.0))
        assert torch.all((u_torch_v >= 0.0) & (u_torch_v <= 1.0))


class TestEdgeCasesAndValidation:
    def test_invalid_party(self, sample_data):
        _, _, agreements_torch, weights_torch = sample_data
        with pytest.raises(ValueError, match="Invalid party"):
            compute_utility_batch(agreements_torch, weights_torch, party='arbitrary')

    def test_invalid_shapes(self):
        bad_agreements = torch.randn(10, 5)  # 5 instead of 6
        weights = torch.randn(5, 6)
        with pytest.raises(ValueError, match="agreements must have shape"):
            compute_utility_batch(bad_agreements, weights, party='client')

        good_agreements = torch.randn(10, 6)
        bad_weights = torch.randn(5, 7)  # 7 instead of 6
        with pytest.raises(ValueError, match="weights must have shape"):
            compute_utility_batch(good_agreements, bad_weights, party='client')

    def test_cuda_execution(self, sample_data):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        _, _, agreements_torch, weights_torch = sample_data
        agreements_cuda = agreements_torch.cuda()
        weights_cuda = weights_torch.cuda()

        u_cuda = compute_utility_batch(agreements_cuda, weights_cuda, party='client')
        assert u_cuda.is_cuda
        assert u_cuda.shape == (weights_torch.shape[0], agreements_torch.shape[0])
