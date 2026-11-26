"""
Vectorized ZOPA (Zone of Possible Agreement) Estimator — PyTorch GPU
====================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Evaluates ZOPA feasibility and volume across K belief particles and N candidate
agreements on GPU using vectorized tensor operations:
  - Agreements [N, 6] sampled once on GPU and cached
  - u_c = compute_utility_batch(agreements, customer_particles, 'customer') -> [K, N]
  - u_v = compute_utility_batch(agreements, vendor_particles, 'vendor')     -> [K, N]
  - feasible_mask = (u_c > d_c) & (u_v > d_v)
  - Returns (zopa_exists: bool, zopa_fraction: float)
"""

import time
from typing import Dict, Optional, Tuple
import torch

from src.math_core.utility_torch import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch,
)


class ZOPAEstimatorGPU:
    """
    GPU-accelerated vectorized Zone of Possible Agreement (ZOPA) estimator.

    Pre-samples a dense grid/cloud of candidate SLA agreements on the target
    compute device (CUDA GPU if available) and evaluates joint feasibility
    against both parties' disagreement points across K belief particles.
    """

    def __init__(
        self,
        n_agreements: int = 50000,
        bounds_lo: Optional[torch.Tensor] = None,
        bounds_hi: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
        round_discrete: bool = True,
    ) -> None:
        """
        Initializes the ZOPA estimator and samples the base agreements tensor once.

        Args:
            n_agreements:   Default number of candidate agreements to sample (default: 50,000).
            bounds_lo:      Optional lower SLA bounds [6]. Defaults to DEFAULT_BOUNDS_LO.
            bounds_hi:      Optional upper SLA bounds [6]. Defaults to DEFAULT_BOUNDS_HI.
            device:         Target torch.device. Defaults to 'cuda' if available else 'cpu'.
            seed:           Optional RNG seed for reproducible agreement sampling.
            round_discrete: If True, rounds discrete terms x[4] (Support) and x[5] (Residency).
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.bounds_lo = (
            DEFAULT_BOUNDS_LO if bounds_lo is None else bounds_lo
        ).to(device=self.device, dtype=torch.float32)
        self.bounds_hi = (
            DEFAULT_BOUNDS_HI if bounds_hi is None else bounds_hi
        ).to(device=self.device, dtype=torch.float32)

        self.round_discrete = round_discrete
        self.seed = seed
        self._agreements_cache: Dict[int, torch.Tensor] = {}
        self.last_latency_ms: float = 0.0

        # Sample the primary [n_agreements, 6] tensor once on GPU/target device
        self._agreements_cache[n_agreements] = self._sample_agreements(n_agreements)

    def _sample_agreements(self, n_agreements: int) -> torch.Tensor:
        """Samples [n_agreements, 6] candidate contracts within SLA bounds on self.device."""
        if n_agreements <= 0:
            raise ValueError(f"n_agreements must be positive, got {n_agreements}")

        generator = None
        if self.seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.seed)

        u = torch.rand(
            (n_agreements, 6),
            device=self.device,
            dtype=torch.float32,
            generator=generator,
        )
        agreements = self.bounds_lo + u * (self.bounds_hi - self.bounds_lo)

        if self.round_discrete:
            # Support Tier x[4] in {1, 2, 3, 4}, Data Residency x[5] in {0, 1, 2}
            agreements[:, 4] = torch.clamp(torch.round(agreements[:, 4]), 1.0, 4.0)
            agreements[:, 5] = torch.clamp(torch.round(agreements[:, 5]), 0.0, 2.0)

        return agreements

    def get_agreements(self, n_agreements: int = 50000) -> torch.Tensor:
        """Returns cached [n_agreements, 6] agreements tensor on self.device."""
        if n_agreements not in self._agreements_cache:
            self._agreements_cache[n_agreements] = self._sample_agreements(n_agreements)
        return self._agreements_cache[n_agreements]

    def estimate_zopa(
        self,
        customer_particles: torch.Tensor,
        vendor_particles: torch.Tensor,
        d_c: float,
        d_v: float,
        n_agreements: int = 50000,
    ) -> Tuple[bool, float]:
        """
        Estimates whether a Zone of Possible Agreement exists and its feasible fraction.

        Args:
            customer_particles: Tensor[K, 6] of customer preference weight particles.
            vendor_particles:   Tensor[K, 6] of vendor preference weight particles.
            d_c:                Customer disagreement utility threshold (reservation value).
            d_v:                Vendor disagreement utility threshold (reservation value).
            n_agreements:       Number of candidate agreements to evaluate (default: 50,000).

        Returns:
            (zopa_exists, zopa_fraction):
              - zopa_exists (bool): True if at least one (particle, agreement) pair is mutually beneficial.
              - zopa_fraction (float): Mean fraction of [K, n_agreements] pairs inside ZOPA.
        """
        if customer_particles.ndim != 2 or customer_particles.shape[1] != 6:
            raise ValueError(
                f"customer_particles must have shape [K, 6], got {list(customer_particles.shape)}"
            )
        if vendor_particles.ndim != 2 or vendor_particles.shape[1] != 6:
            raise ValueError(
                f"vendor_particles must have shape [K, 6], got {list(vendor_particles.shape)}"
            )

        agreements = self.get_agreements(n_agreements)
        c_weights = customer_particles.to(device=self.device, dtype=torch.float32)
        v_weights = vendor_particles.to(device=self.device, dtype=torch.float32)

        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        with torch.no_grad():
            u_c = compute_utility_batch(
                agreements,
                c_weights,
                party="customer",
                bounds_lo=self.bounds_lo,
                bounds_hi=self.bounds_hi,
            )  # [K, n_agreements]
            u_v = compute_utility_batch(
                agreements,
                v_weights,
                party="vendor",
                bounds_lo=self.bounds_lo,
                bounds_hi=self.bounds_hi,
            )  # [K, n_agreements]

            feasible_mask = (u_c > d_c) & (u_v > d_v)
            zopa_exists = bool(feasible_mask.any().item())
            zopa_fraction = float(feasible_mask.float().mean().item())

        if is_cuda:
            torch.cuda.synchronize(self.device)
        self.last_latency_ms = (time.perf_counter() - t_start) * 1000.0

        return zopa_exists, zopa_fraction
