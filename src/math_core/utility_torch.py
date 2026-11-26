"""
PyTorch Vectorized Batch Utility Functions for SLA Negotiation
==============================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Computes multi-issue contract utilities in batch over:
  - N candidate agreements: Tensor[N, 6]
  - M party weight vectors:  Tensor[M, 6]
Output:
  - Tensor[M, N] where [m, n] is utility of agreement n under weight m

Uses only PyTorch tensor ops (no Python loops):
  - Uptime (x0):   log1p (diminishing returns)
  - Latency (x1):  linear (inverse cost)
  - Penalty (x2):  sqrt (concave risk curve)
  - Duration (x3): reciprocal (flexibility vs. lock-in)
  - Support (x4):  linear (tier level)
  - Residency (x5):linear (sovereignty tier)
"""

import torch
from typing import Optional, Union

# Default domain bounds for the 6 negotiable SLA terms:
# [0] Availability / Uptime (%):      99.0 to 99.999
# [1] Latency P99 (ms):               50.0 to 500.0
# [2] Penalty Cap (%):                0.0 to 20.0
# [3] Contract Duration (months):     6.0 to 36.0
# [4] Support Response Tier:          1.0 to 4.0 (discrete: 1, 2, 3, 4)
# [5] Data Residency Level:           0.0 to 2.0 (discrete: 0, 1, 2)
DEFAULT_BOUNDS_LO = torch.tensor([99.0, 50.0,  0.0,  6.0, 1.0, 0.0], dtype=torch.float32)
DEFAULT_BOUNDS_HI = torch.tensor([99.999, 500.0, 20.0, 36.0, 4.0, 2.0], dtype=torch.float32)


def normalize_agreements(
    agreements: torch.Tensor,
    bounds_lo: Optional[torch.Tensor] = None,
    bounds_hi: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Normalizes raw agreement terms into [0, 1] across the 6 dimensions.
    """
    if bounds_lo is None:
        bounds_lo = DEFAULT_BOUNDS_LO.to(agreements.device, dtype=agreements.dtype)
    else:
        bounds_lo = bounds_lo.to(agreements.device, dtype=agreements.dtype)
        
    if bounds_hi is None:
        bounds_hi = DEFAULT_BOUNDS_HI.to(agreements.device, dtype=agreements.dtype)
    else:
        bounds_hi = bounds_hi.to(agreements.device, dtype=agreements.dtype)
        
    # Element-wise min-max scaling to [0, 1]
    denom = bounds_hi - bounds_lo
    denom = torch.where(denom == 0, torch.ones_like(denom), denom)
    normalized = (agreements - bounds_lo) / denom
    return torch.clamp(normalized, 0.0, 1.0)


def compute_component_utilities(
    s: torch.Tensor,
    party: str
) -> torch.Tensor:
    """
    Computes normalized issue-specific utility values [N, 6] from normalized terms [N, 6].
    
    Args:
        s: Normalized contract terms [N, 6], s[:, j] in [0, 1]
        party: 'client' (or 'customer') vs. 'vendor' (or 'provider')
        
    Returns:
        Tensor[N, 6] where each entry is in [0, 1]
    """
    party_clean = party.strip().lower()
    if party_clean not in ('client', 'customer', 'vendor', 'provider'):
        raise ValueError(f"Invalid party '{party}'. Must be 'client'/'customer' or 'vendor'/'provider'.")
        
    is_client = party_clean in ('client', 'customer')
    
    # Preallocate term utilities [N, 6]
    u_terms = torch.empty_like(s)
    
    # -------------------------------------------------------------
    # Term 0: Availability / Uptime (log1p: diminishing returns)
    # -------------------------------------------------------------
    # Normalized s[:, 0] in [0, 1].
    # Using log1p: log1p(s) / log1p(1.0) guarantees output in [0, 1] with diminishing returns.
    log1p_max = torch.log1p(torch.tensor(1.0, device=s.device, dtype=s.dtype))
    u_uptime = torch.log1p(s[:, 0]) / log1p_max
    u_terms[:, 0] = u_uptime if is_client else (1.0 - u_uptime)
    
    # -------------------------------------------------------------
    # Term 1: Latency P99 (linear: lower is better for client)
    # -------------------------------------------------------------
    # Client prefers lower latency (s1=0 -> u=1, s1=1 -> u=0)
    # Vendor prefers higher latency (cheaper infrastructure)
    u_terms[:, 1] = (1.0 - s[:, 1]) if is_client else s[:, 1]
    
    # -------------------------------------------------------------
    # Term 2: Penalty Cap (sqrt: concave risk/protection curve)
    # -------------------------------------------------------------
    # Client prefers higher penalty protection with concave utility sqrt(s2)
    # Vendor prefers lower penalty exposure (1 - sqrt(s2))
    u_penalty = torch.sqrt(torch.clamp(s[:, 2], min=0.0, max=1.0))
    u_terms[:, 2] = u_penalty if is_client else (1.0 - u_penalty)
    
    # -------------------------------------------------------------
    # Term 3: Duration (reciprocal: flexibility vs. lock-in)
    # -------------------------------------------------------------
    # Client dislikes long lock-in: reciprocal f(s) = (1 - s) / (1 + s)
    #   s=0 (short) -> u=1.0; s=1 (long) -> u=0.0
    # Vendor prefers long commitments: (2 * s) / (1 + s)
    #   s=0 (short) -> u=0.0; s=1 (long) -> u=1.0
    # Both formulas strictly map [0, 1] to [0, 1] using reciprocal 1 / (1 + s)
    recip = 1.0 / (1.0 + s[:, 3])
    u_duration_client = 2.0 * (recip - 0.5)  # (1 - s) / (1 + s)
    u_terms[:, 3] = u_duration_client if is_client else (1.0 - u_duration_client)
    
    # -------------------------------------------------------------
    # Term 4: Support Tier (linear: higher tier is better for client)
    # -------------------------------------------------------------
    # Client prefers higher tier (s4=1 -> u=1)
    # Vendor prefers lower headcount cost (s4=0 -> u=1)
    u_terms[:, 4] = s[:, 4] if is_client else (1.0 - s[:, 4])
    
    # -------------------------------------------------------------
    # Term 5: Data Residency (linear: higher sovereignty is better)
    # -------------------------------------------------------------
    # Client prefers dedicated/sovereign enclave (s5=1 -> u=1)
    # Vendor prefers multi-tenant efficiency (s5=0 -> u=1)
    u_terms[:, 5] = s[:, 5] if is_client else (1.0 - s[:, 5])
    
    return torch.clamp(u_terms, 0.0, 1.0)


def compute_utility_batch(
    agreements: torch.Tensor,
    weights: torch.Tensor,
    party: str,
    bounds_lo: Optional[torch.Tensor] = None,
    bounds_hi: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Vectorized computation of utility values for N agreements across M weight vectors.
    
    Args:
        agreements: Tensor of shape [N, 6] (raw or normalized agreement terms)
        weights:    Tensor of shape [M, 6] (issue weight vectors, typically sum to 1)
        party:      'client' (customer) or 'vendor' (provider)
        bounds_lo:  Optional min bounds [6] for normalization
        bounds_hi:  Optional max bounds [6] for normalization
        
    Returns:
        Tensor of shape [M, N] where [m, n] is the utility of agreement n under weight vector m.
    """
    if agreements.ndim != 2 or agreements.shape[1] != 6:
        raise ValueError(f"agreements must have shape [N, 6], got {list(agreements.shape)}")
    if weights.ndim != 2 or weights.shape[1] != 6:
        raise ValueError(f"weights must have shape [M, 6], got {list(weights.shape)}")
        
    # Match device and dtype
    if weights.device != agreements.device:
        weights = weights.to(agreements.device)
    if weights.dtype != agreements.dtype:
        weights = weights.to(dtype=agreements.dtype)
        
    # Step 1: Normalize agreements to [0, 1] without Python loops
    s = normalize_agreements(agreements, bounds_lo=bounds_lo, bounds_hi=bounds_hi)
    
    # Step 2: Compute component utilities [N, 6] using PyTorch ops
    u_terms = compute_component_utilities(s, party=party)
    
    # Step 3: Compute weighted sum across terms for all M weights and N agreements
    # Matrix multiplication: [M, 6] @ [6, N] -> [M, N]
    # No loops: single BLAS GEMM call
    utilities = torch.matmul(weights, u_terms.t())
    
    return utilities
