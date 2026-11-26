"""
NumPy Reference Batch Utility Functions for SLA Negotiation
===========================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Reference implementation of multi-issue contract utilities in NumPy for:
  - Cross-validation against PyTorch vectorized batch implementation (utility_torch.py)
  - Unit test numerical parity verification
  - Fallback CPU evaluation if PyTorch / GPU is unavailable

Computes multi-issue contract utilities in batch over:
  - N candidate agreements: ndarray[N, 6]
  - M party weight vectors:  ndarray[M, 6]
Output:
  - ndarray[M, N] where [m, n] is utility of agreement n under weight m

Uses only NumPy vector operations (no Python loops):
  - Uptime (x0):   log1p (diminishing returns)
  - Latency (x1):  linear (inverse cost)
  - Penalty (x2):  sqrt (concave risk curve)
  - Duration (x3): reciprocal (flexibility vs. lock-in)
  - Support (x4):  linear (tier level)
  - Residency (x5):linear (sovereignty tier)
"""

import numpy as np
from typing import Optional

# Default domain bounds for the 6 negotiable SLA terms:
# [0] Availability / Uptime (%):      99.0 to 99.999
# [1] Latency P99 (ms):               50.0 to 500.0
# [2] Penalty Cap (%):                0.0 to 20.0
# [3] Contract Duration (months):     6.0 to 36.0
# [4] Support Response Tier:          1.0 to 4.0 (discrete: 1, 2, 3, 4)
# [5] Data Residency Level:           0.0 to 2.0 (discrete: 0, 1, 2)
DEFAULT_BOUNDS_LO = np.array([99.0, 50.0,  0.0,  6.0, 1.0, 0.0], dtype=np.float32)
DEFAULT_BOUNDS_HI = np.array([99.999, 500.0, 20.0, 36.0, 4.0, 2.0], dtype=np.float32)


def normalize_agreements_numpy(
    agreements: np.ndarray,
    bounds_lo: Optional[np.ndarray] = None,
    bounds_hi: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Normalizes raw agreement terms into [0, 1] across the 6 dimensions using NumPy.
    """
    if bounds_lo is None:
        bounds_lo = DEFAULT_BOUNDS_LO
    else:
        bounds_lo = np.asarray(bounds_lo, dtype=np.float32)

    if bounds_hi is None:
        bounds_hi = DEFAULT_BOUNDS_HI
    else:
        bounds_hi = np.asarray(bounds_hi, dtype=np.float32)

    denom = bounds_hi - bounds_lo
    denom = np.where(denom == 0, 1.0, denom)
    normalized = (agreements - bounds_lo) / denom
    return np.clip(normalized, 0.0, 1.0)


def compute_component_utilities_numpy(
    s: np.ndarray,
    party: str
) -> np.ndarray:
    """
    Computes normalized issue-specific utility values [N, 6] from normalized terms [N, 6].
    
    Args:
        s: Normalized contract terms [N, 6], s[:, j] in [0, 1]
        party: 'client' (or 'customer') vs. 'vendor' (or 'provider')
        
    Returns:
        ndarray[N, 6] where each entry is in [0, 1]
    """
    party_clean = party.strip().lower()
    if party_clean not in ('client', 'customer', 'vendor', 'provider'):
        raise ValueError(f"Invalid party '{party}'. Must be 'client'/'customer' or 'vendor'/'provider'.")

    is_client = party_clean in ('client', 'customer')

    u_terms = np.empty_like(s, dtype=np.float32)

    # -------------------------------------------------------------
    # Term 0: Availability / Uptime (log1p: diminishing returns)
    # -------------------------------------------------------------
    log1p_max = np.log1p(np.float32(1.0))
    u_uptime = np.log1p(s[:, 0]) / log1p_max
    u_terms[:, 0] = u_uptime if is_client else (1.0 - u_uptime)

    # -------------------------------------------------------------
    # Term 1: Latency P99 (linear: lower is better for client)
    # -------------------------------------------------------------
    u_terms[:, 1] = (1.0 - s[:, 1]) if is_client else s[:, 1]

    # -------------------------------------------------------------
    # Term 2: Penalty Cap (sqrt: concave risk/protection curve)
    # -------------------------------------------------------------
    u_penalty = np.sqrt(np.clip(s[:, 2], 0.0, 1.0))
    u_terms[:, 2] = u_penalty if is_client else (1.0 - u_penalty)

    # -------------------------------------------------------------
    # Term 3: Duration (reciprocal: flexibility vs. lock-in)
    # -------------------------------------------------------------
    recip = 1.0 / (1.0 + s[:, 3])
    u_duration_client = 2.0 * (recip - 0.5)  # (1 - s) / (1 + s)
    u_terms[:, 3] = u_duration_client if is_client else (1.0 - u_duration_client)

    # -------------------------------------------------------------
    # Term 4: Support Tier (linear: higher tier is better for client)
    # -------------------------------------------------------------
    u_terms[:, 4] = s[:, 4] if is_client else (1.0 - s[:, 4])

    # -------------------------------------------------------------
    # Term 5: Data Residency (linear: higher sovereignty is better)
    # -------------------------------------------------------------
    u_terms[:, 5] = s[:, 5] if is_client else (1.0 - s[:, 5])

    return np.clip(u_terms, 0.0, 1.0)


def compute_utility_batch_numpy(
    agreements: np.ndarray,
    weights: np.ndarray,
    party: str,
    bounds_lo: Optional[np.ndarray] = None,
    bounds_hi: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Vectorized computation of utility values for N agreements across M weight vectors using NumPy.
    
    Args:
        agreements: ndarray of shape [N, 6] (raw or normalized agreement terms)
        weights:    ndarray of shape [M, 6] (issue weight vectors, typically sum to 1)
        party:      'client' (customer) or 'vendor' (provider)
        bounds_lo:  Optional min bounds [6] for normalization
        bounds_hi:  Optional max bounds [6] for normalization
        
    Returns:
        ndarray of shape [M, N] where [m, n] is the utility of agreement n under weight vector m.
    """
    if agreements.ndim != 2 or agreements.shape[1] != 6:
        raise ValueError(f"agreements must have shape [N, 6], got {list(agreements.shape)}")
    if weights.ndim != 2 or weights.shape[1] != 6:
        raise ValueError(f"weights must have shape [M, 6], got {list(weights.shape)}")

    agreements = np.asarray(agreements, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)

    # Step 1: Normalize agreements to [0, 1] without Python loops
    s = normalize_agreements_numpy(agreements, bounds_lo=bounds_lo, bounds_hi=bounds_hi)

    # Step 2: Compute component utilities [N, 6]
    u_terms = compute_component_utilities_numpy(s, party=party)

    # Step 3: Compute weighted sum across terms for all M weights and N agreements
    # Matrix multiplication: [M, 6] @ [6, N] -> [M, N]
    utilities = np.matmul(weights, u_terms.T)

    return utilities
