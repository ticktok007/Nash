"""
MCMC Metropolis-Hastings Particle Rejuvenation — V3 FIX 6
==========================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Phase 2, Days 26-27 | Roberts & Rosenthal (2001)

Implements partial MH rejuvenation on the bottom partial_frac of particles
(by importance weight) only. The index split I_high / I_low is computed
ONCE from pre-MH weights and held fixed for all MH steps — this is the
necessary condition for the mixture kernel T~ to leave pi_t invariant.

Roberts-Rosenthal optimal proposal std for d=6:
    sigma* = 2.38 / sqrt(6) ~= 0.972
Target acceptance rate: 0.20 - 0.50 (optimal ~= 0.234 for high-d targets)
"""

import logging
from typing import Callable, Optional
import numpy as np

logger = logging.getLogger(__name__)


# Roberts-Rosenthal optimal proposal std for 6D simplex
# sigma* = 2.38 / sqrt(d) for d-dimensional random walk MH
ROBERTS_ROSENTHAL_STD_6D: float = float(2.38 / np.sqrt(6))  # ~= 0.972


def _softmax_project(v: np.ndarray) -> np.ndarray:
    """Projects an unconstrained vector onto the probability simplex via softmax."""
    v = v - np.max(v)  # numerical stability: subtract max before exp
    e = np.exp(v)
    return e / e.sum()


def _log_simplex(w: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Maps a simplex point to unconstrained log space for the MH proposal."""
    return np.log(np.clip(w, eps, 1.0))


def metropolis_hastings_rejuvenate(
    particles: np.ndarray,
    particle_weights: np.ndarray,
    log_target_fn: Callable[[np.ndarray], float],
    n_steps: int = 50,
    partial_frac: float = 0.20,
    proposal_std: float = ROBERTS_ROSENTHAL_STD_6D,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """
    Applies partial MH rejuvenation to the bottom `partial_frac` of particles
    ranked by importance weight.

    CRITICAL — Index set must be fixed before MH steps:
    I_low is computed from `particle_weights` ONCE at function entry and held
    constant throughout all n_steps. This is the necessary condition for the
    mixture kernel T~(w'|w) to leave pi_t invariant. Never re-sort mid-step.

    Args:
        particles:        [N, 6] array of weight particles on the simplex.
        particle_weights: [N] importance weights (need not be normalized).
        log_target_fn:    Log of Boltzmann target — log pi(w) for one particle [6].
        n_steps:          Number of MH steps per rejuvenated particle (default 50).
        partial_frac:     Fraction of bottom-weight particles to rejuvenate (default 0.20).
        proposal_std:     Gaussian proposal std in log space (default Roberts-Rosenthal).
        rng:              Optional numpy Generator for reproducibility.

    Returns:
        dict with:
          - particles:       [N, 6] updated particles (top 80% unchanged)
          - n_rejuvenated:   int — number of particles mutated
          - acceptance_rate: float — mean MH acceptance rate across rejuvenated particles
          - low_indices:     [n_rejuvenated] int array — which particles were mutated
    """
    if rng is None:
        rng = np.random.default_rng()

    n_total = particles.shape[0]
    n_rejuvenate = max(1, int(n_total * partial_frac))

    # Step 1: Compute fixed index set from PRE-MH weights — never re-sort mid-step
    sorted_idx = np.argsort(particle_weights)  # ascending: low-weight first
    low_indices = sorted_idx[:n_rejuvenate]    # bottom partial_frac — to be mutated

    result_particles = particles.copy()
    total_accepted = 0
    total_proposed = 0

    for idx in low_indices:
        w_current = result_particles[idx].copy()  # [6] on simplex
        log_pi_current = log_target_fn(w_current)

        accepted_steps = 0
        for _ in range(n_steps):
            # Proposal in log space with Gaussian noise, then project back to simplex
            log_w = _log_simplex(w_current)
            log_w_proposed = log_w + rng.standard_normal(6) * proposal_std
            w_proposed = _softmax_project(log_w_proposed)

            log_pi_proposed = log_target_fn(w_proposed)
            log_alpha = log_pi_proposed - log_pi_current

            if np.log(rng.uniform()) < log_alpha:
                w_current = w_proposed
                log_pi_current = log_pi_proposed
                accepted_steps += 1

        result_particles[idx] = w_current
        total_accepted += accepted_steps
        total_proposed += n_steps

    acceptance_rate = total_accepted / total_proposed if total_proposed > 0 else 0.0
    logger.info(
        "MH partial rejuvenation: n_rejuvenated=%d/%d, n_steps=%d, proposal_std=%.3f, acceptance_rate=%.3f",
        n_rejuvenate,
        n_total,
        n_steps,
        proposal_std,
        acceptance_rate,
    )

    return {
        "particles": result_particles,
        "n_rejuvenated": n_rejuvenate,
        "acceptance_rate": float(acceptance_rate),
        "low_indices": low_indices,
    }
