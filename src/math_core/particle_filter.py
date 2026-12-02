"""
Baseline Bayesian Belief Updater (CPU NumPy Particle Filter)
============================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Baseline (Phase 2 adds MCMC rejuvenation)

Maintains a particle cloud over the opponent's 6D SLA preference weights
(on the unit simplex) and updates beliefs from observed negotiation offers
using a Boltzmann rationality likelihood with temperature tau=0.3 and
stratified resampling when ESS < N / 2.
"""

from typing import Dict, Optional
import numpy as np

from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)


class BayesianBeliefUpdater:
    """
    Sequential Monte Carlo (Particle Filter) for inferring opponent utility
    weights w in Delta^5 from observed SLA contract offers.
    """

    def __init__(
        self,
        n_particles: int = 1000,
        alpha: Optional[np.ndarray] = None,
        tau: float = 0.3,
        party: str = "vendor",
        seed: Optional[int] = None,
    ) -> None:
        """
        Initializes N particles from Dirichlet(alpha) with uniform weights.

        Args:
            n_particles: Number of belief particles (default: 1000).
            alpha:       Dirichlet concentration vector [6]. Defaults to ones(6).
            tau:         Boltzmann rationality temperature (default: 0.3).
            party:       Party whose preferences are being inferred ('vendor' or 'customer').
            seed:        Optional RNG seed for reproducibility.
        """
        if n_particles <= 0:
            raise ValueError(f"n_particles must be positive, got {n_particles}")
        if tau <= 0:
            raise ValueError(f"Boltzmann temperature tau must be positive, got {tau}")

        self.n_particles = int(n_particles)
        self.tau = float(tau)
        self.party = party
        self.rng = np.random.default_rng(seed)

        alpha_vec = (
            np.ones(6, dtype=np.float64)
            if alpha is None
            else np.asarray(alpha, dtype=np.float64).reshape(6)
        )
        self.particles: np.ndarray = self.rng.dirichlet(
            alpha_vec, size=self.n_particles
        ).astype(np.float64)
        self.weights: np.ndarray = np.full(
            self.n_particles, 1.0 / self.n_particles, dtype=np.float64
        )

        # Reference contract cloud for normalized Boltzmann partition function Z(w_k)
        # Ensures P(offer | w_k) = exp(u(offer; w_k)/tau) / Z(w_k) is a proper distribution
        n_ref = 1024
        u_ref = self.rng.random((n_ref, 6), dtype=np.float32)
        ref_agreements = DEFAULT_BOUNDS_LO + u_ref * (DEFAULT_BOUNDS_HI - DEFAULT_BOUNDS_LO)
        ref_agreements[:, 4] = np.clip(np.round(ref_agreements[:, 4]), 1.0, 4.0)
        ref_agreements[:, 5] = np.clip(np.round(ref_agreements[:, 5]), 0.0, 2.0)
        self._ref_agreements = ref_agreements
        self._ref_log_z: Optional[np.ndarray] = None
        self._ref_log_z_party: Optional[str] = None

    def effective_sample_size(self) -> float:
        """Computes Effective Sample Size (ESS) = 1 / sum(w_i^2)."""
        denom = float(np.sum(self.weights ** 2))
        if denom <= 0.0:
            return 0.0
        return 1.0 / denom

    def _get_log_z(self, party: str) -> np.ndarray:
        """Computes or returns cached log partition function log Z(w_k) for each particle."""
        if self._ref_log_z is None or self._ref_log_z_party != party:
            ref_u = compute_utility_batch_numpy(
                self._ref_agreements,
                self.particles.astype(np.float32),
                party=party,
            ).astype(np.float64)  # [N, n_ref]
            scaled = ref_u / self.tau
            max_s = np.max(scaled, axis=1, keepdims=True)
            self._ref_log_z = max_s[:, 0] + np.log(
                np.mean(np.exp(scaled - max_s), axis=1)
            )
            self._ref_log_z_party = party
        return self._ref_log_z

    def _boltzmann_likelihood(
        self, offer: np.ndarray, party: Optional[str] = None
    ) -> np.ndarray:
        """
        Computes normalized Boltzmann likelihood:
            P(offer | w_i) = exp(u(offer; w_i) / tau - log Z(w_i))
        stabilized by subtracting the maximum log-likelihood across particles.
        """
        offer_arr = np.asarray(offer, dtype=np.float32).reshape(1, 6)
        active_party = self.party if party is None else party
        utilities = compute_utility_batch_numpy(
            offer_arr,
            self.particles.astype(np.float32),
            party=active_party,
        )[:, 0].astype(np.float64)

        log_z = self._get_log_z(active_party)
        logits = (utilities / self.tau) - log_z
        logits -= np.max(logits)
        return np.exp(logits)

    def stratified_resample(self) -> np.ndarray:
        """
        Performs low-variance stratified resampling of particles and resets
        weights to uniform 1 / N. Returns selected particle indices.
        """
        n = self.n_particles
        positions = (np.arange(n, dtype=np.float64) + self.rng.random(n)) / n
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0  # guard floating-point drift

        indices = np.searchsorted(cdf, positions, side="right")
        indices = np.clip(indices, 0, n - 1)

        self.particles = self.particles[indices].copy()
        if self._ref_log_z is not None:
            self._ref_log_z = self._ref_log_z[indices].copy()
        self.weights = np.full(n, 1.0 / n, dtype=np.float64)
        return indices

    def update(
        self, offer: np.ndarray, party: Optional[str] = None
    ) -> Dict[str, object]:
        """
        Updates particle weights using Boltzmann likelihood of an observed offer,
        normalizes, checks ESS, and performs stratified resampling if ESS < N / 2.

        Args:
            offer: Observed SLA contract offer [6].
            party: Optional override for target party ('vendor' or 'customer').

        Returns:
            Dict containing 'ess', 'resampled', 'expected_weights', 'weight_uncertainty'.
        """
        likelihood = self._boltzmann_likelihood(offer, party=party)
        self.weights = self.weights * likelihood

        weight_sum = float(np.sum(self.weights))
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            self.weights = np.full(
                self.n_particles, 1.0 / self.n_particles, dtype=np.float64
            )
        else:
            self.weights /= weight_sum

        ess = self.effective_sample_size()
        resampled = False
        if ess < (self.n_particles / 2.0):
            self.stratified_resample()
            resampled = True

        return {
            "ess": float(ess),
            "resampled": resampled,
            "expected_weights": self.get_expected_weights(),
            "weight_uncertainty": self.get_weight_uncertainty(),
        }

    def get_expected_weights(self) -> np.ndarray:
        """Returns the weighted mean preference vector [6]."""
        return np.sum(self.weights[:, None] * self.particles, axis=0)

    def get_weight_uncertainty(self) -> np.ndarray:
        """Returns the weighted variance per dimension [6]."""
        mean = self.get_expected_weights()
        diff = self.particles - mean[None, :]
        return np.sum(self.weights[:, None] * (diff ** 2), axis=0)
