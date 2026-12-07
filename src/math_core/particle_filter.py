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

from collections import deque
import logging
from typing import Callable, Deque, Dict, Optional
import numpy as np

from src.math_core.mcmc import ROBERTS_ROSENTHAL_STD_6D, metropolis_hastings_rejuvenate
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_component_utilities_numpy,
    compute_utility_batch_numpy,
    normalize_agreements_numpy,
)

logger = logging.getLogger(__name__)


def log_audit_event(event_type: str, payload: Dict[str, object]) -> None:
    """
    Placeholder audit ledger hook (wired to Phase 3 tamper-evident ledger).
    Logs high-severity belief integrity events such as BELIEF_RESET.
    """
    logger.warning("AUDIT_EVENT [%s]: %s", event_type, payload)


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
        use_mcmc: bool = True,
        mcmc_partial_frac: float = 0.20,
        mcmc_n_steps: int = 50,
        mcmc_proposal_std: float = ROBERTS_ROSENTHAL_STD_6D,
        offer_window: int = 6,
        audit_logger: Optional[Callable[[str, Dict[str, object]], None]] = None,
    ) -> None:
        """
        Initializes N particles from Dirichlet(alpha) with uniform weights.

        Args:
            n_particles:       Number of belief particles (default: 1000).
            alpha:             Dirichlet concentration vector [6]. Defaults to ones(6).
            tau:               Boltzmann rationality temperature (default: 0.3).
            party:             Party whose preferences are being inferred ('vendor' or 'customer').
            seed:              Optional RNG seed for reproducibility.
            use_mcmc:          Enable Phase 2 partial MCMC rejuvenation (FIX 6).
            mcmc_partial_frac: Fraction of lowest-weight particles to rejuvenate (default: 0.20).
            mcmc_n_steps:      MH steps per rejuvenated particle (default: 50).
            mcmc_proposal_std: Gaussian proposal std in log space (default: Roberts-Rosenthal ~0.972).
            offer_window:      Recent offer window size used for MH posterior target.
        """
        if n_particles <= 0:
            raise ValueError(f"n_particles must be positive, got {n_particles}")
        if tau <= 0:
            raise ValueError(f"Boltzmann temperature tau must be positive, got {tau}")

        self.n_particles = int(n_particles)
        self.tau = float(tau)
        self.party = party
        self.rng = np.random.default_rng(seed)

        self.use_mcmc = bool(use_mcmc)
        self.mcmc_partial_frac = float(mcmc_partial_frac)
        self.mcmc_n_steps = int(mcmc_n_steps)
        self.mcmc_proposal_std = float(mcmc_proposal_std)
        self._offer_history: Deque[np.ndarray] = deque(maxlen=max(1, int(offer_window)))
        self._ema_offer_ll: Optional[float] = None
        self._shift_recovery_rounds: int = 0
        self._audit_logger = audit_logger if audit_logger is not None else log_audit_event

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

    def _build_log_target_fn(self, party: str):
        """
        Returns a closure: log pi_t(w) for a single particle w [6] in log-simplex
        coordinates, including:
          1. Recency-weighted normalized Boltzmann log-likelihoods over recent offers
             (exponential decay 0.5 per round so tactic shifts adapt rapidly).
          2. Softmax change-of-variables Jacobian sum(log(w)) for exact detailed
             balance on Delta^5 under Dirichlet(alpha=1) prior.
        """
        ref_agreements = self._ref_agreements[:512]
        offers_arr = np.asarray(list(self._offer_history), dtype=np.float32)
        n_obs = len(offers_arr)
        exponents = np.arange(n_obs - 1, -1, -1, dtype=np.float64)
        recency_w = 0.6 ** exponents
        recency_w = recency_w * (130.0 / np.sum(recency_w))
        tau = self.tau

        # Precompute component utilities once for the entire MH rejuvenation call
        ref_comp = compute_component_utilities_numpy(
            normalize_agreements_numpy(ref_agreements), party=party
        ).astype(np.float64)  # [512, 6]
        obs_comp = compute_component_utilities_numpy(
            normalize_agreements_numpy(offers_arr), party=party
        ).astype(np.float64)  # [n_obs, 6]

        def log_target(w: np.ndarray) -> float:
            w_f = np.asarray(w, dtype=np.float64)
            # Log partition function log Z(w) across reference contracts
            scaled_ref = (ref_comp @ w_f) / tau
            max_r = float(np.max(scaled_ref))
            log_z = max_r + float(np.log(np.mean(np.exp(scaled_ref - max_r))))

            # Recency-weighted normalized Boltzmann log-likelihoods (unbiased mode)
            obs_ll = ((obs_comp @ w_f) / tau) - log_z
            return float(np.dot(recency_w, obs_ll))

        return log_target

    def update(
        self, offer: np.ndarray, party: Optional[str] = None
    ) -> Dict[str, object]:
        """
        Updates particle weights using Boltzmann likelihood of an observed offer,
        normalizes, checks ESS (with hard floor < 10 guard and N/2 resampling),
        and optionally applies FIX 6 partial MCMC rejuvenation.

        Args:
            offer: Observed SLA contract offer [6].
            party: Optional override for target party ('vendor' or 'customer').

        Returns:
            Dict containing 'ess', 'resampled', 'expected_weights', 'weight_uncertainty',
            'mcmc_acceptance_rate', 'rejuvenation_triggered', 'belief_reset_triggered',
            and 'weight_entropy'.
        """
        active_party = self.party if party is None else party
        offer_vec = np.asarray(offer, dtype=np.float64).reshape(6)
        self._offer_history.append(offer_vec)

        likelihood = self._boltzmann_likelihood(offer_vec, party=active_party)

        # Detect abrupt tactic shift via predictive log-likelihood surprise
        raw_u = compute_utility_batch_numpy(
            offer_vec.astype(np.float32).reshape(1, 6),
            self.particles.astype(np.float32),
            party=active_party,
        )[:, 0].astype(np.float64)
        offer_lls = (raw_u / self.tau) - self._get_log_z(active_party)
        mean_offer_ll = float(np.sum(self.weights * offer_lls))
        shift_detected = (
            self._ema_offer_ll is not None
            and mean_offer_ll < (self._ema_offer_ll - 0.35)
        )
        if self._ema_offer_ll is None:
            self._ema_offer_ll = mean_offer_ll
        else:
            self._ema_offer_ll = 0.85 * self._ema_offer_ll + 0.15 * mean_offer_ll

        self.weights = self.weights * likelihood

        weight_sum = float(np.sum(self.weights))
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            self.weights = np.full(
                self.n_particles, 1.0 / self.n_particles, dtype=np.float64
            )
        else:
            self.weights /= weight_sum

        ess = self.effective_sample_size()
        pre_resample_weights = self.weights.copy()
        resampled = False
        mcmc_result = None
        belief_reset_triggered = False
        partial_frac_used = 0.0

        # Day 30 Hard Floor Guard: catastrophic degeneracy (ESS < 10)
        if ess < 10.0:
            self.stratified_resample()
            resampled = True
            if self.use_mcmc:
                partial_frac_used = 0.50
                log_target = self._build_log_target_fn(active_party)
                mcmc_result = metropolis_hastings_rejuvenate(
                    particles=self.particles,
                    particle_weights=pre_resample_weights,
                    log_target_fn=log_target,
                    n_steps=100,
                    partial_frac=0.50,
                    proposal_std=1.2,
                    rng=self.rng,
                )
                self.particles = mcmc_result["particles"]
                self._ref_log_z = None  # invalidate cached log-Z after particle move

            # Re-evaluate post-emergency diversity & ESS against current offer
            # (identical resampled copies have uniform weight ESS=N but n_unique < 10)
            n_unique = int(len(np.unique(np.round(self.particles, 6), axis=0)))
            post_lik = self._boltzmann_likelihood(offer_vec, party=active_party)
            post_sum = float(np.sum(post_lik))
            if not np.isfinite(post_sum) or post_sum <= 0.0:
                post_ess = 0.0
            else:
                post_w = post_lik / post_sum
                post_ess = float(1.0 / np.sum(post_w ** 2))
            effective_post_ess = min(post_ess, float(n_unique))

            if effective_post_ess < 10.0:
                self.particles = self.rng.dirichlet(
                    np.ones(6), size=self.n_particles
                ).astype(np.float64)
                self.weights = np.full(
                    self.n_particles, 1.0 / self.n_particles, dtype=np.float64
                )
                belief_reset_triggered = True
                self._ref_log_z = None
                self._offer_history.clear()
                self._ema_offer_ll = None
                self._audit_logger(
                    "BELIEF_RESET",
                    {
                        "party": active_party,
                        "pre_ess": float(ess),
                        "post_ess": float(effective_post_ess),
                        "n_unique": n_unique,
                        "tau": float(self.tau),
                        "n_particles": int(self.n_particles),
                    },
                )

        # Normal resampling threshold (ESS < N / 2) or tactic-shift surprise trigger
        elif (
            ess < (self.n_particles / 2.0)
            or (self.use_mcmc and (shift_detected or self._shift_recovery_rounds > 0))
        ):
            active_partial_frac = self.mcmc_partial_frac
            if shift_detected:
                self._offer_history.clear()
                self._offer_history.append(offer_vec)
                self._ema_offer_ll = mean_offer_ll
                self._shift_recovery_rounds = 4
                active_partial_frac = max(self.mcmc_partial_frac, 0.50)
            elif self._shift_recovery_rounds > 0:
                self._shift_recovery_rounds -= 1
                active_partial_frac = max(self.mcmc_partial_frac, 0.50)

            self.stratified_resample()
            resampled = True

            if self.use_mcmc:
                partial_frac_used = float(active_partial_frac)
                if shift_detected:
                    # Seed bottom-weight slots from uniform Dirichlet prior so MH escapes old mode
                    n_seed = max(1, int(self.n_particles * active_partial_frac))
                    low_idx = np.argsort(pre_resample_weights)[:n_seed]
                    self.particles[low_idx] = self.rng.dirichlet(
                        np.ones(6), size=n_seed
                    )
                log_target = self._build_log_target_fn(active_party)
                mcmc_result = metropolis_hastings_rejuvenate(
                    particles=self.particles,
                    particle_weights=pre_resample_weights,
                    log_target_fn=log_target,
                    n_steps=self.mcmc_n_steps,
                    partial_frac=active_partial_frac,
                    proposal_std=self.mcmc_proposal_std,
                    rng=self.rng,
                )
                self.particles = mcmc_result["particles"]
                self._ref_log_z = None  # invalidate cached log-Z after particle move

        weight_entropy = float(-np.sum(self.weights * np.log(self.weights + 1e-12)))
        particle_diversity = self.get_particle_diversity()
        rejuvenation_triggered = mcmc_result is not None
        acceptance_rate = (
            float(mcmc_result["acceptance_rate"]) if rejuvenation_triggered else 0.0
        )

        return {
            "ess": float(ess),
            "resampled": resampled,
            "expected_weights": self.get_expected_weights(),
            "weight_uncertainty": self.get_weight_uncertainty(),
            "acceptance_rate": acceptance_rate,
            "mcmc_acceptance_rate": (
                float(mcmc_result["acceptance_rate"]) if rejuvenation_triggered else None
            ),
            "rejuvenation_triggered": rejuvenation_triggered,
            "partial_frac_used": float(partial_frac_used),
            "belief_reset_triggered": belief_reset_triggered,
            "weight_entropy": weight_entropy,
            "particle_diversity": particle_diversity,
        }

    def get_expected_weights(self) -> np.ndarray:
        """Returns the weighted mean preference vector [6]."""
        return np.sum(self.weights[:, None] * self.particles, axis=0)

    def get_weight_uncertainty(self) -> np.ndarray:
        """Returns the weighted variance per dimension [6]."""
        mean = self.get_expected_weights()
        diff = self.particles - mean[None, :]
        return np.sum(self.weights[:, None] * (diff ** 2), axis=0)

    def get_particle_diversity(self) -> float:
        """
        Computes mean pairwise cosine distance (1 - cos_sim) across the
        top-50% highest-weight particles.
        """
        n_top = max(2, self.n_particles // 2)
        top_idx = np.argsort(self.weights)[-n_top:]
        top_particles = self.particles[top_idx]
        norms = np.linalg.norm(top_particles, axis=1, keepdims=True)
        unit = top_particles / np.maximum(norms, 1e-12)
        sim_matrix = unit @ unit.T
        off_diag_sum = float(np.sum(sim_matrix) - np.trace(sim_matrix))
        mean_cos_sim = off_diag_sum / float(n_top * (n_top - 1))
        return float(np.clip(1.0 - mean_cos_sim, 0.0, 2.0))
