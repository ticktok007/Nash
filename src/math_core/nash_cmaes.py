"""
CMA-ES Global + SLSQP Polish Nash Bargaining Solution (NBS) Solver
===================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Dual-Engine Optimization

Implements NashSolverCMAES:
  1. Normalizes the 6D SLA contract space to [0, 1]^6 so CMA-ES step-size
     sigma0=0.3 is uniformly conditioned across uptime, latency, penalty,
     duration, support tier, and data residency.
  2. Global search via cma.CMAEvolutionStrategy(x0, 0.3, ...).
  3. Local polish via scipy.optimize.minimize(..., method='SLSQP').
  4. Warm-start support: initializes x0 from previous_solution when provided.
  5. Discrete term rounding for Support Tier (x[4] in {1..4}) and
     Data Residency (x[5] in {0..2}).
"""

import math
import time
from typing import Callable, Optional, Tuple
import cma
import numpy as np
from scipy.optimize import minimize

from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
)

_LOG2 = math.log(2.0)


class NashSolverCMAES:
    """
    Two-phase global-then-local Nash Bargaining Solution solver using
    CMA-ES (gradient-free global search) followed by SLSQP local polish.
    """

    def __init__(
        self,
        bounds_lo: Optional[np.ndarray] = None,
        bounds_hi: Optional[np.ndarray] = None,
        sigma0: float = 0.3,
        maxiter: int = 200,
        tolx: float = 1e-6,
        round_discrete: bool = True,
        seed: Optional[int] = None,
        u_c_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
        u_v_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    ) -> None:
        self.bounds_lo = (
            DEFAULT_BOUNDS_LO.astype(np.float64)
            if bounds_lo is None
            else np.asarray(bounds_lo, dtype=np.float64)
        )
        self.bounds_hi = (
            DEFAULT_BOUNDS_HI.astype(np.float64)
            if bounds_hi is None
            else np.asarray(bounds_hi, dtype=np.float64)
        )
        self.sigma0 = float(sigma0)
        self.maxiter = int(maxiter)
        self.tolx = float(tolx)
        self.round_discrete = bool(round_discrete)
        self.seed = seed
        self.u_c_fn = u_c_fn
        self.u_v_fn = u_v_fn
        self.last_latency_ms: float = 0.0
        self.last_cmaes_iters: int = 0
        self.last_slsqp_iters: int = 0

    def _to_normalized(self, x: np.ndarray) -> np.ndarray:
        """Maps raw SLA agreement vector [6] to normalized [0, 1]^6."""
        denom = np.where(
            (self.bounds_hi - self.bounds_lo) == 0,
            1.0,
            self.bounds_hi - self.bounds_lo,
        )
        return np.clip((x - self.bounds_lo) / denom, 0.0, 1.0)

    def _to_raw(self, s: np.ndarray) -> np.ndarray:
        """Maps normalized [0, 1]^6 vector back to raw SLA domain bounds."""
        s_clipped = np.clip(s, 0.0, 1.0)
        return np.clip(
            self.bounds_lo + s_clipped * (self.bounds_hi - self.bounds_lo),
            self.bounds_lo,
            self.bounds_hi,
        )

    @staticmethod
    def round_discrete_terms(x: np.ndarray) -> np.ndarray:
        """Rounds discrete SLA terms: Support Tier x[4] in {1..4}, Residency x[5] in {0..2}."""
        out = x.copy()
        out[4] = np.clip(np.round(out[4]), 1.0, 4.0)
        out[5] = np.clip(np.round(out[5]), 0.0, 2.0)
        return out

    def _eval_utilities_from_norm(
        self, s: np.ndarray, cw: np.ndarray, vw: np.ndarray
    ) -> Tuple[float, float]:
        """Evaluates (u_c, u_v) from normalized agreement s in [0, 1]^6."""
        if self.u_c_fn is not None and self.u_v_fn is not None:
            x_raw = self._to_raw(s)
            return float(self.u_c_fn(x_raw, cw)), float(self.u_v_fn(x_raw, vw))

        s0 = float(min(max(s[0], 0.0), 1.0))
        s1 = float(min(max(s[1], 0.0), 1.0))
        s2 = float(min(max(s[2], 0.0), 1.0))
        s3 = float(min(max(s[3], 0.0), 1.0))
        s4 = float(min(max(s[4], 0.0), 1.0))
        s5 = float(min(max(s[5], 0.0), 1.0))

        u0 = math.log1p(s0) / _LOG2
        u1 = 1.0 - s1
        u2 = math.sqrt(s2)
        u3 = 2.0 * (1.0 / (1.0 + s3) - 0.5)
        u4 = s4
        u5 = s5

        u_c = (
            cw[0] * u0
            + cw[1] * u1
            + cw[2] * u2
            + cw[3] * u3
            + cw[4] * u4
            + cw[5] * u5
        )
        u_v = (
            vw[0] * (1.0 - u0)
            + vw[1] * (1.0 - u1)
            + vw[2] * (1.0 - u2)
            + vw[3] * (1.0 - u3)
            + vw[4] * (1.0 - u4)
            + vw[5] * (1.0 - u5)
        )
        return float(u_c), float(u_v)

    def _nash_product_norm(
        self, s: np.ndarray, cw: np.ndarray, vw: np.ndarray, d_c: float, d_v: float
    ) -> float:
        """Computes Nash Product (u_c - d_c) * (u_v - d_v), clamped to 0.0 if infeasible."""
        u_c, u_v = self._eval_utilities_from_norm(s, cw, vw)
        if u_c <= d_c or u_v <= d_v:
            return 0.0
        return float((u_c - d_c) * (u_v - d_v))

    def solve(
        self,
        cw: np.ndarray,
        vw: np.ndarray,
        d_c: float,
        d_v: float,
        previous_solution: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, bool, bool]:
        """
        Solves for the Nash Bargaining Solution agreement.

        Args:
            cw:                Customer preference weights [6].
            vw:                Vendor preference weights [6].
            d_c:               Customer disagreement point utility.
            d_v:               Vendor disagreement point utility.
            previous_solution: Optional previous round agreement [6] for warm-start.

        Returns:
            (agreement, nash_product, cmaes_converged, slsqp_converged)
        """
        cw_arr = np.asarray(cw, dtype=np.float64).reshape(6)
        vw_arr = np.asarray(vw, dtype=np.float64).reshape(6)

        rng = np.random.default_rng(self.seed)
        t_start = time.perf_counter()

        # Warm-start: normalize previous_solution if provided, else random in [0, 1]^6
        if previous_solution is not None:
            prev_arr = np.asarray(previous_solution, dtype=np.float64).reshape(6)
            x0_norm = np.clip(self._to_normalized(prev_arr), 1e-4, 1.0 - 1e-4)
            active_sigma0 = min(self.sigma0, 0.05)
        else:
            x0_norm = rng.uniform(0.05, 0.95, size=6)
            active_sigma0 = self.sigma0

        lo_bounds = [0.0] * 6
        hi_bounds = [1.0] * 6

        def objective(s: np.ndarray) -> float:
            return -self._nash_product_norm(s, cw_arr, vw_arr, d_c, d_v)

        cma_opts = {
            "bounds": [lo_bounds, hi_bounds],
            "maxiter": self.maxiter,
            "tolx": self.tolx,
            "tolfun": 1e-7,
            "verbose": -9,
        }
        if self.seed is not None:
            cma_opts["seed"] = int(self.seed)

        # Phase 1: CMA-ES Global Search
        es = cma.CMAEvolutionStrategy(x0_norm.tolist(), active_sigma0, cma_opts)
        es.optimize(objective)
        self.last_cmaes_iters = int(es.countiter)

        s_cmaes = np.clip(np.asarray(es.result.xbest, dtype=np.float64), 0.0, 1.0)
        np_cmaes = self._nash_product_norm(s_cmaes, cw_arr, vw_arr, d_c, d_v)
        cmaes_converged = bool(es.stop()) and (np_cmaes > 0.0)

        # Phase 2: SLSQP Local Polish on best CMA-ES result
        slsqp_res = minimize(
            objective,
            s_cmaes,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 6,
            options={"maxiter": 100, "ftol": 1e-9},
        )
        self.last_slsqp_iters = int(getattr(slsqp_res, "nit", 0))
        s_slsqp = np.clip(np.asarray(slsqp_res.x, dtype=np.float64), 0.0, 1.0)
        np_slsqp = self._nash_product_norm(s_slsqp, cw_arr, vw_arr, d_c, d_v)

        if np_slsqp >= np_cmaes:
            best_s = s_slsqp
            best_np = np_slsqp
        else:
            best_s = s_cmaes
            best_np = np_cmaes

        slsqp_converged = bool(slsqp_res.success) and (best_np > 0.0)

        agreement = self._to_raw(best_s)
        if self.round_discrete:
            agreement = self.round_discrete_terms(agreement)
            best_np = self._nash_product_norm(
                self._to_normalized(agreement), cw_arr, vw_arr, d_c, d_v
            )

        self.last_latency_ms = (time.perf_counter() - t_start) * 1000.0
        return agreement, float(best_np), cmaes_converged, slsqp_converged
