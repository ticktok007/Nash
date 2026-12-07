"""
gRPC Math Server — NashSolverService + ZOPAService
==================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 gRPC Layer, Phase 1 Math-Core Microservice

Implements GrpcMathServer serving:
  1. NashSolverService.SolveNash  -> V3 Two-Stage NBS Solver (SLSQP + CMA-ES)
  2. ZOPAService.CheckZOPA        -> PyTorch CUDA ZOPAEstimatorGPU

Includes strict server-side input validation:
  - Weight vectors must have length 6, be non-negative, and sum to 1.0 +/- 1e-4
  - Agreement values (warm-start) must lie within SLA domain bounds
  - Differential privacy epsilon (when provided) must lie in (0, 50]
  - Disagreement points d_c, d_v must lie in [0.0, 1.0]
  Violations abort with grpc.StatusCode.INVALID_ARGUMENT and a readable message.
"""

from concurrent import futures
import math
import os
import threading
import time
from typing import Dict, Optional, Tuple
import grpc
import numpy as np
import torch

try:
    from grpc_health.v1 import health, health_pb2, health_pb2_grpc
    _HAS_GRPC_HEALTH = True
except ImportError:
    _HAS_GRPC_HEALTH = False

from src.grpc_layer import negotiation_pb2, negotiation_pb2_grpc
from src.math_core.nash_solver_enterprise import (
    BOUNDS_HI,
    BOUNDS_LO,
    solve as solve_nbs_two_stage,
)
from src.math_core.particle_filter import BayesianBeliefUpdater
from src.math_core.utility_numpy import compute_utility_batch_numpy
from src.math_core.zopa_torch import ZOPAEstimatorGPU

WEIGHT_SUM_TOL = 1e-4
BOUNDS_TOL = 1e-4
MAX_EPSILON = 50.0
_LOG2 = math.log(2.0)


def _norm_term(val: float, lo: float, hi: float) -> float:
    denom = hi - lo
    if denom == 0.0:
        return 0.0
    s = (val - lo) / denom
    if s < 0.0:
        return 0.0
    if s > 1.0:
        return 1.0
    return s


def _customer_utility(x: np.ndarray, cw: np.ndarray) -> float:
    s0 = _norm_term(float(x[0]), 99.0, 99.999)
    s1 = _norm_term(float(x[1]), 50.0, 500.0)
    s2 = _norm_term(float(x[2]), 0.0, 20.0)
    s3 = _norm_term(float(x[3]), 6.0, 36.0)
    s4 = _norm_term(float(x[4]), 1.0, 4.0)
    s5 = _norm_term(float(x[5]), 0.0, 2.0)

    u0 = math.log1p(s0) / _LOG2
    u1 = 1.0 - s1
    u2 = math.sqrt(s2)
    u3 = 2.0 * (1.0 / (1.0 + s3) - 0.5)
    u4 = s4
    u5 = s5

    return float(
        cw[0] * u0 + cw[1] * u1 + cw[2] * u2 + cw[3] * u3 + cw[4] * u4 + cw[5] * u5
    )


def _vendor_utility(x: np.ndarray, vw: np.ndarray) -> float:
    s0 = _norm_term(float(x[0]), 99.0, 99.999)
    s1 = _norm_term(float(x[1]), 50.0, 500.0)
    s2 = _norm_term(float(x[2]), 0.0, 20.0)
    s3 = _norm_term(float(x[3]), 6.0, 36.0)
    s4 = _norm_term(float(x[4]), 1.0, 4.0)
    s5 = _norm_term(float(x[5]), 0.0, 2.0)

    u0 = 1.0 - (math.log1p(s0) / _LOG2)
    u1 = s1
    u2 = 1.0 - math.sqrt(s2)
    u3 = 1.0 - 2.0 * (1.0 / (1.0 + s3) - 0.5)
    u4 = 1.0 - s4
    u5 = 1.0 - s5

    return float(
        vw[0] * u0 + vw[1] * u1 + vw[2] * u2 + vw[3] * u3 + vw[4] * u4 + vw[5] * u5
    )


def _validate_weight_vector(weights: np.ndarray, label: str) -> Optional[str]:
    if weights.shape != (6,):
        return f"{label} must contain exactly 6 weights, got {weights.shape}."
    if not np.all(np.isfinite(weights)):
        return f"{label} contains non-finite values."
    if np.any(weights < 0.0):
        return f"{label} must be non-negative."
    w_sum = float(np.sum(weights))
    if abs(w_sum - 1.0) > WEIGHT_SUM_TOL:
        return (
            f"{label} must sum to 1.0 +/- {WEIGHT_SUM_TOL:.0e}, "
            f"got {w_sum:.6f}."
        )
    return None


def _validate_agreement_bounds(agreement: np.ndarray, label: str) -> Optional[str]:
    if agreement.shape != (6,):
        return f"{label} must contain exactly 6 SLA terms, got {agreement.shape}."
    if not np.all(np.isfinite(agreement)):
        return f"{label} contains non-finite values."
    below = agreement < (BOUNDS_LO - BOUNDS_TOL)
    above = agreement > (BOUNDS_HI + BOUNDS_TOL)
    if np.any(below) or np.any(above):
        return (
            f"{label} values out of SLA bounds "
            f"[{BOUNDS_LO.tolist()} .. {BOUNDS_HI.tolist()}], "
            f"got {agreement.tolist()}."
        )
    return None


def _validate_epsilon(request) -> Optional[str]:
    if request.HasField("epsilon"):
        eps = float(request.epsilon)
        if not np.isfinite(eps) or eps <= 0.0 or eps > MAX_EPSILON:
            return f"epsilon must be in (0, {MAX_EPSILON}], got {eps}."
    return None


def _validate_particle_cloud(
    cloud: negotiation_pb2.ParticleCloud, label: str
) -> tuple[Optional[np.ndarray], Optional[str]]:
    if cloud.n_particles <= 0:
        return None, f"{label}.n_particles must be positive, got {cloud.n_particles}."
    expected_len = cloud.n_particles * 6
    if len(cloud.flat_weights) != expected_len:
        return None, (
            f"{label}.flat_weights length must equal n_particles * 6 ({expected_len}), "
            f"got {len(cloud.flat_weights)}."
        )
    arr = np.asarray(cloud.flat_weights, dtype=np.float32).reshape(
        cloud.n_particles, 6
    )
    if not np.all(np.isfinite(arr)):
        return None, f"{label} contains non-finite particle weights."
    if np.any(arr < 0.0):
        return None, f"{label} particle weights must be non-negative."
    sums = np.sum(arr, axis=1)
    bad_idx = np.where(np.abs(sums - 1.0) > WEIGHT_SUM_TOL)[0]
    if len(bad_idx) > 0:
        idx0 = int(bad_idx[0])
        return None, (
            f"{label} particle {idx0} weights must sum to 1.0 +/- {WEIGHT_SUM_TOL:.0e}, "
            f"got {float(sums[idx0]):.6f}."
        )
    return arr, None


class GrpcMathServer(
    negotiation_pb2_grpc.NashSolverServiceServicer,
    negotiation_pb2_grpc.ZOPAServiceServicer,
    negotiation_pb2_grpc.BeliefServiceServicer,
):
    """
    Unified gRPC Math-Core Server implementing NashSolverService, ZOPAService,
    and BeliefService (FIX 7 BatchUpdateBelief).
    """

    def __init__(
        self,
        zopa_n_agreements: int = 50000,
        device: Optional[torch.device] = None,
        seed: Optional[int] = 42,
        n_belief_particles: int = 1000,
    ) -> None:
        self._seed = seed
        self._n_belief_particles = int(n_belief_particles)
        self._belief_updaters: Dict[Tuple[str, str], BayesianBeliefUpdater] = {}
        self._belief_lock = threading.Lock()
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.zopa_estimator = ZOPAEstimatorGPU(
            n_agreements=zopa_n_agreements,
            device=self.device,
            seed=seed,
        )
        # Warm up CUDA cuBLAS context at server startup so first RPC hits <150ms
        if self.device.type == "cuda":
            with torch.no_grad():
                dummy = torch.full(
                    (1, 6), 1.0 / 6.0, device=self.device, dtype=torch.float32
                )
                self.zopa_estimator.estimate_zopa(
                    dummy, dummy, 0.5, 0.5, n_agreements=zopa_n_agreements
                )
        self._server: Optional[grpc.Server] = None

    def SolveNash(
        self,
        request: negotiation_pb2.SolveNashRequest,
        context: grpc.ServicerContext,
    ) -> negotiation_pb2.SolveNashResponse:
        try:
            # 1. Validate weights
            cw = np.asarray(request.customer_weights, dtype=np.float64)
            vw = np.asarray(request.vendor_weights, dtype=np.float64)

            err = _validate_weight_vector(cw, "customer_weights")
            if err:
                raise ValueError(err)

            err = _validate_weight_vector(vw, "vendor_weights")
            if err:
                raise ValueError(err)

            # 2. Validate disagreement points
            if not (0.0 <= request.d_c <= 1.0) or not (0.0 <= request.d_v <= 1.0):
                raise ValueError(
                    f"Disagreement points d_c={request.d_c}, d_v={request.d_v} must be in [0, 1]."
                )

            # 3. Validate epsilon if provided
            err = _validate_epsilon(request)
            if err:
                raise ValueError(err)

            # 4. Validate warm-start agreement if provided
            warm_start = None
            if request.has_warm_start or len(request.previous_solution) > 0:
                ws = np.asarray(request.previous_solution, dtype=np.float64)
                err = _validate_agreement_bounds(ws, "previous_solution")
                if err:
                    raise ValueError(err)
                warm_start = np.clip(ws, BOUNDS_LO, BOUNDS_HI)

            rough_np_max = request.rough_np_max if request.rough_np_max > 0.0 else 0.25

            # 5. Solve via V3 Two-Stage NBS Solver
            res = solve_nbs_two_stage(
                cw=cw,
                vw=vw,
                d_c=float(request.d_c),
                d_v=float(request.d_v),
                u_c_fn=_customer_utility,
                u_v_fn=_vendor_utility,
                warm_start=warm_start,
                rough_np_max=float(rough_np_max),
            )

            ag = res["agreement"]
            if ag is None:
                ag = (BOUNDS_LO + BOUNDS_HI) / 2.0

            u_c = _customer_utility(ag, cw)
            u_v = _vendor_utility(ag, vw)

            sla_msg = negotiation_pb2.SLATerms(
                uptime=float(ag[0]),
                latency_p99=float(ag[1]),
                penalty_cap=float(ag[2]),
                duration_months=float(ag[3]),
                support_tier=int(round(ag[4])),
                data_residency=int(round(ag[5])),
            )

            return negotiation_pb2.SolveNashResponse(
                agreement=sla_msg,
                agreement_vector=[float(v) for v in ag],
                nash_product=float(res["nash_product"]),
                customer_utility=u_c,
                vendor_utility=u_v,
                stage_used=int(res["stage_used"]),
                converged=bool(res["converged"]),
                latency_ms=float(res["latency_ms"]),
            )
        except grpc.RpcError:
            raise
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, f"SolveNash internal error: {exc}")

    def CheckZOPA(
        self,
        request: negotiation_pb2.CheckZOPARequest,
        context: grpc.ServicerContext,
    ) -> negotiation_pb2.CheckZOPAResponse:
        try:
            t0 = time.perf_counter()

            # 1. Validate particle clouds
            c_arr, err = _validate_particle_cloud(
                request.customer_particles, "customer_particles"
            )
            if err:
                raise ValueError(err)

            v_arr, err = _validate_particle_cloud(
                request.vendor_particles, "vendor_particles"
            )
            if err:
                raise ValueError(err)

            # 2. Validate disagreement points
            if not (0.0 <= request.d_c <= 1.0) or not (0.0 <= request.d_v <= 1.0):
                raise ValueError(
                    f"Disagreement points d_c={request.d_c}, d_v={request.d_v} must be in [0, 1]."
                )

            # 3. Validate epsilon if provided
            err = _validate_epsilon(request)
            if err:
                raise ValueError(err)

            n_agreements = request.n_agreements if request.n_agreements > 0 else 50000

            c_tensor = torch.from_numpy(c_arr).to(self.device)
            v_tensor = torch.from_numpy(v_arr).to(self.device)

            zopa_exists, zopa_fraction = self.zopa_estimator.estimate_zopa(
                customer_particles=c_tensor,
                vendor_particles=v_tensor,
                d_c=float(request.d_c),
                d_v=float(request.d_v),
                n_agreements=n_agreements,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0

            return negotiation_pb2.CheckZOPAResponse(
                zopa_exists=bool(zopa_exists),
                zopa_fraction=float(zopa_fraction),
                latency_ms=float(total_ms),
            )
        except grpc.RpcError:
            raise
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, f"CheckZOPA internal error: {exc}")

    def BatchUpdateBelief(
        self,
        request: negotiation_pb2.BatchBeliefUpdateRequest,
        context: grpc.ServicerContext,
    ) -> negotiation_pb2.BatchBeliefUpdateResponse:
        """
        FIX 7: Batch unary RPC updating beliefs for multiple parties/observations
        in a single gRPC round-trip (replaces V2 bidirectional streaming).
        """
        try:
            t_batch_start = time.perf_counter()

            if len(request.requests) == 0:
                raise ValueError(
                    "BatchBeliefUpdateRequest.requests must contain at least 1 item."
                )

            responses = []
            for idx, req in enumerate(request.requests):
                t_item_start = time.perf_counter()

                party = req.party.strip().lower()
                if party not in ("customer", "client", "vendor", "provider"):
                    raise ValueError(
                        f"requests[{idx}].party '{req.party}' must be 'customer' or 'vendor'."
                    )

                offer = np.asarray(req.observed_offer, dtype=np.float64)
                err = _validate_agreement_bounds(offer, f"requests[{idx}].observed_offer")
                if err:
                    raise ValueError(err)

                tau = float(req.tau) if req.tau > 0.0 else 0.3
                if req.tau < 0.0 or not np.isfinite(tau):
                    raise ValueError(
                        f"requests[{idx}].tau must be positive, got {req.tau}."
                    )

                session_id = req.session_id or "default"
                key = (session_id, party)

                with self._belief_lock:
                    updater = self._belief_updaters.get(key)
                    if updater is None:
                        updater = BayesianBeliefUpdater(
                            n_particles=self._n_belief_particles,
                            tau=tau,
                            party=party,
                            seed=self._seed,
                            use_mcmc=True,
                        )
                        self._belief_updaters[key] = updater
                    info = updater.update(offer, party=party)

                item_ms = (time.perf_counter() - t_item_start) * 1000.0
                rejuv_fired = bool(info["rejuvenation_triggered"])
                responses.append(
                    negotiation_pb2.BeliefUpdateResponse(
                        session_id=session_id,
                        round_index=int(req.round_index),
                        expected_weights=[float(w) for w in info["expected_weights"]],
                        weight_uncertainty=[float(v) for v in info["weight_uncertainty"]],
                        ess=float(info["ess"]),
                        resampled=bool(info["resampled"]),
                        rejuvenated=rejuv_fired,
                        latency_ms=float(item_ms),
                        acceptance_rate=float(info["acceptance_rate"]),
                        rejuvenation_triggered=rejuv_fired,
                        partial_frac_used=float(info["partial_frac_used"]),
                        weight_entropy=float(info["weight_entropy"]),
                        particle_diversity=float(info["particle_diversity"]),
                        belief_reset_triggered=bool(info["belief_reset_triggered"]),
                    )
                )

            total_ms = (time.perf_counter() - t_batch_start) * 1000.0
            return negotiation_pb2.BatchBeliefUpdateResponse(
                responses=responses,
                total_latency_ms=float(total_ms),
            )
        except grpc.RpcError:
            raise
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:
            context.abort(
                grpc.StatusCode.INTERNAL, f"BatchUpdateBelief internal error: {exc}"
            )

    def start(self, host: str = "127.0.0.1", port: int = 50051, max_workers: int = 4) -> int:
        """Starts the gRPC server and returns the bound port."""
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
        negotiation_pb2_grpc.add_NashSolverServiceServicer_to_server(self, self._server)
        negotiation_pb2_grpc.add_ZOPAServiceServicer_to_server(self, self._server)
        negotiation_pb2_grpc.add_BeliefServiceServicer_to_server(self, self._server)

        if _HAS_GRPC_HEALTH:
            health_servicer = health.HealthServicer()
            health_pb2_grpc.add_HealthServicer_to_server(health_servicer, self._server)
            for svc in (
                "",
                "negotiation.NashSolverService",
                "negotiation.ZOPAService",
                "negotiation.BeliefService",
            ):
                health_servicer.set(svc, health_pb2.HealthCheckResponse.SERVING)

        bound_port = self._server.add_insecure_port(f"{host}:{port}")
        self._server.start()
        return bound_port

    def stop(self, grace: Optional[float] = 1.0) -> None:
        if self._server is not None:
            self._server.stop(grace).wait()
            self._server = None


def serve(host: str = "0.0.0.0", port: Optional[int] = None) -> None:
    """Blocking entrypoint for standalone math-core gRPC container."""
    target_port = port if port is not None else int(os.getenv("MATH_CORE_PORT", "50051"))
    servicer = GrpcMathServer()
    bound_port = servicer.start(host=host, port=target_port)
    print(f"GrpcMathServer listening on {host}:{bound_port} (device={servicer.device})")
    if servicer._server is not None:
        servicer._server.wait_for_termination()


if __name__ == "__main__":
    serve()
