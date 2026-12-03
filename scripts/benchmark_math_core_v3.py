"""
FIX 2 · Full Math-Core gRPC Latency Benchmark & Phase 1 Smoke Test
====================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Math Core, Phase 1 Completion Gate

Executes against the containerized math-core gRPC server (localhost:50051):
  1. Calls all 3 gRPC services 100x each with explicit timeout=2.0 (FIX 2):
       - ZOPAService.CheckZOPA          (Target p95 < 150 ms)
       - NashSolverService.SolveNash    (Target p95 <  50 ms)
       - BeliefService.BatchUpdateBelief(Target p95 <  30 ms)
  2. Verifies FIX 2 deadline enforcement (StatusCode.DEADLINE_EXCEEDED).
  3. Runs a 20-round simulated negotiation smoke test using gRPC only,
     asserting convergence and individual rationality (u_c > d_c, u_v > d_v).
"""

import os
import time
import grpc
import numpy as np

from src.grpc_layer import negotiation_pb2, negotiation_pb2_grpc
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)

GRPC_TARGET = os.getenv("MATH_CORE_ADDR", "127.0.0.1:50051")
GRPC_TIMEOUT = 2.0


def _sample_rational_offer(weights: np.ndarray, party: str, rng: np.random.Generator) -> list:
    """Samples a near-optimal offer for the given party using Boltzmann choice (tau=0.05)."""
    n_cand = 200
    u = rng.random((n_cand, 6), dtype=np.float32)
    cands = DEFAULT_BOUNDS_LO + u * (DEFAULT_BOUNDS_HI - DEFAULT_BOUNDS_LO)
    cands[:, 4] = np.clip(np.round(cands[:, 4]), 1.0, 4.0)
    cands[:, 5] = np.clip(np.round(cands[:, 5]), 0.0, 2.0)

    utils = compute_utility_batch_numpy(
        cands, weights.reshape(1, 6).astype(np.float32), party=party
    )[0].astype(np.float64)
    logits = (utils - np.max(utils)) / 0.05
    probs = np.exp(logits)
    probs /= np.sum(probs)
    idx = int(rng.choice(n_cand, p=probs))
    return [float(v) for v in cands[idx]]


def _pct(values, q):
    return float(np.percentile(values, q))


def run_benchmark_and_smoke_test() -> None:
    print("=" * 76)
    print(f"PHASE 1 MATH-CORE V3 GRPC BENCHMARK & SMOKE TEST ({GRPC_TARGET})")
    print("=" * 76)

    channel = grpc.insecure_channel(GRPC_TARGET)
    grpc.channel_ready_future(channel).result(timeout=10.0)

    nash_stub = negotiation_pb2_grpc.NashSolverServiceStub(channel)
    zopa_stub = negotiation_pb2_grpc.ZOPAServiceStub(channel)
    belief_stub = negotiation_pb2_grpc.BeliefServiceStub(channel)

    rng = np.random.default_rng(42)
    cw_list = [0.30, 0.25, 0.15, 0.10, 0.10, 0.10]
    vw_list = [0.15, 0.25, 0.20, 0.20, 0.10, 0.10]

    c_particles = rng.dirichlet(np.ones(6), size=100).flatten().tolist()
    v_particles = rng.dirichlet(np.ones(6), size=100).flatten().tolist()

    # ------------------------------------------------------------------
    # Warmup (3 calls per service)
    # ------------------------------------------------------------------
    for _ in range(3):
        zopa_stub.CheckZOPA(
            negotiation_pb2.CheckZOPARequest(
                session_id="warmup",
                customer_particles=negotiation_pb2.ParticleCloud(n_particles=100, flat_weights=c_particles),
                vendor_particles=negotiation_pb2.ParticleCloud(n_particles=100, flat_weights=v_particles),
                d_c=0.30,
                d_v=0.30,
                n_agreements=50000,
                timeout_ms=2000.0,
            ),
            timeout=GRPC_TIMEOUT,
        )
        nash_stub.SolveNash(
            negotiation_pb2.SolveNashRequest(
                session_id="warmup",
                customer_weights=cw_list,
                vendor_weights=vw_list,
                d_c=0.25,
                d_v=0.25,
                rough_np_max=0.10,
                timeout_ms=2000.0,
            ),
            timeout=GRPC_TIMEOUT,
        )
        belief_stub.BatchUpdateBelief(
            negotiation_pb2.BatchBeliefUpdateRequest(
                requests=[
                    negotiation_pb2.BeliefUpdateRequest(
                        session_id="warmup",
                        round_index=0,
                        observed_offer=[99.9, 100.0, 10.0, 12.0, 3.0, 1.0],
                        party="customer",
                        tau=0.3,
                        timeout_ms=2000.0,
                    ),
                    negotiation_pb2.BeliefUpdateRequest(
                        session_id="warmup",
                        round_index=0,
                        observed_offer=[99.1, 400.0, 5.0, 36.0, 1.0, 0.0],
                        party="vendor",
                        tau=0.3,
                        timeout_ms=2000.0,
                    ),
                ],
                timeout_ms=2000.0,
            ),
            timeout=GRPC_TIMEOUT,
        )

    # ------------------------------------------------------------------
    # 1. CheckZOPA (100x, target p95 < 150 ms)
    # ------------------------------------------------------------------
    zopa_times = []
    zopa_req = negotiation_pb2.CheckZOPARequest(
        session_id="bench-zopa",
        customer_particles=negotiation_pb2.ParticleCloud(n_particles=100, flat_weights=c_particles),
        vendor_particles=negotiation_pb2.ParticleCloud(n_particles=100, flat_weights=v_particles),
        d_c=0.30,
        d_v=0.30,
        n_agreements=50000,
        timeout_ms=2000.0,
    )
    for _ in range(100):
        t0 = time.perf_counter()
        z_resp = zopa_stub.CheckZOPA(zopa_req, timeout=GRPC_TIMEOUT)
        zopa_times.append((time.perf_counter() - t0) * 1000.0)
        assert z_resp.zopa_exists is True

    z_p50, z_p95, z_mean = _pct(zopa_times, 50), _pct(zopa_times, 95), float(np.mean(zopa_times))
    print(f"CheckZOPA (100x):          mean={z_mean:6.2f} ms | p50={z_p50:6.2f} ms | p95={z_p95:6.2f} ms (Target < 150 ms)")

    # ------------------------------------------------------------------
    # 2. SolveNash (100x sequential with warm-start, target p95 < 50 ms)
    # ------------------------------------------------------------------
    nash_times = []
    warm_start = None
    for idx in range(100):
        cw_noisy = np.clip(np.array(cw_list) + rng.normal(0.0, 0.005, 6), 0.05, 1.0)
        cw_noisy = (cw_noisy / cw_noisy.sum()).tolist()
        req = negotiation_pb2.SolveNashRequest(
            session_id="bench-nash",
            customer_weights=cw_noisy,
            vendor_weights=vw_list,
            d_c=0.25,
            d_v=0.25,
            previous_solution=warm_start if warm_start is not None else [],
            has_warm_start=warm_start is not None,
            rough_np_max=0.10,
            timeout_ms=2000.0,
        )
        t0 = time.perf_counter()
        n_resp = nash_stub.SolveNash(req, timeout=GRPC_TIMEOUT)
        nash_times.append((time.perf_counter() - t0) * 1000.0)
        assert n_resp.converged is True
        assert n_resp.nash_product > 0.0
        warm_start = list(n_resp.agreement_vector)

    n_p50, n_p95, n_mean = _pct(nash_times, 50), _pct(nash_times, 95), float(np.mean(nash_times))
    print(f"SolveNash (100x):          mean={n_mean:6.2f} ms | p50={n_p50:6.2f} ms | p95={n_p95:6.2f} ms (Target <  50 ms)")

    # ------------------------------------------------------------------
    # 3. BatchUpdateBelief (100x, 2 parties per call, target p95 < 30 ms)
    # ------------------------------------------------------------------
    belief_times = []
    for idx in range(100):
        b_req = negotiation_pb2.BatchBeliefUpdateRequest(
            requests=[
                negotiation_pb2.BeliefUpdateRequest(
                    session_id="bench-belief",
                    round_index=idx + 1,
                    observed_offer=[99.95, 85.0, 14.0, 12.0, 3.0, 1.0],
                    party="customer",
                    tau=0.3,
                    timeout_ms=2000.0,
                ),
                negotiation_pb2.BeliefUpdateRequest(
                    session_id="bench-belief",
                    round_index=idx + 1,
                    observed_offer=[99.1, 420.0, 4.0, 30.0, 1.0, 0.0],
                    party="vendor",
                    tau=0.3,
                    timeout_ms=2000.0,
                ),
            ],
            timeout_ms=2000.0,
        )
        t0 = time.perf_counter()
        b_resp = belief_stub.BatchUpdateBelief(b_req, timeout=GRPC_TIMEOUT)
        belief_times.append((time.perf_counter() - t0) * 1000.0)
        assert len(b_resp.responses) == 2

    b_p50, b_p95, b_mean = _pct(belief_times, 50), _pct(belief_times, 95), float(np.mean(belief_times))
    print(f"BatchUpdateBelief (100x):  mean={b_mean:6.2f} ms | p50={b_p50:6.2f} ms | p95={b_p95:6.2f} ms (Target <  30 ms)")

    # Assert all 3 p95 latency targets
    assert z_p95 < 150.0, f"CheckZOPA p95 {z_p95:.2f}ms >= 150ms"
    assert n_p95 < 50.0, f"SolveNash p95 {n_p95:.2f}ms >= 50ms"
    assert b_p95 < 30.0, f"BatchUpdateBelief p95 {b_p95:.2f}ms >= 30ms"

    # ------------------------------------------------------------------
    # 4. FIX 2 Timeout Enforcement Check
    # ------------------------------------------------------------------
    try:
        nash_stub.SolveNash(
            negotiation_pb2.SolveNashRequest(
                session_id="timeout-test",
                customer_weights=cw_list,
                vendor_weights=vw_list,
                d_c=0.25,
                d_v=0.25,
                timeout_ms=0.1,
            ),
            timeout=0.0001,
        )
        raise AssertionError("Expected DEADLINE_EXCEEDED for 0.1ms timeout")
    except grpc.RpcError as exc:
        assert exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        print("FIX 2 Timeout Check:       DEADLINE_EXCEEDED properly enforced on 0.1ms deadline")

    # ------------------------------------------------------------------
    # 5. Phase 1 Integration Smoke Test (20-round gRPC-only negotiation)
    # ------------------------------------------------------------------
    print("-" * 76)
    print("Running 20-Round Simulated Negotiation Smoke Test (gRPC only)...")
    true_cw = np.array(cw_list, dtype=np.float64)
    true_vw = np.array(vw_list, dtype=np.float64)
    d_c, d_v = 0.20, 0.20
    smoke_session = "phase1-smoke-20rounds"
    smoke_ws = None
    last_nash_resp = None

    for r in range(1, 21):
        c_offer = _sample_rational_offer(true_cw, "customer", rng)
        v_offer = _sample_rational_offer(true_vw, "vendor", rng)

        # Step A: BatchUpdateBelief (FIX 7)
        b_resp = belief_stub.BatchUpdateBelief(
            negotiation_pb2.BatchBeliefUpdateRequest(
                requests=[
                    negotiation_pb2.BeliefUpdateRequest(
                        session_id=smoke_session,
                        round_index=r,
                        observed_offer=c_offer,
                        party="customer",
                        tau=0.3,
                        timeout_ms=2000.0,
                    ),
                    negotiation_pb2.BeliefUpdateRequest(
                        session_id=smoke_session,
                        round_index=r,
                        observed_offer=v_offer,
                        party="vendor",
                        tau=0.3,
                        timeout_ms=2000.0,
                    ),
                ],
                timeout_ms=2000.0,
            ),
            timeout=GRPC_TIMEOUT,
        )
        est_cw = np.array(b_resp.responses[0].expected_weights, dtype=np.float64)
        est_vw = np.array(b_resp.responses[1].expected_weights, dtype=np.float64)
        est_cw /= est_cw.sum()
        est_vw /= est_vw.sum()

        # Step B: CheckZOPA on GPU
        c_cloud = np.clip(est_cw + rng.normal(0.0, 0.02, (100, 6)), 1e-4, 1.0)
        c_cloud /= c_cloud.sum(axis=1, keepdims=True)
        v_cloud = np.clip(est_vw + rng.normal(0.0, 0.02, (100, 6)), 1e-4, 1.0)
        v_cloud /= v_cloud.sum(axis=1, keepdims=True)

        z_resp = zopa_stub.CheckZOPA(
            negotiation_pb2.CheckZOPARequest(
                session_id=smoke_session,
                customer_particles=negotiation_pb2.ParticleCloud(
                    n_particles=100, flat_weights=c_cloud.flatten().tolist()
                ),
                vendor_particles=negotiation_pb2.ParticleCloud(
                    n_particles=100, flat_weights=v_cloud.flatten().tolist()
                ),
                d_c=d_c,
                d_v=d_v,
                n_agreements=50000,
                timeout_ms=2000.0,
            ),
            timeout=GRPC_TIMEOUT,
        )
        assert z_resp.zopa_exists is True, f"Round {r}: ZOPA vanished unexpectedly"

        # Step C: SolveNash with explicit timeout=2.0
        n_resp = nash_stub.SolveNash(
            negotiation_pb2.SolveNashRequest(
                session_id=smoke_session,
                customer_weights=est_cw.tolist(),
                vendor_weights=est_vw.tolist(),
                d_c=d_c,
                d_v=d_v,
                previous_solution=smoke_ws if smoke_ws is not None else [],
                has_warm_start=smoke_ws is not None,
                rough_np_max=0.10,
                timeout_ms=2000.0,
            ),
            timeout=GRPC_TIMEOUT,
        )
        assert n_resp.converged is True, f"Round {r}: NBS failed to converge"
        assert n_resp.customer_utility > d_c, f"Round {r}: Customer rationality violated"
        assert n_resp.vendor_utility > d_v, f"Round {r}: Vendor rationality violated"
        assert n_resp.nash_product > 0.0

        smoke_ws = list(n_resp.agreement_vector)
        last_nash_resp = n_resp

    print(
        f"20-Round Smoke Test PASSED | Final Round: "
        f"u_c={last_nash_resp.customer_utility:.4f} (> {d_c}), "
        f"u_v={last_nash_resp.vendor_utility:.4f} (> {d_v}), "
        f"NP={last_nash_resp.nash_product:.4f}, stage={last_nash_resp.stage_used}"
    )
    print("=" * 76)
    print("ALL 3 LATENCY TARGETS MET & PHASE 1 SMOKE TEST PASSED!")
    print("=" * 76)
    channel.close()


if __name__ == "__main__":
    run_benchmark_and_smoke_test()
