"""
Integration & Validation Tests for GrpcMathServer (NashSolverService + ZOPAService)
===================================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 gRPC Layer, Phase 1 Math-Core Microservice
"""

import grpc
import numpy as np
import pytest

from src.grpc_layer import negotiation_pb2, negotiation_pb2_grpc
from src.grpc_layer.math_server import GrpcMathServer


@pytest.fixture(scope="module")
def grpc_channel():
    server = GrpcMathServer(zopa_n_agreements=50000, seed=42)
    port = server.start(host="127.0.0.1", port=0, max_workers=4)
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    grpc.channel_ready_future(channel).result(timeout=5)
    yield channel
    channel.close()
    server.stop(grace=0.5)


def test_solve_nash_valid_cold_and_warm_start(grpc_channel):
    stub = negotiation_pb2_grpc.NashSolverServiceStub(grpc_channel)

    cw = [0.30, 0.25, 0.15, 0.10, 0.10, 0.10]
    vw = [0.15, 0.25, 0.20, 0.20, 0.10, 0.10]

    req0 = negotiation_pb2.SolveNashRequest(
        session_id="grpc-test-01",
        customer_weights=cw,
        vendor_weights=vw,
        d_c=0.25,
        d_v=0.25,
        has_warm_start=False,
        rough_np_max=0.10,
        timeout_ms=2000.0,
        epsilon=3.42,
    )
    resp0 = stub.SolveNash(req0, timeout=5.0)
    assert resp0.converged is True
    assert resp0.nash_product > 0.05
    assert resp0.customer_utility > 0.25
    assert resp0.vendor_utility > 0.25
    assert len(resp0.agreement_vector) == 6
    assert resp0.stage_used == 2

    # Warm-start follow-up
    req1 = negotiation_pb2.SolveNashRequest(
        session_id="grpc-test-01",
        customer_weights=cw,
        vendor_weights=vw,
        d_c=0.25,
        d_v=0.25,
        previous_solution=list(resp0.agreement_vector),
        has_warm_start=True,
        rough_np_max=0.10,
        timeout_ms=2000.0,
    )
    resp1 = stub.SolveNash(req1, timeout=5.0)
    assert resp1.converged is True
    assert resp1.stage_used == 1
    assert resp1.nash_product > 0.05


def test_check_zopa_valid_gpu(grpc_channel):
    stub = negotiation_pb2_grpc.ZOPAServiceStub(grpc_channel)

    rng = np.random.default_rng(42)
    K = 100
    c_w = rng.dirichlet(np.ones(6), size=K).astype(np.float64)
    v_w = rng.dirichlet(np.ones(6), size=K).astype(np.float64)

    req = negotiation_pb2.CheckZOPARequest(
        session_id="grpc-test-01",
        customer_particles=negotiation_pb2.ParticleCloud(
            n_particles=K, flat_weights=c_w.flatten().tolist()
        ),
        vendor_particles=negotiation_pb2.ParticleCloud(
            n_particles=K, flat_weights=v_w.flatten().tolist()
        ),
        d_c=0.30,
        d_v=0.30,
        n_agreements=50000,
        timeout_ms=500.0,
        epsilon=10.0,
    )
    resp = stub.CheckZOPA(req, timeout=5.0)
    assert resp.zopa_exists is True
    assert 0.0 < resp.zopa_fraction <= 1.0
    assert resp.latency_ms < 150.0


def test_solve_nash_invalid_weight_sum_returns_invalid_argument(grpc_channel):
    stub = negotiation_pb2_grpc.NashSolverServiceStub(grpc_channel)
    req = negotiation_pb2.SolveNashRequest(
        session_id="bad-weights",
        customer_weights=[0.5, 0.5, 0.5, 0.0, 0.0, 0.0],  # sum = 1.5
        vendor_weights=[0.15, 0.25, 0.20, 0.20, 0.10, 0.10],
        d_c=0.25,
        d_v=0.25,
    )
    with pytest.raises(grpc.RpcError) as exc:
        stub.SolveNash(req, timeout=5.0)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "customer_weights" in exc.value.details()


def test_solve_nash_out_of_bounds_agreement_returns_invalid_argument(grpc_channel):
    stub = negotiation_pb2_grpc.NashSolverServiceStub(grpc_channel)
    req = negotiation_pb2.SolveNashRequest(
        session_id="bad-bounds",
        customer_weights=[0.30, 0.25, 0.15, 0.10, 0.10, 0.10],
        vendor_weights=[0.15, 0.25, 0.20, 0.20, 0.10, 0.10],
        d_c=0.25,
        d_v=0.25,
        previous_solution=[85.0, 100.0, 10.0, 12.0, 2.0, 1.0],  # uptime 85 < 99.0
        has_warm_start=True,
    )
    with pytest.raises(grpc.RpcError) as exc:
        stub.SolveNash(req, timeout=5.0)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "bounds" in exc.value.details().lower()


@pytest.mark.parametrize("bad_eps", [0.0, -1.5, 50.1])
def test_invalid_epsilon_returns_invalid_argument(grpc_channel, bad_eps):
    stub = negotiation_pb2_grpc.NashSolverServiceStub(grpc_channel)
    req = negotiation_pb2.SolveNashRequest(
        session_id="bad-eps",
        customer_weights=[0.30, 0.25, 0.15, 0.10, 0.10, 0.10],
        vendor_weights=[0.15, 0.25, 0.20, 0.20, 0.10, 0.10],
        d_c=0.25,
        d_v=0.25,
        epsilon=bad_eps,
    )
    with pytest.raises(grpc.RpcError) as exc:
        stub.SolveNash(req, timeout=5.0)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "epsilon" in exc.value.details().lower()


def test_check_zopa_invalid_particle_weights_returns_invalid_argument(grpc_channel):
    stub = negotiation_pb2_grpc.ZOPAServiceStub(grpc_channel)
    req = negotiation_pb2.CheckZOPARequest(
        session_id="bad-zopa",
        customer_particles=negotiation_pb2.ParticleCloud(
            n_particles=1, flat_weights=[0.2, 0.2, 0.2, 0.2, 0.1, 0.0]  # sum=0.9
        ),
        vendor_particles=negotiation_pb2.ParticleCloud(
            n_particles=1, flat_weights=[0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
        ),
        d_c=0.3,
        d_v=0.3,
    )
    with pytest.raises(grpc.RpcError) as exc:
        stub.CheckZOPA(req, timeout=5.0)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "customer_particles" in exc.value.details()


def test_fix7_batch_update_belief_both_parties_single_call(grpc_channel):
    stub = negotiation_pb2_grpc.BeliefServiceStub(grpc_channel)

    req_customer = negotiation_pb2.BeliefUpdateRequest(
        session_id="batch-belief-sess-01",
        round_index=1,
        observed_offer=[99.99, 60.0, 18.0, 6.0, 4.0, 2.0],  # strong customer offer
        party="customer",
        tau=0.3,
        timeout_ms=500.0,
    )
    req_vendor = negotiation_pb2.BeliefUpdateRequest(
        session_id="batch-belief-sess-01",
        round_index=1,
        observed_offer=[99.1, 450.0, 2.0, 36.0, 1.0, 0.0],  # strong vendor offer
        party="vendor",
        tau=0.3,
        timeout_ms=500.0,
    )

    batch_req = negotiation_pb2.BatchBeliefUpdateRequest(
        requests=[req_customer, req_vendor],
        timeout_ms=1000.0,
    )
    batch_resp = stub.BatchUpdateBelief(batch_req, timeout=5.0)

    assert len(batch_resp.responses) == 2
    assert batch_resp.total_latency_ms > 0.0

    resp_c, resp_v = batch_resp.responses[0], batch_resp.responses[1]
    assert resp_c.session_id == "batch-belief-sess-01"
    assert resp_v.session_id == "batch-belief-sess-01"
    assert resp_c.round_index == 1 and resp_v.round_index == 1

    # Both expected weight vectors are valid probability distributions on simplex
    assert len(resp_c.expected_weights) == 6
    assert len(resp_v.expected_weights) == 6
    assert np.isclose(sum(resp_c.expected_weights), 1.0, atol=1e-5)
    assert np.isclose(sum(resp_v.expected_weights), 1.0, atol=1e-5)
    assert len(resp_c.weight_uncertainty) == 6
    assert len(resp_v.weight_uncertainty) == 6
    assert 0.0 < resp_c.ess <= 1000.0
    assert 0.0 < resp_v.ess <= 1000.0
    # Phase 2 BeliefUpdateResponse fields
    assert resp_c.weight_entropy > 0.0
    assert resp_v.weight_entropy > 0.0
    assert 0.0 <= resp_c.particle_diversity <= 2.0
    assert 0.0 <= resp_v.particle_diversity <= 2.0
    assert 0.0 <= resp_c.partial_frac_used <= 1.0
    assert 0.0 <= resp_c.acceptance_rate <= 1.0
    assert isinstance(resp_c.rejuvenation_triggered, bool)


def test_fix7_batch_update_belief_validation_errors(grpc_channel):
    stub = negotiation_pb2_grpc.BeliefServiceStub(grpc_channel)

    # Empty batch
    with pytest.raises(grpc.RpcError) as exc_empty:
        stub.BatchUpdateBelief(negotiation_pb2.BatchBeliefUpdateRequest(), timeout=5.0)
    assert exc_empty.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    # Invalid party
    bad_party_req = negotiation_pb2.BatchBeliefUpdateRequest(
        requests=[
            negotiation_pb2.BeliefUpdateRequest(
                session_id="bad-party",
                round_index=1,
                observed_offer=[99.5, 100.0, 10.0, 12.0, 2.0, 1.0],
                party="mediator",
                tau=0.3,
            )
        ]
    )
    with pytest.raises(grpc.RpcError) as exc_party:
        stub.BatchUpdateBelief(bad_party_req, timeout=5.0)
    assert exc_party.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "party" in exc_party.value.details().lower()

