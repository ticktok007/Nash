"""
Unit Tests for V3 negotiation.proto & Generated gRPC Stubs (FIX 7)
===================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 gRPC Layer, FIX 7 Batch Unary RPC
"""

from src.grpc_layer import negotiation_pb2, negotiation_pb2_grpc


def test_service_stubs_and_servicers_exist():
    # Verify all 3 V3 services are generated
    assert hasattr(negotiation_pb2_grpc, "NashSolverServiceStub")
    assert hasattr(negotiation_pb2_grpc, "NashSolverServiceServicer")
    assert hasattr(negotiation_pb2_grpc, "ZOPAServiceStub")
    assert hasattr(negotiation_pb2_grpc, "ZOPAServiceServicer")
    assert hasattr(negotiation_pb2_grpc, "BeliefServiceStub")
    assert hasattr(negotiation_pb2_grpc, "BeliefServiceServicer")

    # Verify FIX 7 BatchUpdateBelief RPC method exists on BeliefServiceServicer
    assert hasattr(negotiation_pb2_grpc.BeliefServiceServicer, "BatchUpdateBelief")
    assert hasattr(negotiation_pb2_grpc.NashSolverServiceServicer, "SolveNash")
    assert hasattr(negotiation_pb2_grpc.ZOPAServiceServicer, "CheckZOPA")


def test_solve_nash_request_response_roundtrip():
    req = negotiation_pb2.SolveNashRequest(
        session_id="sess-001",
        customer_weights=[0.3, 0.25, 0.15, 0.1, 0.1, 0.1],
        vendor_weights=[0.15, 0.25, 0.2, 0.2, 0.1, 0.1],
        d_c=0.25,
        d_v=0.25,
        previous_solution=[99.9, 120.0, 10.0, 12.0, 3.0, 1.0],
        has_warm_start=True,
        rough_np_max=0.12,
        timeout_ms=1500.0,
    )
    raw = req.SerializeToString()
    decoded = negotiation_pb2.SolveNashRequest()
    decoded.ParseFromString(raw)

    assert decoded.session_id == "sess-001"
    assert len(decoded.customer_weights) == 6
    assert decoded.has_warm_start is True
    assert decoded.timeout_ms == 1500.0

    resp = negotiation_pb2.SolveNashResponse(
        agreement=negotiation_pb2.SLATerms(
            uptime=99.95,
            latency_p99=95.0,
            penalty_cap=12.0,
            duration_months=18.0,
            support_tier=3,
            data_residency=1,
        ),
        agreement_vector=[99.95, 95.0, 12.0, 18.0, 3.0, 1.0],
        nash_product=0.105,
        customer_utility=0.58,
        vendor_utility=0.57,
        stage_used=1,
        converged=True,
        latency_ms=16.5,
    )
    assert resp.agreement.support_tier == 3
    assert resp.stage_used == 1


def test_check_zopa_request_response_roundtrip():
    req = negotiation_pb2.CheckZOPARequest(
        session_id="sess-001",
        customer_particles=negotiation_pb2.ParticleCloud(
            n_particles=2,
            flat_weights=[0.3, 0.2, 0.2, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1],
        ),
        vendor_particles=negotiation_pb2.ParticleCloud(
            n_particles=2,
            flat_weights=[0.1, 0.3, 0.2, 0.2, 0.1, 0.1, 0.15, 0.25, 0.2, 0.2, 0.1, 0.1],
        ),
        d_c=0.3,
        d_v=0.3,
        n_agreements=50000,
        timeout_ms=500.0,
    )
    raw = req.SerializeToString()
    decoded = negotiation_pb2.CheckZOPARequest()
    decoded.ParseFromString(raw)

    assert decoded.n_agreements == 50000
    assert decoded.timeout_ms == 500.0
    assert decoded.customer_particles.n_particles == 2
    assert len(decoded.customer_particles.flat_weights) == 12


def test_fix7_batch_belief_update_unary_roundtrip():
    item1 = negotiation_pb2.BeliefUpdateRequest(
        session_id="sess-001",
        round_index=1,
        observed_offer=[99.9, 100.0, 10.0, 12.0, 3.0, 1.0],
        party="vendor",
        tau=0.3,
        timeout_ms=300.0,
    )
    item2 = negotiation_pb2.BeliefUpdateRequest(
        session_id="sess-001",
        round_index=2,
        observed_offer=[99.95, 90.0, 12.0, 18.0, 3.0, 1.0],
        party="vendor",
        tau=0.3,
        timeout_ms=300.0,
    )
    batch_req = negotiation_pb2.BatchBeliefUpdateRequest(
        requests=[item1, item2],
        timeout_ms=1000.0,
    )

    raw = batch_req.SerializeToString()
    decoded = negotiation_pb2.BatchBeliefUpdateRequest()
    decoded.ParseFromString(raw)

    assert len(decoded.requests) == 2
    assert decoded.requests[0].round_index == 1
    assert decoded.requests[1].round_index == 2
    assert decoded.timeout_ms == 1000.0

    batch_resp = negotiation_pb2.BatchBeliefUpdateResponse(
        responses=[
            negotiation_pb2.BeliefUpdateResponse(
                session_id="sess-001",
                round_index=1,
                expected_weights=[0.2, 0.2, 0.2, 0.2, 0.1, 0.1],
                weight_uncertainty=[0.01] * 6,
                ess=750.0,
                resampled=False,
                rejuvenated=False,
                latency_ms=4.2,
            )
        ],
        total_latency_ms=4.5,
    )
    assert len(batch_resp.responses) == 1
    assert batch_resp.responses[0].ess == 750.0
