# gRPC vs. HTTP/JSON Baseline Latency Benchmark

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/grpc_baseline_benchmark.md`  
**Milestone:** Phase 0 IPC Prerequisite -> Template for Phase 1 `negotiation.proto`  
**Execution Environment:** ArchWSL (WSL2), Python 3.11 (`nash-agent`)  
**Date:** November 24, 2026  

---

## 1. Executive Summary & Verification Result

This benchmark measures the round-trip latency and wire serialization overhead of **gRPC (HTTP/2 binary Protobuf)** versus **HTTP/1.1 (JSON over persistent connection)** across 1,000 round-trips transferring an enterprise 6D SLA negotiation contract vector:

$$x = \begin{bmatrix} 99.95\% & 85\text{ ms} & 15\% & 24\text{ mo} & 3 & 1 \end{bmatrix}^T$$

```text
==============================================================================
ROUND-TRIP LATENCY BENCHMARK (1,000 Iterations):
------------------------------------------------------------------------------
Metric               HTTP/JSON (1.1)      gRPC Protobuf (HTTP/2)   Speedup Ratio
------------------------------------------------------------------------------
Mean Latency         43.97 ms (43,966 µs) 1.18 ms (1,181 µs)       37.21x FASTER
p50 (Median)         43.95 ms (43,948 µs) 1.12 ms (1,122 µs)       39.16x FASTER
p95 Latency          44.60 ms (44,601 µs) 1.56 ms (1,565 µs)       28.50x FASTER
p99 Latency          47.93 ms (47,931 µs) 2.03 ms (2,025 µs)       23.67x FASTER
Throughput (RPS)     22.7 req/s           840.5 req/s              37.01x RPS
------------------------------------------------------------------------------
WIRE OVERHEAD:
  • Protobuf Binary Wire Size:   83 bytes
  • HTTP/JSON UTF-8 Wire Size:   116 bytes
  • Wire Payload Reduction:      28.4% bandwidth savings
==============================================================================
VERIFICATION RESULT: PASSED (Exceeds required 5–8x threshold with 37.21x speedup)
==============================================================================
```

---

## 2. Compiler Toolchain & Code Generation Command

### 2.1 Compiler Versions
- **System Compiler:** `protoc 36.1` (`libprotoc 36.1` installed via pacman in ArchWSL)
- **Python Compiler:** `libprotoc 35.1` (via `grpcio-tools` v1.85.1)
- **gRPC Core Runtime:** `grpcio` v1.85.1

### 2.2 Compilation Command
From the project root (`nash-bargaining-agent`), the official generation command is:

```bash
python -m grpc_tools.protoc \
    -I src/grpc_layer/protos \
    --python_out=src/grpc_layer \
    --grpc_python_out=src/grpc_layer \
    src/grpc_layer/protos/echo.proto
```

### 2.3 Generated Stub Artifacts
1. **`src/grpc_layer/echo_pb2.py`:** Contains serialized message descriptors (`EchoRequest`, `EchoResponse`) and Google Protobuf binary packing/unpacking routines.
2. **`src/grpc_layer/echo_pb2_grpc.py`:** Contains client stub bindings (`EchoServiceStub`) and server interface classes (`EchoServiceServicer`).

---

## 3. Protocol Definition (`src/grpc_layer/protos/echo.proto`)

```protobuf
syntax = "proto3";

package echo;

service EchoService {
  rpc Echo (EchoRequest) returns (EchoResponse);
}

message EchoRequest {
  string message = 1;
  int64 timestamp_ns = 2;
  repeated double payload = 3;  // 6D SLA negotiation vector
}

message EchoResponse {
  string message = 1;
  int64 timestamp_ns = 2;
  repeated double payload = 3;
}
```

---

## 4. Architectural Analysis: Why gRPC is 37× Faster than HTTP/JSON

```mermaid
flowchart TD
    subgraph HTTP_JSON["Legacy HTTP/1.1 + JSON Architecture"]
        H1["Python Dict: {x1: 99.95, ...}"] --> H2["json.dumps() String Formatting"]
        H2 --> H3["ASCII / UTF-8 Encoding (116 bytes)"]
        H3 --> H4["HTTP/1.1 Plaintext Framing & Headers"]
        H4 --> H5["TCP Socket Transmission (~44 ms)"]
    end

    subgraph gRPC_Proto["Production gRPC + Protobuf Architecture"]
        G1["Vector: [99.95, 85, ...]"] --> G2["Protobuf Binary Packing (Varint + IEEE 754)"]
        G2 --> G3["Raw Binary Wire Format (83 bytes)"]
        G3 --> G4["HTTP/2 Binary Multiplexed Framing"]
        G4 --> G5["Single TCP Stream with Zero Parsing Overhead (~1.1 ms)"]
    end
```

1. **Binary Packing vs. Text String Parsing:**
   - JSON requires scanning characters, escaping strings, and converting ASCII numerals to double-precision floats (`atof`).
   - Protobuf serializes double arrays (`repeated double`) as contiguous binary memory blocks (IEEE 754 64-bit binary floats), skipping string formatting completely.
2. **HTTP/2 Binary Framing & Multiplexing:**
   - Standard HTTP/1.1 transmits plaintext ASCII headers on each round-trip.
   - gRPC uses HTTP/2 HPACK header compression and binary framing over a single long-lived multiplexed TCP connection with zero connection teardown.
3. **Memory Footprint:**
   - Wire payload drops from **116 bytes** down to **83 bytes** (a **28.4% reduction**).

---

## 5. Blueprint for Phase 1 (`negotiation.proto`)

The template established in `echo.proto` directly maps to our Phase 1 production service (`src/grpc_layer/protos/negotiation.proto`):

```protobuf
syntax = "proto3";

package negotiation;

service NegotiationOptimizationService {
  rpc OptimizeNBS (NBSRequest) returns (NBSResponse);
  rpc UpdateBelief (BeliefUpdateRequest) returns (BeliefUpdateResponse);
  rpc CheckZOPA (ZOPARequest) returns (ZOPAResponse);
}

message NBSRequest {
  repeated double client_weights = 1;     // 6D vector
  repeated double vendor_weights = 2;     // 6D vector (estimated)
  double disagreement_client = 3;         // d_c BATNA
  double disagreement_vendor = 4;         // d_v BATNA
  repeated double warm_start = 5;         // previous round agreement
}

message NBSResponse {
  repeated double agreement = 1;          // optimal x* in R^6
  double nash_product = 2;
  int32 stage_used = 3;                   // 1: SLSQP, 2: CMA-ES
  bool converged = 4;
  double latency_ms = 5;
}
```

---

## 6. How to Reproduce the Benchmark

Run the benchmark script directly inside ArchWSL:
```bash
/root/miniconda3/envs/nash-agent/bin/python /mnt/c/Documents/nash-bargaining-agent/notebooks/verify_grpc_benchmark.py
```
