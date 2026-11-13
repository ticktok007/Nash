# Environment Setup & Verification Record

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Course / Context:** AAIS AM4602 PBL, CIT Chennai  
**Supervisor:** Dr. P. Karthikeyan  
**Date:** November 13, 2026  
**Status:** Phase 0 / Day 0 Gate PASSED  

---

## 1. System & Hardware Specifications

| Component | Specification / Version | Status |
| :--- | :--- | :--- |
| **Host Operating System** | Windows 11 Pro 64-bit | Verified |
| **Linux Subsystem** | Arch Linux (WSL2 / ArchWSL kernel 5.15+) | Active |
| **Host GPU** | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 VRAM) | Verified |
| **NVIDIA Driver (Host)** | Version `621.24` (Exceeds required $\ge 537$) | Verified |
| **NVIDIA CUDA UMD** | Version `13.5` (Driver API) | Verified |
| **Container Engine** | Docker Desktop `29.9.3` (build `5457199`) | Verified |
| **Docker Engine Backend** | WSL 2 Engine with NVIDIA GPU paravirtualization | Verified |

---

## 2. Phase 0 Day 0 CUDA-in-Docker Gate Test

**Command Executed:**
```bash
docker run --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

**Verification Log Output:**
```text
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.73.02              KMD Version: 621.24        CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3050 ...    On  |   00000000:01:00.0  On |                  N/A |
| N/A   71C    P0             12W /   62W |    1036MiB /   4096MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
```

**Result:** **GATE PASSED.** Containerized CUDA workloads have direct, uninhibited access to the NVIDIA RTX 3050 GPU via WSL2 paravirtualization.

---

## 3. Python & Machine Learning Stack (`nash-agent`)

- **Environment Name:** `nash-agent`
- **Python Version:** `3.11` (Managed via Miniconda)
- **PyTorch Build:** PyTorch 2.x with CUDA 12.1 wheel (`https://download.pytorch.org/whl/cu121`)
- **Core Dependencies:**
  - Optimization & Inference: `scipy`, `numpy`, `pycma`, `cma`, `jax`, `jaxlib`
  - RPC & Microservices: `grpcio`, `grpcio-tools`, `protobuf`
  - Multi-Agent Orchestration: `langchain`, `langgraph`, `langsmith`, `anthropic`
  - API & Realtime Server: `fastapi`, `uvicorn`, `websockets`, `pydantic`
  - Testing & Verification: `pytest`, `pytest-asyncio`

---

## 4. Next Phase Milestone

With Day 0 verified, proceeding to **Phase 1: Dual-Engine Core Implementation (Days 1–5)**:
- Day 1: gRPC Protobuf schema definition (`negotiation.proto`) & dual-service scaffolding.
- Day 2: Numerical Nash Bargaining core (SLSQP / SciPy solver, convex hull Pareto frontier).
- Day 3: CMA-ES non-convex solver fallback for non-linear utility terms.
- Day 4: Dirichlet Particle Filter for Bayesian opponent preference belief updates.
- Day 5: Local microservice integration test & baseline 50-negotiation simulation.
