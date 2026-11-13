# Semantic Contract Negotiation Agent with Nash Bargaining

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch 2.2 CUDA 12.1](https://img.shields.io/badge/PyTorch-2.2%20%2B%20CUDA%2012.1-ee4c2c.svg)](https://pytorch.org/)
[![gRPC IPC](https://img.shields.io/badge/gRPC-v1.62-blue.svg)](https://grpc.io/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-green.svg)](https://langchain-ai.github.io/langgraph/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade autonomous negotiation platform combining game-theoretic mathematical optimization with multi-turn LLM semantic grounding. Designed for multi-issue contract bargaining with strict differential privacy guarantees, Bayesian opponent belief modeling, and tamper-evident audit logging.

**Academic PBL Project:** AAIS AM4602 Project-Based Learning  
**Institution:** CIT Chennai  
**Supervisor:** Dr. P. Karthikeyan  

---

## 1. Enterprise Architecture Overview

The system features a **Dual-Engine Co-Optimization Architecture** decoupling real-time game-theoretic mathematical calculation from semantic natural-language grounding.

```mermaid
flowchart TD
    subgraph HumanOrCounterparty["External Counterparty / Client"]
        CP[Counterparty Proposal / NL Offer]
    end

    subgraph SemanticLayer["Semantic Grounding Layer (LangGraph & Anthropic Claude)"]
        NLExtractor["Proposal Extractor & Intent Parser"]
        StateGraph["LangGraph Negotiation State Machine"]
        SemanticReconciler["Semantic Reconciler & Counter-Offer Formulator"]
    end

    subgraph SecurityLayer["Security, Privacy & Audit Guardrails"]
        DPEngine["Differential Privacy Engine (DP-Gaussian / Laplace)"]
        PrivacyAccountant["Epsilon Privacy Budget Accountant (Hard Stop)"]
        AuditLogger["Tamper-Evident SHA-256 Audit Trail"]
    end

    subgraph MathCore["Numerical Optimization Microservice (gRPC < 2ms)"]
        BeliefUpdater["Bayesian Dirichlet Particle Filter (Opponent Weights w_B)"]
        NashOptimizer["Nash Bargaining Optimizer (SLSQP / SciPy)"]
        CMAESFallback["CMA-ES Non-Convex Solver Fallback"]
        ParetoFrontier["Convex Hull Pareto Frontier Projector"]
    end

    CP -->|Raw Text / Form| NLExtractor
    NLExtractor -->|Structured Vector x| StateGraph
    StateGraph -->|RPC: Update Belief & Solve| BeliefUpdater
    BeliefUpdater -->|Estimated w_B| NashOptimizer
    NashOptimizer -->|Convex Solution| ParetoFrontier
    NashOptimizer -.->|If Non-Convex / Degenerate| CMAESFallback
    CMAESFallback --> ParetoFrontier
    ParetoFrontier -->|Optimal Contract x*| DPEngine
    DPEngine -->|Calibrated Noise Injection| PrivacyAccountant
    PrivacyAccountant -->|Sanitized Vector x_safe| SemanticReconciler
    SemanticReconciler -->|Natural Language Counter-Offer| CP
    StateGraph -->|Cryptographic Hash| AuditLogger
```

### Key Architectural Tenets
1. **Separation of Concerns:** The mathematical solver operates as an isolated, high-performance gRPC microservice (`< 2ms` round-trip latency), strictly isolated from the nondeterministic LLM generation loop.
2. **Game-Theoretic Rigor:** Guaranteed Axiomatic Nash Bargaining Solution (NBS) satisfying Pareto optimality, invariance to affine utility transformations, and independence of irrelevant alternatives (IIA).
3. **Information Security & Anti-Exploitation:** Private valuation vectors $w_A$ are protected by Differential Privacy ($\epsilon=0.5, \delta=10^{-5}$) with a formal privacy budget accountant to defeat adversarial inverse-inference attacks.
4. **Bayesian Opponent Modeling:** Particle filter maintaining a Dirichlet prior over counterparty issue weights $w_B$, continuously refined via Boltzmann rationality likelihoods.

---

## 2. Mathematical Formulation

### The Generalized Nash Bargaining Problem
Given $m$ negotiable contract issues (e.g., Price, SLA, Payment Terms, Penalty Cap, Exclusivity, IP Rights), the agent seeks an agreement vector $x^* \in \mathcal{X} \subset \mathbb{R}^m$ maximizing the Nash Product over disagreement thresholds (BATNA) $d = (d_A, d_B)$:

$$\max_{x \in \mathcal{X}} \left( u_A(x; w_A) - d_A \right)^\alpha \left( u_B(x; w_B) - d_B \right)^\beta$$

$$\text{subject to} \quad u_A(x) \ge d_A, \quad u_B(x) \ge d_B, \quad g_j(x) \le 0 \; \forall j$$

Where:
- $u_A(x) = \sum_{i=1}^m w_{A, i} \cdot f_i(x_i)$ is Party A's private utility function.
- $w_B \sim \text{ParticleFilter}(\mathcal{D}_t)$ is Party B's inferred weight vector.
- $\alpha, \beta$ are bargaining power coefficients (default $\alpha = \beta = 1.0$).

### Differential Privacy Guarantee
To prevent the counterparty from reverse-engineering private reserve weights $w_A$ over repeated negotiation rounds $T$:
$$\tilde{x}_t = x_t^* + \mathcal{N}\left(0, \sigma^2 I_m\right), \quad \sigma = \frac{\Delta_2(f) \sqrt{2 \ln(1.25 / \delta)}}{\epsilon}$$
The cumulative privacy loss $\sum_{t=1}^T \epsilon_t \le \epsilon_{\max}$ is tracked by the DP Accountant.

---

## 3. Directory Layout

```
nash-bargaining-agent/
├── audit/                  # Cryptographic SHA-256 tamper-evident logs
├── checkpoints/            # Model checkpoints and belief filter state caches
├── dashboard/              # Real-time React monitoring & visualization UI
│   └── src/
│       ├── components/     # Pareto frontier visualizers, negotiation charts
│       └── hooks/          # WebSocket hooks for live negotiation streaming
├── docker/                 # Container definitions & compose configs
├── docs/                   # System architecture & verification records
│   └── environment_setup.md# Phase 0 Day 0 CUDA/Docker verification log
├── notebooks/              # Exploratory data analysis & strategy simulations
├── src/
│   ├── agents/             # Semantic Grounding Agent & LLM prompt harnesses
│   ├── grpc_layer/         # Protobuf definitions & generated gRPC RPC stubs
│   ├── math_core/          # SLSQP Nash optimizer, CMA-ES, Dirichlet filter
│   ├── orchestration/      # LangGraph state machine & multi-turn negotiation
│   └── security/           # Differential privacy engine & SHA-256 audit logger
├── tests/
│   ├── unit/               # Mathematical unit tests (NBS, DP, particle filter)
│   ├── integration/        # gRPC microservice & LangGraph workflow tests
│   └── adversarial/        # Inverse inference attacks & jailbreak stress tests
├── .env.example            # Environment variables template
├── .gitignore              # Git ignore configuration
├── environment.yml         # Conda environment definition (nash-agent)
├── requirements.txt        # Pip dependencies (PyTorch CUDA 12.1, LangGraph, etc.)
└── README.md               # Enterprise system documentation
```

---

## 4. Quickstart & Verification

### Step 1: Clone & Configure Environment
Ensure ArchWSL and Docker Desktop with WSL2 integration are active.
```bash
# Clone the repository
git clone <repo-url>
cd nash-bargaining-agent

# Configure environment variables
cp .env.example .env
# Edit .env with your Anthropic & LangSmith API keys
```

### Step 2: Activate Conda Environment
```bash
conda activate nash-agent
pip install -r requirements.txt
```

### Step 3: Run Hardware & CUDA Verification
```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0))"
```

For complete environment setup details and Docker GPU benchmarks, consult [docs/environment_setup.md](docs/environment_setup.md).
