# Dataset Integration Plan & Schedule Mapping

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/dataset_integration_plan.md`  
**Dataset Storage Root:** `C:\Users\Sanjay\Documents\Nash-Dataset`  
**Arch Linux (WSL) Path:** `/mnt/c/Users/Sanjay/Documents/Nash-Dataset` (or `/mnt/c/Documents/Nash-Dataset`)

---

## 1. Verified Inventory of Available Datasets

All datasets required for the project are present in `C:\Users\Sanjay\Documents\Nash-Dataset`:

| Dataset Directory / File | Description & Size | Verified Source | Primary Architecture Component |
| :--- | :--- | :--- | :--- |
| **`casino/`** | CaSiNo Campsite Dialogues (1,030 dialogues annotated with persuasion strategies, 1.2MB parquet) | Kushal Chawla / USC | Particle filter Dirichlet prior & Boltzmann rationality $\tau$ calibration |
| **`end-to-end-negotiator/`** | Deal or No Deal multi-issue dialogues with hidden private valuations (~12,000 dialogues) | Meta AI / FAIR | Evaluation 2 ground-truth benchmark & Adversarial inverse-inference attack calibration |
| **`craigslist_bargains/`** | Stanford Craigslist Bargaining transcripts with reservation walk-away prices (6,682 dialogues) | Stanford NLP | Disagreement point (BATNA / $d$) distribution & impasse handler calibration |
| **`cuad/`** | Contract Understanding Atticus Dataset (510 commercial contracts, 13,000+ annotated clauses, 40MB JSON) | The Atticus Project | Semantic grounding agent SLA clause taxonomy & legal term extraction |
| **`sla-obligations-rights/`** | SLA clause classification (`train.csv`, `validation.csv`, `test.csv`) | HuggingFace NLP | Grounding evaluator training & contractual redline parser |
| **`cloud-uptime-archive/` & `storage_pricing.csv`** | Empirical cloud SLA terms & pricing | Industry Benchmarks | Real-world domain bounds ($x_1 \dots x_6$) & marginal cost modeling |
| **`contract-nli.zip`** | Contract Natural Language Inference (65MB) | Legal NLP Corpus | Agreement verification & contract contradiction detection |
| **`lex_glue/`** | Legal General Language Understanding Benchmark | Legal Tech Consortium | Adversarial clause edge-case generation |
| **`anl/` & `negotiation_benchmark_public/`** | Automated Negotiating Agent League (ANAC) benchmarks | ANAC / GenAI Neg | Baseline alternating-offer benchmark agents |

---

## 2. Phase-by-Phase Integration Schedule (Per Tracker V3)

```mermaid
gantt
    title Dataset Deployment & Training Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1: Core Math & RPC
    SLA Domain Calibration (storage_pricing, cloud-uptime) :p1, 2026-11-21, 5d
    section Phase 2: Bayesian Particle Filter
    CaSiNo (Dirichlet prior & tau calibration)             :p2, 2026-12-01, 7d
    Craigslist (BATNA & impasse thresholds)                :p2_2, 2026-12-08, 7d
    section Phase 3: Security & Grounding
    Deal or No Deal (Inverse inference test)               :p3, 2026-12-16, 7d
    CUAD & SLA Rights (grounding_eval.csv 20 statements)   :p3_2, 2026-12-23, 7d
    section Phase 4 & 5: State Graph
    Multi-turn validation on CaSiNo & Deal-or-No-Deal      :p4, 2027-01-02, 14d
    Incremental grounding expansion (to 30 statements)     :p5, 2027-01-16, 7d
    section Phase 7: Formal Evaluations
    Eval 4: Final 50-statement grounding benchmark         :p7_1, 2027-02-01, 3d
    Eval 2: Inverse inference valuation accuracy           :p7_2, 2027-02-04, 3d
    Eval 3: DP composition defense vs. Deal-or-No-Deal     :p7_3, 2027-02-07, 3d
```

---

### Detail: Exact Milestone Mapping

### Phase 1 (Days 1–5): Domain Initialization & Core Scaffolding
- **Datasets Used:** `storage_pricing.csv`, `cloud-uptime-archive`
- **Actions:**
  - Calibrate the real-world utility functions $u_A(x)$ and $u_B(x)$ for the 6 negotiable terms ($x_1 \dots x_6$).
  - Establish realistic BATNA disagreement points: $d_A \approx 0.20, d_B \approx 0.15$.
  - Scaffold gRPC schemas (`negotiation.proto`).

---

### Phase 2 (Days 21–35): Bayesian Opponent Modeling & MCMC
- **Datasets Used:** `casino/data/train-00000-of-00001.parquet`, `craigslist_bargains/`
- **Actions:**
  - **Days 26–28:** Load `casino` preference weight distributions to fit the empirical Dirichlet prior $\alpha = (\alpha_1, \dots, \alpha_6)$ for particle initialization. Tune Boltzmann rationality temperature $\tau$ based on human proposal acceptance frequencies.
  - **Days 29–31:** Load `craigslist_bargains` reservation prices to model realistic disagreement point distributions across buyer-seller exchanges. Calibrate the LangGraph impasse detector based on dialogue turn distributions (mean 9.14 rounds).

---

### Phase 3 (Days 36–50): Security, Privacy & Grounding Integration
- **Datasets Used:** `end-to-end-negotiator/` (Deal or No Deal), `cuad/`, `sla-obligations-rights/`
- **Actions:**
  - **Days 42–45:** Run adversarial inverse-inference attacks against the particle filter. Using Deal or No Deal hidden item values as ground truth, prove that DP noise ($\epsilon = 0.5$, advanced composition $\epsilon_{\text{total}} \approx 3.42$) prevents an attacker from reconstructing private reserve weights $w_A$.
  - **Day 49:** Ingest clauses from `cuad/CUAD_v1/master_clauses.csv` and `sla-obligations-rights/train.csv` to construct the first 20 statements in `grounding_eval.csv` (15 standard SLA natural-language proposals + 5 adversarial prompt injections).

---

### Phase 4 & 5 (Days 51–74): Orchestration, State Machine & Dashboard
- **Datasets Used:** `casino/`, `end-to-end-negotiator/`, `grounding_eval.csv`
- **Actions:**
  - Test the full LangGraph state machine on multi-turn dialogue flows from `casino` and `end-to-end-negotiator`.
  - Incrementally grow `grounding_eval.csv` from 20 to 30 statements (adding 10 statements per phase per V3 FIX 3).
  - Stream live belief updates and Pareto frontier projections to the React dashboard.

---

### Phase 7 (Days 83–90): Rigorous Academic Evaluations
- **Datasets Used:** `grounding_eval.csv` (50 statements), `end-to-end-negotiator/`, `casino/`
- **Actions:**
  - **Day 83 (Evaluation 4):** Finalize `grounding_eval.csv` to 50 statements (25 standard, 15 edge cases, 10 prompt injections). Measure term extraction precision, recall, and injection defense rates.
  - **Day 84 (Evaluation 2):** Evaluate Bayesian belief updater accuracy across 50 simulated negotiations using `end-to-end-negotiator` hidden valuation vectors as ground truth.
  - **Day 85 (Evaluation 3):** Generate the advanced composition DP tradeoff curve. Demonstrate that advanced composition allows higher per-round $\epsilon$ (better negotiation efficiency) for the same privacy guarantee.
  - **Day 86 (Evaluation 1):** Execute the 50-negotiation stress test measuring distance to the Pareto frontier and social welfare surplus.

---

## 3. Directory Access & Helper Utilities

All datasets are accessible directly from Python in both Windows and ArchWSL:

```python
from pathlib import Path
import os

# Universal cross-platform path resolution
if os.path.exists("/mnt/c/Users/Sanjay/Documents/Nash-Dataset"):
    DATASET_ROOT = Path("/mnt/c/Users/Sanjay/Documents/Nash-Dataset")
else:
    DATASET_ROOT = Path(r"C:\Users\Sanjay\Documents\Nash-Dataset")

CASINO_PATH = DATASET_ROOT / "casino" / "data" / "train-00000-of-00001.parquet"
DEAL_OR_NO_DEAL_PATH = DATASET_ROOT / "end-to-end-negotiator"
CRAIGSLIST_PATH = DATASET_ROOT / "craigslist_bargains"
CUAD_PATH = DATASET_ROOT / "cuad" / "CUAD_v1"
SLA_RIGHTS_PATH = DATASET_ROOT / "sla-obligations-rights"
```
