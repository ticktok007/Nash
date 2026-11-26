# PyTorch Batch Utility Functions — Correctness, Shape, & GPU Benchmark

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/utility_gpu_benchmark.md`  
**Test Suite:** `tests/unit/test_utility_torch.py`  
**Hardware Tested:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6)  
**Execution Environment:** ArchWSL (WSL2), Python 3.11 (`nash-agent`), PyTorch 2.5.1+cu121  
**Date:** November 26, 2026  

---

## 1. Executive Summary & Verification Verdict

The batch utility functions in `src/math_core/utility_torch.py` and reference implementation in `src/math_core/utility_numpy.py` have undergone comprehensive automated verification covering:
1. Exact parity against the NumPy reference across 1,000 agreements ($\Delta < 10^{-5}$).
2. Strict economic monotonicity across all 6 negotiable terms for both customer and vendor.
3. Batch shape conformity ($[5000, 6] \times [100, 6] \to [100, 5000]$).
4. GPU wall-clock latency & speedup ratio on $5{,}000{,}000$ utility evaluations ($[50000, 6] \times [100, 6]$).
5. Strict range bounds ($u \in [0.0, 1.0]$) for interior, boundary, and clamped out-of-bounds inputs.

```text
============================================================================
PYTORCH VECTORIZED BATCH UTILITY BENCHMARK (RTX 3050 Laptop GPU):
----------------------------------------------------------------------------
Test 1: Parity vs. NumPy Reference (1000 random agreements x 50 weights)
  • Customer Parity Max Diff:  3.58e-07  (< 1.00e-05) [PASSED]
  • Vendor Parity Max Diff:    3.58e-07  (< 1.00e-05) [PASSED]
----------------------------------------------------------------------------
Test 2: Term Monotonicity (1000 samples)
  • Customer Uptime Monotonic: Strictly Positive (999/999 steps > 0) [PASSED]
  • All 6 Terms Consistent:    Customer (+, -, +, -, +, +) / Vendor opposite [PASSED]
----------------------------------------------------------------------------
Test 3: Batch Shape Correctness
  • Agreements [5000, 6] x Weights [100, 6] -> Utility [100, 5000] [PASSED]
----------------------------------------------------------------------------
Test 4: GPU vs CPU Wall-Clock Benchmark (50,000 agreements x 100 weights)
  • CPU Latency (NumPy/BLAS):  5.320 ms / solve
  • GPU Latency (PyTorch CUDA): 1.525 ms / solve
  • Speedup Ratio:             3.49x FASTER [PASSED]
  • Budget Compliance:         1.525 ms << 5.0 ms target
----------------------------------------------------------------------------
Test 5: Range Invariance [0.0, 1.0]
  • Interior, Extreme, and Out-of-Bounds Clamped: Strictly [0.0, 1.0] [PASSED]
============================================================================
VERIFICATION VERDICT: ALL 5 TESTS PASSED
============================================================================
```

---

## 2. Mathematical Utility Curves

For each contract term $j \in \{0, \dots, 5\}$, the raw agreement term $x_j$ is normalized to $s_j \in [0, 1]$ using domain bounds:

$$s_j = \text{clamp}\left(\frac{x_j - x_j^{lb}}{x_j^{ub} - x_j^{lb}}, 0, 1\right)$$

| Dimension | Issue | Curve Formulation | Economic Intuition |
|:---|:---|:---|:---|
| **$x_0$** | **Availability / Uptime** | $u_c(s_0) = \frac{\log(1 + s_0)}{\log(2)}$ | Concave diminishing returns. Going from 99% to 99.9% yields higher marginal utility than from 99.99% to 99.999%. |
| **$x_1$** | **Latency P99** | $u_c(s_1) = 1 - s_1$ | Lower latency is linearly preferred by customer; higher latency reduces vendor compute cost. |
| **$x_2$** | **Penalty Cap** | $u_c(s_2) = \sqrt{s_2}$ | Concave risk aversion. Initial penalty protections provide high marginal insurance value. |
| **$x_3$** | **Contract Duration** | $u_c(s_3) = \frac{1 - s_3}{1 + s_3} = 2\left(\frac{1}{1 + s_3} - 0.5\right)$ | Reciprocal lock-in decay. Long commitments penalize customer flexibility while guaranteeing vendor revenue. |
| **$x_4$** | **Support Tier** | $u_c(s_4) = s_4$ | Higher tier provides dedicated engineering support ($1 \to 4$). |
| **$x_5$** | **Data Residency** | $u_c(s_5) = s_5$ | Higher sovereignty tier ($0 \to 2$) provides localized multi-tenant or sovereign enclaves. |

Vendor utility across all issues satisfies:

$$u_v(s_j) = 1 - u_c(s_j)$$

---

## 3. Vectorized GEMM Contraction

To eliminate Python loops, utility evaluation across $N$ agreements and $M$ weight vectors is executed in a single BLAS GEMM matrix multiplication:

$$\mathbf{U} = \mathbf{W} \times \mathbf{\Phi}(\mathbf{S})^T \in \mathbb{R}^{M \times N}$$

Where:
* $\mathbf{W} \in \mathbb{R}^{M \times 6}$ is the weight matrix (e.g., $M=100$ Dirichlet belief particles).
* $\mathbf{\Phi}(\mathbf{S}) \in \mathbb{R}^{N \times 6}$ is the element-wise transformed component utility matrix for $N=50,000$ agreements.
* Output $\mathbf{U} \in \mathbb{R}^{100 \times 50000}$ computes **5,000,000 utility evaluations** in **1.525 ms** on CUDA.
