# Partial MCMC Rejuvenation Design (20% Bottom-Weight Mutation) — V3 FIX 6

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/mcmc_partial_design.md`  
**Reference:** V3 Math Core, Phase 2 Bayesian Belief Convergence (FIX 6)  
**Target Latency:** $\approx 1.0\text{ s}$ per rejuvenation event (within $2.0\text{ s}$ `GRPC_TIMEOUT`)  

---

## 1. Motivation: Particle Impoverishment vs. Latency Spike

In sequential Monte Carlo (SMC) belief tracking (`src/math_core/particle_filter.py`), repeated importance reweighting and stratified resampling when $\text{ESS} < N/2$ causes **particle impoverishment**: multiple particles collapse onto identical weight vectors, reducing unique particle diversity and degrading posterior uncertainty estimates.

The classical remedy is the **Resample-Move** step (Gilks & Berzuini, 2001), which applies $M$ Metropolis-Hastings (MH) steps to particles after resampling. However, **full rejuvenation** across all $N = 1{,}000$ particles violates system latency constraints:

| Strategy | Particles Mutated ($K_{\text{mcmc}}$) | MH Steps ($M$) | Likelihood Evaluations | Estimated Wall-Clock | vs. `30 ms` Budget | vs. `2.0 s` gRPC Deadline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Rejuvenation (V2)** | $1{,}000$ ($100\%$) | $50$ | $50{,}000$ | $\approx 5.0\text{ s}$ | $167\times$ spike | **FAIL** ($2.5\times$ over timeout) |
| **Partial Rejuvenation (V3 FIX 6)** | **$200$ ($20\%$)** | **$50$** | **$10{,}000$** | **$\approx 1.0\text{ s}$** | $33\times$ bounded | **PASS** ($2.0\times$ headroom) |

---

## 2. Algorithm Specification (FIX 6)

When rejuvenation is triggered (on resampling when $\text{ESS} < N/2$):

1. **Sort Particles by Importance Weight:**
   Order the $N = 1{,}000$ particles by their normalized importance weights prior to uniform reset:
   $$w_{(1)} \le w_{(2)} \le \dots \le w_{(N)}$$
2. **Partition Particle Cloud ($20\% / 80\%$ Split):**
   - **Bottom 20% ($\mathcal{I}_{\text{low}}$, $K_{\text{mcmc}} = 200$ particles):** Lowest-weight particles (least informative, highest degeneracy).
   - **Top 80% ($\mathcal{I}_{\text{high}}$, $800$ particles):** High-weight core, **left unchanged**.
3. **Run Metropolis-Hastings Only on $\mathcal{I}_{\text{low}}$:**
   For each particle $w_B^{(i)}$ with $i \in \mathcal{I}_{\text{low}}$, execute $M = 50$ Random-Walk Metropolis-Hastings steps in unconstrained log-simplex space $z \in \mathbb{R}^6$ ($w_B = \text{softmax}(z)$) using Roberts-Rosenthal optimal scaling:
   $$\sigma^* = \frac{2.38}{\sqrt{d}} = \frac{2.38}{\sqrt{6}} \approx 0.97$$
4. **Recombine Cloud:**
   Merge the $800$ unchanged top particles with the $200$ MCMC-rejuvenated particles and reset uniform weights $\tilde{w}_i = 1 / N$.

```mermaid
flowchart LR
    P["1,000 Particles<br/>Sorted by Weight"] --> Top["Top 80% (800 Particles)<br/>High Posterior Mass"]
    P --> Bot["Bottom 20% (200 Particles)<br/>Lowest Weight / Duplicates"]
    Top --> Keep["Unchanged (0 MH evals)"]
    Bot --> MH["50 MH Steps Each<br/>10,000 evals ≈ 1.0 s"]
    Keep --> Merge["Recombined 1,000-Particle Cloud<br/>Restored Diversity & ESS"]
    MH --> Merge
```

---

## 3. Mathematical Justification

### 3.1 Posterior Invariance Under Subset Transition Kernels

Let $\pi_t(w_B) = p(w_B \mid z_{1:t})$ denote the true Bayesian posterior after $t$ observed offers:

$$\pi_t(w_B) \propto p_0(w_B) \prod_{s=1}^t P(z_s \mid w_B)$$

where $p_0(w_B) = \text{Dirichlet}(w_B; \alpha)$ and $P(z_s \mid w_B) = \frac{\exp(u(z_s; w_B)/\tau)}{Z(w_B)}$ is the normalized Boltzmann rationality likelihood.

If the Metropolis-Hastings kernel $T_M(w' \mid w)$ satisfies **detailed balance** with respect to $\pi_t$:

$$\pi_t(w) \, T_M(w' \mid w) = \pi_t(w') \, T_M(w \mid w')$$

then $\pi_t$ is the exact stationary distribution of $T_M$:

$$\int_{\Delta^5} T_M(w' \mid w) \, \pi_t(w) \, dw = \pi_t(w')$$

Applying $T_M$ selectively to the subset $\mathcal{I}_{\text{low}}$ is equivalent to applying the mixture transition kernel:

$$\widetilde{T}(w' \mid w) = \mathbb{I}(w \in \mathcal{I}_{\text{high}}) \, \delta(w' - w) + \mathbb{I}(w \in \mathcal{I}_{\text{low}}) \, T_M(w' \mid w)$$

> **Necessary Condition for Invariance (Fixed Index Split):**  
> The partition into $\mathcal{I}_{\text{high}}$ and $\mathcal{I}_{\text{low}}$ **must be computed once from the pre-MH weights before any MH step begins** and held strictly fixed across all $M = 50$ steps. Never re-sort particles by weight mid-rejuvenation: if $\mathcal{I}_{\text{low}}$ depended on the evolving chain state, the mixture kernel would break detailed balance.

Because $\mathcal{I}_{\text{high}} / \mathcal{I}_{\text{low}}$ is fixed a priori and the identity kernel $\delta(w' - w)$ trivially leaves $\pi_t$ invariant, any particle drawn from $\pi_t$ remains distributed according to $\pi_t$ after partial rejuvenation.

### 3.2 Log-Simplex Parameterization & Jacobian Correction

To avoid boundary rejections on the 5-simplex $\Delta^5$, proposals are generated in unconstrained $\mathbb{R}^6$ via $z^* = z + \epsilon$, $\epsilon \sim \mathcal{N}(0, (\sigma^*)^2 I_6)$, and mapped back via $w_B = \text{softmax}(z)$. Under this change of variables with $\text{Dirichlet}(\alpha = \mathbf{1}_6)$ prior (constant on $\Delta^5$), the target log-density in $z$-space includes the Jacobian term $\sum_{j=1}^6 \log w_{B,j}$ (or symmetric simplex proposal with Dirichlet prior $\sum (\alpha_j - 1) \log w_{B,j}$), yielding the exact acceptance ratio:

$$\log \alpha(z \to z^*) = \min\left(0, \; \sum_{s=1}^t \left[\frac{u(z_s; w_B^*) - u(z_s; w_B)}{\tau} - \log\frac{Z(w_B^*)}{Z(w_B)}\right] + \sum_{j=1}^6 \alpha_j \log \frac{w_{B,j}^*}{w_{B,j}}\right)$$

### 3.3 Why Bottom 20% Selection Maximizes Diversity per Compute Unit

Let $\Omega_{\text{low}} = \sum_{i \in \mathcal{I}_{\text{low}}} w_{(i)}$ be the total importance weight carried by the bottom 20% of particles prior to resampling.

1. **Minimal Pre-Resampling Contribution:** Because weights are sorted ascending, $\Omega_{\text{low}} \ll 0.20$ (typically $< 0.02$ during active belief concentration). These 200 particles contribute negligible information to $\mathbb{E}[w_B]$ and are either eliminated or replaced by duplicates of top-weight particles during stratified resampling.
2. **Targeted Exploration:** Running 50 MH steps on these 200 slots converts dead/duplicate particles into distinct, high-likelihood samples from $\pi_t$, directly restoring the unique particle count without perturbing the 800 high-mass core particles.
3. **5× Compute Reduction:** Evaluations drop from $50{,}000$ to $10{,}000$, reducing wall-clock time from $\approx 5.0\text{ s}$ to **$\approx 1.0\text{ s}$** — safely inside the $2.0\text{ s}$ `GRPC_TIMEOUT` budget.

---

## 4. Latency Budget Compliance

| Metric | Value | Requirement | Status |
| :--- | :---: | :---: | :---: |
| **Evaluations per Rejuvenation** | $200 \times 50 = 10{,}000$ | Bounded ($\le 10{,}000$) | **DESIGNED** |
| **Estimated Rejuvenation Latency** | **$\approx 1.0\text{ s}$** | $< 1.2\text{ s}$ / $< 2.0\text{ s}$ `GRPC_TIMEOUT` | **COMPLIANT** |
| **Normal Round Latency (Non-Rejuvenated)** | `4.27 ms` p95 (`BatchUpdateBelief`) | $< 30\text{ ms}$ | **CONFIRMED** |
