# MCMC Prerequisites: Metropolis-Hastings Algorithm

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/mcmc_prerequisites.md`  
**Foundational Literature:**
- Christopher M. Bishop (2006), *Pattern Recognition and Machine Learning*, Chapter 11.1–11.3
- Nicholas Metropolis et al. (1953), *Equation of State Calculations by Fast Computing Machines*, J. Chem. Phys.
- W. Keith Hastings (1970), *Monte Carlo Sampling Methods Using Markov Chains and Their Applications*, Biometrika

---

## 1. The Sampling Problem (Bishop §11.1)

In Bayesian negotiation, we need to compute expectations under the posterior distribution over opponent weights:

$$\mathbb{E}_{w_B \sim p(w_B \mid z_{1:t})}[f(w_B)] = \int f(w_B) \cdot p(w_B \mid z_{1:t}) \, dw_B$$

This integral is analytically intractable because:
1. The Boltzmann rationality likelihood $p(z_t \mid w_B) \propto \exp(u_B(z_t; w_B) / \tau)$ is nonlinear.
2. The domain is the 5-simplex $\Delta^5$ (non-Euclidean, bounded geometry).
3. The posterior may be multimodal (opponent may have multiple plausible preference profiles).

**Solution:** Generate samples $\{w_B^{(1)}, \dots, w_B^{(K)}\}$ from $p(w_B \mid z_{1:t})$ using MCMC, then approximate:

$$\mathbb{E}[f(w_B)] \approx \frac{1}{K} \sum_{k=1}^K f(w_B^{(k)})$$

---

## 2. Markov Chains & Stationarity (Bishop §11.1.1–11.1.5)

### 2.1 Markov Chain Definition
A sequence of random variables $x^{(0)}, x^{(1)}, \dots$ forms a Markov chain if:
$$p(x^{(t+1)} \mid x^{(0)}, x^{(1)}, \dots, x^{(t)}) = p(x^{(t+1)} \mid x^{(t)})$$

The chain is defined by a **transition kernel** $T(x' \mid x) = p(x^{(t+1)} = x' \mid x^{(t)} = x)$.

### 2.2 Stationary Distribution
A distribution $\pi(x)$ is **stationary** (invariant) under $T$ if:
$$\pi(x') = \int T(x' \mid x) \, \pi(x) \, dx$$

If we construct $T$ such that $\pi = p(w_B \mid z_{1:t})$, then after sufficient burn-in, samples from the chain are distributed according to the target posterior.

### 2.3 Detailed Balance (Sufficient Condition for Stationarity)
A transition kernel $T$ satisfies **detailed balance** with respect to $\pi$ if:
$$\pi(x) \cdot T(x' \mid x) = \pi(x') \cdot T(x \mid x')$$

**Proof that detailed balance implies stationarity:**
$$\int T(x' \mid x) \, \pi(x) \, dx = \int T(x \mid x') \, \pi(x') \, dx = \pi(x') \underbrace{\int T(x \mid x') \, dx}_{= 1} = \pi(x')$$

Detailed balance is a *sufficient* (not necessary) condition. The Metropolis-Hastings algorithm explicitly constructs $T$ to satisfy it.

---

## 3. The Metropolis-Hastings Algorithm (Bishop §11.2)

### 3.1 Algorithm Statement

Given target density $\pi(x)$ (known up to a normalizing constant) and proposal distribution $q(x' \mid x)$:

**At each step $t$:**

1. **Propose:** Draw candidate $x^* \sim q(x^* \mid x^{(t)})$

2. **Compute Acceptance Ratio:**
   $$\alpha(x^{(t)} \to x^*) = \min\left(1, \; \frac{\pi(x^*) \cdot q(x^{(t)} \mid x^*)}{\pi(x^{(t)}) \cdot q(x^* \mid x^{(t)})}\right)$$

3. **Accept or Reject:**
   - Draw $u \sim \text{Uniform}(0, 1)$
   - If $u < \alpha$: set $x^{(t+1)} = x^*$ (accept)
   - Else: set $x^{(t+1)} = x^{(t)}$ (reject, stay at current state)

### 3.2 Random Walk Metropolis (Symmetric Proposal)

When $q(x^* \mid x) = q(x \mid x^*)$ (e.g., $q(x^* \mid x) = \mathcal{N}(x, \sigma^2 I)$), the proposal densities cancel:

$$\alpha = \min\left(1, \; \frac{\pi(x^*)}{\pi(x^{(t)})}\right)$$

This is the **Metropolis algorithm** (1953), a special case of Hastings' (1970) generalization.

**Intuition:**
- If the proposal $x^*$ has **higher** density than the current state: $\pi(x^*) > \pi(x) \implies \alpha = 1$ (always accept — move uphill).
- If the proposal has **lower** density: $\alpha = \pi(x^*) / \pi(x) < 1$ (accept probabilistically — occasionally move downhill to explore).

### 3.3 Proof of Detailed Balance for MH

The transition kernel of MH is:
$$T(x' \mid x) = q(x' \mid x) \cdot \alpha(x \to x') + \left(1 - \int q(y \mid x) \alpha(x \to y) \, dy \right) \delta(x' - x)$$

For the continuous part ($x' \neq x$):
$$\pi(x) \cdot q(x' \mid x) \cdot \alpha(x \to x')$$
$$= \pi(x) \cdot q(x' \mid x) \cdot \min\left(1, \frac{\pi(x') q(x \mid x')}{\pi(x) q(x' \mid x)}\right)$$
$$= \min\left(\pi(x) q(x' \mid x), \; \pi(x') q(x \mid x')\right)$$

This expression is symmetric in $(x, x')$, so:
$$\pi(x) \cdot T_{\text{cont}}(x' \mid x) = \pi(x') \cdot T_{\text{cont}}(x \mid x') \quad \blacksquare$$

---

## 4. Proposal Distribution & Acceptance Rate Trade-Off

The proposal standard deviation $\sigma$ creates a fundamental trade-off:

| $\sigma$ | Acceptance Rate | Mixing Behavior | Problem |
| :--- | :--- | :--- | :--- |
| **Too small** ($\sigma \ll 1$) | Very high ($> 0.8$) | Random walk with tiny steps | Slow exploration; chain gets stuck near starting point |
| **Optimal** ($\sigma = \sigma^*$) | $\approx 0.234$ (high-$d$) or $\approx 0.44$ (1D) | Efficient exploration with large accepted jumps | Maximum Expected Squared Jumping Distance (ESJD) |
| **Too large** ($\sigma \gg 1$) | Very low ($< 0.1$) | Proposes far-off points | Most proposals land in low-density tails; nearly all rejected |

### Roberts-Rosenthal Optimal Scaling (Recap)

For $d$-dimensional targets:
$$\sigma_{\text{opt}} = \frac{2.38}{\sqrt{d}}, \qquad \text{optimal acceptance rate} \approx 0.234$$

For our 6D negotiation: $\sigma^* = 2.38 / \sqrt{6} \approx 0.97$.

---

## 5. Why Partial MCMC Rejuvenation (Bottom 20%) Makes Computational Sense

### 5.1 The Problem: Post-Resampling Particle Degeneracy

After stratified resampling in our Dirichlet particle filter, many particles are **identical copies** of the same high-weight ancestors. The particle cloud has correct weights but zero diversity. MCMC rejuvenation restores diversity by running MH steps to perturb particles.

### 5.2 Full vs. Partial Rejuvenation

| Approach | Particles Mutated | MH Steps | Total Likelihood Evaluations | Est. Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Full (V2)** | 1000 (100%) | 50 | **50,000** | ~5 seconds |
| **Partial (V3 FIX 6)** | 200 (bottom 20%) | 50 | **10,000** | ~1 second |
| **Emergency (ESS < 10)** | 500 (50%) | 50 | **25,000** | ~2.5 seconds |

### 5.3 Why Only the Bottom 20%?

**Key Insight:** After importance reweighting, particles naturally stratify:

- **High-weight particles** ($w_i \gg 1/N$): These particles are already in high-probability regions of the posterior. They correctly represent the target distribution. **Perturbing them risks moving them away from high-density regions**, potentially *degrading* the posterior approximation.

- **Low-weight particles** ($w_i \ll 1/N$): These particles have diverged from the target. Their low weight means they contribute almost nothing to the posterior estimate. These are the particles that **need** mutation to explore new regions and restore diversity.

### 5.4 Formal Justification

After resampling, the bottom 20% by pre-resampling weight are the particles that were:
1. **Duplicated from marginal ancestors** (barely above the resampling threshold).
2. **Located in transition regions** between modes (neither fully committed to mode 1 nor mode 2).

Running MH on these particles allows them to either:
- Migrate toward a nearby mode (improving posterior accuracy), or
- Explore the inter-modal region (maintaining diversity for future rounds).

The top 80% are already well-positioned. Running MH on them provides negligible improvement at 4× the computational cost.
