# Bayesian Inference, Particle Filters & MCMC Prerequisites

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/bayesian_prerequisites.md`  
**Foundational Literature:**
- Thomas Bayes (1763), *An Essay towards solving a Problem in the Doctrine of Chances*
- M. Sanjeev Arulampalam, Simon Maskell, Neil Gordon, Tim Clapp (2002), *A Tutorial on Particle Filters for Online Nonlinear/Non-Gaussian Bayesian Tracking*, IEEE Transactions on Signal Processing, 50(2).
- Gareth O. Roberts & Jeffrey S. Rosenthal (2001), *Optimal Scaling for Various Metropolis-Hastings Algorithms*, Statistical Science, 16(4).

---

## 1. Bayes' Theorem: Foundations

### 1.1 Statement

Given a hypothesis $H$ and observed evidence $E$:

$$P(H \mid E) = \frac{P(E \mid H) \cdot P(H)}{P(E)}$$

| Term | Name | Role in Negotiation |
| :--- | :--- | :--- |
| $P(H)$ | **Prior** | Initial belief about opponent's weight vector $w_B$ before observing any proposals |
| $P(E \mid H)$ | **Likelihood** | Probability of observing the opponent's proposal $x_t$ given their weights are $w_B = H$ |
| $P(E)$ | **Evidence / Marginal Likelihood** | Normalizing constant $\int P(E \mid H) P(H) \, dH$ |
| $P(H \mid E)$ | **Posterior** | Updated belief about $w_B$ after observing the proposal |

### 1.2 Worked Example 1: Binary Hypothesis

**Scenario:** A cloud provider either values uptime highly ($H_1$: $w_{\text{uptime}} = 0.4$) or values it moderately ($H_2$: $w_{\text{uptime}} = 0.15$). Your prior belief is $P(H_1) = 0.3$ and $P(H_2) = 0.7$.

The provider proposes $99.95\%$ uptime (a generous offer). The likelihoods of this proposal under each hypothesis:
- $P(\text{propose } 99.95\% \mid H_1) = 0.7$ (high-uptime-weight provider likely offers high uptime)
- $P(\text{propose } 99.95\% \mid H_2) = 0.2$ (moderate-uptime-weight provider unlikely to offer this)

**Posterior Computation:**

$$P(E) = P(E \mid H_1) P(H_1) + P(E \mid H_2) P(H_2) = 0.7 \times 0.3 + 0.2 \times 0.7 = 0.21 + 0.14 = 0.35$$

$$P(H_1 \mid E) = \frac{0.7 \times 0.3}{0.35} = \frac{0.21}{0.35} = \mathbf{0.60}$$

$$P(H_2 \mid E) = \frac{0.2 \times 0.7}{0.35} = \frac{0.14}{0.35} = \mathbf{0.40}$$

**Interpretation:** A single generous uptime proposal shifted our belief from $30\%$ to $60\%$ that the provider genuinely values uptime. This is exactly what our particle filter does over 20 negotiation rounds.

### 1.3 Worked Example 2: Sequential Bayesian Update (Two Rounds)

Continuing from Example 1, the provider's next proposal offers a relaxed latency target of $80\text{ ms}$ (not generous on latency).

New likelihoods:
- $P(\text{relaxed latency} \mid H_1) = 0.6$ (provider focused on uptime, indifferent to latency)
- $P(\text{relaxed latency} \mid H_2) = 0.3$ (moderate-uptime provider would try harder on latency)

Using the **previous posterior as the new prior** ($P(H_1) = 0.60$, $P(H_2) = 0.40$):

$$P(E_2) = 0.6 \times 0.60 + 0.3 \times 0.40 = 0.36 + 0.12 = 0.48$$

$$P(H_1 \mid E_1, E_2) = \frac{0.6 \times 0.60}{0.48} = \frac{0.36}{0.48} = \mathbf{0.75}$$

**Interpretation:** After two rounds of observing proposals, our belief in the high-uptime-weight hypothesis rose from $30\% \to 60\% \to 75\%$. This is the sequential Bayesian update that our Dirichlet particle filter automates continuously.

---

## 2. The Dirichlet Distribution

### 2.1 Definition & Simplex Geometry

The **Dirichlet distribution** $\text{Dir}(\alpha_1, \dots, \alpha_m)$ is a probability distribution over the $(m-1)$-dimensional probability simplex:

$$\Delta^{m-1} = \left\{ w \in \mathbb{R}^m : w_i \ge 0, \; \sum_{i=1}^m w_i = 1 \right\}$$

The probability density function is:

$$p(w_1, \dots, w_m \mid \alpha) = \frac{\Gamma(\alpha_0)}{\prod_{i=1}^m \Gamma(\alpha_i)} \prod_{i=1}^m w_i^{\alpha_i - 1}$$

where $\alpha_0 = \sum_{i=1}^m \alpha_i$ is the **concentration parameter** (total pseudocount).

### 2.2 Parameters & Their Interpretation

| Parameter | Symbol | Effect | Negotiation Interpretation |
| :--- | :--- | :--- | :--- |
| **Concentration** | $\alpha_0 = \sum \alpha_i$ | Controls spread. High $\alpha_0 \to$ concentrated near mean; low $\alpha_0 \to$ diffuse/uniform | High $\alpha_0$: confident belief about opponent weights. Low $\alpha_0$: uncertain, exploratory phase |
| **Component Ratios** | $\alpha_i / \alpha_0$ | Determines the expected value $\mathbb{E}[w_i] = \alpha_i / \alpha_0$ | Expected weight on issue $i$ (e.g., uptime, latency) |
| **Uniform Prior** | $\alpha_i = 1 \; \forall i$ | Flat distribution over simplex: maximum ignorance | Round 0 initialization: no prior information about opponent |

### 2.3 Key Properties

For $w \sim \text{Dir}(\alpha_1, \dots, \alpha_m)$:

$$\mathbb{E}[w_i] = \frac{\alpha_i}{\alpha_0}, \qquad \text{Var}(w_i) = \frac{\alpha_i(\alpha_0 - \alpha_i)}{\alpha_0^2(\alpha_0 + 1)}$$

### 2.4 Why Dirichlet for Negotiation Weights?

Our opponent's private issue weights $w_B = (w_{B,1}, \dots, w_{B,6})$ satisfy:
1. **Non-negativity:** $w_{B,i} \ge 0$ (each issue has non-negative importance).
2. **Normalization:** $\sum_{i=1}^6 w_{B,i} = 1$ (weights represent relative importance, summing to unity).

These are precisely the constraints defining the 5-simplex $\Delta^5$. The Dirichlet distribution is the **conjugate prior** for categorical/multinomial data on the simplex, making it the natural Bayesian prior for opponent weight modeling.

**Initial Prior:** $w_B^{(0)} \sim \text{Dir}(1, 1, 1, 1, 1, 1)$ — uniform over the 5-simplex, representing complete uncertainty about opponent preferences.

---

## 3. Sequential Monte Carlo: Particle Filters (Arulampalam et al. 2002)

### 3.1 The Core Problem (Sections 1–2)

We want to estimate a hidden state $x_t$ (opponent weights $w_B$) from noisy observations $z_{1:t}$ (opponent proposals). The exact Bayesian posterior $p(x_t \mid z_{1:t})$ is analytically intractable because:
1. The state space is a 5-simplex (non-Euclidean geometry).
2. The observation model (Boltzmann rationality likelihood) is nonlinear and non-Gaussian.
3. The state may drift as the opponent's strategy evolves.

**Key Insight (Arulampalam §2):** Represent the posterior as a **weighted set of $N$ point masses (particles)**:

$$p(x_t \mid z_{1:t}) \approx \sum_{i=1}^N w_t^{(i)} \cdot \delta\left(x_t - x_t^{(i)}\right)$$

where $\{x_t^{(i)}, w_t^{(i)}\}_{i=1}^N$ are particles and their normalized importance weights ($\sum_i w_t^{(i)} = 1$).

### 3.2 Sequential Importance Sampling / Particle Reweighting (Section 3)

At each negotiation round $t$:

1. **Predict:** Propagate each particle through the state transition model:
   $$\hat{x}_t^{(i)} \sim p(x_t \mid x_{t-1}^{(i)})$$
   In our system, this is a small random walk on the simplex (opponent preferences may slowly drift).

2. **Update / Reweight:** Compute the importance weight update using the **Boltzmann rationality likelihood**:
   $$\tilde{w}_t^{(i)} = w_{t-1}^{(i)} \cdot p(z_t \mid \hat{x}_t^{(i)})$$
   In our system, $p(z_t \mid w_B^{(i)}) \propto \exp\left( \frac{u_B(z_t; w_B^{(i)})}{\tau} \right)$, where $\tau$ is the Boltzmann temperature parameter controlling assumed opponent rationality.

3. **Normalize:**
   $$w_t^{(i)} = \frac{\tilde{w}_t^{(i)}}{\sum_{j=1}^N \tilde{w}_t^{(j)}}$$

### 3.3 Effective Sample Size & Weight Degeneracy (Section 3.4)

After several rounds, a few particles accumulate nearly all the weight while most become negligible. The **Effective Sample Size (ESS)** quantifies this degeneracy:

$$\text{ESS} = \frac{1}{\sum_{i=1}^N \left( w_t^{(i)} \right)^2}$$

- If all weights are uniform ($w_t^{(i)} = 1/N$): $\text{ESS} = N$ (maximum diversity).
- If one particle has weight $1$: $\text{ESS} = 1$ (complete collapse).

**Threshold Rule:** Resample when $\text{ESS} < N/2$.

### 3.4 Stratified Resampling (Section 4)

When $\text{ESS}$ drops below threshold, we resample particles proportional to their weights. **Stratified resampling** (Arulampalam §4.2.3) produces lower variance than multinomial resampling:

1. Divide $[0, 1]$ into $N$ equal strata: $\left[\frac{i-1}{N}, \frac{i}{N}\right)$ for $i = 1, \dots, N$.
2. Draw one uniform random number $u_i \sim \text{Uniform}\left[\frac{i-1}{N}, \frac{i}{N}\right)$ per stratum.
3. Use the cumulative weight CDF to select the particle index for each $u_i$.
4. After resampling, reset all weights to $w_t^{(i)} = 1/N$.

**Advantage:** Stratified resampling guarantees that particles with weight $\ge 1/N$ are always retained at least once, reducing variance compared to pure multinomial resampling.

---

## 4. MCMC Rejuvenation: Roberts-Rosenthal Optimal Scaling

### 4.1 The Weight Degeneracy Problem After Resampling

After stratified resampling, many particles are **duplicates** of the same high-weight ancestors. This destroys particle diversity. To restore diversity, we apply **Metropolis-Hastings (MH) MCMC rejuvenation** to the lowest-weight $20\%$ of particles (Partial MCMC, per V3 FIX 6).

### 4.2 The Roberts-Rosenthal (2001) Optimal Scaling Result

**Theorem (Roberts & Rosenthal, 2001):**  
For a $d$-dimensional target distribution $\pi$ (assumed sufficiently smooth and log-concave), the Random Walk Metropolis-Hastings algorithm with isotropic Gaussian proposals $q(x' \mid x) = \mathcal{N}(x, \sigma^2 I_d)$ achieves optimal efficiency (maximum Expected Squared Jumping Distance, ESJD) when:

$$\sigma_{\text{opt}} = \frac{2.38}{\sqrt{d}}$$

This tuning produces an asymptotically optimal **acceptance rate of approximately $0.234$** (23.4%).

### 4.3 Application to Our 6-Dimensional Negotiation Problem

Our opponent belief particles live on the 5-simplex $\Delta^5 \subset \mathbb{R}^6$:
$$d = 6 \quad \implies \quad \sigma_{\text{opt}} = \frac{2.38}{\sqrt{6}} = \frac{2.38}{2.44949} \approx \mathbf{0.9716}$$

> [!IMPORTANT]
> **Implementation Decision (V3 FIX 5):**  
> Use $\sigma_{\text{proposal}} = 0.97$ directly in the MCMC rejuvenation kernel, instead of running a 500-run tuning sweep. The Roberts-Rosenthal formula provides the theoretically optimal value. On Day 29, empirically validate with $\pm 20\%$ around this value: test $\sigma \in \{0.78, 0.97, 1.16\}$ and confirm acceptance rate is near $0.234$. This takes $\sim 1$ hour instead of $\sim 1$ day.

### 4.4 Empirical Validation Plan ($\pm 20\%$ Sweep)

| $\sigma$ | Scaling | Expected Acceptance Rate | Diagnostic |
| :---: | :---: | :---: | :--- |
| $0.78$ | $\sigma_{\text{opt}} \times 0.8$ | $> 0.234$ (too conservative, slow mixing) | Should mix slowly, high acceptance |
| $\mathbf{0.97}$ | **$\sigma_{\text{opt}}$ (Roberts-Rosenthal)** | **$\approx 0.234$** | **Target operating point** |
| $1.16$ | $\sigma_{\text{opt}} \times 1.2$ | $< 0.234$ (too aggressive, many rejections) | Should have lower acceptance, some wasted computation |

### 4.5 Caveat: Non-Gaussian Target on the Simplex

The Roberts-Rosenthal result assumes a Gaussian target. The Boltzmann likelihood over the Dirichlet simplex is **not Gaussian** — it has bounded support and may be multimodal for adversarial opponents. The $\pm 20\%$ empirical validation (Day 29) covers this discrepancy: if the optimal $\sigma$ differs significantly from $0.97$ due to non-Gaussian simplex geometry, the validation sweep will detect it.

---

## 5. Summary: Parameters Fixed Before Implementation

| Parameter | Symbol | Value | Source |
| :--- | :--- | :--- | :--- |
| Number of particles | $N$ | $1000$ | V3 tracker `.env` |
| Boltzmann temperature | $\tau$ | $0.1$ | V3 tracker `.env` |
| MCMC proposal std | $\sigma$ | $0.97$ | Roberts-Rosenthal: $2.38 / \sqrt{6}$ |
| Partial rejuvenation fraction | $f$ | $0.20$ (bottom 20%) | V3 FIX 6 |
| ESS resample threshold | $N_{\text{thresh}}$ | $N / 2 = 500$ | Arulampalam §3.4 |
| Emergency rejuvenation threshold | $\text{ESS}_{\text{emerg}}$ | $< 10$ (50% particles) | V3 Day 30 |
| MH steps per rejuvenated particle | $K$ | $5$ | V3 schedule |
| Target acceptance rate | $\alpha^*$ | $0.234$ | Roberts-Rosenthal |
