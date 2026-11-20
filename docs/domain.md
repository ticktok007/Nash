# Domain Specification & Game-Theoretic Foundations

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/domain.md`  
**Theoretical Foundation:** MIT 14.12 Game Theory & Nash (1950) Axiomatic Bargaining  
**Domain Scope:** Enterprise Cloud Service Level Agreement (SLA) Negotiation  

---

## 1. Game Theory Foundations (MIT 14.12 Synthesis)

### 1.1 Normal Form Games & Strategic Dominance
A strategic game in normal form is characterized by the triple:
$$\Gamma = \left\langle \mathcal{N}, (S_i)_{i \in \mathcal{N}}, (u_i)_{i \in \mathcal{N}} \right\rangle$$
Where:
- $\mathcal{N} = \{1, 2, \dots, n\}$ is the finite set of players (in our negotiation setting, $n=2$: Party A [Customer] and Party B [Provider]).
- $S_i$ is the strategy space available to player $i$. An action profile is $s = (s_1, \dots, s_n) \in S = \prod_{i} S_i$.
- $u_i: S \to \mathbb{R}$ is player $i$'s payoff (von Neumann–Morgenstern utility) function.

#### Strict and Weak Dominance
- A strategy $s_i \in S_i$ is **strictly dominant** for player $i$ if:
  $$u_i(s_i, s_{-i}) > u_i(s_i', s_{-i}) \quad \forall s_i' \in S_i \setminus \{s_i\}, \; \forall s_{-i} \in S_{-i}$$
- A strategy $s_i \in S_i$ is **strictly dominated** if there exists $\sigma_i \in \Delta(S_i)$ such that $u_i(\sigma_i, s_{-i}) > u_i(s_i, s_{-i})$ for all $s_{-i}$.
- **Iterated Elimination of Strictly Dominated Strategies (IESDS):** Rational players will never play strictly dominated strategies. Successive elimination preserves all Nash equilibria.

### 1.2 Nash Equilibrium
A strategy profile $s^* = (s_1^*, \dots, s_n^*) \in S$ is a **Nash Equilibrium (NE)** if no player has a profitable unilateral deviation:
$$u_i(s_i^*, s_{-i}^*) \ge u_i(s_i, s_{-i}^*) \quad \forall s_i \in S_i, \; \forall i \in \mathcal{N}$$
In other words, $s_i^*$ is a best response to the profile $s_{-i}^*$: $s_i^* \in \arg\max_{s_i \in S_i} u_i(s_i, s_{-i}^*)$.

### 1.3 Pareto Optimality
An outcome / strategy profile $s \in S$ is **Pareto Optimal (Efficient)** if there exists no alternative profile $s' \in S$ such that:
$$u_i(s') \ge u_i(s) \quad \forall i \in \mathcal{N} \quad \text{and} \quad \exists j \in \mathcal{N} \text{ s.t. } u_j(s') > u_j(s)$$
An outcome is Pareto inefficient if there is "money left on the table" — a reallocation exists that makes at least one party strictly better off without harming any other.

---

## 2. Canonical Case Study: The Prisoner's Dilemma & The Transition to Bargaining

### 2.1 The Payoff Matrix
Consider two suspects, Player 1 and Player 2, deciding independently whether to Cooperate ($C$) with each other (stay silent) or Defect ($D$) (confess):

| Player 1 \ Player 2 | Cooperate ($C$) | Defect ($D$) |
| :---: | :---: | :---: |
| **Cooperate ($C$)** | $(-1, -1)$ | $(-10, 0)$ |
| **Defect ($D$)** | $(0, -10)$ | $(-6, -6)$ |

### 2.2 Strategic Analysis: Dominance & Inefficiency
1. **Dominant Strategy:**
   - If Player 2 chooses $C$: Player 1 gets $-1$ by $C$, $0$ by $D \implies D \succ C$.
   - If Player 2 chooses $D$: Player 1 gets $-10$ by $C$, $-6$ by $D \implies D \succ C$.
   - For both players, **Defection ($D$) is a strictly dominant strategy**.
2. **Unique Nash Equilibrium:**
   - The unique Nash Equilibrium is $(D, D)$ with payoff vector $(-6, -6)$.
3. **The Pareto Paradox:**
   - The cooperative profile $(C, C)$ yields $(-1, -1)$.
   - Since $-1 > -6$, $(C, C)$ is strictly Pareto superior to $(D, D)$ for both players.
   - Non-cooperative self-interest leads rationally to a Pareto-dominated outcome.

### 2.3 Why Non-Cooperative Games Fail in Contract Negotiations
In enterprise multi-issue bargaining:
- If parties treat negotiation as a static non-cooperative game without binding commitments, both sides play defensive dominant strategies (e.g., demanding extreme uptime, offering minimal penalties, refusing duration commitments), leading to deadlocks or suboptimal agreements equivalent to $(D, D)$.
- **Solution:** Contract negotiation is fundamentally **cooperative game theory** with **binding contracts**. Parties can communicate, make contingent multi-issue trade-offs, and execute a legally enforceable agreement that coordinates on the Pareto frontier.

---

## 3. Axiomatic Bargaining Theory (Nash 1950)

### 3.1 The Formal Bargaining Problem $(S, d)$
Following John Nash's seminal 1950 paper (*"The Bargaining Problem"*, Econometrica 18(2): 155–162):
A two-person bargaining problem is a pair $(S, d)$ where:
1. $S \subset \mathbb{R}^2$ is a **compact, convex set** representing all feasible von Neumann–Morgenstern utility pairs $(u_1, u_2)$ attainable through mutual agreement.
2. $d = (d_1, d_2) \in S$ is the **disagreement point (BATNA)** — the utilities the parties receive if no agreement is reached.
3. **Individual Rationality:** There exists at least one $u \in S$ such that $u > d$ (i.e., $u_1 > d_1$ and $u_2 > d_2$).

A **bargaining solution** is a function $f: \Sigma \to \mathbb{R}^2$ that assigns a unique agreement outcome $f(S, d) \in S$ to every valid bargaining problem $(S, d)$.

### 3.2 The Four Nash Axioms

```mermaid
flowchart LR
    A1["1. Pareto Optimality (PO)<br/>No surplus wasted"] --- NBS["Nash Bargaining<br/>Solution f(S, d)"]
    A2["2. Affine Invariance (INV)<br/>Scale & origin independent"] --- NBS
    A3["3. Symmetry (SYM)<br/>Equal power = equal utility"] --- NBS
    A4["4. Independence of Irrelevant Alternatives (IIA)<br/>Shrinking non-chosen space retains choice"] --- NBS
```

#### Axiom 1: Pareto Optimality (PO)
The agreed outcome must be Pareto efficient. If $u \in S$ and $u \ge f(S, d)$ with $u \neq f(S, d)$, then $u \notin S$.
*Economic rationale:* Rational negotiators will never sign an agreement if another feasible agreement exists that makes one party better off without harming the other.

#### Axiom 2: Invariance to Equivalent Utility Representations (INV / Scale Invariance)
Let $\tau(u) = (\alpha_1 u_1 + \beta_1, \alpha_2 u_2 + \beta_2)$ with $\alpha_1, \alpha_2 > 0$ and $\beta_1, \beta_2 \in \mathbb{R}$. If $S' = \tau(S)$ and $d' = \tau(d)$, then:
$$f(S', d') = \tau(f(S, d))$$
*Economic rationale:* VNM utilities are cardinal up to positive affine transformations ($u \sim \alpha u + \beta$). The physical contract negotiated must not depend on whether utility is measured in dollars, euros, or arbitrary cardinal units.

#### Axiom 3: Symmetry (SYM)
If $(S, d)$ is symmetric (i.e., $d_1 = d_2$ and $(u_1, u_2) \in S \iff (u_2, u_1) \in S$), then:
$$f_1(S, d) = f_2(S, d)$$
*Economic rationale:* If the bargaining set and disagreement point treat both players symmetrically, neither player has a structural claim to a larger share of the surplus.

#### Axiom 4: Independence of Irrelevant Alternatives (IIA)
If $T \subseteq S$, $d \in T$, and $f(S, d) \in T$, then:
$$f(T, d) = f(S, d)$$
*Economic rationale:* If the parties agreed upon $x^*$ when a broader set of alternatives $S$ was feasible, eliminating options that were *not* chosen ($S \setminus T$) cannot provide a rational justification for switching to a different agreement.

---

### 3.3 Theorem & Proof Sketch (Nash 1950)

**Theorem (Nash, 1950):**  
There exists a **unique** bargaining solution $f(S, d)$ satisfying Axioms 1–4. It is given by the maximizer of the **Nash Product**:
$$f(S, d) = \arg\max_{\substack{u \in S \\ u \ge d}} \left( u_1 - d_1 \right) \left( u_2 - d_2 \right)$$
For asymmetric bargaining powers $\alpha, \beta > 0$:
$$f(S, d) = \arg\max_{\substack{u \in S \\ u \ge d}} \left( u_1 - d_1 \right)^\alpha \left( u_2 - d_2 \right)^\beta$$

#### Complete Proof Sketch:
1. **Existence & Uniqueness:**
   - The objective $g(u) = (u_1 - d_1)(u_2 - d_2)$ is continuous on the compact set $\{u \in S : u \ge d\}$, so a maximum exists by the Weierstrass theorem.
   - Taking the natural logarithm: $\ln g(u) = \ln(u_1 - d_1) + \ln(u_2 - d_2)$.
   - The Hessian $\nabla^2 \ln g(u) = \operatorname{diag}\left(-\frac{1}{(u_1 - d_1)^2}, -\frac{1}{(u_2 - d_2)^2}\right)$ is strictly negative definite on $u > d$.
   - Since the objective is strictly concave and the feasible set $S$ is convex, the maximizer $z^* = (z_1^*, z_2^*)$ is **unique**.

2. **Step 1: Affine Normalization:**
   - Apply the positive affine transformation $\tau_i(u_i) = \frac{u_i - d_i}{z_i^* - d_i}$.
   - Under this transformation, $d \mapsto (0, 0)$ and the Nash product maximizer $z^* \mapsto (1, 1)$.
   - Let the transformed set be $S' = \tau(S)$, with $(1, 1) \in S'$.

3. **Step 2: Supporting Hyperplane at $(1, 1)$:**
   - At $(1, 1)$, the gradient of the normalized Nash product $u_1 u_2$ is $\nabla(u_1 u_2)|_{(1,1)} = (1, 1)$.
   - The supporting line at $(1, 1)$ perpendicular to this gradient is $u_1 + u_2 = 2$.
   - We claim that for all $u \in S'$, $u_1 + u_2 \le 2$.
   - *Proof by contradiction:* Suppose $\exists w \in S'$ with $w_1 + w_2 > 2$. By convexity of $S'$, the segment connecting $(1, 1)$ and $w$ lies in $S'$: $v(\lambda) = (1 - \lambda)(1, 1) + \lambda w$ for $\lambda \in (0, 1)$.
   - The directional derivative of $u_1 u_2$ along $w - (1, 1)$ is $\nabla g \cdot (w - (1, 1)) = (w_1 - 1) + (w_2 - 1) = w_1 + w_2 - 2 > 0$.
   - This implies points on $v(\lambda)$ have a higher Nash product than $(1, 1)$, contradicting that $(1, 1)$ was the unique maximizer in $S'$. Hence, $S' \subseteq \{u \in \mathbb{R}^2 : u_1 + u_2 \le 2\}$.

4. **Step 3: Constructing a Symmetric Super-Set:**
   - Define a square or symmetric region $S_{\text{sym}} = \{u \in \mathbb{R}^2 : u_1 + u_2 \le 2, u_1 \ge 0, u_2 \ge 0\} \cup \text{symmetric reflection of } S'$.
   - Notice $S' \subseteq S_{\text{sym}}$ and $S_{\text{sym}}$ is symmetric around the $45^\circ$ line.

5. **Step 4: Applying Symmetry & Pareto Optimality:**
   - For $(S_{\text{sym}}, (0, 0))$, by Symmetry (Axiom 3), $f_1(S_{\text{sym}}, (0, 0)) = f_2(S_{\text{sym}}, (0, 0))$.
   - By Pareto Optimality (Axiom 1), the solution must lie on the frontier $u_1 + u_2 = 2$.
   - Therefore, $f(S_{\text{sym}}, (0, 0)) = (1, 1)$.

6. **Step 5: Applying IIA (Axiom 4):**
   - We have $S' \subseteq S_{\text{sym}}$, $(0, 0) \in S'$, and $f(S_{\text{sym}}, (0, 0)) = (1, 1) \in S'$.
   - By Axiom 4 (IIA), $f(S', (0, 0)) = (1, 1)$.

7. **Step 6: Inverting the Affine Transformation:**
   - By Invariance to Affine Transformations (Axiom 2), $f(S, d) = \tau^{-1}(f(S', (0, 0))) = \tau^{-1}(1, 1) = z^*$.
   - Thus, the Nash Bargaining Solution must equal the unique Nash Product maximizer. $\blacksquare$

---

## 4. SLA Domain Scoping: The 6 Negotiable Terms

In enterprise SaaS and cloud infrastructure, contracts are structured around **Service Level Agreements (SLAs)**. The negotiation space is spanned by $m = 6$ continuous and discrete-ordered variables:

$$x = \begin{bmatrix} x_1 & x_2 & x_3 & x_4 & x_5 & x_6 \end{bmatrix}^T \in \mathcal{X} \subset \mathbb{R}^6$$

```
Issue Vector x:
├── x₁: Availability / Uptime Guarantee (%)
├── x₂: P99 Request Latency (ms)
├── x₃: Outage Penalty Cap / Service Credit (%)
├── x₄: Contract Duration (Months)
├── x₅: P1 Support Response Time (Minutes)
└── x₆: Data Sovereignty & Infrastructure Tier (Index 0, 1, 2)
```

---

### Detailed Specification of Negotiable Terms

| Symbol | Term Name | Domain Range $\mathcal{X}_i$ | Step / Granularity | Default BATNA ($d_A, d_B$) | Customer Preference | Provider Preference |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **$x_1$** | **Availability (Uptime)** | $[99.00\%, 99.99\%]$ | $0.01\%$ | $99.00\%$ | Monotonically Increasing $\uparrow$ | Monotonically Decreasing $\downarrow$ |
| **$x_2$** | **Latency P99** | $[5\text{ ms}, 200\text{ ms}]$ | $1\text{ ms}$ | $200\text{ ms}$ | Monotonically Decreasing $\downarrow$ | Monotonically Increasing $\uparrow$ |
| **$x_3$** | **Penalty Cap** | $[5.0\%, 50.0\%]$ | $1.0\%$ | $5.0\%$ | Monotonically Increasing $\uparrow$ | Monotonically Decreasing $\downarrow$ |
| **$x_4$** | **Contract Duration**| $[1\text{ mo}, 36\text{ mo}]$ | $1\text{ mo}$ | $1\text{ mo}$ | Context-dependent / Decreasing $\downarrow$ | Monotonically Increasing $\uparrow$ |
| **$x_5$** | **Support SLA (P1)** | $[15\text{ min}, 240\text{ min}]$ | $5\text{ min}$ | $240\text{ min}$ | Monotonically Decreasing $\downarrow$ | Monotonically Increasing $\uparrow$ |
| **$x_6$** | **Data Sovereignty** | $\{0, 1, 2\}$ | Integer ordinal | $0$ (Public Shared) | Higher Tier Preferred $\uparrow$ | Lower Tier Preferred $\downarrow$ |

---

### Term 1: Availability / Uptime Guarantee ($x_1$)
- **Domain:** $x_1 \in [99.00, 99.99]\%$.
- **Economic Mechanics:**
  - Annual downtime allowed:
    - $99.0\% = 87.6$ hours/year.
    - $99.9\% = 8.76$ hours/year.
    - $99.99\% = 52.6$ minutes/year ("four nines").
- **Customer Utility $f_{A, 1}(x_1)$:**
  - High concavity. Going from $99.0\%$ to $99.9\%$ prevents catastrophic multi-hour downtime; going from $99.9\%$ to $99.99\%$ provides diminishing returns unless mission-critical banking/healthcare:
    $$f_{A, 1}(x_1) = \frac{\ln(1 - 0.990) - \ln(1 - x_1 / 100)}{\ln(1 - 0.990) - \ln(1 - 0.9999)}$$
- **Provider Cost $C_{B, 1}(x_1)$:**
  - **Super-exponential marginal cost.** Moving from $99.9\%$ to $99.99\%$ requires multi-region active-active database clustering, redundant load balancers, automated failover, and standby site replication:
    $$C_{B, 1}(x_1) = \kappa_1 \cdot \left( \frac{1}{100 - x_1} \right)^\gamma, \quad \gamma \approx 1.5$$

---

### Term 2: Latency P99 ($x_2$)
- **Domain:** $x_2 \in [5, 200]\text{ ms}$.
- **Economic Mechanics:**
  - Reflects the 99th percentile response time for API / transaction calls.
  - Amazon & Google empirical studies show every $100\text{ ms}$ latency increase reduces sales/conversion by $1\%$.
- **Customer Utility $f_{A, 2}(x_2)$:**
  - Decreasing in $x_2$. Sub-50ms is crucial for real-time applications:
    $$f_{A, 2}(x_2) = \frac{200 - x_2}{200 - 5}$$
- **Provider Cost $C_{B, 2}(x_2)$:**
  - Sub-20ms latency requires edge nodes (Cloudflare Workers, AWS CloudFront), warm memory caches, dedicated fiber interconnects, and NVMe tier storage:
    $$C_{B, 2}(x_2) = \kappa_2 \cdot \exp\left( - \frac{x_2 - 5}{40} \right)$$

---

### Term 3: Outage Penalty Cap / Service Credit ($x_3$)
- **Domain:** $x_3 \in [5.0, 50.0]\%$ of monthly recurring charges.
- **Economic Mechanics:**
  - If uptime falls below $x_1$, the provider credits up to $x_3\%$ of that month's invoice.
  - This is an **insurance allocation mechanism**.
- **Customer Utility $f_{A, 3}(x_3)$:**
  - Linear or weakly concave: protects against unhedged provider negligence.
    $$f_{A, 3}(x_3) = \frac{x_3 - 5}{50 - 5}$$
- **Provider Cost $C_{B, 3}(x_3)$:**
  - Downside financial risk reserve. Under IFRS/GAAP accounting, potential SLA refund liabilities must be accrued as unearned revenue reserves:
    $$C_{B, 3}(x_3) = \kappa_3 \cdot \left( \frac{x_3}{100} \right) \cdot P(\text{Outage})$$

---

### Term 4: Contract Duration ($x_4$)
- **Domain:** $x_4 \in [1, 36]\text{ months}$.
- **Economic Mechanics:**
  - **Provider:** Strong positive utility. Higher duration amortizes Customer Acquisition Cost (CAC), guarantees Monthly Recurring Revenue (MRR), and reduces churn.
  - **Customer:** Mixed trade-off. Longer duration creates vendor lock-in and switching friction, but customers willingly trade longer duration for major pricing/uptime concessions.
- **Provider Utility $f_{B, 4}(x_4)$:**
  - Concave saturation (12 to 24 months provides most value; 36 months adds residual discount risk):
    $$f_{B, 4}(x_4) = \frac{\ln(x_4) - \ln(1)}{\ln(36) - \ln(1)}$$
- **Customer Utility $f_{A, 4}(x_4)$:**
  - Without discounts, customer prefers agility ($x_4 \to 1$). When paired with term concessions, customer trades duration elasticity:
    $$f_{A, 4}(x_4) = 1 - \theta \cdot \left(\frac{x_4 - 1}{35}\right)$$

---

### Term 5: P1 Support Response SLA ($x_5$)
- **Domain:** $x_5 \in [15, 240]\text{ minutes}$.
- **Economic Mechanics:**
  - Time elapsed from ticket creation of a Sev-1 (service down) incident to human engineering triage.
- **Customer Utility $f_{A, 5}(x_5)$:**
  - High urgency. Rapid triage reduces Mean Time to Resolution (MTTR):
    $$f_{A, 5}(x_5) = \frac{240 - x_5}{240 - 15}$$
- **Provider Cost $C_{B, 5}(x_5)$:**
  - 15-minute SLA requires 24/7/365 follow-the-sun Site Reliability Engineers (SRE) on paid pager rotations with guaranteed response penalties:
    $$C_{B, 5}(x_5) = \kappa_5 \cdot \left( \frac{240}{x_5} \right)$$

---

### Term 6: Data Sovereignty & Infrastructure Tier ($x_6$)
- **Domain:** $x_6 \in \{0, 1, 2\}$
  - $0$: **Shared Multi-Tenant Public Cloud** (data routed globally across any datacenter).
  - $1$: **Geo-Fenced Regional Tenant** (data confined strictly to designated jurisdiction, e.g., EU GDPR / India RBI data localization).
  - $2$: **Isolated Sovereign Single-Tenant Enclave** (dedicated bare-metal compute, hardware security module HSM encryption, air-gapped management planes).
- **Economic Mechanics:**
  - Governed by regulatory compliance (GDPR Article 44–49, HIPAA, DORA, FedRAMP). Non-compliance carries statutory fines up to 4% of global turnover.
- **Customer Utility $f_{A, 6}(x_6)$:**
  - Step utility: If customer is a financial institution or healthcare provider, tier 0 yields severe regulatory risk (utility near 0), tier 1 is baseline acceptable, tier 2 is premium security.
- **Provider Cost $C_{B, 6}(x_6)$:**
  - Tier 0 has zero incremental overhead (multi-tenant economies of scale).
  - Tier 1 imposes routing constraints (+15% infra cost).
  - Tier 2 requires dedicated hardware reservations, custom VPC peering, and manual compliance auditing (+80% infra cost).

---

## 5. Marginal Rate of Substitution (MRS) & Value Creation

The fundamental power of multi-issue Nash bargaining is that **parties place differing relative weights on different issues**. This allows mutual surplus creation through Pareto trade-offs:

$$\text{MRS}_{i, j}^A = -\frac{\frac{\partial u_A}{\partial x_i}}{\frac{\partial u_A}{\partial x_j}} \neq -\frac{\frac{\partial u_B}{\partial x_i}}{\frac{\partial u_B}{\partial x_j}} = \text{MRS}_{i, j}^B$$

### Canonical Trade-Off Archetypes

```mermaid
flowchart TD
    subgraph ValueCreation["Pareto Surplus Creation Trade-Offs"]
        T1["Trade-Off 1: Uptime vs Duration<br/>Provider grants 99.95% uptime (high provider cost)<br/>in exchange for 24-month duration (high provider value)"]
        T2["Trade-Off 2: Latency vs Penalty Cap<br/>Customer accepts 60ms latency (low customer cost)<br/>in exchange for 40% penalty cap (high customer protection)"]
        T3["Trade-Off 3: Support vs Data Residency<br/>Customer relaxes support SLA from 15m to 45m<br/>in exchange for Tier 1 EU Data Sovereignty"]
    end
```

1. **Duration for Availability:**
   - The provider incurs fixed setup costs to build high availability ($99.95\%$), but can comfortably absorb this investment if guaranteed a 24-month or 36-month contract. The customer secures four-nines uptime without paying prohibitive monthly premiums.
2. **Penalty Cap for Latency Flexibility:**
   - A provider with strong baseline reliability is willing to accept a high penalty cap ($35\%$) because their expected outage probability is low, while providing the customer peace of mind. In return, the provider secures a relaxed P99 latency target ($60\text{ ms}$ instead of $15\text{ ms}$), drastically cutting edge routing expenses.

---

## 6. Disagreement Point (BATNA) Formulation

The disagreement point $d = (d_A, d_B)$ is defined by outside market options:
- **Customer Disagreement Point ($d_A$):** The utility obtained by choosing an alternative commercial off-the-shelf vendor at standard list pricing with zero custom clauses ($d_A \approx 0.20$ on normalized scale $[0, 1]$).
- **Provider Disagreement Point ($d_B$):** The zero-margin baseline: selling unreserved capacity on spot markets or leaving infrastructure idle ($d_B \approx 0.15$).

Any valid agreement must satisfy strict individual rationality:
$$u_A(x) > d_A \quad \text{and} \quad u_B(x) > d_B$$

If at any point during negotiation the opponent's offers imply $u_A(x) \le d_A$, the agent identifies an **impasse** and exercises its BATNA walk-away option.

---

## 7. Dual-Engine System Architecture Mapping

This domain specification feeds directly into both engines of our architecture:

1. **Numerical Engine (`src/math_core/`):**
   - Implements $u_A(x; w_A)$ and estimated $u_B(x; w_B)$.
   - Solves the constrained nonlinear program:
     $$\max_{x \in \mathcal{X}} \left( u_A(x) - d_A \right) \left( u_B(x) - d_B \right) \quad \text{s.t.} \quad x_{\min} \le x \le x_{\max}$$
   - Uses SLSQP (`scipy.optimize.minimize`) with CMA-ES fallback for non-convex terms ($x_6$ discrete step functions).
2. **Semantic Engine (`src/agents/`):**
   - Parses incoming emails, contract redlines, and chat statements into numerical values for $x_1, \dots, x_6$.
   - Reconciles numerical counter-proposals into natural, professionally phrased SLA clauses explaining the economic rationale for each trade-off.
