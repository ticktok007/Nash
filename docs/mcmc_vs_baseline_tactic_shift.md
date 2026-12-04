# Non-Stationary Opponent Tactic Shift: MCMC vs. Baseline Particle Filter

**Project:** Semantic Contract Negotiation Agent with Nash Bargaining  
**Document:** `docs/mcmc_vs_baseline_tactic_shift.md`  
**Test Suite:** `tests/unit/test_mcmc_tactic_shift.py`  
**Reference:** V3 Phase 2, Day 28 (FIX 5 + FIX 6)  

---

## 1. Experiment Design

To evaluate belief recovery under an abrupt mid-negotiation tactic shift:
- **Rounds 0–9 (Phase 1 — Uptime-Dominant):** Opponent true weights $w^{(1)} = [0.80, 0.10, 0.05, 0.025, 0.025, 0.0]$
- **Rounds 10–24 (Phase 2 — Duration-Dominant):** Opponent switches abruptly at **Round 10** to $w^{(2)} = [0.0, 0.10, 0.05, 0.80, 0.025, 0.025]$
- **Euclidean Shift Distance:** $\|w^{(1)} - w^{(2)}\|_2 = 1.114$
- **Recovery Criterion:** First round $r \ge 10$ where $L_2(\hat{w}_r, w^{(2)}) < 0.15$.
- **Target:** `use_mcmc=True` recovers in **$\le 5$ rounds** post-shift.

---

## 2. Measured Round-by-Round Comparison (`seed=42`)

| Round | Phase | `MCMC=True` $L_2$ | `MCMC=True` Diversity | `MCMC=True` Rejuv / Acc | `MCMC=False` $L_2$ | `MCMC=False` Diversity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | Phase 1 | `0.6534` | `0.3451` | `False` / `—` | `0.6534` | `0.3451` |
| `5` | Phase 1 | `0.1468` | `0.1378` | `False` / `—` | `0.4372` | `0.1892` |
| `9` | Phase 1 | `0.0969` | `0.0004` | `False` / `—` | `0.2931` | `0.0561` |
| **`10`** | **SHIFT** | **`0.8435`** | **`0.5287`** | **`True` / `0.294`** | `0.8795` | `0.1509` |
| `11` | Phase 2 | `0.6168` | `0.5882` | `True` / `0.357` | `0.8572` | `0.1773` |
| `12` | Phase 2 | `0.5364` | `0.3320` | `True` / `0.268` | `0.8278` | `0.2035` |
| `13` | Phase 2 | `0.3045` | `0.2154` | `True` / `0.403` | `0.7991` | `0.2193` |
| **`14`** | **Phase 2** | **`0.0829` (< 0.15)** | **`0.1528`** | **`True` / `0.530`** | `0.7820` | `0.2397` |
| `15` | Phase 2 | `0.1157` | `0.0542` | `True` / `0.641` | `0.7618` | `0.2530` |
| `20` | Phase 2 | `0.1038` | `0.0700` | `False` / `—` | `0.7116` | `0.2553` |
| `24` | Phase 2 | `0.1567` | `0.0047` | `False` / `—` | `0.6552` | `0.2113` |

---

## 3. Outcomes & Root-Cause Analysis

### 3.1 `MCMC=True` (Partial MH Rejuvenation + Surprise Trigger)
- **Recovery Time (`seed=42`):** **4 rounds** post-shift (Round 10 $\to$ Round 14, $L_2 = 0.0829 < 0.15$), meeting the **$\le 5$ rounds** target.
- **Diversity Restoration:** Prior to Round 10, `particle_diversity` collapsed to `0.0004` as the cloud converged on $w^{(1)}$. Upon the Round 10 shift, predictive log-likelihood surprise triggered MH rejuvenation, immediately restoring `particle_diversity` to `0.5287` (`1,320×` increase) and pulling particles to $w^{(2)}$.
- **MH Acceptance Rate (`test_mcmc_acceptance_rate_in_target_range`):** Mean `0.468` across 10 rejuvenation events (within `[0.20, 0.50]`).

### 3.2 `MCMC=False` (Baseline Particle Filter)
- **Recovery Time:** **Never recovered** within the 25-round negotiation (`0 / 5` seeds recovered within 5 rounds; `seed=42` ended at $L_2 = 0.6552$).
- **Root Cause (Particle Impoverishment):** Stratified resampling during Rounds 0–9 eliminated almost all particles in the duration-dominant region of $\Delta^5$. Without MCMC mutation to introduce fresh proposals outside the collapsed support, reweighting alone cannot create particles near $w^{(2)}$.

---

## 4. Verification Verdict (`tests/unit/test_mcmc_tactic_shift.py`)

| Test | Criterion | Result | Verdict |
| :--- | :--- | :--- | :---: |
| `test_mcmc_recovers_within_5_rounds_after_shift` | Recovery $\le 5$ rounds post-shift | **4 rounds** (Round 14, $L_2 = 0.0829$) | **PASSED** |
| `test_baseline_does_not_recover_reliably` | Baseline fails recovery in $\ge 3/5$ seeds | Failed in **`5 / 5` seeds** | **PASSED** |
| `test_mcmc_acceptance_rate_in_target_range` | Mean MH acceptance in $[0.20, 0.50]$ | Mean **`0.468`** | **PASSED** |
