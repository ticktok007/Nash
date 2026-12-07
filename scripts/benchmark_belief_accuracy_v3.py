"""
Phase 2 Belief Accuracy Benchmark: MCMC vs. Baseline over 50 Negotiations
=========================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Phase 2, Day 31

Runs 50 negotiations each for MCMC=True and MCMC=False (matched seeds 0..49):
  - 25 stationary negotiations (true weights [0.4, 0.1, 0.2, 0.1, 0.1, 0.1])
  - 25 non-stationary tactic-shift negotiations (shift at Round 10 from
    uptime-dominant [0.8, 0.1, 0.05, 0.025, 0.025, 0.0] to
    duration-dominant [0.0, 0.1, 0.05, 0.8, 0.025, 0.025])

Records per-round L2(estimated, true) mean +/- std, convergence time
(rounds until L2 < 0.1), and BELIEF_RESET rate. Saves:
  - docs/belief_accuracy_mcmc_v3.json
  - docs/belief_accuracy_mcmc_vs_baseline.png
"""

import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.math_core.particle_filter import BayesianBeliefUpdater
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)

N_STATIONARY = 25
N_SHIFT = 25
N_TOTAL = N_STATIONARY + N_SHIFT
N_ROUNDS = 25
SHIFT_ROUND = 10

W_STATIONARY = np.array([0.4, 0.1, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
W_SHIFT_1 = np.array([0.80, 0.10, 0.05, 0.025, 0.025, 0.0], dtype=np.float64)
W_SHIFT_2 = np.array([0.0, 0.10, 0.05, 0.80, 0.025, 0.025], dtype=np.float64)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "docs" / "belief_accuracy_mcmc_v3.json"
OUT_PLOT = ROOT / "docs" / "belief_accuracy_mcmc_vs_baseline.png"


def _sample_offer(weights: np.ndarray, rng: np.random.Generator, tau_gen: float = 0.03) -> np.ndarray:
    n_cand = 500
    u = rng.random((n_cand, 6), dtype=np.float32)
    cands = DEFAULT_BOUNDS_LO + u * (DEFAULT_BOUNDS_HI - DEFAULT_BOUNDS_LO)
    cands[:, 4] = np.clip(np.round(cands[:, 4]), 1.0, 4.0)
    cands[:, 5] = np.clip(np.round(cands[:, 5]), 0.0, 2.0)

    utils = compute_utility_batch_numpy(
        cands, weights.reshape(1, 6).astype(np.float32), party="vendor"
    )[0].astype(np.float64)
    logits = (utils - np.max(utils)) / tau_gen
    probs = np.exp(logits)
    probs /= np.sum(probs)
    return cands[int(rng.choice(n_cand, p=probs))].astype(np.float64)


def _run_negotiation(seed: int, non_stationary: bool, use_mcmc: bool):
    pf = BayesianBeliefUpdater(
        n_particles=1000,
        tau=0.3,
        party="vendor",
        seed=seed,
        use_mcmc=use_mcmc,
    )
    rng = np.random.default_rng(7000 + seed)
    l2_curve = np.zeros(N_ROUNDS + 1, dtype=np.float64)

    w0 = W_SHIFT_1 if non_stationary else W_STATIONARY
    l2_curve[0] = float(np.linalg.norm(pf.get_expected_weights() - w0))

    conv_round = None
    reset_events = 0
    acc_rates = []

    for r in range(N_ROUNDS):
        if non_stationary:
            true_w = W_SHIFT_1 if r < SHIFT_ROUND else W_SHIFT_2
        else:
            true_w = W_STATIONARY

        offer = _sample_offer(true_w, rng)
        info = pf.update(offer)
        l2 = float(np.linalg.norm(info["expected_weights"] - true_w))
        l2_curve[r + 1] = l2

        if info["rejuvenation_triggered"]:
            acc_rates.append(info["acceptance_rate"])
        if info["belief_reset_triggered"]:
            reset_events += 1

        # Convergence round: for stationary check r >= 0; for shift check post-shift r >= SHIFT_ROUND
        if not non_stationary:
            if conv_round is None and l2 < 0.10:
                conv_round = r + 1
        else:
            if r >= SHIFT_ROUND and conv_round is None and l2 < 0.10:
                conv_round = (r - SHIFT_ROUND) + 1

    return l2_curve, conv_round, reset_events, acc_rates


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("PHASE 2 BELIEF ACCURACY BENCHMARK: MCMC=True vs MCMC=False (50 NEGOTIATIONS)")
    print("=" * 76)

    mcmc_all = np.zeros((N_TOTAL, N_ROUNDS + 1), dtype=np.float64)
    base_all = np.zeros((N_TOTAL, N_ROUNDS + 1), dtype=np.float64)

    mcmc_conv_rounds = []
    mcmc_shift_conv_rounds = []
    mcmc_total_resets = 0
    mcmc_negs_with_reset = 0
    mcmc_acc_all = []

    for i in range(N_TOTAL):
        non_stat = i >= N_STATIONARY
        m_curve, m_conv, m_resets, m_acc = _run_negotiation(
            seed=i, non_stationary=non_stat, use_mcmc=True
        )
        b_curve, _, _, _ = _run_negotiation(
            seed=i, non_stationary=non_stat, use_mcmc=False
        )
        mcmc_all[i] = m_curve
        base_all[i] = b_curve
        mcmc_total_resets += m_resets
        if m_resets > 0:
            mcmc_negs_with_reset += 1
        mcmc_acc_all.extend(m_acc)

        if m_conv is not None:
            mcmc_conv_rounds.append(m_conv)
            if non_stat:
                mcmc_shift_conv_rounds.append(m_conv)

    # Split subsets
    m_stat, b_stat = mcmc_all[:N_STATIONARY], base_all[:N_STATIONARY]
    m_shift, b_shift = mcmc_all[N_STATIONARY:], base_all[N_STATIONARY:]

    def _stats(arr):
        return (
            [round(float(x), 6) for x in np.mean(arr, axis=0)],
            [round(float(x), 6) for x in np.std(arr, axis=0)],
        )

    m_all_mean, m_all_std = _stats(mcmc_all)
    b_all_mean, b_all_std = _stats(base_all)
    m_stat_mean, m_stat_std = _stats(m_stat)
    b_stat_mean, b_stat_std = _stats(b_stat)
    m_shift_mean, m_shift_std = _stats(m_shift)
    b_shift_mean, b_shift_std = _stats(b_shift)

    reset_rate_per_round = mcmc_total_resets / float(N_TOTAL * N_ROUNDS)
    reset_rate_per_neg = mcmc_negs_with_reset / float(N_TOTAL)
    mean_conv_time = float(np.mean(mcmc_conv_rounds)) if mcmc_conv_rounds else float(N_ROUNDS)

    payload = {
        "n_negotiations_total": N_TOTAL,
        "n_stationary": N_STATIONARY,
        "n_non_stationary_shift": N_SHIFT,
        "n_rounds": N_ROUNDS,
        "shift_round": SHIFT_ROUND,
        "n_particles": 1000,
        "tau": 0.3,
        "rounds": list(range(N_ROUNDS + 1)),
        "summary": {
            "mcmc_final_mean_l2_overall": round(float(np.mean(mcmc_all[:, -1])), 6),
            "baseline_final_mean_l2_overall": round(float(np.mean(base_all[:, -1])), 6),
            "mcmc_final_mean_l2_stationary": round(float(np.mean(m_stat[:, -1])), 6),
            "baseline_final_mean_l2_stationary": round(float(np.mean(b_stat[:, -1])), 6),
            "mcmc_final_mean_l2_tactic_shift": round(float(np.mean(m_shift[:, -1])), 6),
            "baseline_final_mean_l2_tactic_shift": round(float(np.mean(b_shift[:, -1])), 6),
            "mcmc_mean_convergence_rounds_to_0_1": round(mean_conv_time, 2),
            "mcmc_converged_count": len(mcmc_conv_rounds),
            "mcmc_belief_reset_events": mcmc_total_resets,
            "mcmc_belief_reset_rate_per_round": round(reset_rate_per_round, 6),
            "mcmc_belief_reset_rate_per_negotiation": round(reset_rate_per_neg, 4),
            "mcmc_mean_acceptance_rate": round(float(np.mean(mcmc_acc_all)), 4) if mcmc_acc_all else 0.0,
        },
        "overall": {
            "mcmc_mean_l2": m_all_mean,
            "mcmc_std_l2": m_all_std,
            "baseline_mean_l2": b_all_mean,
            "baseline_std_l2": b_all_std,
        },
        "stationary_subset": {
            "mcmc_mean_l2": m_stat_mean,
            "mcmc_std_l2": m_stat_std,
            "baseline_mean_l2": b_stat_mean,
            "baseline_std_l2": b_stat_std,
        },
        "tactic_shift_subset": {
            "mcmc_mean_l2": m_shift_mean,
            "mcmc_std_l2": m_shift_std,
            "baseline_mean_l2": b_shift_mean,
            "baseline_std_l2": b_shift_std,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------
    # Side-by-side comparison plot (Overall vs. Non-Stationary Tactic Shift)
    # ------------------------------------------------------------------
    rounds = np.arange(N_ROUNDS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

    # Panel 1: All 50 Negotiations
    ax = axes[0]
    m_m, m_s = np.array(m_all_mean), np.array(m_all_std)
    b_m, b_s = np.array(b_all_mean), np.array(b_all_std)
    ax.plot(rounds, m_m, label="MCMC=True (Partial 20% MH)", color="#1f77b4", linewidth=2.2)
    ax.fill_between(rounds, np.clip(m_m - m_s, 0, None), m_m + m_s, color="#1f77b4", alpha=0.18)
    ax.plot(rounds, b_m, label="MCMC=False (Baseline PF)", color="#d62728", linestyle="--", linewidth=2.0)
    ax.fill_between(rounds, np.clip(b_m - b_s, 0, None), b_m + b_s, color="#d62728", alpha=0.15)
    ax.axhline(0.10, color="#2ca02c", linestyle=":", linewidth=1.4, label="Target L2 = 0.10")
    ax.set_title("Overall Learning Curve (50 Negotiations, Mean ± 1 SD)")
    ax.set_xlabel("Negotiation Round")
    ax.set_ylabel("L2 Weight Estimation Error")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    # Panel 2: Non-Stationary Tactic-Shift Subset (25 Negotiations)
    ax2 = axes[1]
    ms_m, ms_s = np.array(m_shift_mean), np.array(m_shift_std)
    bs_m, bs_s = np.array(b_shift_mean), np.array(b_shift_std)
    ax2.plot(rounds, ms_m, label="MCMC=True (Partial 20% MH)", color="#1f77b4", linewidth=2.2)
    ax2.fill_between(rounds, np.clip(ms_m - ms_s, 0, None), ms_m + ms_s, color="#1f77b4", alpha=0.18)
    ax2.plot(rounds, bs_m, label="MCMC=False (Baseline PF)", color="#d62728", linestyle="--", linewidth=2.0)
    ax2.fill_between(rounds, np.clip(bs_m - bs_s, 0, None), bs_m + bs_s, color="#d62728", alpha=0.15)
    ax2.axvline(SHIFT_ROUND, color="#ff7f0e", linestyle="-.", linewidth=1.6, label="Tactic Shift (Round 10)")
    ax2.axhline(0.10, color="#2ca02c", linestyle=":", linewidth=1.4, label="Target L2 = 0.10")
    ax2.set_title("Non-Stationary Tactic-Shift Subset (25 Negotiations)")
    ax2.set_xlabel("Negotiation Round")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=9)

    plt.suptitle("Bayesian Belief Accuracy: Partial MCMC Rejuvenation vs. Baseline Particle Filter", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=150)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    s = payload["summary"]
    print(f"(1) MCMC Final Mean L2 (Overall / Tactic-Shift):     {s['mcmc_final_mean_l2_overall']:.4f} / {s['mcmc_final_mean_l2_tactic_shift']:.4f}")
    print(f"(2) Baseline Final Mean L2 (Overall / Tactic-Shift): {s['baseline_final_mean_l2_overall']:.4f} / {s['baseline_final_mean_l2_tactic_shift']:.4f}")
    print(f"(3) MCMC Mean Convergence Time (L2 < 0.1):           {s['mcmc_mean_convergence_rounds_to_0_1']:.2f} rounds (n={s['mcmc_converged_count']}/50)")
    print(f"(4) BELIEF_RESET Rate (MCMC):                        {s['mcmc_belief_reset_events']} events ({s['mcmc_belief_reset_rate_per_round']*100:.3f}%/round)")
    print(f"Mean MH Acceptance Rate:                             {s['mcmc_mean_acceptance_rate']:.4f}")
    print(f"Saved JSON: {OUT_JSON}")
    print(f"Saved Plot: {OUT_PLOT}")
    print(f"Completed in {elapsed:.1f}s")
    print("=" * 76)


if __name__ == "__main__":
    main()
