"""
Day 29 & 30: Extended 5-Value Roberts-Rosenthal Sweep + 50-Negotiation Comparison
=================================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Phase 2, Days 29-30

1. Sweeps PROPOSAL_STDS = [0.78, 0.97, 1.16, 1.40, 1.70] over 20 negotiations x 20 rounds
   on TRUE_WEIGHTS = [0.4, 0.1, 0.2, 0.1, 0.1, 0.1] and prints (accept_rate, final_L2, conv_round).
2. Runs 50-negotiation MCMC=True vs MCMC=False comparison and writes
   docs/belief_accuracy_mcmc_v3.json.
"""

import json
from pathlib import Path
import time
import numpy as np

from src.math_core.particle_filter import BayesianBeliefUpdater
from src.math_core.utility_numpy import (
    DEFAULT_BOUNDS_HI,
    DEFAULT_BOUNDS_LO,
    compute_utility_batch_numpy,
)

PROPOSAL_STDS = [0.78, 0.97, 1.16, 1.40, 1.70]
N_NEGOTIATIONS_SWEEP = 20
N_ROUNDS = 20
TRUE_WEIGHTS = np.array([0.4, 0.1, 0.2, 0.1, 0.1, 0.1], dtype=np.float64)
OUT_JSON = Path(__file__).resolve().parents[1] / "docs" / "belief_accuracy_mcmc_v3.json"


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


def run_5_value_sweep():
    print("=" * 74)
    print("DAY 29: 5-VALUE ROBERTS-ROSENTHAL PROPOSAL_STD SWEEP (20 NEGOTIATIONS)")
    print("=" * 74)
    print(f"{'proposal_std':<15} {'accept_rate':<15} {'final_L2':<12} {'conv_round':<12} {'time_s'}")

    results = {}
    for std in PROPOSAL_STDS:
        t0 = time.perf_counter()
        acceptance_rates = []
        final_l2_errors = []
        convergence_rounds = []

        for seed in range(N_NEGOTIATIONS_SWEEP):
            pf = BayesianBeliefUpdater(
                n_particles=1000,
                tau=0.3,
                party="vendor",
                seed=seed,
                use_mcmc=True,
                mcmc_partial_frac=0.20,
                mcmc_n_steps=50,
                mcmc_proposal_std=std,
            )
            rng = np.random.default_rng(3000 + seed)
            conv_r = N_ROUNDS

            for r in range(N_ROUNDS):
                info = pf.update(_sample_offer(TRUE_WEIGHTS, rng))
                if info["rejuvenation_triggered"]:
                    acceptance_rates.append(info["acceptance_rate"])
                l2 = float(np.linalg.norm(info["expected_weights"] - TRUE_WEIGHTS))
                if l2 < 0.10 and conv_r == N_ROUNDS:
                    conv_r = r + 1

            final_l2_errors.append(float(np.linalg.norm(pf.get_expected_weights() - TRUE_WEIGHTS)))
            convergence_rounds.append(conv_r)

        elapsed = time.perf_counter() - t0
        res = {
            "mean_acceptance_rate": float(np.mean(acceptance_rates)) if acceptance_rates else 0.0,
            "mean_final_l2": float(np.mean(final_l2_errors)),
            "mean_convergence_round": float(np.mean(convergence_rounds)),
        }
        results[std] = res
        print(
            f"{std:<15.2f} {res['mean_acceptance_rate']:<15.4f} "
            f"{res['mean_final_l2']:<12.4f} {res['mean_convergence_round']:<12.1f} {elapsed:.1f}s"
        )
    return results


def run_50_negotiation_comparison(best_std: float):
    print("=" * 74)
    print(f"DAY 30: 50-NEGOTIATION MCMC (std={best_std}) VS BASELINE COMPARISON")
    print("=" * 74)
    n_negs = 50
    mcmc_curves = np.zeros((n_negs, N_ROUNDS + 1), dtype=np.float64)
    base_curves = np.zeros((n_negs, N_ROUNDS + 1), dtype=np.float64)
    mcmc_acc = []

    for seed in range(n_negs):
        pf_m = BayesianBeliefUpdater(
            n_particles=1000, tau=0.3, party="vendor", seed=seed,
            use_mcmc=True, mcmc_proposal_std=best_std
        )
        pf_b = BayesianBeliefUpdater(
            n_particles=1000, tau=0.3, party="vendor", seed=seed,
            use_mcmc=False
        )
        rng = np.random.default_rng(5000 + seed)
        mcmc_curves[seed, 0] = float(np.linalg.norm(pf_m.get_expected_weights() - TRUE_WEIGHTS))
        base_curves[seed, 0] = float(np.linalg.norm(pf_b.get_expected_weights() - TRUE_WEIGHTS))

        for r in range(N_ROUNDS):
            offer = _sample_offer(TRUE_WEIGHTS, rng)
            im = pf_m.update(offer)
            ib = pf_b.update(offer)
            if im["rejuvenation_triggered"]:
                mcmc_acc.append(im["acceptance_rate"])
            mcmc_curves[seed, r + 1] = float(np.linalg.norm(im["expected_weights"] - TRUE_WEIGHTS))
            base_curves[seed, r + 1] = float(np.linalg.norm(ib["expected_weights"] - TRUE_WEIGHTS))

    payload = {
        "n_negotiations": n_negs,
        "n_rounds": N_ROUNDS,
        "n_particles": 1000,
        "tau": 0.3,
        "proposal_std": best_std,
        "true_weights": TRUE_WEIGHTS.tolist(),
        "rounds": list(range(N_ROUNDS + 1)),
        "mcmc_mean_l2_per_round": [round(float(x), 6) for x in np.mean(mcmc_curves, axis=0)],
        "baseline_mean_l2_per_round": [round(float(x), 6) for x in np.mean(base_curves, axis=0)],
        "mcmc_final_mean_l2": round(float(np.mean(mcmc_curves[:, -1])), 6),
        "baseline_final_mean_l2": round(float(np.mean(base_curves[:, -1])), 6),
        "mcmc_mean_acceptance_rate": round(float(np.mean(mcmc_acc)), 4) if mcmc_acc else 0.0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Saved {OUT_JSON.name}: "
        f"MCMC final L2={payload['mcmc_final_mean_l2']:.4f} (acc={payload['mcmc_mean_acceptance_rate']:.3f}) | "
        f"Baseline final L2={payload['baseline_final_mean_l2']:.4f}"
    )


if __name__ == "__main__":
    sweep = run_5_value_sweep()
    # Select std closest to 0.35 practical target acceptance rate
    best_std = min(sweep.keys(), key=lambda s: abs(sweep[s]["mean_acceptance_rate"] - 0.35))
    print(f"\nSelected empirical optimal proposal_std closest to 0.35 acceptance: {best_std:.2f}")
    run_50_negotiation_comparison(best_std)
