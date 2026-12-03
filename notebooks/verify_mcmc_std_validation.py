"""
Day 29: Roberts-Rosenthal Proposal Standard Deviation Validation
================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 Phase 2, Day 29

Validates proposal_stds = [0.78, 0.97, 1.16] (-20%, baseline, +20% of
sigma* = 2.38 / sqrt(6) ~= 0.972) across 20 simulated 25-round negotiations
with a tactic shift at Round 10. Records:
  - Mean MH acceptance rate
  - Mean final L2 error (Round 24)
  - Mean convergence rounds post-shift (to L2 < 0.15)
"""

import time
import numpy as np
from src.math_core.particle_filter import BayesianBeliefUpdater
from tests.unit.test_mcmc_tactic_shift import (
    WEIGHTS_PHASE_1,
    WEIGHTS_PHASE_2,
    SHIFT_ROUND,
    TOTAL_ROUNDS,
    RECOVERY_THRESHOLD,
    _sample_offer,
)


def validate_proposal_stds():
    proposal_stds = [0.78, 0.97, 1.16]
    n_negotiations = 20

    print("=" * 76)
    print("ROBERTS-ROSENTHAL PROPOSAL_STD VALIDATION (20 NEGOTIATIONS EACH)")
    print("=" * 76)

    for std in proposal_stds:
        acc_rates = []
        final_l2s = []
        conv_rounds = []
        t0 = time.perf_counter()

        for seed in range(n_negotiations):
            pf = BayesianBeliefUpdater(
                n_particles=1000,
                tau=0.3,
                party="vendor",
                seed=seed,
                use_mcmc=True,
                mcmc_proposal_std=std,
            )
            rng = np.random.default_rng(2000 + seed)
            rec_round = TOTAL_ROUNDS - SHIFT_ROUND

            for r in range(TOTAL_ROUNDS):
                w = WEIGHTS_PHASE_1 if r < SHIFT_ROUND else WEIGHTS_PHASE_2
                info = pf.update(_sample_offer(w, rng))
                if info["rejuvenation_triggered"] and info["mcmc_acceptance_rate"] is not None:
                    acc_rates.append(info["mcmc_acceptance_rate"])
                if r >= SHIFT_ROUND and rec_round == TOTAL_ROUNDS - SHIFT_ROUND:
                    l2 = float(np.linalg.norm(info["expected_weights"] - WEIGHTS_PHASE_2))
                    if l2 < RECOVERY_THRESHOLD:
                        rec_round = r - SHIFT_ROUND

            final_l2s.append(float(np.linalg.norm(pf.get_expected_weights() - WEIGHTS_PHASE_2)))
            conv_rounds.append(rec_round)

        elapsed = time.perf_counter() - t0
        print(
            f"proposal_std={std:.2f} | "
            f"mean_acc={np.mean(acc_rates):.3f} | "
            f"mean_final_L2={np.mean(final_l2s):.4f} | "
            f"mean_conv_rounds={np.mean(conv_rounds):.2f} | "
            f"time={elapsed:.1f}s"
        )


if __name__ == "__main__":
    validate_proposal_stds()
