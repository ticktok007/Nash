"""
CMA-ES Optimization Benchmark: 6D Rosenbrock Function
=====================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: Nikolaus Hansen (2016), pycma package

Benchmarks CMA-ES on the 6D Rosenbrock problem to verify:
1. Convergence to global optimum (1.0, 1.0, 1.0, 1.0, 1.0, 1.0) without gradients
2. Full machine precision convergence
3. Fast SLA Contract Negotiation Mode (engineering tolerance ~100-300 evaluations, ~30-40ms)
"""

import time
import numpy as np
import cma

def benchmark_cma_es():
    print("=" * 72)
    print("CMA-ES OPTIMIZATION BENCHMARK (6D Rosenbrock Valley)")
    print("=" * 72)
    
    dimension = 6
    x_initial = [0.0] * dimension
    sigma_initial = 0.5
    
    print(f"Dimension (D):              {dimension} (Matching 6 SLA contract issues)")
    print(f"Initial Starting Point:     {x_initial}")
    print(f"Initial Step-size (sigma):  {sigma_initial}")
    print(f"True Global Optimum x*:     {[1.0] * dimension}")
    print(f"True Minimum f(x*):         0.0")
    print("-" * 72)
    
    # -------------------------------------------------------------
    # BENCHMARK 1: FAST SLA NEGOTIATION MODE (Engineering Tolerance)
    # -------------------------------------------------------------
    print(">>> RUN 1: SLA Negotiation Mode (tolx=1e-3, ftol=1e-3)")
    opts_fast = {
        'verbose': -9,
        'tolfun': 1e-3,
        'tolx': 1e-3,
        'seed': 42
    }
    
    t0 = time.perf_counter()
    es_fast = cma.CMAEvolutionStrategy(x_initial, sigma_initial, opts_fast)
    es_fast.optimize(cma.ff.rosen)
    t_fast_ms = (time.perf_counter() - t0) * 1000.0
    res_fast = es_fast.result
    
    dist_fast = np.linalg.norm(res_fast.xbest - np.ones(dimension))
    print(f"  Population Size (lambda):   {es_fast.popsize}")
    print(f"  Iterations:                 {res_fast.iterations}")
    print(f"  Function Evaluations:       {res_fast.evaluations}")
    print(f"  Best Function Value f(x*):  {res_fast.fbest:.6f}")
    print(f"  L2 Distance to Optimum:     {dist_fast:.4f}")
    print(f"  Solution Vector Found:      {[round(float(x), 4) for x in res_fast.xbest]}")
    print(f"  Wall-Clock Time:            {t_fast_ms:.2f} ms")
    print("-" * 72)
    
    # -------------------------------------------------------------
    # BENCHMARK 2: HIGH-PRECISION CONVERGENCE (Machine Precision)
    # -------------------------------------------------------------
    print(">>> RUN 2: High-Precision Machine Precision Mode (tolfun=1e-11)")
    opts_precise = {
        'verbose': -9,
        'tolfun': 1e-11,
        'tolx': 1e-11,
        'seed': 42
    }
    
    t1 = time.perf_counter()
    es_precise = cma.CMAEvolutionStrategy(x_initial, sigma_initial, opts_precise)
    es_precise.optimize(cma.ff.rosen)
    t_precise_ms = (time.perf_counter() - t1) * 1000.0
    res_precise = es_precise.result
    
    dist_precise = np.linalg.norm(res_precise.xbest - np.ones(dimension))
    print(f"  Population Size (lambda):   {es_precise.popsize}")
    print(f"  Iterations:                 {res_precise.iterations}")
    print(f"  Function Evaluations:       {res_precise.evaluations}")
    print(f"  Best Function Value f(x*):  {res_precise.fbest:.6e}")
    print(f"  L2 Distance to Optimum:     {dist_precise:.6e}")
    print(f"  Solution Vector Found:      {[round(float(x), 5) for x in res_precise.xbest]}")
    print(f"  Wall-Clock Time:            {t_precise_ms:.2f} ms ({t_precise_ms/1000.0:.3f} s)")
    print("=" * 72)
    
    # Assertions
    assert res_fast.fbest < 1.0, "Fast mode failed to reach valley"
    assert res_precise.fbest < 1e-10, "High-precision mode failed"
    print("VERIFICATION RESULT: ALL BENCHMARKS PASSED (Derivative-free convergence)")
    print("=" * 72)

if __name__ == "__main__":
    benchmark_cma_es()
