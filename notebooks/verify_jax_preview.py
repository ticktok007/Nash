"""
FIX 4 · JAX Preview Benchmark: vmap & grad vs. SciPy 50-Run Loop
================================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: JAX Quickstart (jax.numpy, jit, grad, vmap), V3 Fix 4 Gate Preview

Benchmarks:
1. Pure gradient evaluation: 50 points via Python loop vs. JAX vmap(grad)
2. Multi-start optimization: 50 scipy.optimize.minimize calls vs. JAX batched optimizer
3. CPU latency comparison & Day 16 Gate assessment (< 3x speedup threshold)
"""

import time
import numpy as np
from scipy.optimize import minimize
import jax
import jax.numpy as jnp

# Set CPU platform explicitly
jax.config.update('jax_platform_name', 'cpu')

def run_jax_preview_benchmark():
    print("=" * 72)
    print("JAX PREVIEW BENCHMARK: vmap & grad on CPU vs. SciPy Optimization Loop")
    print("=" * 72)
    print(f"JAX Version:               {jax.__version__}")
    print(f"JAX Backend Device:        {jax.devices()[0]}")
    
    # -------------------------------------------------------------
    # 1. DEFINE 6D QUADRATIC PROBLEM
    # -------------------------------------------------------------
    # f(x) = 0.5 * x^T A x - b^T x
    # Optimum is at x* = A^(-1) b
    dim = 6
    n_points = 50
    
    np.random.seed(42)
    # Generate positive definite 6x6 matrix A
    Q = np.random.randn(dim, dim)
    A_np = np.dot(Q.T, Q) + 2.0 * np.eye(dim)
    b_np = np.random.randn(dim)
    
    # 50 random starting points
    x0_batch_np = np.random.randn(n_points, dim)
    
    # True analytical optimum
    x_opt_true = np.linalg.solve(A_np, b_np)
    f_opt_true = 0.5 * np.dot(x_opt_true, np.dot(A_np, x_opt_true)) - np.dot(b_np, x_opt_true)
    
    print(f"Problem Dimension (d):     {dim} (SLA contract space)")
    print(f"Batch Size (Points):       {n_points} multi-start initializations")
    print(f"True Optimum f(x*):        {f_opt_true:.6f}")
    print("-" * 72)
    
    # -------------------------------------------------------------
    # 2. SCIPY LOOP BENCHMARK (50 sequential runs of minimize)
    # -------------------------------------------------------------
    def scipy_obj(x):
        return 0.5 * np.dot(x, np.dot(A_np, x)) - np.dot(b_np, x)
    
    def scipy_grad(x):
        return np.dot(A_np, x) - b_np
    
    # Benchmark 2A: SciPy pure gradient loop (50 calls)
    n_grad_trials = 100
    t0 = time.perf_counter()
    for _ in range(n_grad_trials):
        grads_scipy = [scipy_grad(x0_batch_np[i]) for i in range(n_points)]
    scipy_grad_loop_ms = ((time.perf_counter() - t0) / n_grad_trials) * 1000.0
    
    # Benchmark 2B: SciPy full optimization loop (50 SLSQP / BFGS runs)
    n_opt_trials = 5
    t0 = time.perf_counter()
    for _ in range(n_opt_trials):
        scipy_results = []
        for i in range(n_points):
            res = minimize(scipy_obj, x0_batch_np[i], method='SLSQP', jac=scipy_grad, tol=1e-5)
            scipy_results.append(res)
    scipy_opt_loop_ms = ((time.perf_counter() - t0) / n_opt_trials) * 1000.0
    
    # -------------------------------------------------------------
    # 3. JAX BENCHMARK (grad + vmap + jit on CPU)
    # -------------------------------------------------------------
    A_jax = jnp.array(A_np)
    b_jax = jnp.array(b_np)
    x0_batch_jax = jnp.array(x0_batch_np)
    
    # Scalar objective
    def jax_obj(x):
        return 0.5 * jnp.dot(x, jnp.dot(A_jax, x)) - jnp.dot(b_jax, x)
    
    # Scalar gradient
    jax_grad_fn = jax.grad(jax_obj)
    
    # Vectorized gradient over 50 starting points using vmap
    jax_vmap_grad = jax.vmap(jax_grad_fn)
    jax_jit_vmap_grad = jax.jit(jax_vmap_grad)
    
    # Warmup / Compilation
    t_compile_0 = time.perf_counter()
    _ = jax_jit_vmap_grad(x0_batch_jax).block_until_ready()
    jax_compile_grad_ms = (time.perf_counter() - t_compile_0) * 1000.0
    
    # Benchmark 3A: JAX pure gradient evaluation (50 points via vmap)
    t0 = time.perf_counter()
    for _ in range(n_grad_trials):
        _ = jax_jit_vmap_grad(x0_batch_jax).block_until_ready()
    jax_vmap_grad_ms = ((time.perf_counter() - t0) / n_grad_trials) * 1000.0
    
    # Benchmark 3B: JAX batched gradient descent optimizer (50 points simultaneously)
    # 30 iterations of gradient descent with step size eta = 1 / L
    L = float(np.max(np.linalg.eigvalsh(A_np)))
    step_size = 1.0 / L
    
    @jax.jit
    def jax_batched_opt(x_batch):
        def step(x_b, _):
            grads = jax.vmap(jax_grad_fn)(x_b)
            x_next = x_b - step_size * grads
            return x_next, None
        x_final, _ = jax.lax.scan(step, x_batch, None, length=30)
        return x_final
    
    # Warmup compilation for batched optimizer
    t_compile_opt = time.perf_counter()
    _ = jax_batched_opt(x0_batch_jax).block_until_ready()
    jax_compile_opt_ms = (time.perf_counter() - t_compile_opt) * 1000.0
    
    # Benchmark steady-state batched optimization
    t0 = time.perf_counter()
    for _ in range(n_opt_trials):
        x_opt_batch_jax = jax_batched_opt(x0_batch_jax).block_until_ready()
    jax_batched_opt_ms = ((time.perf_counter() - t0) / n_opt_trials) * 1000.0
    
    # -------------------------------------------------------------
    # 4. RESULTS & LATENCY COMPARISON
    # -------------------------------------------------------------
    grad_speedup = scipy_grad_loop_ms / jax_vmap_grad_ms
    opt_speedup = scipy_opt_loop_ms / jax_batched_opt_ms
    
    print("BENCHMARK RESULTS (CPU Timings averaged across trials):")
    print("-" * 72)
    print("PART A: Pure Gradient Evaluation (50 points)")
    print(f"  SciPy / NumPy loop (50 calls):    {scipy_grad_loop_ms:.4f} ms")
    print(f"  JAX vmap(grad) compile time:      {jax_compile_grad_ms:.2f} ms")
    print(f"  JAX vmap(grad) steady-state:      {jax_vmap_grad_ms:.4f} ms")
    print(f"  Gradient Speedup (NumPy / JAX):   {grad_speedup:.2f}x")
    print("-" * 72)
    print("PART B: Multi-Start Optimization (50 starting points)")
    print(f"  SciPy minimize loop (50 SLSQP):   {scipy_opt_loop_ms:.2f} ms")
    print(f"  JAX batched optimizer compile:    {jax_compile_opt_ms:.2f} ms")
    print(f"  JAX batched optimizer run:        {jax_batched_opt_ms:.2f} ms")
    print(f"  Optimization Speedup:             {opt_speedup:.2f}x")
    print("=" * 72)
    
    # -------------------------------------------------------------
    # 5. DAY 16 GATE PREVIEW DECISION ANALYSIS
    # -------------------------------------------------------------
    print("DAY 16 BENCHMARK GATE ASSESSMENT:")
    print("-" * 72)
    print(f"Target threshold for JAX retention: >= 3.0x speedup on CPU")
    print(f"Observed full solve speedup:        {opt_speedup:.2f}x")
    print(f"XLA Compilation Overhead:           {jax_compile_opt_ms:.2f} ms (cold start)")
    
    if opt_speedup < 3.0 or jax_compile_opt_ms > 100.0:
        verdict = "RECOMMEND DROP JAX (Adopt SLSQP + CMA-ES fallback, recover 1.5 days)"
    else:
        verdict = "RETAIN JAX (Proceed to Day 16 formal gate)"
        
    print(f"Preview Gate Verdict:               {verdict}")
    print("=" * 72)

if __name__ == "__main__":
    run_jax_preview_benchmark()
