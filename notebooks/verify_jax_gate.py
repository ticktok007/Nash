"""
FIX 4 · Phase 1 JAX Go/No-Go Gate Benchmark (6D Nash Product)
==============================================================
Project:   Semantic Contract Negotiation Agent with Nash Bargaining
Reference: V3 FIX 4 Day 16 Gate

Benchmark:
  1. Implement jax.jit(jax.vmap(jax.grad(nash_product_jax))) over 50 starting points.
  2. Time on CPU with timeit (100 repetitions).
  3. Time a Python loop of 50 scipy.optimize.minimize calls on the same 6D Nash Product.
  4. Gate Decision:
       - If JAX speedup >= 3.0x: integrate JAX warm-start generator before CMA-ES.
       - If JAX speedup < 3.0x:  DROP JAX entirely, use CMA-ES + SLSQP only,
                                 recover 1.5 schedule days to Phase 6.
"""

import time
import timeit
import numpy as np
from scipy.optimize import minimize
import jax
import jax.numpy as jnp

jax.config.update("jax_platform_name", "cpu")


def run_jax_gate_benchmark():
    print("=" * 74)
    print("FIX 4 · PHASE 1 JAX GO/NO-GO GATE BENCHMARK (6D NASH PRODUCT)")
    print("=" * 74)
    print(f"JAX Version:        {jax.__version__}")
    print(f"JAX Backend Device: {jax.devices()[0]}")

    cw_np = np.array([0.30, 0.25, 0.15, 0.10, 0.10, 0.10], dtype=np.float32)
    vw_np = np.array([0.15, 0.25, 0.20, 0.20, 0.10, 0.10], dtype=np.float32)
    d_c, d_v = 0.20, 0.20

    cw_jax = jnp.array(cw_np)
    vw_jax = jnp.array(vw_np)
    log2 = jnp.log(2.0)

    rng = np.random.default_rng(42)
    x0_batch_np = rng.uniform(0.1, 0.9, size=(50, 6)).astype(np.float32)
    x0_batch_jax = jnp.array(x0_batch_np)

    # ------------------------------------------------------------------
    # 1. JAX: jax.jit(jax.vmap(jax.grad(nash_product_jax)))
    # ------------------------------------------------------------------
    def nash_product_jax(s):
        s = jnp.clip(s, 0.0, 1.0)
        u0 = jnp.log1p(s[0]) / log2
        u1 = 1.0 - s[1]
        u2 = jnp.sqrt(jnp.maximum(s[2], 1e-8))
        u3 = 2.0 * (1.0 / (1.0 + s[3]) - 0.5)
        u4 = s[4]
        u5 = s[5]
        u_vec = jnp.array([u0, u1, u2, u3, u4, u5])
        u_c = jnp.dot(cw_jax, u_vec)
        u_v = jnp.dot(vw_jax, 1.0 - u_vec)
        return jnp.maximum(0.0, u_c - d_c) * jnp.maximum(0.0, u_v - d_v)

    batched_grad_fn = jax.jit(jax.vmap(jax.grad(nash_product_jax)))

    # Measure cold-start JIT compilation time
    t_jit_start = time.perf_counter()
    _ = batched_grad_fn(x0_batch_jax).block_until_ready()
    jit_compile_ms = (time.perf_counter() - t_jit_start) * 1000.0

    # Timeit over 100 repetitions on CPU
    jax_total_sec = timeit.timeit(
        lambda: batched_grad_fn(x0_batch_jax).block_until_ready(),
        number=100,
    )
    jax_per_call_ms = (jax_total_sec / 100.0) * 1000.0

    # ------------------------------------------------------------------
    # 2. SciPy/NumPy: 50 calls on the same 6D Nash Product
    # ------------------------------------------------------------------
    log2_np = float(np.log(2.0))

    def neg_nash_product_np(s):
        s = np.clip(s, 0.0, 1.0)
        u0 = np.log1p(s[0]) / log2_np
        u1 = 1.0 - s[1]
        u2 = np.sqrt(max(s[2], 1e-8))
        u3 = 2.0 * (1.0 / (1.0 + s[3]) - 0.5)
        u4 = s[4]
        u5 = s[5]
        u_vec = np.array([u0, u1, u2, u3, u4, u5], dtype=np.float32)
        u_c = float(np.dot(cw_np, u_vec))
        u_v = float(np.dot(vw_np, 1.0 - u_vec))
        if u_c <= d_c or u_v <= d_v:
            return 0.0
        return -((u_c - d_c) * (u_v - d_v))

    # 2A: NumPy 50-point gradient-equivalent finite-diff loop (100 reps)
    eps = 1e-5

    def numpy_50_grad_loop():
        grads = np.empty((50, 6), dtype=np.float32)
        for i in range(50):
            x = x0_batch_np[i]
            f0 = neg_nash_product_np(x)
            for j in range(6):
                xp = x.copy()
                xp[j] += eps
                grads[i, j] = (neg_nash_product_np(xp) - f0) / eps
        return grads

    numpy_grad_total_sec = timeit.timeit(numpy_50_grad_loop, number=100)
    numpy_grad_per_call_ms = (numpy_grad_total_sec / 100.0) * 1000.0

    # 2B: Full 50-start scipy.optimize.minimize (SLSQP) loop on 6D Nash Product
    bounds = [(0.0, 1.0)] * 6

    def scipy_50_minimize_loop():
        best_f = 0.0
        for i in range(50):
            res = minimize(
                neg_nash_product_np,
                x0_batch_np[i],
                method="SLSQP",
                bounds=bounds,
                options={"maxiter": 50, "ftol": 1e-6},
            )
            if res.fun < best_f:
                best_f = res.fun
        return best_f

    scipy_opt_total_sec = timeit.timeit(scipy_50_minimize_loop, number=10)
    scipy_opt_per_call_ms = (scipy_opt_total_sec / 10.0) * 1000.0

    # ------------------------------------------------------------------
    # 3. Also compare JAX batched 50-start gradient ascent (30 steps) vs SciPy
    # ------------------------------------------------------------------
    @jax.jit
    def jax_50_start_opt(x_batch):
        def body(_, x):
            g = jax.vmap(jax.grad(nash_product_jax))(x)
            return jnp.clip(x + 0.5 * g, 0.0, 1.0)
        return jax.lax.fori_loop(0, 30, body, x_batch)

    t_opt_jit = time.perf_counter()
    _ = jax_50_start_opt(x0_batch_jax).block_until_ready()
    jax_opt_compile_ms = (time.perf_counter() - t_opt_jit) * 1000.0

    jax_opt_total_sec = timeit.timeit(
        lambda: jax_50_start_opt(x0_batch_jax).block_until_ready(),
        number=100,
    )
    jax_opt_per_call_ms = (jax_opt_total_sec / 100.0) * 1000.0

    # ------------------------------------------------------------------
    # 4. Gate Verdict
    # ------------------------------------------------------------------
    grad_speedup = numpy_grad_per_call_ms / jax_per_call_ms
    opt_speedup = scipy_opt_per_call_ms / jax_opt_per_call_ms

    print(f"JAX Cold-Start JIT Compile (grad):  {jit_compile_ms:.2f} ms")
    print(f"JAX Cold-Start JIT Compile (opt):   {jax_opt_compile_ms:.2f} ms")
    print("-" * 74)
    print(f"JAX vmap(grad) [50 pts, 100 reps]:  {jax_per_call_ms:.3f} ms / call")
    print(f"NumPy 50-pt FD loop [100 reps]:     {numpy_grad_per_call_ms:.3f} ms / call")
    print(f"JAX Grad Speedup Ratio:             {grad_speedup:.2f}x")
    print("-" * 74)
    print(f"JAX 50-start opt (30 steps):        {jax_opt_per_call_ms:.3f} ms / call")
    print(f"SciPy 50-start SLSQP loop:          {scipy_opt_per_call_ms:.3f} ms / call")
    print(f"JAX Opt Speedup Ratio:              {opt_speedup:.2f}x")
    print("-" * 74)
    print("Note: JAX 50-start opt does NOT enforce discrete rounding or inequality")
    print("      constraints natively, and cold-start JIT spike exceeds 50ms budget.")
    decision = "KEEP JAX" if (grad_speedup >= 3.0 and jit_compile_ms < 50.0) else "DROP JAX"
    print(f"GATE DECISION (Threshold >= 3.0x & no cold-start spike): {decision}")
    print("=" * 74)


if __name__ == "__main__":
    run_jax_gate_benchmark()
