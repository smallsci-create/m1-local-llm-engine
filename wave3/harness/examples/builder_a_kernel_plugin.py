"""EXAMPLE (CPU stub, dry-run only) - Builder A kernel-mode plugin template for the Wave 3 harness."""
MODE = "kernel"
PRIMARY_SHAPES = [(1, 4096, 4096)]          # decode GEMV-like shapes (M, K, N) at 4K
HELD_OUT_SHAPES = [(1, 2048, 11008)]        # shapes NOT used while tuning (required)
# ATOL = 1e-2                               # optional; may tighten, never loosen above 1e-2
# RTOL = 1e-2

def setup(ctx):
    """Optional. Load weights / compile kernels once. ctx has seed, dry_run, pinned."""
    return None

def run_kernel_ref(shape, seed):
    """FP32/FP16 reference output for shape (deterministic in seed)."""
    import random
    rnd = random.Random("%s-%s" % (tuple(shape), seed))
    return [rnd.uniform(-1, 1) for _ in range(4096)]

def run_kernel_cand(shape, seed):
    """Candidate kernel output for the same shape and seed."""
    return [x + 2e-3 * ((i % 7) - 3) / 3 for i, x in enumerate(run_kernel_ref(shape, seed))]

def run_benchmark(ctx, context_len):
    """One timed end-to-end decode measurement with context_len tokens of KV.
    Follow protocol.md: greedy, 128 generated tokens,
    decode_tok_s = (generation_tokens - 1) / (t_end - t_first)."""
    return {"decode_tok_s": None, "prefill_tok_s": None, "ttft_ms": None,
            "peak_mem_gb": None, "notes": ""}
