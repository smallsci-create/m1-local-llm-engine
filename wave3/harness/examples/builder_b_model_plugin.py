"""EXAMPLE (CPU stub, dry-run only) - Builder B model-mode plugin template for the Wave 3 harness."""
MODE = "model"
PRIMARY_PROMPTS = ["primary example prompt"]
HELD_OUT_PROMPTS = ["held-out example prompt"]   # required

def setup(ctx):
    """Optional. Load pinned reference + candidate models; greedy (temp=0.0)."""
    return None

def get_reference_logits(prompt, seed):
    """Reference logits [T, V] (or [V]) from the FP16 / baseline model."""
    import random
    rnd = random.Random("%s-%s" % (prompt, seed))
    return [[rnd.gauss(0, 2) for _ in range(128)] for _ in range(16)]

def get_candidate_logits(prompt, seed):
    """Candidate logits for the same prompt and positions."""
    return [[x + 0.01 for x in row] for row in get_reference_logits(prompt, seed)]

def generate_text(prompt, seed):
    """Greedy candidate generation (>= 64 tokens recommended); str or token id list."""
    return ("Memory hierarchies exist because fast storage is expensive and slow storage is cheap. "
            "Registers sit closest to the arithmetic units, caches exploit temporal and spatial "
            "locality, and main memory holds the working set of a running program.")

def run_benchmark(ctx, context_len):
    return {"decode_tok_s": None, "prefill_tok_s": None, "ttft_ms": None,
            "peak_mem_gb": None, "notes": ""}
