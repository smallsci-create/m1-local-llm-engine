// =============================================================================
// EXP-005 | family: conditional/routing | builder: B | bottleneck: decode
// moe_spec_router.metal - Apple7 (M1) fused MoE-Spec expert-budgeted union
// selection + token-to-expert compact dispatch table.
// Kill criteria (queue.tsv): kill if MoE-Spec speedup over the non-speculative
//   MoE target is < 1.10x at 4K, or if budgeted verification changes greedy
//   output beyond the M4 fidelity floor
// Source ref: https://arxiv.org/abs/2602.16052
// M1 timings: PENDING_M1
//
// Target: Apple7 M1 (8-core GPU, SIMD width 32, max 1024 threads/threadgroup,
//         32 KB threadgroup memory).
// Launch: ONE threadgroup of 256 threads (= 8 SIMD-groups) per MoE layer.
//         grid = (256, 1, 1), threadgroup = (256, 1, 1).
// Limits: K <= 8 verification positions, E <= 256 experts, k <= 16, C <= 32.
//         DeepSeek-V2-Lite: E=64,  k=6, C=9.   Ling-mini-2.0: E=256, k=8, C=12.
//
// Threadgroup memory budget (static allocation, identical for all shapes):
//   tg_probs   [8][256] float : 8192 B   router probabilities g_t,e
//   tg_sel     [8][256] float : 8192 B   selection scores (g + optional bias)
//   tg_contrib [8][256] float : 8192 B   g_t,e if e in natural top-k of t else 0
//   tg_score   [256]    float : 1024 B   aggregate expert scores
//   tg_nat     [8][16]  int   :  512 B   natural top-k ids
//   tg_rid     [8][16]  int   :  512 B   budgeted routing ids
//   tg_rw      [8][16]  float :  512 B   budgeted routing weights
//   tg_selidx  [32]     int   :  128 B   selected experts (then sorted ascending)
//   tg_union   [256]    uchar :  256 B   in naive union
//   tg_inset   [256]    uchar :  256 B   in selected budget
//   tg_anchor  [256]    uchar :  256 B   in anchor (position 0) natural top-k
//   tg_taken   [256]    uchar :  256 B   already selected during greedy pick
//   tg_scal    [8]      int   :   32 B   scalars (counts, flags)
//   TOTAL (incl. tg_cnt[32] int = 128 B declared in step 6) = 28448 B < 32768 B, 4320 B spare.
//
// Why one threadgroup: router softmax/sigmoid, top-k, union scoring, budget
// selection, constrained re-routing, weight renormalization and the
// expert-major prefix-sum dispatch table all happen inside a single dispatch
// with threadgroup barriers only. No intermediate buffers are written for the
// host to read back, so no CPU<->GPU synchronization is needed between routing
// and the expert GEMMs; the dispatch table stays on the GPU.
//
// Determinism: every "max" uses the strict rule
//   better(a, b) := key_a > key_b || (key_a == key_b && idx_a < idx_b)
// (ties -> lower expert index), which is exactly the rule of the NumPy
// reference compact_dispatch() in moe_spec_budget.py, so expert ids, token
// indices and weights agree bit-for-bit up to the router's exp() accuracy.
// =============================================================================

#if defined(__METAL_VERSION__)
  #include <metal_stdlib>
  using namespace metal;
#else
  #include "_msl_syntax_check.h"
#endif

constexpr constant int MS_MAX_K = 8;
constexpr constant int MS_MAX_E = 256;
constexpr constant int MS_MAX_KTOP = 16;
constexpr constant int MS_MAX_C = 32;
constexpr constant int MS_NT = 256;
constexpr constant float MS_NEG = -3.0e38f;

// params layout (int32[10]):
//   0:K  1:E  2:k  3:C  4:scoring  5:policy  6:router  7:norm_topk  8:has_bias  9:reserved
// scoring: 0 prob_sum, 1 frequency, 2 position_priority, 3 position_priority_frequency
// policy : 0 substitute, 1 truncate
// router : 0 softmax, 1 sigmoid
//
// logits        : float[K*E]  router logits, row-major (position, expert)
// bias          : float[E]    selection-only correction bias (read iff has_bias)
// scalars       : float[1]    routed_scaling_factor
// selected      : int[32]     selected experts ascending, -1 padded
// seg_offsets   : int[33]     exclusive prefix sum of per-selected-expert pair counts
// pair_token    : int[128]    token (position) index of each (expert, token) pair
// pair_slot     : int[128]    slot j in 0..k-1 of that pair
// pair_weight   : float[128]  mixing weight of that pair
// route_ids     : int[K*k]    per-position budgeted expert ids (-1 = dropped)
// route_w       : float[K*k]  per-position mixing weights
// stats         : int[8]      n_selected, n_pairs, naive_union, loaded,
//                             anchor_exact, n_substituted_or_dropped, K, C
// scores_out    : float[256]  aggregate scores (debug / inspection)
kernel void moe_spec_budget_dispatch(
    device const float* logits       [[buffer(0)]],
    device const float* bias         [[buffer(1)]],
    device const int*   params       [[buffer(2)]],
    device const float* scalars      [[buffer(3)]],
    device int*         selected     [[buffer(4)]],
    device int*         seg_offsets  [[buffer(5)]],
    device int*         pair_token   [[buffer(6)]],
    device int*         pair_slot    [[buffer(7)]],
    device float*       pair_weight  [[buffer(8)]],
    device int*         route_ids    [[buffer(9)]],
    device float*       route_w      [[buffer(10)]],
    device int*         stats        [[buffer(11)]],
    device float*       scores_out   [[buffer(12)]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_probs[MS_MAX_K][MS_MAX_E];
    threadgroup float tg_sel[MS_MAX_K][MS_MAX_E];
    threadgroup float tg_contrib[MS_MAX_K][MS_MAX_E];
    threadgroup float tg_score[MS_MAX_E];
    threadgroup int   tg_nat[MS_MAX_K][MS_MAX_KTOP];
    threadgroup int   tg_rid[MS_MAX_K][MS_MAX_KTOP];
    threadgroup float tg_rw[MS_MAX_K][MS_MAX_KTOP];
    threadgroup int   tg_selidx[MS_MAX_C];
    threadgroup uchar tg_union[MS_MAX_E];
    threadgroup uchar tg_inset[MS_MAX_E];
    threadgroup uchar tg_anchor[MS_MAX_E];
    threadgroup uchar tg_taken[MS_MAX_E];
    threadgroup int   tg_scal[8];

    const int K = params[0];
    const int E = params[1];
    const int k = params[2];
    const int C = params[3];
    const int scoring = params[4];
    const int policy = params[5];
    const int router = params[6];
    const bool norm_topk = params[7] != 0;
    const bool has_bias = params[8] != 0;
    const float routed_scaling = scalars[0];
    const bool priority = scoring >= 2;
    const bool use_freq = (scoring == 1) || (scoring == 3);
    const int e = int(tid);               // this thread's expert (tid < 256 = MS_MAX_E)
    const bool valid_e = e < E;

    // ---- 1. router probabilities ------------------------------------------
    for (int t = 0; t < K; ++t) {
        float z = valid_e ? logits[t * E + e] : 0.0f;
        float p;
        if (router == 0) {
            float m = valid_e ? z : MS_NEG;
            m = simd_max(m);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_lane == 0) tg_score[simd_id] = m;   // scratch: 8 SIMD maxima
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mx = tg_score[0];
            for (int s = 1; s < MS_NT / 32; ++s) mx = max(mx, tg_score[s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ex = valid_e ? exp(z - mx) : 0.0f;
            float ssum = simd_sum(ex);
            if (simd_lane == 0) tg_score[simd_id] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (int s = 0; s < MS_NT / 32; ++s) tot += tg_score[s];
            p = valid_e ? ex / tot : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            p = valid_e ? 1.0f / (1.0f + exp(-z)) : 0.0f;
        }
        if (valid_e) {
            tg_probs[t][e] = p;
            tg_sel[t][e] = has_bias ? p + bias[e] : p;
            tg_contrib[t][e] = 0.0f;
        }
    }
    if (valid_e) {
        tg_union[e] = 0;
        tg_inset[e] = 0;
        tg_anchor[e] = 0;
        tg_taken[e] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 2. natural top-k per position (thread 0, deterministic) ----------
    if (tid == 0) {
        for (int t = 0; t < K; ++t) {
            for (int j = 0; j < k; ++j) {
                int best = -1;
                float bk = MS_NEG;
                for (int ee = 0; ee < E; ++ee) {
                    bool dup = false;
                    for (int jj = 0; jj < j; ++jj) dup = dup || (tg_nat[t][jj] == ee);
                    if (dup) continue;
                    float key = tg_sel[t][ee];
                    if (best < 0 || key > bk || (key == bk && ee < best)) {
                        best = ee;
                        bk = key;
                    }
                }
                tg_nat[t][j] = best;
            }
            for (int j = 0; j < k; ++j) {
                int ee = tg_nat[t][j];
                tg_contrib[t][ee] = tg_probs[t][ee];
                tg_union[ee] = 1;
                if (t == 0) tg_anchor[ee] = 1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 3. aggregate scores + naive union size (parallel over experts) ---
    if (valid_e) {
        float ps = 0.0f;
        float fs = 0.0f;
        for (int t = 0; t < K; ++t) {
            bool in_nat = false;
            for (int j = 0; j < k; ++j) in_nat = in_nat || (tg_nat[t][j] == e);
            ps += tg_contrib[t][e];
            fs += in_nat ? 1.0f : 0.0f;
        }
        tg_score[e] = use_freq ? (fs * float(K + 1) + ps / float(K + 1)) : ps;
        scores_out[e] = tg_score[e];
    } else {
        scores_out[e] = 0.0f;
    }
    {
        uint u = (valid_e && tg_union[e]) ? 1u : 0u;
        u = simd_sum(u);
        if (simd_lane == 0) tg_scal[simd_id] = int(u);  // scratch
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int U = 0;
            for (int s = 0; s < MS_NT / 32; ++s) U += tg_scal[s];
            tg_scal[0] = U;  // naive union size
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int U = tg_scal[0];

    // ---- 4. budget selection (thread 0) ------------------------------------
    if (tid == 0) {
        int n_sel = 0;
        if (U <= C) {
            // Budget not binding: selected = naive union (identical to naive verification).
            for (int ee = 0; ee < E; ++ee) {
                if (tg_union[ee]) {
                    tg_selidx[n_sel++] = ee;
                    tg_inset[ee] = 1;
                }
            }
        } else {
            if (priority) {
                for (int j = 0; j < k; ++j) {
                    int ee = tg_nat[0][j];
                    if (!tg_taken[ee]) {
                        tg_taken[ee] = 1;
                        tg_inset[ee] = 1;
                        tg_selidx[n_sel++] = ee;
                    }
                }
            }
            while (n_sel < C) {
                int best = -1;
                float bk = MS_NEG;
                for (int ee = 0; ee < E; ++ee) {
                    if (!tg_union[ee] || tg_taken[ee]) continue;
                    float key = tg_score[ee];
                    if (best < 0 || key > bk || (key == bk && ee < best)) {
                        best = ee;
                        bk = key;
                    }
                }
                if (best < 0) break;
                tg_taken[best] = 1;
                tg_inset[best] = 1;
                tg_selidx[n_sel++] = best;
            }
        }
        // insertion sort ascending (n_sel <= 32)
        for (int i = 1; i < n_sel; ++i) {
            int v = tg_selidx[i];
            int j = i - 1;
            while (j >= 0 && tg_selidx[j] > v) {
                tg_selidx[j + 1] = tg_selidx[j];
                --j;
            }
            tg_selidx[j + 1] = v;
        }
        tg_scal[1] = n_sel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int n_sel = tg_scal[1];

    // ---- 5. constrained re-routing + weight (re)normalization (thread 0) ---
    if (tid == 0) {
        int n_changed = 0;
        for (int t = 0; t < K; ++t) {
            if (policy == 0) {
                for (int j = 0; j < k; ++j) {
                    int best = -1;
                    float bk = MS_NEG;
                    for (int ee = 0; ee < E; ++ee) {
                        if (!tg_inset[ee]) continue;
                        bool dup = false;
                        for (int jj = 0; jj < j; ++jj) dup = dup || (tg_rid[t][jj] == ee);
                        if (dup) continue;
                        float key = tg_sel[t][ee];
                        if (best < 0 || key > bk || (key == bk && ee < best)) {
                            best = ee;
                            bk = key;
                        }
                    }
                    tg_rid[t][j] = best;
                }
                float den = 0.0f;
                for (int j = 0; j < k; ++j) den += tg_probs[t][tg_rid[t][j]];
                for (int j = 0; j < k; ++j) {
                    float w = tg_probs[t][tg_rid[t][j]];
                    if (norm_topk) w = w / den;
                    tg_rw[t][j] = w * routed_scaling;
                    bool in_nat = false;
                    for (int jj = 0; jj < k; ++jj) in_nat = in_nat || (tg_nat[t][jj] == tg_rid[t][j]);
                    if (!in_nat) ++n_changed;
                }
            } else {
                float kept = 0.0f;
                float all = 0.0f;
                for (int j = 0; j < k; ++j) {
                    int ee = tg_nat[t][j];
                    all += tg_probs[t][ee];
                    if (tg_inset[ee]) kept += tg_probs[t][ee];
                }
                float den_nat = norm_topk ? all : 1.0f;
                float scale = 1.0f;
                if (norm_topk) scale = (kept > 0.0f) ? (all / kept) : 0.0f;
                for (int j = 0; j < k; ++j) {
                    int ee = tg_nat[t][j];
                    if (tg_inset[ee]) {
                        tg_rid[t][j] = ee;
                        tg_rw[t][j] = (tg_probs[t][ee] / den_nat) * scale * routed_scaling;
                    } else {
                        tg_rid[t][j] = -1;
                        tg_rw[t][j] = 0.0f;
                        ++n_changed;
                    }
                }
            }
        }
        tg_scal[2] = n_changed;
        // anchor exactness: same expert set and same weights as natural routing
        bool same = true;
        for (int j = 0; j < k; ++j) {
            bool found = false;
            for (int jj = 0; jj < k; ++jj) found = found || (tg_rid[0][jj] == tg_nat[0][j]);
            same = same && found;
        }
        float den_nat0 = 0.0f;
        for (int j = 0; j < k; ++j) den_nat0 += tg_probs[0][tg_nat[0][j]];
        for (int j = 0; j < k; ++j) {
            int ee = tg_nat[0][j];
            float wn = tg_probs[0][ee];
            if (norm_topk) wn = wn / den_nat0;
            wn *= routed_scaling;
            bool wok = false;
            for (int jj = 0; jj < k; ++jj)
                wok = wok || (tg_rid[0][jj] == ee && tg_rw[0][jj] == wn);
            same = same && wok;
        }
        tg_scal[3] = same ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- 6. expert-major compact dispatch + prefix sums (parallel) ---------
    // Thread s < n_sel owns selected expert tg_selidx[s]; counts its pairs.
    int cnt = 0;
    if (int(tid) < n_sel) {
        int ee = tg_selidx[tid];
        for (int t = 0; t < K; ++t)
            for (int j = 0; j < k; ++j)
                if (tg_rid[t][j] == ee) ++cnt;
    }
    threadgroup int tg_cnt[MS_MAX_C];   // 128 B -> grand total 28480 B < 32768 B
    if (tid < uint(MS_MAX_C)) tg_cnt[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int acc = 0;
        int loaded = 0;
        for (int s = 0; s < n_sel; ++s) {
            seg_offsets[s] = acc;
            acc += tg_cnt[s];
            if (tg_cnt[s] > 0) ++loaded;
            selected[s] = tg_selidx[s];
        }
        for (int s = n_sel; s < MS_MAX_C; ++s) {
            seg_offsets[s] = acc;
            selected[s] = -1;
        }
        seg_offsets[MS_MAX_C] = acc;
        tg_scal[4] = loaded;
        tg_scal[5] = acc;
        for (int i = 0; i < MS_MAX_K * MS_MAX_KTOP; ++i) {
            pair_token[i] = -1;
            pair_slot[i] = -1;
            pair_weight[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < n_sel) {
        int ee = tg_selidx[tid];
        int pos = seg_offsets[tid];
        for (int t = 0; t < K; ++t) {
            for (int j = 0; j < k; ++j) {
                if (tg_rid[t][j] == ee) {
                    pair_token[pos] = t;
                    pair_slot[pos] = j;
                    pair_weight[pos] = tg_rw[t][j];
                    ++pos;
                }
            }
        }
    }
    if (tid == 0) {
        for (int t = 0; t < K; ++t) {
            for (int j = 0; j < k; ++j) {
                route_ids[t * k + j] = tg_rid[t][j];
                route_w[t * k + j] = tg_rw[t][j];
            }
        }
        stats[0] = n_sel;
        stats[1] = tg_scal[5];
        stats[2] = U;
        stats[3] = tg_scal[4];
        stats[4] = tg_scal[3];
        stats[5] = tg_scal[2];
        stats[6] = K;
        stats[7] = C;
    }
}
