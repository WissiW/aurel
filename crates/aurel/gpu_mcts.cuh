// GPU-Resident Unified Single-Tree MCTS + 36 MiB Lock-Free VRAM EvalCache (`sm_120` RTX 5080).
// Preserves 100% PUCT / FPU / virtual-loss / proven-WDL / forced-pass / subtree-reuse semantics of `mcts.rs`,
// eliminating per-wave host-PCIe roundtrips while streaming shallow (`<= handoff`) endgame leaves to CPU `Solver`.
#pragma once

static constexpr uint32_t GM_NEW = 0u;
static constexpr uint32_t GM_BUSY = 1u;
static constexpr uint32_t GM_EXPANDED = 2u;
static constexpr uint32_t GM_SETTLED = 3u;

static constexpr uint8_t GM_OPEN = 0u;
static constexpr uint8_t GM_LOSS = 1u;
static constexpr uint8_t GM_DRAW = 2u;
static constexpr uint8_t GM_WIN  = 3u;

static constexpr uint8_t GM_PASS = 64u;
static constexpr float   GM_ONE  = float(1 << 20);
static constexpr int     GM_MAX_PATH = 128;
static constexpr int     GM_MAX_WAVE = 504;
static constexpr int     GM_MAX_SOLVE_Q = 64;
static constexpr uint32_t GM_ARENA_CAP = 2u << 20; // 2,097,152 nodes/arena * 2 = 128 MiB
static constexpr uint32_t GM_CACHE_LEN = 1u << 17; // 131,072 entries * 288 B = 36 MiB

struct __align__(32) GpuNode {
    long long w_fixed; // [0..8]   accumulated utility * 2^20 (parent mover perspective)
    uint32_t  n;       // [8..12]  visits (completed + active in-wave reservations)
    float     prior;   // [12..16] softmax probability
    uint32_t  first;   // [16..20] first child index in arena
    uint32_t  state;   // [20..24] GM_NEW / GM_BUSY / GM_EXPANDED / GM_SETTLED
    uint32_t  lock;    // [24..28] per-node spinlock inside single-CTA selector
    uint32_t  info;    // [28..32] (kids << 16) | (mv << 8) | proven
};
static_assert(sizeof(GpuNode) == 32, "GpuNode must be 32 bytes");

struct __align__(32) GpuEvalSlot {
    uint64_t own;
    uint64_t opp;
    uint32_t epoch;
    float    value;
    float    policy[64];
    uint32_t pad[2];
};
static_assert(sizeof(GpuEvalSlot) == 288, "GpuEvalSlot must be 288 bytes");

struct GpuSolveReq {
    uint64_t own;
    uint64_t opp;
    uint32_t path_len;
    uint32_t path[GM_MAX_PATH];
};

struct GpuSettledLeaf {
    int32_t  score_sign; // -1, 0, +1 for mover at path[path_len - 1]
    uint32_t path_len;
    uint32_t path[GM_MAX_PATH];
};

struct GpuExportNode {
    long long w_fixed;
    uint32_t  n;
    float     prior;
    uint8_t   mv;
    uint8_t   proven;
    uint8_t   state;
    uint8_t   kids;
    uint32_t  pad;
};
static_assert(sizeof(GpuExportNode) == 24, "GpuExportNode must be 24 bytes");

struct GpuWaveCtrl {
    // Host -> GPU inputs per burst
    uint64_t exact_loss_mask;
    uint64_t exact_draw_mask;
    uint32_t handoff;
    uint32_t wave_target;
    float    cpuct;
    float    fpu;
    float    vloss;
    float    scale; // <= 0.0 means win_prob in [-1, 1]
    uint32_t n_settled_in;
    uint32_t pad0;
    GpuSettledLeaf settled_in[GM_MAX_SOLVE_Q];

    // GPU -> Host outputs per burst
    uint32_t n_solve_reqs;
    uint32_t pad1;
    GpuSolveReq solve_reqs[GM_MAX_SOLVE_Q];

    // Cumulative search counters (reset per move on host)
    unsigned long long playouts;
    unsigned long long evals;
    unsigned long long cache_hits;
    unsigned long long expanded;
    unsigned long long gpu_launches;

    // Exported root snapshot
    uint32_t root_idx;
    uint32_t arena_used;
    uint32_t alloc_overflow;
    uint32_t pad2;
    GpuExportNode root_snap;
    GpuExportNode kids_snap[64];
};
static_assert(sizeof(GpuWaveCtrl) == 69256, "GpuWaveCtrl size mismatch");

__device__ __forceinline__ uint8_t gm_proven(uint32_t info) { return uint8_t(info & 0xffu); }
__device__ __forceinline__ uint8_t gm_mv(uint32_t info)     { return uint8_t((info >> 8) & 0xffu); }
__device__ __forceinline__ uint8_t gm_kids(uint32_t info)   { return uint8_t((info >> 16) & 0xffu); }
__device__ __forceinline__ uint32_t gm_pack_info(uint8_t kids, uint8_t mv, uint8_t proven) {
    return (uint32_t(kids) << 16) | (uint32_t(mv) << 8) | uint32_t(proven);
}

__device__ __forceinline__ void gm_set_proven_atomic(uint32_t *info_ptr, uint8_t p) {
    uint32_t old = *info_ptr;
    while (true) {
        uint32_t desired = (old & 0xffffff00u) | uint32_t(p);
        if (desired == old) return;
        uint32_t prev = atomicCAS(info_ptr, old, desired);
        if (prev == old) return;
        old = prev;
    }
}

__device__ __forceinline__ void gm_reset_node(GpuNode &nd, uint8_t mv, float prior) {
    nd.w_fixed = 0LL;
    nd.n = 0u;
    nd.prior = prior;
    nd.first = 0u;
    nd.state = GM_NEW;
    nd.lock = 0u;
    nd.info = gm_pack_info(0u, mv, GM_OPEN);
}

__device__ __forceinline__ float gm_q(const GpuNode &nd, uint32_t n) {
    return float(nd.w_fixed) / (GM_ONE * float(n));
}

__device__ __forceinline__ float gm_utility(float raw, float scale) {
    if (scale <= 0.f) {
        float c = fminf(fmaxf(raw, -1.f), 1.f);
        return c * 0.98f;
    }
    return tanhf(raw / scale);
}

__device__ __forceinline__ uint64_t gm_hash_board(uint64_t own, uint64_t opp) {
    uint64_t h = own * 0x9e3779b97f4a7c15ULL;
    h ^= opp * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

__device__ __forceinline__ void gm_play(uint64_t own, uint64_t opp, uint8_t sq, uint64_t &next_own, uint64_t &next_opp) {
    if (sq == GM_PASS) {
        next_own = opp;
        next_opp = own;
        return;
    }
    constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t mv = 1ULL << sq;
    uint64_t flips = 0ULL;
    const int deltas[4] = {1, 7, 8, 9};
    const uint64_t lmasks[4] = {NH, NA, ~0ULL, NH};
    const uint64_t rmasks[4] = {NA, NH, ~0ULL, NA};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int dl = deltas[d];
        uint64_t lm = lmasks[d], rm = rmasks[d];
        uint64_t ll = ((mv & lm) << dl) & opp;
        #pragma unroll
        for (int i = 0; i < 5; ++i) ll |= ((ll & lm) << dl) & opp;
        if (((ll & lm) << dl) & own) flips |= ll;

        uint64_t lr = ((mv & rm) >> dl) & opp;
        #pragma unroll
        for (int i = 0; i < 5; ++i) lr |= ((lr & rm) >> dl) & opp;
        if (((lr & rm) >> dl) & own) flips |= lr;
    }
    next_own = opp ^ flips;
    next_opp = own | mv | flips;
}

// Backup along path[0..plen-1], removing virtual loss `vloss` added during descend.
__device__ __forceinline__ void gm_backup_with_vloss(
    GpuNode *nodes, const uint32_t *path, int plen, float leaf_v, float vloss
) {
    float v = -leaf_v;
    for (int d = plen - 1; d >= 0; --d) {
        long long add = (long long)((v + vloss) * GM_ONE);
        atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[path[d]].w_fixed), static_cast<unsigned long long>(add));
        v = -v;
    }
}

// Clean 1-visit backup without virtual loss (for asynchronous CPU-settled exact leaves).
__device__ __forceinline__ void gm_backup_clean(
    GpuNode *nodes, const uint32_t *path, int plen, float leaf_v
) {
    float v = -leaf_v;
    for (int d = plen - 1; d >= 0; --d) {
        uint32_t idx = path[d];
        atomicAdd(&nodes[idx].n, 1u);
        long long add = (long long)(v * GM_ONE);
        atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[idx].w_fixed), static_cast<unsigned long long>(add));
        v = -v;
    }
}

// Roll back virtual loss on blocked or deferred path[0..plen-1].
__device__ __forceinline__ void gm_unblock(
    GpuNode *nodes, const uint32_t *path, int plen, long long loss_fixed
) {
    for (int d = 0; d < plen; ++d) {
        uint32_t idx = path[d];
        atomicSub(&nodes[idx].n, 1u);
        atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[idx].w_fixed), static_cast<unsigned long long>(loss_fixed));
    }
}

// Exact ancestor proof propagation matching `mcts.rs:spread_proof`.
__device__ __forceinline__ void gm_spread_proof(GpuNode *nodes, const uint32_t *path, int plen) {
    for (int d = plen - 2; d >= 0; --d) {
        uint32_t p_idx = path[d];
        uint32_t info = nodes[p_idx].info;
        uint32_t first = nodes[p_idx].first;
        int kids = int(gm_kids(info));
        if (kids <= 0) return;
        uint8_t best = 0u;
        bool open = false;
        for (int k = 0; k < kids; ++k) {
            uint8_t cp = gm_proven(nodes[first + k].info);
            if (cp == GM_OPEN) {
                open = true;
            } else {
                uint8_t parent_res = uint8_t(4u - cp);
                if (parent_res > best) best = parent_res;
            }
        }
        if (best != GM_WIN && open) return;
        gm_set_proven_atomic(&nodes[p_idx].info, best);
    }
}

// Warp-collaborative legal softmax + descending sort + child publication for 1 leaf.
__device__ __forceinline__ bool gm_warp_expand_leaf(
    GpuNode *nodes,
    uint32_t *d_len,
    uint32_t *d_overflow,
    uint32_t leaf_idx,
    uint64_t us,
    const float *logits,
    int lane
) {
    // Gather up to 64 legal moves across 32 lanes (2 slots per lane)
    int n_moves = __popcll(us);
    if (n_moves <= 0) return false;

    uint32_t base = 0u;
    if (lane == 0) {
        uint32_t cur = *d_len;
        if (cur + uint32_t(n_moves) <= GM_ARENA_CAP) {
            uint32_t got = atomicAdd(d_len, uint32_t(n_moves));
            if (got + uint32_t(n_moves) <= GM_ARENA_CAP) {
                base = got;
            } else {
                *d_overflow = 1u;
                base = 0xffffffffu;
            }
        } else {
            *d_overflow = 1u;
            base = 0xffffffffu;
        }
    }
    base = __shfl_sync(0xffffffffu, base, 0);
    if (base == 0xffffffffu) return false;

    // Extract moves and find max logit across warp
    float my_l0 = -1e30f, my_l1 = -1e30f;
    int my_sq0 = -1, my_sq1 = -1;
    // Rank of set bits in `us`: lane `k` handles rank `k` and `k + 32`
    uint64_t rem = us;
    for (int r = 0; r < n_moves; ++r) {
        int sq = __ffsll(rem) - 1;
        rem &= rem - 1ULL;
        if (r == lane) {
            my_sq0 = sq;
            my_l0 = logits[sq];
        } else if (r == lane + 32) {
            my_sq1 = sq;
            my_l1 = logits[sq];
        }
    }

    float max_l = fmaxf(my_l0, my_l1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, off));
    }

    float p0 = (my_sq0 >= 0) ? expf(my_l0 - max_l) : 0.f;
    float p1 = (my_sq1 >= 0) ? expf(my_l1 - max_l) : 0.f;
    float sum_p = p0 + p1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, off);
    }
    float inv_sum = 1.f / fmaxf(sum_p, 1e-30f);
    p0 *= inv_sum;
    p1 *= inv_sum;

    // Compute exact descending rank for each move (ties broken by lower initial index `r`)
    int rank0 = 0, rank1 = 0;
    for (int src = 0; src < 32; ++src) {
        float sp0 = __shfl_sync(0xffffffffu, p0, src);
        int ssq0 = __shfl_sync(0xffffffffu, my_sq0, src);
        if (ssq0 >= 0) {
            if (my_sq0 >= 0 && (sp0 > p0 || (sp0 == p0 && src < lane))) ++rank0;
            if (my_sq1 >= 0 && (sp0 > p1 || (sp0 == p1 && src < lane + 32))) ++rank1;
        }
        if (n_moves > 32) {
            float sp1 = __shfl_sync(0xffffffffu, p1, src);
            int ssq1 = __shfl_sync(0xffffffffu, my_sq1, src);
            if (ssq1 >= 0) {
                if (my_sq0 >= 0 && (sp1 > p0 || (sp1 == p0 && src + 32 < lane))) ++rank0;
                if (my_sq1 >= 0 && (sp1 > p1 || (sp1 == p1 && src < lane))) ++rank1;
            }
        }
    }

    if (my_sq0 >= 0) gm_reset_node(nodes[base + rank0], uint8_t(my_sq0), p0);
    if (my_sq1 >= 0) gm_reset_node(nodes[base + rank1], uint8_t(my_sq1), p1);
    __syncwarp();

    if (lane == 0) {
        nodes[leaf_idx].first = base;
        uint32_t cur_info = nodes[leaf_idx].info;
        uint8_t cur_mv = gm_mv(cur_info);
        uint8_t cur_pr = gm_proven(cur_info);
        nodes[leaf_idx].info = gm_pack_info(uint8_t(n_moves), cur_mv, cur_pr);
        __threadfence();
        atomicExch(&nodes[leaf_idx].state, GM_EXPANDED);
    }
    __syncwarp();
    return true;
}

// Kernel 1: Single-CTA 8-warp collaborative PUCT selector (`<<<1, 256, 0, stream>>>`).
__global__ void __launch_bounds__(256, 1) mcts_select_k(
    GpuNode *nodes,
    uint32_t *d_len,
    uint32_t *d_root_idx,
    const GpuEvalSlot *__restrict__ d_cache,
    uint32_t cache_epoch,
    uint64_t root_own,
    uint64_t root_opp,
    GpuWaveCtrl *ctrl,
    int wave_idx,
    int *d_wave_leaves,
    uint64_t *d_leaf_boards,
    uint32_t *d_leaf_paths,
    int *d_leaf_plens
) {
    __shared__ uint32_t s_known;
    __shared__ uint32_t s_blocked;
    __shared__ uint32_t s_ovf;
    __shared__ int      s_target;

    const int tid = int(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t root_idx = *d_root_idx;

    if (tid == 0) {
        *d_wave_leaves = 0;
        s_known = 0u;
        s_blocked = 0u;
        s_ovf = 0u;

        // On wave 0 of a burst, apply host solver proofs and CPU-solved exact leaves!
        if (wave_idx == 0) {
            ctrl->n_solve_reqs = 0u;
            ctrl->alloc_overflow = 0u;

            if (nodes[root_idx].state == GM_EXPANDED && (ctrl->exact_loss_mask || ctrl->exact_draw_mask)) {
                uint32_t first = nodes[root_idx].first;
                int kids = int(gm_kids(nodes[root_idx].info));
                bool changed = false;
                for (int k = 0; k < kids; ++k) {
                    uint8_t mv = gm_mv(nodes[first + k].info);
                    if (mv < 64u) {
                        uint64_t bit = 1ULL << mv;
                        uint8_t cur_p = gm_proven(nodes[first + k].info);
                        if ((ctrl->exact_loss_mask & bit) && cur_p != GM_WIN) {
                            gm_set_proven_atomic(&nodes[first + k].info, GM_WIN);
                            changed = true;
                        } else if ((ctrl->exact_draw_mask & bit) && cur_p == GM_OPEN) {
                            gm_set_proven_atomic(&nodes[first + k].info, GM_DRAW);
                            changed = true;
                        }
                    }
                }
                if (changed) {
                    uint32_t dummy[2] = {root_idx, nodes[root_idx].first};
                    gm_spread_proof(nodes, dummy, 2);
                }
            }

            uint32_t n_in = ctrl->n_settled_in;
            if (n_in > GM_MAX_SOLVE_Q) n_in = GM_MAX_SOLVE_Q;
            for (uint32_t s_i = 0u; s_i < n_in; ++s_i) {
                const GpuSettledLeaf &sl = ctrl->settled_in[s_i];
                int plen = int(sl.path_len);
                if (plen >= 2 && plen <= GM_MAX_PATH && sl.path[0] == root_idx) {
                    uint32_t leaf = sl.path[plen - 1];
                    int sc = sl.score_sign;
                    uint8_t pr = uint8_t(sc > 0 ? GM_WIN : (sc < 0 ? GM_LOSS : GM_DRAW));
                    gm_set_proven_atomic(&nodes[leaf].info, pr);
                    if (nodes[leaf].state == GM_NEW) {
                        nodes[leaf].state = GM_SETTLED;
                    }
                    gm_spread_proof(nodes, sl.path, plen);
                    gm_backup_clean(nodes, sl.path, plen, float(sc));
                    ctrl->playouts += 1ULL;
                }
            }
            ctrl->n_settled_in = 0u;
        }

        uint32_t rn = nodes[root_idx].n;
        int ramp = (nodes[root_idx].state != GM_EXPANDED) ? 1 : int(rn < 128u ? (rn * 2u + 8u) : ctrl->wave_target);
        if (ramp > int(ctrl->wave_target)) ramp = int(ctrl->wave_target);
        if (ramp > GM_MAX_WAVE) ramp = GM_MAX_WAVE;
        if (gm_proven(nodes[root_idx].info) != GM_OPEN) ramp = 0;
        s_target = ramp;
    }
    __syncthreads();

    if (s_target <= 0) return;

    const float cpuct = ctrl->cpuct;
    const float fpu = ctrl->fpu;
    const float vloss = ctrl->vloss;
    const float scale = ctrl->scale;
    const long long loss_fixed = (long long)(vloss * GM_ONE);
    const uint32_t handoff = ctrl->handoff;

    // Only warp 0 runs if s_target == 1 (unexpanded root)
    if (s_target == 1 && wid > 0) {
        // wait at end barrier
    } else {
        uint32_t path[GM_MAX_PATH];
        for (int iter = 0; iter < 512; ++iter) {
            int cur_leaves = *reinterpret_cast<volatile int *>(d_wave_leaves);
            uint32_t cur_known = *reinterpret_cast<volatile uint32_t *>(&s_known);
            uint32_t cur_blk = *reinterpret_cast<volatile uint32_t *>(&s_blocked);
            uint32_t ovf = *reinterpret_cast<volatile uint32_t *>(&s_ovf);
            if (cur_leaves >= s_target || cur_known >= 96u || cur_blk >= 96u || ovf != 0u) break;
            if (gm_proven(nodes[root_idx].info) != GM_OPEN) break;

            uint32_t cur = root_idx;
            uint64_t own = root_own, opp = root_opp;
            int plen = 0;
            bool root_reserved = false;

            while (plen < GM_MAX_PATH) {
                uint32_t st = *reinterpret_cast<volatile uint32_t *>(&nodes[cur].state);
                uint8_t pr = gm_proven(*reinterpret_cast<volatile uint32_t *>(&nodes[cur].info));

                if (pr != GM_OPEN && cur != root_idx) {
                    if (lane == 0) {
                        if (!root_reserved) {
                            // Ensure path[0] was reserved if somehow entered directly
                        }
                        gm_backup_with_vloss(nodes, path, plen, float(int(pr) - 2), vloss);
                        atomicAdd(&ctrl->playouts, 1ULL);
                        atomicAdd(&s_known, 1u);
                    }
                    __syncwarp();
                    break;
                }

                if (st == GM_EXPANDED) {
                    // Lock `cur` briefly so PUCT score + virtual-loss reservation are strictly serialized per node!
                    if (lane == 0) {
                        while (atomicCAS(&nodes[cur].lock, 0u, 1u) != 0u) {
                            __nanosleep(20);
                        }
                        __threadfence_block();
                        if (plen == 0) {
                            path[0] = cur;
                            plen = 1;
                            root_reserved = true;
                            atomicAdd(&nodes[cur].n, 1u);
                            atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[cur].w_fixed), static_cast<unsigned long long>(-loss_fixed));
                        }
                    }
                    __syncwarp();
                    plen = __shfl_sync(0xffffffffu, plen, 0);
                    path[0] = root_idx;

                    uint32_t p_n = nodes[cur].n;
                    if (p_n < 1u) p_n = 1u;
                    float parent_q = gm_q(nodes[cur], p_n);
                    float growth = logf((float(p_n) + 19652.f) * (1.f / 19652.f));
                    float explore = (cpuct + growth) * sqrtf(float(p_n));
                    float unseen = -parent_q - fpu;

                    uint32_t first = nodes[cur].first;
                    int kids = int(gm_kids(nodes[cur].info));

                    // Pass 1 across children: compute has_open, any_viable, and first_unseen_idx
                    bool has_open = false, any_viable = false;
                    int first_unseen = 1000;
                    for (int base_k = 0; base_k < kids; base_k += 32) {
                        int k = base_k + lane;
                        bool act = k < kids;
                        uint8_t cp = act ? gm_proven(nodes[first + k].info) : GM_WIN;
                        uint32_t cn = act ? nodes[first + k].n : 1u;
                        if (__any_sync(0xffffffffu, act && cp == GM_OPEN)) has_open = true;
                        if (__any_sync(0xffffffffu, act && cp != GM_WIN)) any_viable = true;
                        unsigned unseen_mask = __ballot_sync(0xffffffffu, act && cp == GM_OPEN && cn == 0u);
                        if (unseen_mask != 0u && first_unseen == 1000) {
                            first_unseen = base_k + (__ffs(unseen_mask) - 1);
                        }
                    }

                    // Pass 2: parallel PUCT argmax matching `mcts.rs:select`
                    float best_s = -1e30f;
                    int best_k = 0;
                    for (int base_k = 0; base_k < kids; base_k += 32) {
                        int k = base_k + lane;
                        float s = -1e30f;
                        if (k < kids) {
                            const GpuNode &c = nodes[first + k];
                            uint32_t cn = c.n;
                            uint8_t cp = gm_proven(c.info);
                            bool skip = (any_viable && cp == GM_WIN)
                                     || (has_open && cp == GM_DRAW)
                                     || (cp == GM_OPEN && cn == 0u && k > first_unseen);
                            if (!skip) {
                                float q = (cp == GM_OPEN)
                                    ? (cn == 0u ? unseen : gm_q(c, cn))
                                    : (cp == GM_WIN ? -10.f : float(2 - int(cp)));
                                s = q + explore * c.prior / float(1u + cn);
                            }
                        }
                        // Butterfly argmax across 32 lanes (tie-break: smaller k)
                        float cand_s = s;
                        int cand_k = k;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            float oth_s = __shfl_xor_sync(0xffffffffu, cand_s, off);
                            int oth_k = __shfl_xor_sync(0xffffffffu, cand_k, off);
                            if (oth_s > cand_s || (oth_s == cand_s && oth_k < cand_k)) {
                                cand_s = oth_s;
                                cand_k = oth_k;
                            }
                        }
                        if (cand_s > best_s || (cand_s == best_s && cand_k < best_k)) {
                            best_s = cand_s;
                            best_k = cand_k;
                        }
                    }

                    uint32_t next_idx = first + uint32_t(best_k);
                    uint8_t mv = 0u;
                    if (lane == 0) {
                        if (plen < GM_MAX_PATH) {
                            atomicAdd(&nodes[next_idx].n, 1u);
                            atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[next_idx].w_fixed), static_cast<unsigned long long>(-loss_fixed));
                            path[plen] = next_idx;
                            plen += 1;
                            mv = gm_mv(nodes[next_idx].info);
                        } else {
                            mv = 255u;
                        }
                        __threadfence_block();
                        atomicExch(&nodes[cur].lock, 0u);
                    }
                    __syncwarp();
                    plen = __shfl_sync(0xffffffffu, plen, 0);
                    next_idx = __shfl_sync(0xffffffffu, next_idx, 0);
                    path[plen - 1] = next_idx;
                    mv = uint8_t(__shfl_sync(0xffffffffu, int(mv), 0));
                    if (mv == 255u) {
                        if (lane == 0) gm_unblock(nodes, path, plen, loss_fixed);
                        __syncwarp();
                        break;
                    }
                    uint64_t n_own, n_opp;
                    gm_play(own, opp, mv, n_own, n_opp);
                    own = n_own;
                    opp = n_opp;
                    cur = next_idx;
                    continue;
                }

                // If `cur == root_idx` and not yet EXPANDED, reserve root first
                if (plen == 0) {
                    if (lane == 0) {
                        path[0] = root_idx;
                        plen = 1;
                        root_reserved = true;
                        atomicAdd(&nodes[root_idx].n, 1u);
                        atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[root_idx].w_fixed), static_cast<unsigned long long>(-loss_fixed));
                    }
                    __syncwarp();
                    plen = 1;
                    path[0] = root_idx;
                }

                if (st == GM_SETTLED) {
                    if (lane == 0) {
                        uint8_t p2 = gm_proven(nodes[cur].info);
                        gm_backup_with_vloss(nodes, path, plen, float(int(p2) - 2), vloss);
                        atomicAdd(&ctrl->playouts, 1ULL);
                        atomicAdd(&s_known, 1u);
                    }
                    __syncwarp();
                    break;
                }

                // Attempt to claim NEW -> BUSY
                uint32_t prev_st = GM_BUSY;
                if (lane == 0) {
                    prev_st = atomicCAS(&nodes[cur].state, GM_NEW, GM_BUSY);
                }
                prev_st = __shfl_sync(0xffffffffu, prev_st, 0);

                if (prev_st != GM_NEW) {
                    if (prev_st == GM_EXPANDED || prev_st == GM_SETTLED) {
                        if (plen == 1 && cur == root_idx) {
                            if (lane == 0) gm_unblock(nodes, path, 1, loss_fixed);
                            plen = 0;
                            root_reserved = false;
                        }
                        __syncwarp();
                        continue;
                    }
                    // Another warp already claimed `cur` in this wave -> roll back virtual loss cleanly!
                    if (lane == 0) {
                        gm_unblock(nodes, path, plen, loss_fixed);
                        atomicAdd(&s_blocked, 1u);
                    }
                    __syncwarp();
                    break;
                }

                // We exclusively own `cur` (`GM_BUSY`)!
                uint64_t us = legal(own, opp);
                if (us == 0ULL) {
                    uint64_t them = legal(opp, own);
                    if (them != 0ULL) {
                        // Forced pass: allocate 1 PASS child and continue descent!
                        uint32_t pass_kid = 0xffffffffu;
                        if (lane == 0) {
                            uint32_t c_len = *d_len;
                            if (c_len + 1u <= GM_ARENA_CAP) {
                                uint32_t got = atomicAdd(d_len, 1u);
                                if (got + 1u <= GM_ARENA_CAP) {
                                    pass_kid = got;
                                    gm_reset_node(nodes[got], GM_PASS, 1.0f);
                                    nodes[cur].first = got;
                                    uint8_t cmv = gm_mv(nodes[cur].info);
                                    nodes[cur].info = gm_pack_info(1u, cmv, GM_OPEN);
                                    __threadfence();
                                    atomicExch(&nodes[cur].state, GM_EXPANDED);
                                    atomicAdd(&ctrl->expanded, 1ULL);
                                    if (plen < GM_MAX_PATH) {
                                        atomicAdd(&nodes[got].n, 1u);
                                        atomicAdd(reinterpret_cast<unsigned long long *>(&nodes[got].w_fixed), static_cast<unsigned long long>(-loss_fixed));
                                        path[plen] = got;
                                        plen += 1;
                                    } else {
                                        pass_kid = 0xfffffffeu;
                                    }
                                } else {
                                    ctrl->alloc_overflow = 1u;
                                }
                            } else {
                                ctrl->alloc_overflow = 1u;
                            }
                        }
                        __syncwarp();
                        pass_kid = __shfl_sync(0xffffffffu, pass_kid, 0);
                        plen = __shfl_sync(0xffffffffu, plen, 0);
                        if (pass_kid >= 0xfffffffeu) {
                            if (lane == 0) {
                                if (pass_kid == 0xffffffffu) atomicExch(&nodes[cur].state, GM_NEW);
                                gm_unblock(nodes, path, plen, loss_fixed);
                            }
                            __syncwarp();
                            break;
                        }
                        path[plen - 1] = pass_kid;
                        uint64_t tmp = own;
                        own = opp;
                        opp = tmp;
                        cur = pass_kid;
                        continue;
                    } else {
                        // Terminal game over!
                        if (lane == 0) {
                            int sc = __popcll(own) - __popcll(opp);
                            uint8_t pr_term = uint8_t(sc > 0 ? GM_WIN : (sc < 0 ? GM_LOSS : GM_DRAW));
                            gm_set_proven_atomic(&nodes[cur].info, pr_term);
                            __threadfence();
                            atomicExch(&nodes[cur].state, GM_SETTLED);
                            gm_spread_proof(nodes, path, plen);
                            float v_term = sc > 0 ? 1.f : (sc < 0 ? -1.f : 0.f);
                            gm_backup_with_vloss(nodes, path, plen, v_term, vloss);
                            atomicAdd(&ctrl->playouts, 1ULL);
                            atomicAdd(&s_known, 1u);
                        }
                        __syncwarp();
                        break;
                    }
                }

                // Shallow endgame leaf (`0 < empties <= handoff`): queue for overlapped CPU exact solver
                // and roll back reservation immediately so zero virtual-loss debt crosses bursts!
                uint32_t emp_cnt = uint32_t(__popcll(~(own | opp)));
                if (cur != root_idx && emp_cnt <= handoff) {
                    uint32_t q_slot = 0xffffffffu;
                    if (lane == 0) {
                        uint32_t cur_q = ctrl->n_solve_reqs;
                        if (cur_q < GM_MAX_SOLVE_Q) {
                            uint32_t got = atomicAdd(&ctrl->n_solve_reqs, 1u);
                            if (got < GM_MAX_SOLVE_Q) q_slot = got;
                        }
                    }
                    q_slot = __shfl_sync(0xffffffffu, q_slot, 0);
                    if (q_slot < GM_MAX_SOLVE_Q) {
                        if (lane == 0) {
                            ctrl->solve_reqs[q_slot].own = own;
                            ctrl->solve_reqs[q_slot].opp = opp;
                            ctrl->solve_reqs[q_slot].path_len = uint32_t(plen);
                            for (int d = 0; d < plen; ++d) ctrl->solve_reqs[q_slot].path[d] = path[d];
                            atomicExch(&nodes[cur].state, GM_NEW);
                            gm_unblock(nodes, path, plen, loss_fixed);
                            atomicAdd(&s_known, 1u);
                        }
                        __syncwarp();
                        break;
                    }
                    // If CPU solve queue is full for this burst, fall through to neural eval so tree keeps expanding!
                }

                // Check VRAM 36 MiB EvalCache (lock-free read; writers only run in `mcts_expand_backup_k`)
                uint32_t c_idx = uint32_t(gm_hash_board(own, opp)) & (GM_CACHE_LEN - 1u);
                const GpuEvalSlot &slot = d_cache[c_idx];
                bool hit = (slot.epoch == cache_epoch && slot.own == own && slot.opp == opp);
                if (hit) {
                        bool ok = gm_warp_expand_leaf(nodes, d_len, &s_ovf, cur, us, slot.policy, lane);
                    if (lane == 0) {
                        if (ok) {
                            gm_backup_with_vloss(nodes, path, plen, gm_utility(slot.value, scale), vloss);
                            atomicAdd(&ctrl->cache_hits, 1ULL);
                            atomicAdd(&ctrl->expanded, 1ULL);
                            atomicAdd(&ctrl->playouts, 1ULL);
                            atomicAdd(&s_known, 1u);
                        } else {
                            atomicExch(&nodes[cur].state, GM_NEW);
                            gm_unblock(nodes, path, plen, loss_fixed);
                        }
                    }
                    __syncwarp();
                    break;
                }

                // VRAM Cache Miss -> Enqueue leaf for `carbon_forward_mcts`!
                if (lane == 0) {
                    int got = atomicAdd(d_wave_leaves, 1);
                    if (got < s_target) {
                        d_leaf_boards[2 * got + 0] = own;
                        d_leaf_boards[2 * got + 1] = opp;
                        d_leaf_plens[got] = plen;
                        uint32_t *dst_p = d_leaf_paths + got * GM_MAX_PATH;
                        for (int d = 0; d < plen; ++d) dst_p[d] = path[d];
                        atomicAdd(&ctrl->evals, 1ULL);
                    } else {
                        atomicExch(&nodes[cur].state, GM_NEW);
                        gm_unblock(nodes, path, plen, loss_fixed);
                    }
                }
                __syncwarp();
                break;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (s_ovf != 0u) ctrl->alloc_overflow = 1u;
        if (*d_wave_leaves > s_target) *d_wave_leaves = s_target;
        if (*d_wave_leaves > 0) {
            ctrl->gpu_launches += 1ULL;
        }
    }
}

// Kernel 3: 1-warp-per-leaf VRAM EvalCache insert + child expansion + backup (`<<<GM_MAX_WAVE, 32, 0, stream>>>`).
__global__ void __launch_bounds__(32, 8) mcts_expand_backup_k(
    GpuNode *nodes,
    uint32_t *d_len,
    GpuEvalSlot *d_cache,
    uint32_t *d_cache_locks,
    uint32_t cache_epoch,
    GpuWaveCtrl *ctrl,
    const int *__restrict__ d_wave_leaves,
    const uint64_t *__restrict__ d_leaf_boards,
    const uint32_t *__restrict__ d_leaf_paths,
    const int *__restrict__ d_leaf_plens,
    const float *__restrict__ d_eval_out
) {
    const int idx = int(blockIdx.x);
    if (idx >= *d_wave_leaves) return;

    const int lane = int(threadIdx.x);
    const uint64_t own = d_leaf_boards[2 * idx + 0];
    const uint64_t opp = d_leaf_boards[2 * idx + 1];
    const int plen = d_leaf_plens[idx];
    const uint32_t *path = d_leaf_paths + idx * GM_MAX_PATH;
    const uint32_t leaf_idx = path[plen - 1];
    const float *out_row = d_eval_out + idx * 65;
    const float val = out_row[64];

    // Write evaluated leaf into VRAM EvalCache (skip if another leaf in same wave holds slot lock)
    uint32_t c_idx = uint32_t(gm_hash_board(own, opp)) & (GM_CACHE_LEN - 1u);
    uint32_t got_lock = 1u;
    if (lane == 0) {
        got_lock = atomicCAS(&d_cache_locks[c_idx], 0u, 1u);
    }
    got_lock = __shfl_sync(0xffffffffu, got_lock, 0);
    if (got_lock == 0u) {
        GpuEvalSlot &slot = d_cache[c_idx];
        slot.policy[lane] = out_row[lane];
        slot.policy[lane + 32] = out_row[lane + 32];
        __syncwarp();
        if (lane == 0) {
            slot.own = own;
            slot.opp = opp;
            slot.value = val;
            slot.epoch = cache_epoch;
            __threadfence();
            atomicExch(&d_cache_locks[c_idx], 0u);
        }
        __syncwarp();
    }

    uint64_t us = legal(own, opp);
    bool ok = gm_warp_expand_leaf(nodes, d_len, &ctrl->alloc_overflow, leaf_idx, us, out_row, lane);
    if (lane == 0) {
        if (ok) {
            gm_backup_with_vloss(nodes, path, plen, gm_utility(val, ctrl->scale), ctrl->vloss);
            atomicAdd(&ctrl->expanded, 1ULL);
            atomicAdd(&ctrl->playouts, 1ULL);
        } else {
            long long loss_fixed = (long long)(ctrl->vloss * GM_ONE);
            atomicExch(&nodes[leaf_idx].state, GM_NEW);
            gm_unblock(nodes, path, plen, loss_fixed);
        }
    }
}

__device__ __forceinline__ void gm_export_root_snapshot(const GpuNode *nodes, uint32_t root_idx, uint32_t used, GpuWaveCtrl *ctrl) {
    ctrl->root_idx = root_idx;
    ctrl->arena_used = used;
    const GpuNode &r = nodes[root_idx];
    uint8_t kids = gm_kids(r.info);
    ctrl->root_snap.w_fixed = r.w_fixed;
    ctrl->root_snap.n = r.n;
    ctrl->root_snap.prior = r.prior;
    ctrl->root_snap.mv = gm_mv(r.info);
    ctrl->root_snap.proven = gm_proven(r.info);
    ctrl->root_snap.state = uint8_t(r.state);
    ctrl->root_snap.kids = kids;
    if (r.state == GM_EXPANDED) {
        uint32_t first = r.first;
        for (uint8_t k = 0u; k < kids && k < 64u; ++k) {
            const GpuNode &c = nodes[first + k];
            ctrl->kids_snap[k].w_fixed = c.w_fixed;
            ctrl->kids_snap[k].n = c.n;
            ctrl->kids_snap[k].prior = c.prior;
            ctrl->kids_snap[k].mv = gm_mv(c.info);
            ctrl->kids_snap[k].proven = gm_proven(c.info);
            ctrl->kids_snap[k].state = uint8_t(c.state);
            ctrl->kids_snap[k].kids = gm_kids(c.info);
        }
    }
}

__global__ void mcts_reset_k(GpuNode *nodes, uint32_t *d_len, uint32_t *d_root_idx, GpuWaveCtrl *ctrl) {
    if (threadIdx.x == 0) {
        gm_reset_node(nodes[0], GM_PASS, 1.0f);
        *d_len = 1u;
        *d_root_idx = 0u;
        gm_export_root_snapshot(nodes, 0u, 1u, ctrl);
    }
}

// Iterative bounded 4-ply DFS (zero recursion -> static stack size in ptxas!)
__device__ __forceinline__ int gm_find_child_board(
    const GpuNode *nodes, uint32_t root_i, uint64_t root_own, uint64_t root_opp, uint64_t tgt_own, uint64_t tgt_opp
) {
    if (root_own == tgt_own && root_opp == tgt_opp) return int(root_i);
    uint32_t st_idx[5];
    uint64_t st_own[5], st_opp[5];
    int st_k[5];
    st_idx[0] = root_i;
    st_own[0] = root_own;
    st_opp[0] = root_opp;
    st_k[0] = 0;
    int top = 0;
    while (top >= 0) {
        uint32_t idx = st_idx[top];
        if (nodes[idx].state != GM_EXPANDED || top >= 4) {
            top -= 1;
            continue;
        }
        int kids = int(gm_kids(nodes[idx].info));
        int k = st_k[top];
        if (k >= kids) {
            top -= 1;
            continue;
        }
        st_k[top] = k + 1;
        uint32_t c_idx = nodes[idx].first + uint32_t(k);
        uint8_t mv = gm_mv(nodes[c_idx].info);
        uint64_t n_own, n_opp;
        gm_play(st_own[top], st_opp[top], mv, n_own, n_opp);
        if (n_own == tgt_own && n_opp == tgt_opp) return int(c_idx);
        top += 1;
        st_idx[top] = c_idx;
        st_own[top] = n_own;
        st_opp[top] = n_opp;
        st_k[top] = 0;
    }
    return -1;
}

__global__ void mcts_locate_k(
    GpuNode *src_nodes,
    GpuNode *dst_nodes,
    uint32_t *d_len,
    uint32_t *d_root_idx,
    uint32_t *d_swapped,
    int has_prev,
    uint64_t prev_own,
    uint64_t prev_opp,
    uint64_t new_own,
    uint64_t new_opp,
    GpuWaveCtrl *ctrl
) {
    if (threadIdx.x != 0) return;
    *d_swapped = 0u;
    int found = -1;
    if (has_prev) {
        found = gm_find_child_board(src_nodes, *d_root_idx, prev_own, prev_opp, new_own, new_opp);
    }
    if (found < 0) {
        gm_reset_node(src_nodes[0], GM_PASS, 1.0f);
        *d_len = 1u;
        *d_root_idx = 0u;
        gm_export_root_snapshot(src_nodes, 0u, 1u, ctrl);
        return;
    }

    uint32_t r_idx = uint32_t(found);
    if (src_nodes[r_idx].state == GM_SETTLED) {
        src_nodes[r_idx].state = GM_NEW;
    }
    uint32_t used = *d_len;
    if (used <= (GM_ARENA_CAP * 3u) / 4u) {
        *d_root_idx = r_idx;
        gm_export_root_snapshot(src_nodes, r_idx, used, ctrl);
        return;
    }

    // BFS compaction into `dst_nodes` matching `mcts.rs:copy_from` (`KEEP = 8`)
    dst_nodes[0] = src_nodes[r_idx];
    dst_nodes[0].lock = 0u;
    uint32_t i = 0u, len = 1u;
    while (i < len) {
        GpuNode &nd = dst_nodes[i];
        if (nd.state == GM_EXPANDED) {
            uint32_t first = nd.first;
            int kids = int(gm_kids(nd.info));
            if (i > 0u && gm_proven(nd.info) != GM_OPEN) {
                nd.state = GM_SETTLED;
            } else if ((i > 0u && nd.n < 8u) || len + uint32_t(kids) > GM_ARENA_CAP / 2u) {
                nd.state = GM_NEW;
            } else {
                nd.first = len;
                for (int k = 0; k < kids; ++k) {
                    dst_nodes[len] = src_nodes[first + k];
                    dst_nodes[len].lock = 0u;
                    len += 1u;
                }
            }
        }
        i += 1u;
    }
    *d_len = len;
    *d_root_idx = 0u;
    *d_swapped = 1u;
    gm_export_root_snapshot(dst_nodes, 0u, len, ctrl);
}

__global__ void mcts_export_k(const GpuNode *nodes, const uint32_t *d_len, const uint32_t *d_root_idx, GpuWaveCtrl *ctrl) {
    if (threadIdx.x == 0) {
        gm_export_root_snapshot(nodes, *d_root_idx, *d_len, ctrl);
    }
}

__global__ void mcts_seed_cache_k(
    GpuEvalSlot *d_cache,
    uint32_t cache_epoch,
    const uint64_t *__restrict__ boards,
    const float *__restrict__ out_rows,
    int n
) {
    int idx = int(blockIdx.x);
    if (idx >= n) return;
    int lane = int(threadIdx.x);
    uint64_t own = boards[2 * idx + 0];
    uint64_t opp = boards[2 * idx + 1];
    if (legal(own, opp) == 0ULL) return;
    uint32_t c_idx = uint32_t(gm_hash_board(own, opp)) & (GM_CACHE_LEN - 1u);
    GpuEvalSlot &slot = d_cache[c_idx];
    const float *row = out_rows + idx * 65;
    slot.policy[lane] = row[lane];
    slot.policy[lane + 32] = row[lane + 32];
    __syncwarp();
    if (lane == 0) {
        slot.own = own;
        slot.opp = opp;
        slot.value = row[64];
        slot.epoch = cache_epoch;
    }
}

struct GpuMctsState {
    GpuNode *arenas[2]{};
    int cur_arena{0};
    uint32_t *d_len{};
    uint32_t *d_root_idx{};
    uint32_t *d_swapped{};
    GpuEvalSlot *d_cache{};
    uint32_t *d_cache_locks{};
    uint32_t cache_epoch{1};

    int *d_wave_leaves{};
    uint64_t *d_leaf_boards{};
    uint32_t *d_leaf_paths{};
    int *d_leaf_plens{};
    float *d_eval_out{};

    GpuWaveCtrl *h_ctrl{};
    GpuWaveCtrl *d_ctrl{};
    uint32_t h_swapped_staging{0};
};

