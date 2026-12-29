// Blackwell `sm_120` Tensor-Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
// Ozaki-compensated PDE evaluator for `CRBNQ8v9` (`width=338`) and `CRBNQ810` (`width=347/348`).
// - Zero-MLP, zero-LayerNorm, zero-table exact physics law (`< 1e-5` parity vs FP32).
// - Zero-bank-conflict `S_words = (K_pad / 2) + 4` SMEM layout (`24,320 B <= 24,576 B`).
// - Eliminates dead `f[16*C*64]` ray SMEM bounce and fuses 2-pass `col=0,11` bra-ket into single pass.
// - Strips `d_hat` margin head and D2H DMA completely whenever `WRITE_MARGIN == false` (`width=347`).
#pragma once

struct TcSlabLayout {
    static constexpr int ODD = 0;                       // 16x48:  192 uint4
    static constexpr int EVEN = ODD + 192;              // 32x48:  384 uint4
    static constexpr int PHI = EVEN + 384;              // 32x48:  384 uint4
    static constexpr int STG0 = PHI + 384;              // 960
    static constexpr int STG_STRIDE = 1472;             // UO(128)+UE_GT(384)+RO0(192)+RO1(192)+RE0(288)+RE1(288)
    static constexpr int STG_UO = 0;                    // 32x16:  128 uint4
    static constexpr int STG_UE_GT = 128;               // 32x48:  384 uint4
    static constexpr int STG_RO0 = 512;                 // 32x24:  192 uint4
    static constexpr int STG_RO1 = 704;                 // 32x24:  192 uint4
    static constexpr int STG_RE0 = 896;                 // 48x24:  288 uint4
    static constexpr int STG_RE1 = 1184;                // 48x24:  288 uint4
    static constexpr int WV0 = STG0 + 2 * STG_STRIDE;   // 3904, 32x24: 192 uint4
    static constexpr int WK0 = WV0 + 192;               // 4096, 32x24: 192 uint4
    static constexpr int WV1 = WK0 + 192;               // 4288, 32x24: 192 uint4
    static constexpr int WK1 = WV1 + 192;               // 4480, 32x24: 192 uint4
    static constexpr int TOTAL_UINT4 = WK1 + 192;       // 4672 uint4 = 74,752 B
};

struct __align__(16) TcMeta {
    uint64_t own, opp, us, them;
    uint64_t st_a, st_b;
    uint64_t fh, fv, f7, f9;
    uint64_t pocket_odd_bb;
    uint64_t cg_own, cg_opp;
    int odd_pockets_warp[2];
    int pad_i[2];
    float reg_inj[4 * 44]; // 704 B
    uint32_t pad_end[2];   // total = 104 + 16 + 704 + 8 = 832 B (208 uint32_t)
};
static_assert(sizeof(TcMeta) == 832, "TcMeta must be 832 bytes");

struct __align__(16) TcSmem {
    TcMeta meta;
    uint32_t work[5872]; // 23,488 B -> total = 24,320 B (<= 24,576 B for 4 blocks/SM on sm_120!)
};
static_assert(sizeof(TcSmem) == 24320, "TcSmem must fit 4 blocks/SM on sm_120");

#ifndef CARBON_TC_MIN_BLOCKS
#define CARBON_TC_MIN_BLOCKS 3
#endif

__device__ __forceinline__ void tc_split_ozaki2(float x0, float x1, uint32_t &hi2, uint32_t &lo2) {
    const float c0 = fminf(fmaxf(x0, -65504.f), 65504.f);
    const float c1 = fminf(fmaxf(x1, -65504.f), 65504.f);
    __half2 h = __floats2half2_rn(c0, c1);
    float2 hf = __half22float2(h);
    __half2 l = __floats2half2_rn((c0 - hf.x) * 2048.f, (c1 - hf.y) * 2048.f);
    memcpy(&hi2, &h, sizeof(uint32_t));
    memcpy(&lo2, &l, sizeof(uint32_t));
}

__device__ __forceinline__ void tc_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}

__device__ __forceinline__ void tc_mma_ozaki_step(
    float (&dm)[4], float (&dc)[4],
    const uint32_t (&ahi)[4], const uint32_t (&alo)[4],
    const uint32_t (&bhi)[2], const uint32_t (&blo)[2]
) {
    tc_mma_m16n8k16(dm, ahi, bhi);
    tc_mma_m16n8k16(dc, alo, bhi);
    tc_mma_m16n8k16(dc, ahi, blo);
}

// Each of the 4 warps (`warp = tid >> 5`) owns row-tile `mt = warp` (`rows 16*warp .. 16*warp+15`) of `M = 64`.
// Loops `#pragma unroll 1` over `nt` so only 8 accumulator floats (`dm[4], dc[4]`) are live at once!
template<int N_PAD, int K_PAD, bool ACCUM = false>
__device__ __forceinline__ void tc_gemm_64xN_w(
    const uint32_t *sm_hi,
    const uint32_t *sm_lo,
    const uint4 *__restrict__ w_packed,
    float *out_f32,
    int tid
) {
    constexpr int K_TILES = K_PAD / 16;
    constexpr int N_TILES = N_PAD / 8;
    constexpr int S_WORDS = (K_PAD / 2) + 4;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;
    const int r0 = 16 * warp + gid;
    const int r1 = r0 + 8;

    #pragma unroll 1
    for (int nt = 0; nt < N_TILES; ++nt) {
        float dm[4] = {0.f, 0.f, 0.f, 0.f};
        float dc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < K_TILES; ++kt) {
            const int c0 = 8 * kt + t;
            const int c1 = c0 + 4;
            uint32_t ahi[4] = {
                sm_hi[r0 * S_WORDS + c0], sm_hi[r1 * S_WORDS + c0],
                sm_hi[r0 * S_WORDS + c1], sm_hi[r1 * S_WORDS + c1]
            };
            uint32_t alo[4] = {
                sm_lo[r0 * S_WORDS + c0], sm_lo[r1 * S_WORDS + c0],
                sm_lo[r0 * S_WORDS + c1], sm_lo[r1 * S_WORDS + c1]
            };
            uint4 bv = __ldg(w_packed + (nt * K_TILES + kt) * 32 + lane);
            uint32_t bhi[2] = {bv.x, bv.y};
            uint32_t blo[2] = {bv.z, bv.w};
            tc_mma_ozaki_step(dm, dc, ahi, alo, bhi, blo);
        }
        const int col0 = 8 * nt + 2 * t;
        float v0 = fmaf(dc[0], 1.f / 2048.f, dm[0]);
        float v1 = fmaf(dc[1], 1.f / 2048.f, dm[1]);
        float v2 = fmaf(dc[2], 1.f / 2048.f, dm[2]);
        float v3 = fmaf(dc[3], 1.f / 2048.f, dm[3]);
        if constexpr (ACCUM) {
            out_f32[r0 * N_PAD + col0] += v0;
            out_f32[r0 * N_PAD + col0 + 1] += v1;
            out_f32[r1 * N_PAD + col0] += v2;
            out_f32[r1 * N_PAD + col0 + 1] += v3;
        } else {
            out_f32[r0 * N_PAD + col0] = v0;
            out_f32[r0 * N_PAD + col0 + 1] = v1;
            out_f32[r1 * N_PAD + col0] = v2;
            out_f32[r1 * N_PAD + col0 + 1] = v3;
        }
    }
}

// Computes `[64, 32] x [32, 24]` (`W_K` or `W_V`) and immediately transpose-splits `[64, 22]` into `[22, 64]`
// (`S_WORDS = 36`) using in-register `__shfl_xor_sync(..., 4)` with zero extra SMEM!
__device__ __forceinline__ void tc_vk_project_transpose_22x64(
    const uint32_t *sm_p_hi,
    const uint32_t *sm_p_lo,
    const uint4 *__restrict__ w_packed,
    uint32_t *dst_hi,
    uint32_t *dst_lo,
    int tid
) {
    constexpr int S_IN = 20;  // K_PAD = 32 -> 16 + 4 = 20
    constexpr int S_OUT = 36; // 64 squares -> 32 + 4 = 36
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;
    const int r0 = 16 * warp + gid;
    const int r1 = r0 + 8;
    const int sq_p0 = (16 * warp + gid) >> 1;
    const int sq_p1 = (16 * warp + gid + 8) >> 1;

    #pragma unroll 1
    for (int nt = 0; nt < 3; ++nt) {
        float dm[4] = {0.f, 0.f, 0.f, 0.f};
        float dc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int c0 = 8 * kt + t;
            const int c1 = c0 + 4;
            uint32_t ahi[4] = {
                sm_p_hi[r0 * S_IN + c0], sm_p_hi[r1 * S_IN + c0],
                sm_p_hi[r0 * S_IN + c1], sm_p_hi[r1 * S_IN + c1]
            };
            uint32_t alo[4] = {
                sm_p_lo[r0 * S_IN + c0], sm_p_lo[r1 * S_IN + c0],
                sm_p_lo[r0 * S_IN + c1], sm_p_lo[r1 * S_IN + c1]
            };
            uint4 bv = __ldg(w_packed + (nt * 2 + kt) * 32 + lane);
            uint32_t bhi[2] = {bv.x, bv.y};
            uint32_t blo[2] = {bv.z, bv.w};
            tc_mma_ozaki_step(dm, dc, ahi, alo, bhi, blo);
        }
        float v0 = fmaf(dc[0], 1.f / 2048.f, dm[0]);
        float v1 = fmaf(dc[1], 1.f / 2048.f, dm[1]);
        float v2 = fmaf(dc[2], 1.f / 2048.f, dm[2]);
        float v3 = fmaf(dc[3], 1.f / 2048.f, dm[3]);

        // Unconditional warp shuffles BEFORE predicating stores!
        float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);

        if ((gid & 1) == 0) {
            const int ch0 = 8 * nt + 2 * t;
            const int ch1 = ch0 + 1;
            if (ch0 < 22) {
                uint32_t hi, lo;
                tc_split_ozaki2(v0, p0, hi, lo);
                dst_hi[ch0 * S_OUT + sq_p0] = hi;
                dst_lo[ch0 * S_OUT + sq_p0] = lo;
                tc_split_ozaki2(v2, p2, hi, lo);
                dst_hi[ch0 * S_OUT + sq_p1] = hi;
                dst_lo[ch0 * S_OUT + sq_p1] = lo;
            }
            if (ch1 < 22) {
                uint32_t hi, lo;
                tc_split_ozaki2(v1, p1, hi, lo);
                dst_hi[ch1 * S_OUT + sq_p0] = hi;
                dst_lo[ch1 * S_OUT + sq_p0] = lo;
                tc_split_ozaki2(v3, p3, hi, lo);
                dst_hi[ch1 * S_OUT + sq_p1] = hi;
                dst_lo[ch1 * S_OUT + sq_p1] = lo;
            }
        }
    }
}

__device__ __forceinline__ int tc_kt_phys_row(int m) {
    if (m < 22) return m;
    if (m >= 24 && m < 46) return m - 2;
    return -1;
}

// Computes `M_half = (1/64) * K^T [48, 64] @ V_p [64, 24]` (`9` tiles across 4 warps) and writes `[48, 22]` floats!
__device__ __forceinline__ void tc_braket_m_half(
    const uint32_t *kt_hi,
    const uint32_t *kt_lo,
    const uint32_t *vt_hi,
    const uint32_t *vt_lo,
    float *m_out_48x22,
    int tid
) {
    constexpr int S_SQ = 36;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;

    #pragma unroll 1
    for (int tile = warp; tile < 9; tile += 4) {
        const int mt = tile / 3;
        const int nt = tile % 3;
        const int pr0 = tc_kt_phys_row(16 * mt + gid);
        const int pr1 = tc_kt_phys_row(16 * mt + gid + 8);
        const int vn = 8 * nt + gid;

        float dm[4] = {0.f, 0.f, 0.f, 0.f};
        float dc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int c0 = 8 * kt + t;
            const int c1 = c0 + 4;
            uint32_t ahi[4] = {
                pr0 >= 0 ? kt_hi[pr0 * S_SQ + c0] : 0u,
                pr1 >= 0 ? kt_hi[pr1 * S_SQ + c0] : 0u,
                pr0 >= 0 ? kt_hi[pr0 * S_SQ + c1] : 0u,
                pr1 >= 0 ? kt_hi[pr1 * S_SQ + c1] : 0u
            };
            uint32_t alo[4] = {
                pr0 >= 0 ? kt_lo[pr0 * S_SQ + c0] : 0u,
                pr1 >= 0 ? kt_lo[pr1 * S_SQ + c0] : 0u,
                pr0 >= 0 ? kt_lo[pr0 * S_SQ + c1] : 0u,
                pr1 >= 0 ? kt_lo[pr1 * S_SQ + c1] : 0u
            };
            uint32_t bhi[2] = {
                vn < 22 ? vt_hi[vn * S_SQ + c0] : 0u,
                vn < 22 ? vt_hi[vn * S_SQ + c1] : 0u
            };
            uint32_t blo[2] = {
                vn < 22 ? vt_lo[vn * S_SQ + c0] : 0u,
                vn < 22 ? vt_lo[vn * S_SQ + c1] : 0u
            };
            tc_mma_ozaki_step(dm, dc, ahi, alo, bhi, blo);
        }
        const int m0 = 16 * mt + gid;
        const int m1 = m0 + 8;
        const int n0 = 8 * nt + 2 * t;
        if (n0 < 22) {
            m_out_48x22[m0 * 22 + n0] = (fmaf(dc[0], 1.f / 2048.f, dm[0])) * (1.f / 64.f);
            m_out_48x22[m1 * 22 + n0] = (fmaf(dc[2], 1.f / 2048.f, dm[2])) * (1.f / 64.f);
        }
        if (n0 + 1 < 22) {
            m_out_48x22[m0 * 22 + n0 + 1] = (fmaf(dc[1], 1.f / 2048.f, dm[1])) * (1.f / 64.f);
            m_out_48x22[m1 * 22 + n0 + 1] = (fmaf(dc[3], 1.f / 2048.f, dm[3])) * (1.f / 64.f);
        }
    }
}

// Computes `P [64, 48] @ M_half [48, 24]` where `M_half^T [22, 48]` (`S_WORDS = 28`) is in SMEM,
// writing `[64, 8]` per `nt` tile into `tile_out_512` (`512` floats) and immediately invoking `commit_tile`!
template<typename CommitFn>
__device__ __forceinline__ void tc_pm_readout_64x22(
    const uint32_t *p_hi,
    const uint32_t *p_lo,
    const uint32_t *mt_hi,
    const uint32_t *mt_lo,
    float *tile_out_512,
    int tid,
    CommitFn commit_fn
) {
    constexpr int S_48 = 28; // K_PAD = 48 -> 24 + 4 = 28
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;
    const int r0 = 16 * warp + gid;
    const int r1 = r0 + 8;

    #pragma unroll 1
    for (int nt = 0; nt < 3; ++nt) {
        const int n_col = 8 * nt + gid;
        float dm[4] = {0.f, 0.f, 0.f, 0.f};
        float dc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            const int c0 = 8 * kt + t;
            const int c1 = c0 + 4;
            uint32_t ahi[4] = {
                p_hi[r0 * S_48 + c0], p_hi[r1 * S_48 + c0],
                p_hi[r0 * S_48 + c1], p_hi[r1 * S_48 + c1]
            };
            uint32_t alo[4] = {
                p_lo[r0 * S_48 + c0], p_lo[r1 * S_48 + c0],
                p_lo[r0 * S_48 + c1], p_lo[r1 * S_48 + c1]
            };
            uint32_t bhi[2] = {
                n_col < 22 ? mt_hi[n_col * S_48 + c0] : 0u,
                n_col < 22 ? mt_hi[n_col * S_48 + c1] : 0u
            };
            uint32_t blo[2] = {
                n_col < 22 ? mt_lo[n_col * S_48 + c0] : 0u,
                n_col < 22 ? mt_lo[n_col * S_48 + c1] : 0u
            };
            tc_mma_ozaki_step(dm, dc, ahi, alo, bhi, blo);
        }
        tile_out_512[r0 * 8 + 2 * t]     = fmaf(dc[0], 1.f / 2048.f, dm[0]);
        tile_out_512[r0 * 8 + 2 * t + 1] = fmaf(dc[1], 1.f / 2048.f, dm[1]);
        tile_out_512[r1 * 8 + 2 * t]     = fmaf(dc[2], 1.f / 2048.f, dm[2]);
        tile_out_512[r1 * 8 + 2 * t + 1] = fmaf(dc[3], 1.f / 2048.f, dm[3]);
        __syncthreads();
        commit_fn(nt, tile_out_512);
        __syncthreads();
    }
}

// Isolated `__noinline__` Phase-2 legal-move policy epilogue so its bitboard temporaries never inflate Phase-1 loop registers!
__device__ __noinline__ float tc_policy_legal_epilogue_dev(
    const float *__restrict__ w,
    const TcMeta &meta,
    const float *s_ep, // scratch layout inside `work`: s_ep[8..14]=ctx, s_ep[104..119]=ctx_kin, s_ep[120..124]=quad, s_ep[128..192]=q_part, cf_sm at +320
    float pol_part,
    int sq,
    int orb,
    int q_sq
) {
    using L = CarbonLayout;
    const uint64_t own = meta.own, opp = meta.opp, us = meta.us, them = meta.them;
    if (!((us >> sq) & 1ULL)) {
        return pol_part;
    }
    const uint64_t emp_mask = ~(own | opp);
    constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t CORNERS = 0x8100000000000081ULL;
    const uint64_t mv = 1ULL << sq;
    uint64_t flips = 0ULL;
    float axes_cnt = 0.f;

    const int deltas[4] = {1, 7, 8, 9};
    const uint64_t lmasks[4] = {NH, NA, ~0ULL, NH};
    const uint64_t rmasks[4] = {NA, NH, ~0ULL, NA};
    #pragma unroll 1
    for (int d = 0; d < 4; ++d) {
        int dl = deltas[d];
        uint64_t lm = lmasks[d], rm = rmasks[d];
        uint64_t ll = ((mv & lm) << dl) & opp;
        #pragma unroll
        for (int s_i = 0; s_i < 5; ++s_i) ll |= ((ll & lm) << dl) & opp;
        uint64_t fl_l = (((ll & lm) << dl) & own) ? ll : 0ULL;

        uint64_t lr = ((mv & rm) >> dl) & opp;
        #pragma unroll
        for (int s_i = 0; s_i < 5; ++s_i) lr |= ((lr & rm) >> dl) & opp;
        uint64_t fl_r = (((lr & rm) >> dl) & own) ? lr : 0ULL;

        uint64_t fl_ax = fl_l | fl_r;
        flips |= fl_ax;
        if (fl_ax) axes_cnt += 1.f;
    }

    float q_pulled = 0.f;
    uint64_t fl_it = flips;
    while (fl_it) {
        int fsq = __ffsll(fl_it) - 1;
        q_pulled += s_ep[128 + fsq];
        fl_it &= fl_it - 1ULL;
    }

    uint64_t ca = opp ^ flips, cb = own | mv | flips;
    uint64_t emp_post = ~(ca | cb);
    uint64_t n_post = legal(ca, cb);
    uint64_t cor_pre = them & CORNERS, cor_post = n_post & CORNERS;

    float new_c = (cor_post & ~cor_pre) ? 1.f : 0.f;
    float pers_c = (cor_post & cor_pre) ? 1.f : 0.f;
    float wipe = (n_post == 0ULL) ? 1.f : 0.f;
    float log_mob = -log1pf(float(__popcll(n_post))) * 0.25f;

    uint64_t near_pre = near_dev(emp_mask);
    int front_pre = __popcll(own & near_pre) - __popcll(opp & near_pre);
    uint64_t near_post = near_dev(emp_post);
    int front_post = __popcll(cb & near_post) - __popcll(ca & near_post);
    float f_delta = -float(front_post - front_pre) * 0.125f;

    bool recap = false;
    #pragma unroll 1
    for (int d = 0; d < 4; ++d) {
        int dl = deltas[d];
        uint64_t lm = lmasks[d], rm = rmasks[d];
        uint64_t rl = mv;
        #pragma unroll
        for (int s_i = 0; s_i < 6; ++s_i) rl |= ((rl & lm) << dl) & cb;
        uint64_t bl = ((rl & lm) << dl) & ~cb;

        uint64_t rr = mv;
        #pragma unroll
        for (int s_i = 0; s_i < 6; ++s_i) rr |= ((rr & rm) >> dl) & cb;
        uint64_t br = ((rr & rm) >> dl) & ~cb;

        if (((bl & ca) && (br & emp_post)) || ((bl & emp_post) && (br & ca))) {
            recap = true;
            break;
        }
    }

    uint64_t st_post = exact_stability_dev(cb, ca, meta.st_a);
    float s_gain = float(__popcll(st_post) - __popcll(meta.st_a)) * 0.25f;

    float kin[9] = {
        float(__popcll(flips)) * 0.125f, axes_cnt * 0.25f,
        new_c, pers_c, wipe, log_mob, f_delta, recap ? 1.f : 0.f, s_gain
    };
    const float *wk = w + L::KIN + orb * 9;
    float kin_dot = 0.f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        kin_dot = fmaf(kin[k], wk[k] + s_ep[104 + k], kin_dot);
    }

    uint64_t m_post = legal(cb, ca);
    float own_l_mob = log1pf(float(__popcll(m_post))) * 0.25f;
    uint64_t open_xc_p = near_dev(emp_post & CORNERS) & (~CORNERS);
    uint64_t n_safe = n_post & (~open_xc_p);
    float opp_s_mob = -log1pf(float(__popcll(n_safe))) * 0.25f;
    float forced_xc = (n_post != 0ULL && n_safe == 0ULL) ? 1.f : 0.f;
    uint64_t wdg_opp_pre = edge_wedge_dev(them, own);
    uint64_t wdg_post = edge_wedge_dev(n_post, cb);
    float new_wdg = (wdg_post & (~wdg_opp_pre)) ? 1.f : 0.f;
    float pass_only = (n_post == 0ULL && m_post != 0ULL) ? 1.f : 0.f;
    float term_sc = 0.f;
    if (n_post == 0ULL && m_post == 0ULL) {
        int oc = __popcll(cb), ac = __popcll(ca), ec = 64 - oc - ac;
        int fs = (oc > ac) ? ((oc + ec) - ac) : ((ac > oc) ? (oc - (ac + ec)) : 0);
        term_sc = tanhf(float(fs) * 0.25f);
    }
    float kin12[6] = {own_l_mob, opp_s_mob, forced_xc, new_wdg, pass_only, term_sc};
    const float *wk12 = w + L::KIN_R12 + orb * 6;
    float kin12_dot = 0.f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        kin12_dot = fmaf(kin12[k], wk12[k] + s_ep[113 + k], kin12_dot);
    }

    const float *cf_sm = s_ep + 320;
    uint64_t cf_masks[4] = {
        n_post & (~them), them & (~n_post), m_post & (~us), (us & (~mv)) & (~m_post)
    };
    float cf_sum = 0.f;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        uint64_t it = cf_masks[j];
        const float *fj = cf_sm + j * 64;
        float s_j = 0.f;
        while (it) {
            int x = __ffsll(it) - 1;
            s_j += fj[x];
            it &= it - 1ULL;
        }
        cf_sum += s_j;
    }
    float cf_acc = 0.25f * cf_sum;
    if (n_post != 0ULL) {
        const float *f4 = cf_sm + 4 * 64;
        float mx = -1e30f;
        uint64_t it1 = n_post;
        while (it1) {
            int x = __ffsll(it1) - 1;
            mx = fmaxf(mx, f4[x]);
            it1 &= it1 - 1ULL;
        }
        float se = 0.f;
        uint64_t it2 = n_post;
        while (it2) {
            int x = __ffsll(it2) - 1;
            se += expf(f4[x] - mx);
            it2 &= it2 - 1ULL;
        }
        cf_acc -= mx + logf(se / float(__popcll(n_post)));
    }
    return pol_part + q_pulled + kin_dot + kin12_dot + cf_acc + s_ep[120 + q_sq];
}

template<bool USE_CRBN_V10, bool WRITE_MARGIN>
__device__ __forceinline__ void carbon_tc_eval_board_dev(
    const float *__restrict__ w,
    const uint4 *__restrict__ w_tc,
    int loops,
    uint64_t own,
    uint64_t opp,
    float *out,
    TcSmem &sm,
    float *d_margin_out = nullptr
) {
    using L = CarbonLayout;
    using TL = TcSlabLayout;
    constexpr int H = 22, D = 44;
    const int tid = int(threadIdx.x);
    const int g = tid >> 6, sq = tid & 63;

    const uint64_t occ = own | opp;
    const uint64_t emp_mask = ~occ;
    const uint64_t us = legal(own, opp), them = legal(opp, own);
    const int tot_emp_i = __popcll(emp_mask);
    const float tot_emp = float(tot_emp_i);
    const float e_frac = tot_emp * (1.f / 64.f);
    const float p_end = 8.f / (8.f + tot_emp);
    const float par_s = (tot_emp_i & 1) ? 1.f : -1.f;

    // -------------------------------------------------------------------------
    // Phase 0: Exact Layer-0 Bitboards + Green + Ozaki Tensor-Core ODD/EVEN/PHI
    // -------------------------------------------------------------------------
    float *wf = reinterpret_cast<float *>(sm.work);
    float *s_green = wf;                // [0 .. 320)
    float *b_odd = wf + 320;            // [320 .. 1024)
    uint32_t *cg32 = sm.work + 1024;    // [1024 .. 1028)
    uint32_t *podd32 = sm.work + 1028;  // [1028 .. 1030)
    float *b_even = wf + 4848;          // [4848 .. 5872) — kept safe above ODD GEMM!

    if (tid == 0) {
        sm.meta.own = own;
        sm.meta.opp = opp;
        sm.meta.us = us;
        sm.meta.them = them;
        sm.meta.st_a = exact_stability_dev(own, opp, 0ULL);
    } else if (tid == 1) {
        sm.meta.st_b = exact_stability_dev(opp, own, 0ULL);
    } else if (tid == 2) {
        uint64_t fh, fv, f7, f9;
        full_lines_dev(occ, fh, fv, f7, f9);
        sm.meta.fh = fh;
        sm.meta.fv = fv;
        sm.meta.f7 = f7;
        sm.meta.f9 = f9;
    }

    if (g == 0) {
        float p_odd = 0.f, p_small = 0.f;
        unsigned is_odd_rep = 0u, is_podd_sq = 0u;
        if ((emp_mask >> sq) & 1ULL) {
            uint64_t comp = 1ULL << sq;
            #pragma unroll 1
            while (true) {
                uint64_t nxt = near_dev(comp) & emp_mask;
                if (nxt == comp) break;
                comp = nxt;
            }
            int sz = __popcll(comp);
            is_podd_sq = unsigned(sz & 1);
            p_odd = float(is_podd_sq);
            p_small = 1.f / float(1 + sz);
            if ((sz & 1) && ((comp & (~comp + 1ULL)) == (1ULL << sq))) {
                is_odd_rep = 1u;
            }
        }
        b_even[14 * 64 + sq] = p_odd;
        b_even[15 * 64 + sq] = p_small;
        unsigned mask_rep = __ballot_sync(0xffffffffu, is_odd_rep != 0u);
        unsigned mask_podd = __ballot_sync(0xffffffffu, is_podd_sq != 0u);
        if ((sq & 31) == 0) {
            sm.meta.odd_pockets_warp[sq >> 5] = __popc(mask_rep);
            podd32[sq >> 5] = mask_podd;
        }
    }
    __syncthreads();

    if (tid == 0) {
        sm.meta.pocket_odd_bb = uint64_t(podd32[0]) | (uint64_t(podd32[1]) << 32);
    }
    const uint64_t st_a = sm.meta.st_a, st_b = sm.meta.st_b;
    const uint64_t fh = sm.meta.fh, fv = sm.meta.fv, f7 = sm.meta.f7, f9 = sm.meta.f9;

    if (g == 1) {
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            float ro = 0.f, re = 0.f, po = 0.f, pe = 0.f;
            #pragma unroll
            for (int axis = 0; axis < 2; ++axis) {
                int dy = (grp || !axis) ? 1 : 0, dx = grp ? (axis ? -1 : 1) : axis;
                float la, lb, ra, rb;
                exc_run_pair_dev(own, opp, sq, dy, dx, la, lb);
                exc_run_pair_dev(own, opp, sq, -dy, -dx, ra, rb);
                ro += 0.125f * ((la + ra) - (lb + rb));
                re += 0.125f * ((la + ra) + (lb + rb));
                po += 0.125f * ((la * ra) - (lb * rb));
                pe += 0.125f * ((la * ra) + (lb * rb));
            }
            b_odd[(3 + grp) * 64 + sq] = ro;
            b_odd[(5 + grp) * 64 + sq] = po;
            b_even[(6 + grp) * 64 + sq] = re;
            b_even[(8 + grp) * 64 + sq] = pe;
        }
    } else {
        float a = float((own >> sq) & 1ULL), c = float((opp >> sq) & 1ULL);
        float u = float((us >> sq) & 1ULL), v = float((them >> sq) & 1ULL);
        float sa = float((st_a >> sq) & 1ULL), sb = float((st_b >> sq) & 1ULL);
        float d_odd = a - c, m_odd = u - v, s_odd = sa - sb;
        float emp_f = 1.f - a - c, m_sum = u + v;

        s_green[0 * 64 + sq] = d_odd;
        s_green[1 * 64 + sq] = s_odd;
        s_green[2 * 64 + sq] = m_odd;
        s_green[3 * 64 + sq] = emp_f;
        s_green[4 * 64 + sq] = m_sum;

        b_odd[0 * 64 + sq] = d_odd;
        b_odd[1 * 64 + sq] = m_odd;
        b_odd[2 * 64 + sq] = s_odd;

        b_even[0 * 64 + sq] = emp_f;
        b_even[1 * 64 + sq] = m_sum;
        b_even[2 * 64 + sq] = u * v;
        b_even[3 * 64 + sq] = sa + sb;
        b_even[4 * 64 + sq] = e_frac;
        b_even[5 * 64 + sq] = par_s * p_end;
        b_even[10 * 64 + sq] = 0.5f * (float((fh >> sq) & 1ULL) + float((fv >> sq) & 1ULL));
        b_even[11 * 64 + sq] = 0.5f * (float((f7 >> sq) & 1ULL) + float((f9 >> sq) & 1ULL));
    }
    __syncthreads();

    // Coalesced column-major Green + 3-ray corner-give ballot
    if (g == 0) {
        float go0 = 0.f, go1 = 0.f, go2 = 0.f, go3 = 0.f;
        #pragma unroll 4
        for (int t = 0; t < 64; ++t) {
            float w1 = w[L::G1 + t * 64 + sq], w2 = w[L::G2 + t * 64 + sq];
            float d_t = s_green[0 * 64 + t];
            go0 = fmaf(w1, d_t, go0);
            go1 = fmaf(w2, d_t, go1);
            go2 = fmaf(w1, s_green[1 * 64 + t], go2);
            go3 = fmaf(w2, s_green[2 * 64 + t], go3);
        }
        b_odd[7 * 64 + sq] = go0;
        b_odd[8 * 64 + sq] = go1;
        b_odd[9 * 64 + sq] = go2;
        b_odd[10 * 64 + sq] = go3;
    } else {
        float ge0 = 0.f, ge1 = 0.f;
        #pragma unroll 4
        for (int t = 0; t < 64; ++t) {
            float w1 = w[L::G1 + t * 64 + sq], w2 = w[L::G2 + t * 64 + sq];
            ge0 = fmaf(w1, s_green[3 * 64 + t], ge0);
            ge1 = fmaf(w2, s_green[4 * 64 + t], ge1);
        }
        b_even[12 * 64 + sq] = ge0;
        b_even[13 * 64 + sq] = ge1;
    }
    {
        constexpr uint64_t CORNERS = 0x8100000000000081ULL;
        uint64_t mover = g ? opp : own;
        uint64_t other = g ? own : opp;
        uint64_t leg_m = g ? them : us;
        uint64_t leg_o_now = g ? us : them;
        uint64_t mv = 1ULL << sq;
        uint64_t cand_c = emp_mask & CORNERS & (~leg_o_now) & (~mv);
        unsigned gives_c = 0u;
        if (((leg_m >> sq) & 1ULL) && cand_c) {
            uint64_t fl = flips_only_dev(mover, other, mv);
            gives_c = corner_newly_legal_3rays_dev(cand_c, other ^ fl, mover | mv | fl);
        }
        unsigned m32 = __ballot_sync(0xffffffffu, gives_c != 0u);
        if ((sq & 31) == 0) {
            cg32[tid >> 5] = m32;
        }
    }
    __syncthreads();

    const uint64_t cg_own = uint64_t(cg32[0]) | (uint64_t(cg32[1]) << 32);
    const uint64_t cg_opp = uint64_t(cg32[2]) | (uint64_t(cg32[3]) << 32);
    if (tid == 0) {
        sm.meta.cg_own = cg_own;
        sm.meta.cg_opp = cg_opp;
    }

    const int orb = d4_orbit_dev(sq);
    float psi[H], mem_slow[H], src_reg[H], phi_reg[H];

    // 0.2 Tensor-Core `ODD | TACT_ODD` (`[64, 16] x [16, 48]`, `S = 12`)
    {
        float odd_row[16];
        if (g == 0) {
            uint64_t pot_opp = emp_mask & near_dev(opp);
            uint64_t pot_own = emp_mask & near_dev(own);
            uint64_t wdg_own = edge_wedge_dev(us, opp);
            uint64_t wdg_opp = edge_wedge_dev(them, own);
            #pragma unroll
            for (int k = 0; k < 11; ++k) odd_row[k] = b_odd[k * 64 + sq];
            odd_row[11] = float((pot_opp >> sq) & 1ULL) - float((pot_own >> sq) & 1ULL);
            odd_row[12] = float((wdg_own >> sq) & 1ULL) - float((wdg_opp >> sq) & 1ULL);
            odd_row[13] = float((cg_opp >> sq) & 1ULL) - float((cg_own >> sq) & 1ULL);
            odd_row[14] = 0.f;
            odd_row[15] = 0.f;
        }
        __syncthreads(); // `b_odd` dead; `b_even` safe at `wf + 4848`!
        uint32_t *sm_hi = sm.work;        // [0 .. 768)
        uint32_t *sm_lo = sm.work + 768;  // [768 .. 1536)
        float *out_o = wf + 1536;         // [1536 .. 4608) <= 4848!
        if (g == 0) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t hi, lo;
                tc_split_ozaki2(odd_row[2 * p], odd_row[2 * p + 1], hi, lo);
                sm_hi[sq * 12 + p] = hi;
                sm_lo[sq * 12 + p] = lo;
            }
        }
        __syncthreads();
        tc_gemm_64xN_w<48, 16>(sm_hi, sm_lo, w_tc + TL::ODD, out_o, tid);
        __syncthreads();
        if (g == 0) {
            #pragma unroll
            for (int j = 0; j < H; ++j) {
                psi[j] = out_o[sq * 48 + j];
                src_reg[j] = out_o[sq * 48 + 24 + j];
            }
        }
    }

    // 0.3 Tensor-Core `EVEN | TACT_EVEN` and `PHI | TACT_PHI` (`[64, 32] x [32, 48]`, `S = 20`)
    {
        float even_row[20];
        if (g == 1) {
            uint64_t pot_opp = emp_mask & near_dev(opp);
            uint64_t pot_own = emp_mask & near_dev(own);
            uint64_t wdg_own = edge_wedge_dev(us, opp);
            uint64_t wdg_opp = edge_wedge_dev(them, own);
            #pragma unroll
            for (int k = 0; k < 16; ++k) even_row[k] = b_even[k * 64 + sq];
            even_row[16] = 0.5f * (float((pot_opp >> sq) & 1ULL) + float((pot_own >> sq) & 1ULL));
            even_row[17] = float((wdg_own >> sq) & 1ULL) + float((wdg_opp >> sq) & 1ULL);
            even_row[18] = float((cg_opp >> sq) & 1ULL) + float((cg_own >> sq) & 1ULL);
            even_row[19] = 0.f;
        }
        __syncthreads(); // `b_even` dead; full `5872`-word workspace free!
        uint32_t *sm_hi = sm.work;         // [0 .. 1280)
        uint32_t *sm_lo = sm.work + 1280;  // [1280 .. 2560)
        float *out_e = wf + 2560;          // [2560 .. 5632)
        if (g == 1) {
            #pragma unroll
            for (int p = 0; p < 10; ++p) {
                uint32_t hi, lo;
                tc_split_ozaki2(even_row[2 * p], even_row[2 * p + 1], hi, lo);
                sm_hi[sq * 20 + p] = hi;
                sm_lo[sq * 20 + p] = lo;
            }
            #pragma unroll
            for (int p = 10; p < 16; ++p) {
                sm_hi[sq * 20 + p] = 0u;
                sm_lo[sq * 20 + p] = 0u;
            }
        }
        __syncthreads();
        tc_gemm_64xN_w<48, 32>(sm_hi, sm_lo, w_tc + TL::EVEN, out_e, tid);
        __syncthreads();
        if (g == 1) {
            #pragma unroll
            for (int j = 0; j < H; ++j) {
                psi[j] = out_e[sq * 48 + j] + w[L::BEVEN + orb * D + j];
                src_reg[j] = out_e[sq * 48 + 24 + j] + w[L::BEVEN + orb * D + H + j];
            }
        }
        __syncthreads();
        // Reuse packed `sm_hi / sm_lo` (`EVEN | TACT_EVEN`) for `PHI | TACT_PHI`!
        tc_gemm_64xN_w<48, 32>(sm_hi, sm_lo, w_tc + TL::PHI, out_e, tid);
        __syncthreads();
        const int phi_col_off = g * 24;
        const int bphi_off = L::BPHI + orb * D + g * H;
        #pragma unroll
        for (int j = 0; j < H; ++j) {
            phi_reg[j] = out_e[sq * 48 + phi_col_off + j] + w[bphi_off + j];
            mem_slow[j] = psi[j];
        }
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Phase 1: K-Step Tensor-Core PDE Loop (Zero `f[]` Bounce + Single-Pass Bra-Ket)
    // -------------------------------------------------------------------------
    const int q_sq = sq_quad_dev(sq);
    #pragma unroll 1
    for (int step = 0; step < loops; ++step) {
        if (step == 2) {
            #pragma unroll
            for (int j = 0; j < H; ++j) wf[(g * H + j) * 64 + sq] = psi[j];
            __syncthreads();
            if (tid < D) {
                float q_in[4], q_out[4], q_adj[4], e_quad[4];
                pool_quads_ch_dev(wf + tid * 64, q_in, q_out, q_adj, e_quad);
                float g0 = w[L::GREG + 0 * D + tid], g1 = w[L::GREG + 1 * D + tid];
                float g2 = w[L::GREG + 2 * D + tid], g3 = w[L::GREG + 3 * D + tid];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    wf[2816 + q * D + tid] = q_in[q] * g0 + q_out[q] * g1 + q_adj[q] * g2 + e_quad[q] * g3;
                }
            }
            __syncthreads();
            if (tid < D) {
                int p = tid / H, j_out = tid % H;
                const float *w_blk = w + L::WREG + p * H * H;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float *rc = wf + 2816 + q * D + p * H;
                    float acc = 0.f;
                    #pragma unroll
                    for (int k = 0; k < H; ++k) acc = fmaf(rc[k], w_blk[k * H + j_out], acc);
                    sm.meta.reg_inj[q * D + tid] = acc;
                }
            }
            __syncthreads();
        }

        const int stg_off = TL::STG0 + (step >= 2 ? TL::STG_STRIDE : 0);

        // 1.1a Tensor-Core `UO` (`[64, 32] x [32, 16]`)
        float a_ray[8], b_ray[8], x_ray[8], y_ray[8];
        {
            uint32_t *sm_hi = sm.work;
            uint32_t *sm_lo = sm.work + 1280;
            float *out_uo = wf + 2560; // [2560 .. 3584)
            if (g == 0) {
                float o0 = float((sm.meta.own >> sq) & 1ULL) - float((sm.meta.opp >> sq) & 1ULL);
                float o1 = float((sm.meta.us >> sq) & 1ULL) - float((sm.meta.them >> sq) & 1ULL);
                float o2 = float((sm.meta.st_a >> sq) & 1ULL) - float((sm.meta.st_b >> sq) & 1ULL);
                float row[26];
                row[0] = o0; row[1] = o1; row[2] = o2;
                #pragma unroll
                for (int j = 0; j < H; ++j) row[3 + j] = psi[j];
                row[25] = 0.f;
                #pragma unroll
                for (int p = 0; p < 13; ++p) {
                    uint32_t hi, lo;
                    tc_split_ozaki2(row[2 * p], row[2 * p + 1], hi, lo);
                    sm_hi[sq * 20 + p] = hi;
                    sm_lo[sq * 20 + p] = lo;
                }
                #pragma unroll
                for (int p = 13; p < 16; ++p) {
                    sm_hi[sq * 20 + p] = 0u;
                    sm_lo[sq * 20 + p] = 0u;
                }
            }
            __syncthreads();
            tc_gemm_64xN_w<16, 32>(sm_hi, sm_lo, w_tc + stg_off + TL::STG_UO, out_uo, tid);
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 8; ++r) a_ray[r] = out_uo[sq * 16 + g * 8 + r];
            __syncthreads();

            // 1.1b Tensor-Core `UE | GATE` (`[64, 32] x [32, 48]`)
            float *out_eg = wf + 2560; // [2560 .. 5632)
            if (g == 1) {
                uint64_t ow = sm.meta.own, op = sm.meta.opp, u_m = sm.meta.us, t_m = sm.meta.them;
                float u_f = float((u_m >> sq) & 1ULL), v_f = float((t_m >> sq) & 1ULL);
                float sa_f = float((sm.meta.st_a >> sq) & 1ULL), sb_f = float((sm.meta.st_b >> sq) & 1ULL);
                float row[28];
                row[0] = 1.f - float((ow >> sq) & 1ULL) - float((op >> sq) & 1ULL);
                row[1] = u_f + v_f;
                row[2] = u_f * v_f;
                row[3] = sa_f + sb_f;
                row[4] = e_frac;
                row[5] = float((sm.meta.pocket_odd_bb >> sq) & 1ULL);
                #pragma unroll
                for (int j = 0; j < H; ++j) row[6 + j] = psi[j];
                #pragma unroll
                for (int p = 0; p < 14; ++p) {
                    uint32_t hi, lo;
                    tc_split_ozaki2(row[2 * p], row[2 * p + 1], hi, lo);
                    sm_hi[sq * 20 + p] = hi;
                    sm_lo[sq * 20 + p] = lo;
                }
                #pragma unroll
                for (int p = 14; p < 16; ++p) {
                    sm_hi[sq * 20 + p] = 0u;
                    sm_lo[sq * 20 + p] = 0u;
                }
            }
            __syncthreads();
            tc_gemm_64xN_w<48, 32>(sm_hi, sm_lo, w_tc + stg_off + TL::STG_UE_GT, out_eg, tid);
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                b_ray[r] = out_eg[sq * 48 + g * 8 + r];
                x_ray[r] = out_eg[sq * 48 + 16 + g * 16 + r];
                y_ray[r] = out_eg[sq * 48 + 16 + g * 16 + 8 + r];
            }
            __syncthreads();
        }

        // 1.1c Two `C=4` Scan + Direct Ozaki `RO`/`RE` Readout Tiles (ZERO `f[]` SMEM bounce!)
        float ray[H];
        #pragma unroll
        for (int j = 0; j < H; ++j) ray[j] = 0.f;

        #pragma unroll 1
        for (int tl = 0; tl < 2; ++tl) {
            const int ch0 = 4 * tl;
            float *field_g = wf + g * (4 * 4 * 64); // [0 .. 2048)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xv = 1.f / (1.f + expf(-x_ray[ch0 + j]));
                float yv = 1.f / (1.f + expf(-y_ray[ch0 + j]));
                field_g[j * 64 + sq] = tanhf(a_ray[ch0 + j]) * xv;
                field_g[(4 + j) * 64 + sq] = tanhf(b_ray[ch0 + j]) * yv;
                field_g[(8 + j) * 64 + sq] = 1.f - xv;
                field_g[(12 + j) * 64 + sq] = 1.f - yv;
            }
            __syncthreads();

            float taps[5][4]{}, o0[4]{}, e0[4]{}, f_loc[4]{}, s_loc[4]{}, p_loc[4]{};
            #pragma unroll
            for (int axis = 0; axis < 2; ++axis) {
                int dy = (g || !axis) ? 1 : 0, dx = g ? (axis ? -1 : 1) : axis;
                float l[8]{}, r[8]{};
                carbon_scan_unrolled<4>(field_g, sq, dy, dx, l);
                carbon_scan_unrolled<4>(field_g, sq, -dy, -dx, r);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float lo = l[j], le = l[4 + j], ro = r[j], re = r[4 + j];
                    taps[0][j] += lo + ro;
                    taps[1][j] += lo * re + ro * le;
                    taps[2][j] += le + re;
                    taps[3][j] += le * re;
                    taps[4][j] += lo * ro;
                    float aa = tanhf(lo + ro), bb = tanhf(le + re);
                    if (!axis) {
                        o0[j] = aa;
                        e0[j] = bb;
                    } else {
                        f_loc[j] = o0[j] * bb + aa * e0[j];
                        p_loc[j] = e0[j] * bb;
                        s_loc[j] = o0[j] + aa;
                    }
                }
            }
            __syncthreads(); // `field_g` dead; exchange ONLY `S0', P0', S1', P1'` (`1,024` floats at `wf[0..1024)`)!
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[(g * 8 + j) * 64 + sq] = s_loc[j];
                wf[(g * 8 + 4 + j) * 64 + sq] = p_loc[j];
            }
            __syncthreads();

            float s_other[4], p_other[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_other[j] = wf[((1 - g) * 8 + j) * 64 + sq];
                p_other[j] = wf[((1 - g) * 8 + 4 + j) * 64 + sq];
            }
            __syncthreads();

            // Stage `RO` `[64, 32]` (`S = 20`: `sm.work[0..1280)` hi, `sm.work[1280..2560)` lo, `wf[2560..4096)` out)
            {
                uint32_t *ro_hi = sm.work;
                uint32_t *ro_lo = sm.work + 1280;
                float *ro_out = wf + 2560;
                if (g == 0) {
                    float c16[16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        c16[0 + j] = 0.5f * taps[0][j];
                        c16[4 + j] = 0.5f * taps[1][j];
                        c16[8 + j] = f_loc[j];
                        c16[12 + j] = s_loc[j] * p_other[j] + s_other[j] * p_loc[j];
                    }
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t hi, lo;
                        tc_split_ozaki2(c16[2 * p], c16[2 * p + 1], hi, lo);
                        ro_hi[sq * 20 + p] = hi;
                        ro_lo[sq * 20 + p] = lo;
                    }
                } else {
                    float c16[16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        c16[0 + j] = 0.5f * taps[0][j];
                        c16[4 + j] = 0.5f * taps[1][j];
                        c16[8 + j] = f_loc[j];
                        c16[12 + j] = 0.f;
                    }
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t hi, lo;
                        tc_split_ozaki2(c16[2 * p], c16[2 * p + 1], hi, lo);
                        ro_hi[sq * 20 + 8 + p] = hi;
                        ro_lo[sq * 20 + 8 + p] = lo;
                    }
                }
                __syncthreads();
                const int w_ro_off = stg_off + (tl == 0 ? TL::STG_RO0 : TL::STG_RO1);
                tc_gemm_64xN_w<24, 32>(ro_hi, ro_lo, w_tc + w_ro_off, ro_out, tid);
                __syncthreads();
                if (g == 0) {
                    #pragma unroll
                    for (int j = 0; j < H; ++j) ray[j] += ro_out[sq * 24 + j];
                }
                __syncthreads();
            }

            // Stage `RE` `[64, 48]` (`S = 28`: `sm.work[0..1792)` hi, `sm.work[1792..3584)` lo, `wf[3584..5120)` out)
            {
                uint32_t *re_hi = sm.work;
                uint32_t *re_lo = sm.work + 1792;
                float *re_out = wf + 3584;
                if (g == 0) {
                    float c16[16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        c16[0 + j] = 0.5f * taps[2][j];
                        c16[4 + j] = 0.5f * taps[3][j];
                        c16[8 + j] = 0.5f * taps[4][j];
                        c16[12 + j] = p_loc[j];
                    }
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t hi, lo;
                        tc_split_ozaki2(c16[2 * p], c16[2 * p + 1], hi, lo);
                        re_hi[sq * 28 + p] = hi;
                        re_lo[sq * 28 + p] = lo;
                    }
                } else {
                    float c20[20];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        c20[0 + j] = 0.5f * taps[2][j];
                        c20[4 + j] = 0.5f * taps[3][j];
                        c20[8 + j] = 0.5f * taps[4][j];
                        c20[12 + j] = p_loc[j];
                        c20[16 + j] = p_loc[j] * p_other[j];
                    }
                    #pragma unroll
                    for (int p = 0; p < 10; ++p) {
                        uint32_t hi, lo;
                        tc_split_ozaki2(c20[2 * p], c20[2 * p + 1], hi, lo);
                        re_hi[sq * 28 + 8 + p] = hi;
                        re_lo[sq * 28 + 8 + p] = lo;
                    }
                    #pragma unroll
                    for (int p = 18; p < 24; ++p) {
                        re_hi[sq * 28 + p] = 0u;
                        re_lo[sq * 28 + p] = 0u;
                    }
                }
                __syncthreads();
                const int w_re_off = stg_off + (tl == 0 ? TL::STG_RE0 : TL::STG_RE1);
                tc_gemm_64xN_w<24, 48>(re_hi, re_lo, w_tc + w_re_off, re_out, tid);
                __syncthreads();
                if (g == 1) {
                    #pragma unroll
                    for (int j = 0; j < H; ++j) ray[j] += re_out[sq * 24 + j];
                }
                __syncthreads();
            }
        }

        // 1.2 Single-Pass Tensor-Core Bra-Ket (`VK`, `M = (K^T @ V) / 64`, `T = P @ M`) + Jeffreys Update
        {
            // `K^T` (`44` rows x `S=36`): `kt_hi` at `[0..1584)`, `kt_lo` at `[1584..3168)`.
            uint32_t *kt_hi = sm.work;
            uint32_t *kt_lo = sm.work + 1584;
            uint32_t *p_tmp_hi = sm.work + 3168; // [3168 .. 4448) (`1,280`w)
            uint32_t *p_tmp_lo = sm.work + 4448; // [4448 .. 5728) (`1,280`w)

            // Pack `P_0 [64, 32]` -> `K_0` into `K^T[0..21]`
            if (g == 0) {
                #pragma unroll
                for (int p = 0; p < 11; ++p) {
                    uint32_t hi, lo;
                    tc_split_ozaki2(psi[2 * p], psi[2 * p + 1], hi, lo);
                    p_tmp_hi[sq * 20 + p] = hi;
                    p_tmp_lo[sq * 20 + p] = lo;
                }
                #pragma unroll
                for (int p = 11; p < 16; ++p) {
                    p_tmp_hi[sq * 20 + p] = 0u;
                    p_tmp_lo[sq * 20 + p] = 0u;
                }
            }
            __syncthreads();
            tc_vk_project_transpose_22x64(p_tmp_hi, p_tmp_lo, w_tc + TL::WK0, kt_hi, kt_lo, tid);
            __syncthreads();

            // Pack `P_1 [64, 32]` -> `K_1` into `K^T[22..43]`, then immediately `V_1` into `vt` (`[3168..4752)`)!
            if (g == 1) {
                #pragma unroll
                for (int p = 0; p < 11; ++p) {
                    uint32_t hi, lo;
                    tc_split_ozaki2(psi[2 * p], psi[2 * p + 1], hi, lo);
                    p_tmp_hi[sq * 20 + p] = hi;
                    p_tmp_lo[sq * 20 + p] = lo;
                }
                #pragma unroll
                for (int p = 11; p < 16; ++p) {
                    p_tmp_hi[sq * 20 + p] = 0u;
                    p_tmp_lo[sq * 20 + p] = 0u;
                }
            }
            __syncthreads();
            tc_vk_project_transpose_22x64(p_tmp_hi, p_tmp_lo, w_tc + TL::WK1, kt_hi + 22 * 36, kt_lo + 22 * 36, tid);
            __syncthreads();

            // `V_1` into temp `[4816..5872)`? No: compute `V_1` into registers (12 floats) then store into `vt [3168..4752)`!
            // Even cleaner: write `V_1` via `tc_vk_project_transpose_22x64` into `[0..1584)`? No, `kt` is at `[0..3168)`!
            // Look: `p_tmp` is `[3168..5728)` (`2,560`w). If `tc_vk_project_transpose_22x64` reads `p_tmp` FIRST inside each `nt`
            // No, `nt=0` writes `vt` while `nt=1` still reads `p_tmp`!
            // Instead, hold `v1_tiles[3][4]` (`12` floats) across the 3 `nt` iterations (zero `p_tmp` clobber!), `__syncthreads()`, then write `vt` at `[3168..4752)`!
            uint32_t *vt_hi = sm.work + 3168; // [3168 .. 3960) (`792`w)
            uint32_t *vt_lo = sm.work + 3960; // [3960 .. 4752) (`792`w)
            float *m_right_f32 = wf + 4816;   // [4816 .. 5872) (`1,056` floats = `48 * 22`)
            {
                const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
                const int r0 = 16 * warp + gid, r1 = r0 + 8;
                const int sq_p0 = r0 >> 1, sq_p1 = r1 >> 1;
                float v_hold[3][4];
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    float dm[4] = {0.f, 0.f, 0.f, 0.f}, dc[4] = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        const int c0 = 8 * kt + t, c1 = c0 + 4;
                        uint32_t ahi[4] = {p_tmp_hi[r0 * 20 + c0], p_tmp_hi[r1 * 20 + c0], p_tmp_hi[r0 * 20 + c1], p_tmp_hi[r1 * 20 + c1]};
                        uint32_t alo[4] = {p_tmp_lo[r0 * 20 + c0], p_tmp_lo[r1 * 20 + c0], p_tmp_lo[r0 * 20 + c1], p_tmp_lo[r1 * 20 + c1]};
                        uint4 bv = __ldg(w_tc + TL::WV1 + (nt * 2 + kt) * 32 + lane);
                        uint32_t bhi[2] = {bv.x, bv.y}, blo[2] = {bv.z, bv.w};
                        tc_mma_ozaki_step(dm, dc, ahi, alo, bhi, blo);
                    }
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) v_hold[nt][q] = fmaf(dc[q], 1.f / 2048.f, dm[q]);
                }
                __syncthreads(); // All warps done reading `p_tmp`!
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    float p0 = __shfl_xor_sync(0xffffffffu, v_hold[nt][0], 4);
                    float p1 = __shfl_xor_sync(0xffffffffu, v_hold[nt][1], 4);
                    float p2 = __shfl_xor_sync(0xffffffffu, v_hold[nt][2], 4);
                    float p3 = __shfl_xor_sync(0xffffffffu, v_hold[nt][3], 4);
                    if ((gid & 1) == 0) {
                        const int ch0 = 8 * nt + 2 * t, ch1 = ch0 + 1;
                        if (ch0 < 22) {
                            uint32_t hi, lo;
                            tc_split_ozaki2(v_hold[nt][0], p0, hi, lo); vt_hi[ch0 * 36 + sq_p0] = hi; vt_lo[ch0 * 36 + sq_p0] = lo;
                            tc_split_ozaki2(v_hold[nt][2], p2, hi, lo); vt_hi[ch0 * 36 + sq_p1] = hi; vt_lo[ch0 * 36 + sq_p1] = lo;
                        }
                        if (ch1 < 22) {
                            uint32_t hi, lo;
                            tc_split_ozaki2(v_hold[nt][1], p1, hi, lo); vt_hi[ch1 * 36 + sq_p0] = hi; vt_lo[ch1 * 36 + sq_p0] = lo;
                            tc_split_ozaki2(v_hold[nt][3], p3, hi, lo); vt_hi[ch1 * 36 + sq_p1] = hi; vt_lo[ch1 * 36 + sq_p1] = lo;
                        }
                    }
                }
                __syncthreads();
                tc_braket_m_half(kt_hi, kt_lo, vt_hi, vt_lo, m_right_f32, tid);
                __syncthreads();
            }

            // Now compute `V_0` using `p_low` at `[3168..4816)`? Wait: `m_right_f32` is at `[4816..5872)`!
            // `P_0` (`[64, 22]`, only `11` pairs + `4` skew = `S=15`? Wait: `S_WORDS = 20` is `64 * 20 = 1,280`w -> `1,280 * 2 = 2,560`w, `3168 + 2560 = 5728` overlaps `4816`!
            // Solution: `P_0` only has `22` active cols (`kt=0` has `16` cols -> `S=12`, `64*12 = 768`w; `kt=1` has `6` cols -> `S=12`, `768`w = `1,536`w? No: `16` cols per `kt`!).
            // Even simpler: stage `P_0` one `kt` at a time (`[64, 16]`, `S=12`, `2 * 768 = 1,536`w at `[3168 .. 4704)` <= `4816`!!)!
            {
                uint32_t *pk_hi = sm.work + 3168; // [3168 .. 3936) (`768`w)
                uint32_t *pk_lo = sm.work + 3936; // [3936 .. 4704) (`768`w <= 4816!)
                const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
                const int r0 = 16 * warp + gid, r1 = r0 + 8;
                const int sq_p0 = r0 >> 1, sq_p1 = r1 >> 1;
                float dm_v0[3][4]{}, dc_v0[3][4]{};

                #pragma unroll 1
                for (int kt = 0; kt < 2; ++kt) {
                    if (g == 0) {
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            int c0 = 16 * kt + 2 * p;
                            float x0 = (c0 < 22) ? psi[c0] : 0.f;
                            float x1 = (c0 + 1 < 22) ? psi[c0 + 1] : 0.f;
                            uint32_t hi, lo;
                            tc_split_ozaki2(x0, x1, hi, lo);
                            pk_hi[sq * 12 + p] = hi;
                            pk_lo[sq * 12 + p] = lo;
                        }
                    }
                    __syncthreads();
                    const int c0 = t, c1 = t + 4;
                    uint32_t ahi[4] = {pk_hi[r0 * 12 + c0], pk_hi[r1 * 12 + c0], pk_hi[r0 * 12 + c1], pk_hi[r1 * 12 + c1]};
                    uint32_t alo[4] = {pk_lo[r0 * 12 + c0], pk_lo[r1 * 12 + c0], pk_lo[r0 * 12 + c1], pk_lo[r1 * 12 + c1]};
                    #pragma unroll
                    for (int nt = 0; nt < 3; ++nt) {
                        uint4 bv = __ldg(w_tc + TL::WV0 + (nt * 2 + kt) * 32 + lane);
                        uint32_t bhi[2] = {bv.x, bv.y}, blo[2] = {bv.z, bv.w};
                        tc_mma_ozaki_step(dm_v0[nt], dc_v0[nt], ahi, alo, bhi, blo);
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    float v0 = fmaf(dc_v0[nt][0], 1.f / 2048.f, dm_v0[nt][0]);
                    float v1 = fmaf(dc_v0[nt][1], 1.f / 2048.f, dm_v0[nt][1]);
                    float v2 = fmaf(dc_v0[nt][2], 1.f / 2048.f, dm_v0[nt][2]);
                    float v3 = fmaf(dc_v0[nt][3], 1.f / 2048.f, dm_v0[nt][3]);
                    float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
                    float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
                    float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
                    float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
                    if ((gid & 1) == 0) {
                        const int ch0 = 8 * nt + 2 * t, ch1 = ch0 + 1;
                        if (ch0 < 22) {
                            uint32_t hi, lo;
                            tc_split_ozaki2(v0, p0, hi, lo); vt_hi[ch0 * 36 + sq_p0] = hi; vt_lo[ch0 * 36 + sq_p0] = lo;
                            tc_split_ozaki2(v2, p2, hi, lo); vt_hi[ch0 * 36 + sq_p1] = hi; vt_lo[ch0 * 36 + sq_p1] = lo;
                        }
                        if (ch1 < 22) {
                            uint32_t hi, lo;
                            tc_split_ozaki2(v1, p1, hi, lo); vt_hi[ch1 * 36 + sq_p0] = hi; vt_lo[ch1 * 36 + sq_p0] = lo;
                            tc_split_ozaki2(v3, p3, hi, lo); vt_hi[ch1 * 36 + sq_p1] = hi; vt_lo[ch1 * 36 + sq_p1] = lo;
                        }
                    }
                }
                __syncthreads();

                // Compute `M_left` (`9` tiles across 4 warps) into `ml_t[3][4]`, then `K^T` and `V_0^T` are DEAD!
                float ml_t[3][4]{};
                #pragma unroll 1
                for (int pass = 0; pass < 3; ++pass) {
                    int tile = warp + 4 * pass;
                    if (tile < 9) {
                        int mt = tile / 3, nt = tile % 3;
                        int pr0 = tc_kt_phys_row(16 * mt + gid), pr1 = tc_kt_phys_row(16 * mt + gid + 8);
                        int vn = 8 * nt + gid;
                        float dm[4] = {0.f, 0.f, 0.f, 0.f}, dc[4] = {0.f, 0.f, 0.f, 0.f};
                        #pragma unroll
                        for (int kt = 0; kt < 4; ++kt) {
                            int c0 = 8 * kt + t, c1 = c0 + 4;
                            uint32_t ahi[4] = {pr0 >= 0 ? kt_hi[pr0 * 36 + c0] : 0u, pr1 >= 0 ? kt_hi[pr1 * 36 + c0] : 0u, pr0 >= 0 ? kt_hi[pr0 * 36 + c1] : 0u, pr1 >= 0 ? kt_hi[pr1 * 36 + c1] : 0u};
                            uint32_t alo[4] = {pr0 >= 0 ? kt_lo[pr0 * 36 + c0] : 0u, pr1 >= 0 ? kt_lo[pr1 * 36 + c0] : 0u, pr0 >= 0 ? kt_lo[pr0 * 36 + c1] : 0u, pr1 >= 0 ? kt_lo[pr1 * 36 + c1] : 0u};
                            uint32_t bhi[2] = {vn < 22 ? vt_hi[vn * 36 + c0] : 0u, vn < 22 ? vt_hi[vn * 36 + c1] : 0u};
                            uint32_t blo[2] = {vn < 22 ? vt_lo[vn * 36 + c0] : 0u, vn < 22 ? vt_lo[vn * 36 + c1] : 0u};
                            tc_mma_ozaki_step(dm, dc, ahi, alo, bhi, blo);
                        }
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) ml_t[pass][q] = fmaf(dc[q], 1.f / 2048.f, dm[q]) * (1.f / 64.f);
                    }
                }
                __syncthreads(); // `kt` and `vt` are DEAD (`sm.work[0 .. 4816)` completely free, `m_right_f32` at `[4816 .. 5872)`)!

                // Pack full `P [64, 48]` (`S = 28`: `p_hi` at `[0..1792)`, `p_lo` at `[1792..3584)`) ONCE,
                // AND transpose-split `ml_t` into `mt_hi/lo` (`[3584..4816)`)!
                uint32_t *p48_hi = sm.work;
                uint32_t *p48_lo = sm.work + 1792;
                uint32_t *mt_hi = sm.work + 3584; // [3584 .. 4200) (`616`w)
                uint32_t *mt_lo = sm.work + 4200; // [4200 .. 4816) (`616`w)

                const int p_col_base = g * 12;
                #pragma unroll
                for (int p = 0; p < 11; ++p) {
                    uint32_t hi, lo;
                    tc_split_ozaki2(psi[2 * p], psi[2 * p + 1], hi, lo);
                    p48_hi[sq * 28 + p_col_base + p] = hi;
                    p48_lo[sq * 28 + p_col_base + p] = lo;
                }
                p48_hi[sq * 28 + p_col_base + 11] = 0u;
                p48_lo[sq * 28 + p_col_base + 11] = 0u;

                #pragma unroll
                for (int pass = 0; pass < 3; ++pass) {
                    float p0 = __shfl_xor_sync(0xffffffffu, ml_t[pass][0], 4);
                    float p1 = __shfl_xor_sync(0xffffffffu, ml_t[pass][1], 4);
                    float p2 = __shfl_xor_sync(0xffffffffu, ml_t[pass][2], 4);
                    float p3 = __shfl_xor_sync(0xffffffffu, ml_t[pass][3], 4);
                    int tile = warp + 4 * pass;
                    if (tile < 9 && (gid & 1) == 0) {
                        int mt = tile / 3, nt = tile % 3;
                        int mp0 = (16 * mt + gid) >> 1, mp1 = (16 * mt + gid + 8) >> 1;
                        int n0 = 8 * nt + 2 * t, n1 = n0 + 1;
                        if (n0 < 22) {
                            uint32_t hi, lo;
                            tc_split_ozaki2(ml_t[pass][0], p0, hi, lo); mt_hi[n0 * 28 + mp0] = hi; mt_lo[n0 * 28 + mp0] = lo;
                            tc_split_ozaki2(ml_t[pass][2], p2, hi, lo); mt_hi[n0 * 28 + mp1] = hi; mt_lo[n0 * 28 + mp1] = lo;
                        }
                        if (n1 < 22) {
                            uint32_t hi, lo;
                            tc_split_ozaki2(ml_t[pass][1], p1, hi, lo); mt_hi[n1 * 28 + mp0] = hi; mt_lo[n1 * 28 + mp0] = lo;
                            tc_split_ozaki2(ml_t[pass][3], p3, hi, lo); mt_hi[n1 * 28 + mp1] = hi; mt_lo[n1 * 28 + mp1] = lo;
                        }
                    }
                }
                __syncthreads();

                //Wait: `m_right_f32` is at `wf + 4816`, so read `m_right_f32` into `mr_pair` BEFORE overwriting `wf + 4816` with `tile_out_512`!
                // Even simpler: 128 threads x 5 pairs = 640 >= 22 * 24 = 528 pairs (`10` floats = `5` uint32_t pairs per thread)!
                uint32_t mr_hi_loc[5], mr_lo_loc[5];
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    int idx = tid + 128 * k;
                    if (idx < 22 * 24) {
                        int n = idx / 24, mp = idx % 24;
                        tc_split_ozaki2(m_right_f32[(2 * mp) * 22 + n], m_right_f32[(2 * mp + 1) * 22 + n], mr_hi_loc[k], mr_lo_loc[k]);
                    }
                }
                __syncthreads(); // `m_right_f32` at `wf + 4816` is now DEAD -> `wf + 4816` (`512` floats) is free for `tile_out_512`!

                const int jeff_base = (step >= 2) ? L::JEFF1 : L::JEFF;
                float *tile_out_512 = wf + 4816;

                // `T_0 = P @ M_left` -> updates `g == 0` (`psi` and `mem_slow`)!
                tc_pm_readout_64x22(p48_hi, p48_lo, mt_hi, mt_lo, tile_out_512, tid, [&](int nt, const float *tbuf) {
                    if (g == 0) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            int j = 8 * nt + c;
                            if (j < H) {
                                int ch_idx = j;
                                float prev = psi[j];
                                float rq = (step >= 2) ? sm.meta.reg_inj[q_sq * D + ch_idx] : 0.f;
                                float z = src_reg[j] + ray[j] + rq + phi_reg[j] * prev + tbuf[sq * 8 + c];
                                float target = z * rsqrtf(1.f + z * z);
                                float alpha = w[jeff_base + 0 * D + ch_idx];
                                float beta = w[jeff_base + 1 * D + ch_idx];
                                float gamma = w[jeff_base + 2 * D + ch_idx];
                                float p_new = (1.f - alpha - gamma) * prev + alpha * target + gamma * mem_slow[j];
                                mem_slow[j] = (1.f - beta) * mem_slow[j] + beta * p_new;
                                psi[j] = p_new;
                            }
                        }
                    }
                });

                // Publish pre-split `mr_hi_loc / mr_lo_loc` into `mt_hi / mt_lo` (`[3584..4816)`)!
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    int idx = tid + 128 * k;
                    if (idx < 22 * 24) {
                        int n = idx / 24, mp = idx % 24;
                        mt_hi[n * 28 + mp] = mr_hi_loc[k];
                        mt_lo[n * 28 + mp] = mr_lo_loc[k];
                    }
                }
                __syncthreads();

                // `T_1 = P @ M_right` -> updates `g == 1` (`psi` and `mem_slow`)!
                tc_pm_readout_64x22(p48_hi, p48_lo, mt_hi, mt_lo, tile_out_512, tid, [&](int nt, const float *tbuf) {
                    if (g == 1) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            int j = 8 * nt + c;
                            if (j < H) {
                                int ch_idx = H + j;
                                float prev = psi[j];
                                float rq = (step >= 2) ? sm.meta.reg_inj[q_sq * D + ch_idx] : 0.f;
                                float z = src_reg[j] + ray[j] + rq + phi_reg[j] * prev + tbuf[sq * 8 + c];
                                float target = z * rsqrtf(1.f + z * z);
                                float alpha = w[jeff_base + 0 * D + ch_idx];
                                float beta = w[jeff_base + 1 * D + ch_idx];
                                float gamma = w[jeff_base + 2 * D + ch_idx];
                                float p_new = (1.f - alpha - gamma) * prev + alpha * target + gamma * mem_slow[j];
                                mem_slow[j] = (1.f - beta) * mem_slow[j] + beta * p_new;
                                psi[j] = p_new;
                            }
                        }
                    }
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Exact FP32/FP64 Value + Bilinear Context + Counterfactual Policy
    // (`psi`, `mem_slow`, `src_reg`, `phi_reg` dead after staging `psi_sm`!)
    // -------------------------------------------------------------------------
    // Workspace map inside `wf[0 .. 5872)`:
    //   wf[0 .. 640):     epilogue scratch `s_ep` (`double[4]` at 0..8, `ctx[6]` at 8..14, `pol_w[44]` at 16..60,
    //                     `brk_w[44]` at 60..104, `ctx_kin[15]` at 104..119, `quad[4]` at 120..124, `q_part[64]` at 128..192,
    //                     `cf_sm[320]` at 320..640)
    //   wf[640 .. 860):   `w_cf[5 * 44]` (`220` floats)
    //   wf[1024 .. 3840): `psi_sm[44 * 64]` (`2,816` floats)
    float *s_ep = wf;
    float *w_cf = wf + 640;
    float *psi_sm = wf + 1024;

    #pragma unroll
    for (int j = 0; j < H; ++j) psi_sm[(g * H + j) * 64 + sq] = psi[j];
    __syncthreads();

    if (g == 0) {
        float val_sq = 0.f;
        #pragma unroll
        for (int j = 0; j < H; ++j) {
            val_sq = fmaf(psi_sm[j * 64 + sq], w[L::VAL + j], val_sq);
        }
        float v_sq_tot = val_sq * w[L::ORBG + orb];
        if constexpr (USE_CRBN_V10) {
            float orb_dot = 0.f, oe_dot = 0.f;
            const float *w_orb = w + L::W_WIN_ORB + orb * H;
            #pragma unroll
            for (int j = 0; j < H; ++j) {
                float o_j = psi_sm[j * 64 + sq];
                float e_j = psi_sm[(H + j) * 64 + sq];
                orb_dot = fmaf(o_j, w_orb[j], orb_dot);
                oe_dot = fmaf(o_j * e_j, w[L::W_WIN_OE + j], oe_dot);
            }
            v_sq_tot += orb_dot + oe_dot;
        }
        double v_lane = double(v_sq_tot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v_lane += __shfl_down_sync(0xffffffffu, v_lane, off);
        }
        if ((sq & 31) == 0) {
            reinterpret_cast<double *>(s_ep)[sq >> 5] = v_lane;
        }
    } else if constexpr (USE_CRBN_V10 && WRITE_MARGIN) {
        if (d_margin_out != nullptr) {
            float m_dot = 0.f, m_orb_dot = 0.f, m_oe_dot = 0.f;
            const float *w_morb = w + L::W_MAR_ORB + orb * H;
            #pragma unroll
            for (int j = 0; j < H; ++j) {
                float o_j = psi_sm[j * 64 + sq];
                float e_j = psi_sm[(H + j) * 64 + sq];
                m_dot = fmaf(o_j, w[L::W_MAR_COLD + j], m_dot);
                m_orb_dot = fmaf(o_j, w_morb[j], m_orb_dot);
                m_oe_dot = fmaf(o_j * e_j, w[L::W_MAR_OE + j], m_oe_dot);
            }
            double m_lane = double(m_dot * w[L::ORBG + orb] + m_orb_dot + m_oe_dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m_lane += __shfl_down_sync(0xffffffffu, m_lane, off);
            }
            if ((sq & 31) == 0) {
                reinterpret_cast<double *>(s_ep)[2 + (sq >> 5)] = m_lane;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        double v_cold = reinterpret_cast<double *>(s_ep)[0] + reinterpret_cast<double *>(s_ep)[1];
        double m_cold = 0.0;
        if constexpr (USE_CRBN_V10 && WRITE_MARGIN) {
            if (d_margin_out != nullptr) {
                m_cold = reinterpret_cast<double *>(s_ep)[2] + reinterpret_cast<double *>(s_ep)[3];
            }
        }
        constexpr uint64_t CORNERS = 0x8100000000000081ULL;
        const int odd_pockets = sm.meta.odd_pockets_warp[0] + sm.meta.odd_pockets_warp[1];
        uint64_t open_xc_pre = near_dev(emp_mask & CORNERS) & (~CORNERS);
        uint64_t near_emp_pre = near_dev(emp_mask);
        uint64_t pot_opp_m = emp_mask & near_dev(opp);
        uint64_t pot_own_m = emp_mask & near_dev(own);
        uint64_t wdg_own_m = edge_wedge_dev(us, opp);
        uint64_t wdg_opp_m = edge_wedge_dev(them, own);
        float m8[8] = {
            float(__popcll(us) - __popcll(them)) * (1.f / 16.f),
            float(__popcll(us & (~open_xc_pre)) - __popcll(them & (~open_xc_pre))) * (1.f / 16.f),
            float(__popcll(pot_opp_m) - __popcll(pot_own_m)) * (1.f / 16.f),
            float(__popcll(sm.meta.st_a) - __popcll(sm.meta.st_b)) * (1.f / 16.f),
            float(__popcll(own & near_emp_pre) - __popcll(opp & near_emp_pre)) * (1.f / 16.f),
            float(__popcll(wdg_own_m) - __popcll(wdg_opp_m)) * 0.25f,
            float(__popcll(sm.meta.cg_opp) - __popcll(sm.meta.cg_own)) * 0.25f,
            float(__popcll(own & CORNERS) - __popcll(opp & CORNERS)) * 0.25f
        };
        float mom_dot = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            mom_dot = fmaf(m8[k], w[L::MOM_COLD + k], mom_dot);
            mom_dot = fmaf(m8[k] * p_end, w[L::MOM_COLD + 8 + k], mom_dot);
        }
        v_cold += double(mom_dot);
        if constexpr (USE_CRBN_V10 && WRITE_MARGIN) {
            if (d_margin_out != nullptr) {
                float mom_mar_dot = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    mom_mar_dot = fmaf(m8[k], w[L::MOM_MAR + k], mom_mar_dot);
                    mom_mar_dot = fmaf(m8[k] * p_end, w[L::MOM_MAR + 8 + k], mom_mar_dot);
                }
                m_cold += double(mom_mar_dot);
            }
        }
        const bool both_mob = (us != 0ULL) && (them != 0ULL);
        float all_even = (tot_emp_i > 0 && odd_pockets == 0) ? 1.f : 0.f;
        float one_odd = (odd_pockets == 1) ? 1.f : 0.f;
        float multi_odd = (odd_pockets >= 2) ? float(odd_pockets < 4 ? odd_pockets : 4) * 0.25f : 0.f;
        float cor_hot = float(__popcll((us | them) & CORNERS)) * 0.25f;
        float both_leg = float(__popcll(us & them)) * 0.125f;
        float tau[8] = {
            1.f, p_end, par_s * p_end, all_even * p_end,
            one_odd * p_end, multi_odd * p_end, cor_hot, both_leg
        };
        float hot_dot = 0.f;
        if (both_mob) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) hot_dot = fmaf(tau[k], w[L::HOT + k], hot_dot);
        }
        float val_out = tanhf(float(v_cold) + (both_mob ? hot_dot : 0.f));
        out[64] = val_out;
        if constexpr (USE_CRBN_V10 && WRITE_MARGIN) {
            if (d_margin_out != nullptr) {
                float hot_mar_dot = 0.f;
                if (both_mob) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) hot_mar_dot = fmaf(tau[k], w[L::HOT_MAR + k], hot_mar_dot);
                }
                *d_margin_out = float(m_cold) + (both_mob ? (6.f * tanhf(hot_mar_dot)) : 0.f);
            }
        }
        float mob_us = float(__popcll(us));
        float mob_them = float(__popcll(them));
        float mob_asym = (mob_us - mob_them) / (mob_us + mob_them + 1.f);
        s_ep[8] = 2.f * p_end - 1.f;
        s_ep[9] = val_out;
        s_ep[10] = mob_asym;
        s_ep[11] = 1.f - 2.f * (val_out * val_out);
        s_ep[12] = par_s * p_end;
        s_ep[13] = (all_even - one_odd) * p_end;
    }
    __syncthreads();

    if (tid < D) {
        float c0 = s_ep[8], c1 = s_ep[9], c2 = s_ep[10];
        s_ep[16 + tid] = w[L::POL + tid]
            + c0 * w[L::CTX_POL + 0 * D + tid]
            + c1 * w[L::CTX_POL + 1 * D + tid]
            + c2 * w[L::CTX_POL + 2 * D + tid];
        s_ep[60 + tid] = w[L::BRK + tid]
            + c0 * w[L::CTX_BRK + 0 * D + tid]
            + c1 * w[L::CTX_BRK + 1 * D + tid]
            + c2 * w[L::CTX_BRK + 2 * D + tid];
    } else if (tid < D + 9) {
        int k = tid - D;
        float acc = 0.f;
        #pragma unroll
        for (int c = 0; c < 6; ++c) acc = fmaf(s_ep[8 + c], w[L::CTX_KIN + c * 9 + k], acc);
        s_ep[104 + k] = acc;
    } else if (tid >= 53 && tid < 59) {
        int k = tid - 53;
        float acc = 0.f;
        #pragma unroll
        for (int c = 0; c < 6; ++c) acc = fmaf(s_ep[8 + c], w[L::CTX_KIN_R12 + c * 6 + k], acc);
        s_ep[113 + k] = acc;
    } else if (tid >= 64 && tid < 68) {
        int q = tid - 64;
        const int q_in_s[4][4] = {{0, 1, 8, 9}, {6, 7, 14, 15}, {54, 55, 62, 63}, {48, 49, 56, 57}};
        const int q_out_s[4][5] = {{2, 10, 16, 17, 18}, {5, 13, 21, 22, 23}, {45, 46, 47, 53, 61}, {40, 41, 42, 50, 58}};
        const int e_s[4][8] = {
            {0, 1, 2, 3, 4, 5, 6, 7}, {7, 15, 23, 31, 39, 47, 55, 63},
            {56, 57, 58, 59, 60, 61, 62, 63}, {0, 8, 16, 24, 32, 40, 48, 56}
        };
        const int ep0[4] = {0, 0, 2, 2}, ep1[4] = {3, 1, 1, 3};
        float acc = 0.f;
        #pragma unroll 1
        for (int c = 0; c < D; ++c) {
            const float *p64 = psi_sm + c * 64;
            float qi = 0.25f * (p64[q_in_s[q][0]] + p64[q_in_s[q][1]] + p64[q_in_s[q][2]] + p64[q_in_s[q][3]]);
            float qo = 0.2f * (p64[q_out_s[q][0]] + p64[q_out_s[q][1]] + p64[q_out_s[q][2]] + p64[q_out_s[q][3]] + p64[q_out_s[q][4]]);
            int e_a = ep0[q], e_b = ep1[q];
            float ea = 0.f, eb = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                ea += p64[e_s[e_a][k]];
                eb += p64[e_s[e_b][k]];
            }
            float eq = 0.0625f * (ea + eb);
            acc += qi * w[L::WPOLREG + 0 * D + c] + qo * w[L::WPOLREG + 1 * D + c] + eq * w[L::WPOLREG + 2 * D + c];
        }
        s_ep[120 + q] = acc;
    }
    {
        float c0 = s_ep[8], c1 = s_ep[9], c2 = s_ep[10];
        for (int idx = tid; idx < 5 * D; idx += 128) {
            int j = idx / D, c = idx - j * D;
            w_cf[idx] = w[L::W_CF_BASE + idx]
                + c0 * w[L::W_CF_CTX + j * 3 * D + 0 * D + c]
                + c1 * w[L::W_CF_CTX + j * 3 * D + 1 * D + c]
                + c2 * w[L::W_CF_CTX + j * 3 * D + 2 * D + c];
        }
    }
    __syncthreads();

    float pol_part = 0.f;
    if (g == 0) {
        float q_part = 0.f;
        const float *pol_w = s_ep + 16;
        const float *brk_w = s_ep + 60;
        #pragma unroll 2
        for (int c = 0; c < D; ++c) {
            float pv = psi_sm[c * 64 + sq];
            pol_part = fmaf(pv, pol_w[c], pol_part);
            q_part = fmaf(pv, brk_w[c], q_part);
        }
        s_ep[128 + sq] = q_part;
    } else {
        float f0 = w[L::B_CF_ORB + 0 * 10 + orb];
        float f1 = w[L::B_CF_ORB + 1 * 10 + orb];
        float f2 = w[L::B_CF_ORB + 2 * 10 + orb];
        float f3 = w[L::B_CF_ORB + 3 * 10 + orb];
        float f4 = w[L::B_CF_ORB + 4 * 10 + orb];
        #pragma unroll 2
        for (int c = 0; c < D; ++c) {
            float pv = psi_sm[c * 64 + sq];
            f0 = fmaf(pv, w_cf[0 * D + c], f0);
            f1 = fmaf(pv, w_cf[1 * D + c], f1);
            f2 = fmaf(pv, w_cf[2 * D + c], f2);
            f3 = fmaf(pv, w_cf[3 * D + c], f3);
            f4 = fmaf(pv, w_cf[4 * D + c], f4);
        }
        float *cf_sm = s_ep + 320;
        cf_sm[0 * 64 + sq] = f0;
        cf_sm[1 * 64 + sq] = f1;
        cf_sm[2 * 64 + sq] = f2;
        cf_sm[3 * 64 + sq] = f3;
        cf_sm[4 * 64 + sq] = f4;
    }
    __syncthreads();

    if (g == 0) {
        out[sq] = tc_policy_legal_epilogue_dev(w, sm.meta, s_ep, pol_part, sq, orb, q_sq);
    }
}

template<bool USE_CRBN_V10, bool WRITE_MARGIN>
__global__ void __launch_bounds__(128, CARBON_TC_MIN_BLOCKS) carbon_tc_forward(
    const float *__restrict__ w,
    const uint4 *__restrict__ w_tc,
    int loops,
    const uint64_t *boards,
    float *out,
    float *d_margin = nullptr
) {
    __shared__ TcSmem sm;
    const uint64_t *b = boards + 2 * blockIdx.x;
    float *m_out = (USE_CRBN_V10 && WRITE_MARGIN && d_margin != nullptr) ? (d_margin + blockIdx.x) : nullptr;
    carbon_tc_eval_board_dev<USE_CRBN_V10, WRITE_MARGIN>(w, w_tc, loops, b[0], b[1], out + 65 * blockIdx.x, sm, m_out);
}

template<bool USE_CRBN_V10>
__global__ void __launch_bounds__(128, CARBON_TC_MIN_BLOCKS) carbon_tc_forward_mcts(
    const float *__restrict__ w,
    const uint4 *__restrict__ w_tc,
    int loops,
    const int *__restrict__ d_n_leaves,
    const uint64_t *boards,
    float *out
) {
    if (int(blockIdx.x) >= *d_n_leaves) return;
    __shared__ TcSmem sm;
    const uint64_t *b = boards + 2 * blockIdx.x;
    carbon_tc_eval_board_dev<USE_CRBN_V10, false>(w, w_tc, loops, b[0], b[1], out + 65 * blockIdx.x, sm, nullptr);
}
