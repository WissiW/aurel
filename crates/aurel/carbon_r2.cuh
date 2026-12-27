// Fused single-block Othello Carbon 3 PDE evaluator (`CRBNQ8v2`/`v3`/`v4`/`v5`, H=22, R=8, D=44).
// Optimized for RTX 5080 Blackwell (`sm_120`):
// - Coalesced column-major Green kernels (`G1`, `G2`), 0 `mix` loads on `CRBNQ8v3/v4/v5`.
// - Parallel 64-thread register bitboard pocket topology + warp-ballot `odd_pockets` (0 serial stalls).
// - Hoisted loop-invariant `src[22]` & `phi[22]` before `step=0` + `C=4` unrolled ray scans.
// - `22.50 KB` (`5,760` floats) static shared memory (`__launch_bounds__(128, 3)` -> `252` boards/wave, `0` spills).
// - Exact zero-MLP, zero-LayerNorm `318p` Value-Context-to-Policy Bilinear Gate (`CRBNQ8v5`, `USE_VCTX=true`).
#pragma once

struct CarbonLayout {
    static constexpr int H = 22, R = 8, D = 44, C = 4, T = 11;

    static constexpr int LEN = 0;                     // 2
    static constexpr int ODD = LEN + 2;               // 11 * 44 = 484
    static constexpr int EVEN = ODD + 11 * D;         // 16 * 44 = 704
    static constexpr int PHI = EVEN + 16 * D;         // 16 * 44 = 704
    static constexpr int BEVEN = PHI + 16 * D;        // 10 * 44 = 440
    static constexpr int BPHI = BEVEN + 10 * D;       // 10 * 44 = 440
    static constexpr int UO = BPHI + 10 * D;          // 25 * 16 = 400
    static constexpr int UE = UO + (3 + H) * 2 * R;   // 28 * 16 = 448
    static constexpr int GATE = UE + (6 + H) * 2 * R; // 28 * 32 = 896
    static constexpr int RO = GATE + (6 + H) * 4 * R; // 56 * 22 = 1232
    static constexpr int RE = RO + 7 * R * H;         // 72 * 22 = 1584
    static constexpr int VK = RE + 9 * R * H;         // 2 * 22 * 44 = 1936
    static constexpr int MIX = VK + 4 * H * H;        // 2 * 22 * 22 = 968
    static constexpr int JEFF = MIX + 2 * H * H;      // 3 * 44 = 132
    static constexpr int VAL = JEFF + 3 * D;          // 22
    static constexpr int ORBG = VAL + H;              // 10
    static constexpr int POL = ORBG + 10;             // 44
    static constexpr int BRK = POL + D;               // 44
    static constexpr int KIN = BRK + D;               // 10 * 9 = 90
    static constexpr int HOT = KIN + 90;              // 8
    static constexpr int RAW_COUNT = HOT + 8;         // 10588 (CRBNQ8v2/v3/v4)

    static constexpr int CTX_POL = RAW_COUNT;         // 3 * 44 = 132
    static constexpr int CTX_BRK = CTX_POL + 3 * D;   // 3 * 44 = 132
    static constexpr int CTX_KIN = CTX_BRK + 3 * D;   // 6 * 9 = 54
    static constexpr int RAW_COUNT_V5 = CTX_KIN + 54; // 10906 (CRBNQ8v5)

    static constexpr int TACT_ODD = RAW_COUNT_V5;        // 3 * 44 = 132
    static constexpr int TACT_EVEN = TACT_ODD + 3 * D;   // 3 * 44 = 132
    static constexpr int TACT_PHI = TACT_EVEN + 3 * D;   // 3 * 44 = 132
    static constexpr int UO1 = TACT_PHI + 3 * D;         // 25 * 16 = 400
    static constexpr int UE1 = UO1 + (3 + H) * 2 * R;    // 28 * 16 = 448
    static constexpr int GATE1 = UE1 + (6 + H) * 2 * R;  // 28 * 32 = 896
    static constexpr int RO1 = GATE1 + (6 + H) * 4 * R;  // 56 * 22 = 1232
    static constexpr int RE1 = RO1 + 7 * R * H;          // 72 * 22 = 1584
    static constexpr int JEFF1 = RE1 + 9 * R * H;        // 3 * 44 = 132
    static constexpr int GREG = JEFF1 + 3 * D;           // 4 * 44 = 176
    static constexpr int WREG = GREG + 4 * D;            // 2 * 22 * 22 = 968
    static constexpr int WPOLREG = WREG + 2 * H * H;     // 3 * 44 = 132
    static constexpr int RAW_COUNT_V8 = WPOLREG + 3 * D; // 17270 (CRBNQ8v8)

    static constexpr int MOM_COLD = RAW_COUNT_V8;        // 16
    static constexpr int KIN_R12 = MOM_COLD + 16;        // 10 * 6 = 60
    static constexpr int CTX_KIN_R12 = KIN_R12 + 60;     // 6 * 6 = 36
    static constexpr int W_CF_BASE = CTX_KIN_R12 + 36;   // 5 * 44 = 220
    static constexpr int W_CF_CTX = W_CF_BASE + 5 * D;   // 5 * 3 * 44 = 660
    static constexpr int B_CF_ORB = W_CF_CTX + 15 * D;   // 5 * 10 = 50
    static constexpr int RAW_COUNT_V9 = B_CF_ORB + 50;   // 18312 (CRBNQ8v9)

    static constexpr int W_WIN_ORB = RAW_COUNT_V9;         // 10 * 22 = 220
    static constexpr int W_WIN_OE = W_WIN_ORB + 10 * H;    // 22
    static constexpr int W_MAR_COLD = W_WIN_OE + H;        // 22
    static constexpr int W_MAR_ORB = W_MAR_COLD + H;       // 10 * 22 = 220
    static constexpr int W_MAR_OE = W_MAR_ORB + 10 * H;    // 22
    static constexpr int MOM_MAR = W_MAR_OE + H;           // 16
    static constexpr int HOT_MAR = MOM_MAR + 16;           // 8
    static constexpr int RAW_COUNT_V10 = HOT_MAR + 8;      // 18842 (CRBNQ810)

    // Precomputed column-major 64x64 Green matrices (`dst[t * 64 + sq]`) at aligned offset 20480 (> 18842!)
    static constexpr int G1 = 20480;                  // 4096
    static constexpr int G2 = G1 + 4096;              // 4096
    static constexpr int DEV_COUNT = G2 + 4096;       // 28672

    // Static SMEM budget: 9,472 floats ray scratch + dedicated reg_inj[176] at 9,536 -> 9,728 floats = 38,912 B (38.00 KB <= 48 KB, 2 blocks/SM <= 99 KB!)
    static constexpr int REG_INJ_OFF = 9536;
    static constexpr int SMEM = 9728;
};

__device__ __forceinline__ int sq_quad_dev(int sq) {
    int r = sq >> 3, c = sq & 7;
    return (r < 4) ? ((c < 4) ? 0 : 1) : ((c >= 4) ? 2 : 3);
}

__device__ __forceinline__ uint64_t edge_wedge_dev(uint64_t leg_bb, uint64_t other_bb) {
    constexpr uint64_t HE = 0x7e0000000000007eULL, VE = 0x0081818181818100ULL;
    return leg_bb & ((((other_bb << 1) & (other_bb >> 1)) & HE) | (((other_bb << 8) & (other_bb >> 8)) & VE));
}

__device__ __forceinline__ uint64_t flips_only_dev(uint64_t own, uint64_t opp, uint64_t mv) {
    constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
    const int deltas[4] = {1, 7, 8, 9};
    const uint64_t lmasks[4] = {NH, NA, ~0ULL, NH};
    const uint64_t rmasks[4] = {NA, NH, ~0ULL, NA};
    uint64_t flips = 0ULL;
    #pragma unroll 1
    for (int d = 0; d < 4; ++d) {
        int dl = deltas[d];
        uint64_t lm = lmasks[d], rm = rmasks[d];
        uint64_t ll = ((mv & lm) << dl) & opp;
        #pragma unroll
        for (int s_i = 0; s_i < 5; ++s_i) ll |= ((ll & lm) << dl) & opp;
        if (((ll & lm) << dl) & own) flips |= ll;

        uint64_t lr = ((mv & rm) >> dl) & opp;
        #pragma unroll
        for (int s_i = 0; s_i < 5; ++s_i) lr |= ((lr & rm) >> dl) & opp;
        if (((lr & rm) >> dl) & own) flips |= lr;
    }
    return flips;
}

__device__ __forceinline__ unsigned corner_newly_legal_3rays_dev(uint64_t cand_c, uint64_t n_other, uint64_t n_mover) {
    const int cor_sqs[4] = {0, 7, 56, 63};
    const int drs[4][3] = {{0, 1, 1}, {0, 1, 1}, {0, -1, -1}, {0, -1, -1}};
    const int dcs[4][3] = {{1, 0, 1}, {-1, 0, -1}, {1, 0, 1}, {-1, 0, -1}};
    #pragma unroll 1
    for (int ci = 0; ci < 4; ++ci) {
        int cor_sq = cor_sqs[ci];
        if (!((cand_c >> cor_sq) & 1ULL)) continue;
        int r0 = cor_sq >> 3, c0 = cor_sq & 7;
        #pragma unroll 1
        for (int ri = 0; ri < 3; ++ri) {
            int dr = drs[ci][ri], dc = dcs[ci][ri];
            bool all_m = true;
            #pragma unroll 1
            for (int step = 1; step < 7; ++step) {
                int rm = r0 + step * dr, cm = c0 + step * dc;
                int ra = r0 + (step + 1) * dr, ca = c0 + (step + 1) * dc;
                if (unsigned(ra) >= 8u || unsigned(ca) >= 8u) break;
                int sq_m = (rm << 3) + cm, sq_a = (ra << 3) + ca;
                all_m = all_m && (((n_mover >> sq_m) & 1ULL) != 0ULL);
                if (!all_m) break;
                if (((n_other >> sq_a) & 1ULL) != 0ULL) return 1u;
            }
        }
    }
    return 0u;
}

__device__ __forceinline__ void pool_quads_ch_dev(
    const float *p64, float (&q_in)[4], float (&q_out)[4], float (&q_adj)[4], float (&e_quad)[4]
) {
    q_in[0] = 0.25f * (p64[0] + p64[1] + p64[8] + p64[9]);
    q_in[1] = 0.25f * (p64[6] + p64[7] + p64[14] + p64[15]);
    q_in[2] = 0.25f * (p64[54] + p64[55] + p64[62] + p64[63]);
    q_in[3] = 0.25f * (p64[48] + p64[49] + p64[56] + p64[57]);

    q_out[0] = 0.2f * (p64[2] + p64[10] + p64[16] + p64[17] + p64[18]);
    q_out[1] = 0.2f * (p64[5] + p64[13] + p64[21] + p64[22] + p64[23]);
    q_out[2] = 0.2f * (p64[45] + p64[46] + p64[47] + p64[53] + p64[61]);
    q_out[3] = 0.2f * (p64[40] + p64[41] + p64[42] + p64[50] + p64[58]);

    float e0 = 0.125f * (p64[0] + p64[1] + p64[2] + p64[3] + p64[4] + p64[5] + p64[6] + p64[7]);
    float e1 = 0.125f * (p64[7] + p64[15] + p64[23] + p64[31] + p64[39] + p64[47] + p64[55] + p64[63]);
    float e2 = 0.125f * (p64[56] + p64[57] + p64[58] + p64[59] + p64[60] + p64[61] + p64[62] + p64[63]);
    float e3 = 0.125f * (p64[0] + p64[8] + p64[16] + p64[24] + p64[32] + p64[40] + p64[48] + p64[56]);

    q_adj[0] = 0.5f * (q_in[1] + q_in[3]);
    q_adj[1] = 0.5f * (q_in[2] + q_in[0]);
    q_adj[2] = 0.5f * (q_in[3] + q_in[1]);
    q_adj[3] = 0.5f * (q_in[0] + q_in[2]);

    e_quad[0] = 0.5f * (e0 + e3);
    e_quad[1] = 0.5f * (e0 + e1);
    e_quad[2] = 0.5f * (e2 + e1);
    e_quad[3] = 0.5f * (e2 + e3);
}

__device__ __forceinline__ int d4_orbit_dev(int sq) {
    int r = sq >> 3, c = sq & 7;
    int mr = r < 7 - r ? r : 7 - r;
    int mc = c < 7 - c ? c : 7 - c;
    int a = mr < mc ? mr : mc;
    int b = mr < mc ? mc : mr;
    return (a * (9 - a)) / 2 + (b - a);
}

__device__ __forceinline__ uint64_t near_dev(uint64_t m) {
    constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
    uint64_t h = ((m & NH) << 1) | ((m & NA) >> 1);
    return m | h | (m << 8) | (m >> 8) | (h << 8) | (h >> 8);
}

__device__ __forceinline__ void full_lines_dev(uint64_t occ, uint64_t &fh, uint64_t &fv, uint64_t &f7, uint64_t &f9) {
    constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t E7L = 0x80808080808080ffULL, E7R = 0xff01010101010101ULL;
    constexpr uint64_t E9L = 0x01010101010101ffULL, E9R = 0xff80808080808080ULL;

    fh = occ & (occ >> 1 | ~NH);
    fh &= (fh >> 2 | 0xc0c0c0c0c0c0c0c0ULL);
    fh &= (fh >> 4 | 0xf0f0f0f0f0f0f0f0ULL);
    fh = (fh & 0x0101010101010101ULL) * 0xffULL;

    fv = occ & (occ >> 8 | 0xff00000000000000ULL);
    fv &= (fv >> 16 | 0xffff000000000000ULL);
    fv &= (fv >> 32 | 0xffffffff00000000ULL);
    fv = (fv & 0xffULL) * 0x0101010101010101ULL;

    uint64_t l7 = occ, r7 = occ, l9 = occ, r9 = occ;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        l7 &= (((l7 & NA) << 7) | E7L);
        r7 &= (((r7 & NH) >> 7) | E7R);
        l9 &= (((l9 & NH) << 9) | E9L);
        r9 &= (((r9 & NA) >> 9) | E9R);
    }
    f7 = l7 & r7;
    f9 = l9 & r9;
}

__device__ __forceinline__ uint64_t exact_stability_dev(uint64_t own, uint64_t opp, uint64_t init_st) {
    constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
    constexpr uint64_t LR_W = 0x8181818181818181ULL, TB_W = 0xff000000000000ffULL;
    constexpr uint64_t EDGES = LR_W | TB_W;

    uint64_t fh, fv, f7, f9;
    full_lines_dev(own | opp, fh, fv, f7, f9);
    uint64_t ok_h = fh | LR_W, ok_v = fv | TB_W, ok_7 = f7 | EDGES, ok_9 = f9 | EDGES;
    uint64_t st = (own & ok_h & ok_v & ok_7 & ok_9) | (init_st & own);
    #pragma unroll 1
    for (int step = 0; step < 64; ++step) {
        uint64_t nh = ok_h | ((st & NH) << 1) | ((st & NA) >> 1);
        uint64_t nv = ok_v | (st << 8) | (st >> 8);
        uint64_t n7 = ok_7 | ((st & NA) << 7) | ((st & NH) >> 7);
        uint64_t n9 = ok_9 | ((st & NH) << 9) | ((st & NA) >> 9);
        uint64_t nxt = st | (own & nh & nv & n7 & n9);
        if (nxt == st) break;
        st = nxt;
    }
    return st;
}

template<int C>
__device__ __forceinline__ void carbon_scan_unrolled(const float *field, int sq, int dy, int dx, float (&state)[2 * C]) {
    #pragma unroll
    for (int t = 7; t >= 0; --t) {
        const int y = (sq >> 3) - t * dy, x = (sq & 7) - t * dx;
        if (unsigned(y) < 8u && unsigned(x) < 8u) {
            const int p = (y << 3) + x;
            #pragma unroll
            for (int j = 0; j < 2 * C; ++j) {
                state[j] = fmaf(field[(2 * C + j) * 64 + p], state[j], field[j * 64 + p]);
            }
        }
    }
}

template<int H, int T, bool ZERO_MIX>
__device__ __forceinline__ void loop_memory_carbon(
    const float *mix, int col, const float *k, const float *v, float *mat, int g, int sq
) {
    constexpr int I = (H + 7) / 8, J = (2 * T + 7) / 8;
    float a[I][J]{};
    #pragma unroll 4
    for (int t = 0; t < 64; ++t) {
        float x[I], y[J];
        #pragma unroll
        for (int i = 0; i < I; ++i) {
            const int r = (sq >> 3) + 8 * i;
            x[i] = r < H ? k[(g * H + r) * STRIDE + t] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            const int c = (sq & 7) + 8 * j;
            y[j] = c < 2 * T ? v[c * STRIDE + t] : 0.f;
        }
        #pragma unroll
        for (int i = 0; i < I; ++i)
            #pragma unroll
            for (int j = 0; j < J; ++j)
                a[i][j] = fmaf(x[i], y[j], a[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < I; ++i) {
        const int r = (sq >> 3) + 8 * i;
        if (r < H) {
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                const int c = (sq & 7) + 8 * j;
                if (c < 2 * T) {
                    float m = 0.f;
                    if constexpr (!ZERO_MIX) {
                        m = (c < T == !g) ? mix[(g * H + r) * H + col + c % T] : 0.f;
                    }
                    mat[(g * H + r) * 2 * T + c] = fmaf(a[i][j], 1.f / 64.f, m);
                }
            }
        }
    }
}

__device__ __forceinline__ void exc_run_pair_dev(
    uint64_t own, uint64_t opp, int sq, int dy, int dx, float &ra, float &rb
) {
    ra = 0.f;
    rb = 0.f;
    #pragma unroll
    for (int t = 7; t >= 1; --t) {
        int y = (sq >> 3) - t * dy, x = (sq & 7) - t * dx;
        if (unsigned(y) < 8u && unsigned(x) < 8u) {
            int p = (y << 3) + x;
            float a = float((own >> p) & 1ULL);
            float b = float((opp >> p) & 1ULL);
            ra = fmaf(0.85f * a, ra, a);
            rb = fmaf(0.85f * b, rb, b);
        }
    }
}

__device__ __forceinline__ void carbon_rays_dev(
    const float *__restrict__ w_uo,
    const float *__restrict__ w_ue,
    const float *__restrict__ w_gate,
    const float *__restrict__ w_ro,
    const float *__restrict__ w_re,
    const float (&psi)[CarbonLayout::H],
    const float (&o_tap)[3],
    const float (&e_tap)[6],
    float (&ray)[CarbonLayout::H],
    float *s,
    int g,
    int sq
) {
    using L = CarbonLayout;
    constexpr int H = L::H, R = L::R, C = L::C;

    float *field = s + 2 * H * 64 + g * 4 * C * 64;
    float *f = s + (2 * H + 8 * C) * 64;
    float *sum = f + 16 * C * 64;

    #pragma unroll
    for (int j = 0; j < H; ++j) {
        s[(g * H + j) * 64 + sq] = psi[j];
        ray[j] = 0.f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int ch = 0; ch < R; ch += C) {
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            int u = g * R + ch + j, k = g * 2 * R + ch + j;
            float a = o_tap[0] * w_uo[u] + o_tap[1] * w_uo[2 * R + u] + o_tap[2] * w_uo[4 * R + u];
            float b = 0.f, x = 0.f, y = 0.f;
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                b += e_tap[i] * w_ue[i * 2 * R + u];
                x += e_tap[i] * w_gate[i * 4 * R + k];
                y += e_tap[i] * w_gate[i * 4 * R + k + R];
            }
            #pragma unroll 2
            for (int i = 0; i < H; ++i) {
                float v = s[(H + i) * 64 + sq];
                a += s[i * 64 + sq] * w_uo[(3 + i) * 2 * R + u];
                b += v * w_ue[(6 + i) * 2 * R + u];
                x += v * w_gate[(6 + i) * 4 * R + k];
                y += v * w_gate[(6 + i) * 4 * R + k + R];
            }
            x = 1.f / (1.f + expf(-x));
            y = 1.f / (1.f + expf(-y));
            field[j * 64 + sq] = tanhf(a) * x;
            field[(C + j) * 64 + sq] = tanhf(b) * y;
            field[(2 * C + j) * 64 + sq] = 1.f - x;
            field[(3 * C + j) * 64 + sq] = 1.f - y;
        }
        __syncthreads();

        float taps[5][C]{}, o0[C]{}, e0[C]{};
        #pragma unroll
        for (int axis = 0; axis < 2; ++axis) {
            int dy = (g || !axis) ? 1 : 0, dx = g ? (axis ? -1 : 1) : axis;
            float l[2 * C]{}, r[2 * C]{};
            carbon_scan_unrolled<C>(field, sq, dy, dx, l);
            carbon_scan_unrolled<C>(field, sq, -dy, -dx, r);
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                float lo = l[j], le = l[C + j], ro = r[j], re = r[C + j];
                taps[0][j] += lo + ro;
                taps[1][j] += lo * re + ro * le;
                taps[2][j] += le + re;
                taps[3][j] += le * re;
                taps[4][j] += lo * ro;
                float a = tanhf(lo + ro), b = tanhf(le + re);
                if (!axis) {
                    o0[j] = a;
                    e0[j] = b;
                } else {
                    int p = (g * C + j) * 64 + sq;
                    f[p + 4 * C * 64] = o0[j] * b + a * e0[j];
                    f[p + 13 * C * 64] = e0[j] * b;
                    sum[p] = o0[j] + a;
                    #pragma unroll
                    for (int t = 0; t < 5; ++t) {
                        f[p + (2 * t + (t >= 2 ? 3 : 0)) * C * 64] = 0.5f * taps[t][j];
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int t = 0; t < 9; ++t) {
            const int n = g ? 9 : 7;
            if (t < n) {
                #pragma unroll
                for (int j = 0; j < C; ++j) {
                    const int p = j * 64 + sq;
                    float z;
                    if (t == n - 1) {
                        float sp = f[p + 13 * C * 64], dp = f[p + 14 * C * 64];
                        z = g ? sp * dp : sum[p] * dp + sum[p + C * 64] * sp;
                    } else {
                        z = f[p + (t + 7 * g) * C * 64];
                    }
                    const float *row = (g ? w_re : w_ro) + (t * R + ch + j) * H;
                    #pragma unroll
                    for (int i = 0; i < H; ++i) {
                        ray[i] = fmaf(z, row[i], ray[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<bool WIN_PROB = false, bool ZERO_MIX = false, bool USE_VCTX = false, bool USE_CRBN_V8 = false, bool USE_CRBN_V9 = false, bool USE_CRBN_V10 = false>
__device__ __forceinline__ void carbon_eval_board_dev(
    const float *__restrict__ w, int loops, uint64_t own, uint64_t opp, float *out, float *s, float *d_margin_out = nullptr
) {
    using L = CarbonLayout;
    constexpr int H = L::H, T = L::T, D = L::D;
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

    // Phase 0 SMEM layout inside s[0..2896]:
    // s[0..12]: uint64_t meta64[6] (st_a, st_b, fh, fv, f7, f9)
    // s[12..14]: int odd_pockets_warp[2]
    // s[16..336]: s_green[5 * 64]
    // s[336..1040]: b_odd[11 * 64]
    // s[1040..2064]: b_even[16 * 64]
    // s[2064..2844]: AffineRayScan scratch[12 * 65]
    uint64_t *meta64 = reinterpret_cast<uint64_t *>(s);
    int *meta_i = reinterpret_cast<int *>(s + 12);
    float *s_green = s + 16;
    float *b_odd = s_green + 5 * 64;
    float *b_even = b_odd + 11 * 64;

    if (tid == 0) {
        meta64[0] = exact_stability_dev(own, opp, 0ULL);
    } else if (tid == 1) {
        meta64[1] = exact_stability_dev(opp, own, 0ULL);
    } else if (tid == 2) {
        uint64_t fh, fv, f7, f9;
        full_lines_dev(occ, fh, fv, f7, f9);
        meta64[2] = fh;
        meta64[3] = fv;
        meta64[4] = f7;
        meta64[5] = f9;
    }

    // Parallel 64-thread register pocket BFS on g == 0 (zero serial thread-3 stall!)
    if (g == 0) {
        float p_odd = 0.f, p_small = 0.f;
        unsigned is_odd_rep = 0u;
        if ((emp_mask >> sq) & 1ULL) {
            uint64_t comp = 1ULL << sq;
            #pragma unroll 1
            while (true) {
                uint64_t nxt = near_dev(comp) & emp_mask;
                if (nxt == comp) break;
                comp = nxt;
            }
            int sz = __popcll(comp);
            p_odd = float(sz & 1);
            p_small = 1.f / float(1 + sz);
            if ((sz & 1) && ((comp & (~comp + 1ULL)) == (1ULL << sq))) {
                is_odd_rep = 1u;
            }
        }
        b_even[14 * 64 + sq] = p_odd;
        b_even[15 * 64 + sq] = p_small;
        unsigned mask = __ballot_sync(0xffffffffu, is_odd_rep != 0u);
        if ((sq & 31) == 0) {
            meta_i[sq >> 5] = __popc(mask);
        }
    }
    __syncthreads();

    const uint64_t st_a = meta64[0], st_b = meta64[1];
    const uint64_t fh = meta64[2], fv = meta64[3], f7 = meta64[4], f9 = meta64[5];
    const int odd_pockets = meta_i[0] + meta_i[1];

    // Layer-0 0-param AffineRayScan (decay = 0.85, exclusive neighbor, zero SMEM!)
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
    }

    if (g == 0) {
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

    // Coalesced column-major Green's convolution (`w[G1 + t * 64 + sq]`)
    {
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
    }
    if constexpr (USE_CRBN_V8) {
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
            reinterpret_cast<uint32_t *>(s + 2064)[tid >> 5] = m32;
        }
    }
    __syncthreads();

    // Precompute psi[22], mem_slow[22], AND loop-invariant src[22], phi[22], o_tap[3], e_tap[6] ONCE before loop!
    const int orb = d4_orbit_dev(sq);
    float psi[H], mem_slow[H], src_reg[H], phi_reg[H];
    float o_tap[3], e_tap[6];
    #pragma unroll
    for (int k = 0; k < 3; ++k) o_tap[k] = b_odd[k * 64 + sq];
    e_tap[0] = b_even[0 * 64 + sq];
    e_tap[1] = b_even[1 * 64 + sq];
    e_tap[2] = b_even[2 * 64 + sq];
    e_tap[3] = b_even[3 * 64 + sq];
    e_tap[4] = b_even[4 * 64 + sq];
    e_tap[5] = b_even[14 * 64 + sq];

    [[maybe_unused]] float t_odd_sq[3]{};
    [[maybe_unused]] float t_even_sq[3]{};
    if constexpr (USE_CRBN_V8) {
        uint64_t pot_opp = emp_mask & near_dev(opp);
        uint64_t pot_own = emp_mask & near_dev(own);
        uint64_t wdg_own = edge_wedge_dev(us, opp);
        uint64_t wdg_opp = edge_wedge_dev(them, own);
        const uint32_t *cg32 = reinterpret_cast<const uint32_t *>(s + 2064);
        uint64_t cg_own = uint64_t(cg32[0]) | (uint64_t(cg32[1]) << 32);
        uint64_t cg_opp = uint64_t(cg32[2]) | (uint64_t(cg32[3]) << 32);
        if constexpr (USE_CRBN_V9) {
            if (tid == 0) {
                uint64_t *v9_sm = reinterpret_cast<uint64_t *>(s + 9520);
                v9_sm[0] = st_b;
                v9_sm[1] = cg_own;
                v9_sm[2] = cg_opp;
            }
        }
        float po = float((pot_opp >> sq) & 1ULL), pw = float((pot_own >> sq) & 1ULL);
        float wo = float((wdg_own >> sq) & 1ULL), ww = float((wdg_opp >> sq) & 1ULL);
        float co = float((cg_own >> sq) & 1ULL), cw = float((cg_opp >> sq) & 1ULL);
        t_odd_sq[0] = po - pw;
        t_odd_sq[1] = wo - ww;
        t_odd_sq[2] = cw - co;
        t_even_sq[0] = 0.5f * (po + pw);
        t_even_sq[1] = wo + ww;
        t_even_sq[2] = cw + co;
    }

    #pragma unroll
    for (int j = 0; j < H; ++j) {
        int ch_psi = g ? j : j;
        int i_src = H + j;
        int ch_phi = g * H + j;
        float p_val = g ? w[L::BEVEN + orb * D + ch_psi] : 0.f;
        float s_val = g ? w[L::BEVEN + orb * D + i_src] : 0.f;
        float ph_val = w[L::BPHI + orb * D + ch_phi];
        if (!g) {
            #pragma unroll
            for (int k = 0; k < 11; ++k) {
                float bo = b_odd[k * 64 + sq];
                p_val = fmaf(bo, w[L::ODD + k * D + ch_psi], p_val);
                s_val = fmaf(bo, w[L::ODD + k * D + i_src], s_val);
            }
            if constexpr (USE_CRBN_V8) {
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    p_val = fmaf(t_odd_sq[k], w[L::TACT_ODD + k * D + ch_psi], p_val);
                    s_val = fmaf(t_odd_sq[k], w[L::TACT_ODD + k * D + i_src], s_val);
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float be = b_even[k * 64 + sq];
                p_val = fmaf(be, w[L::EVEN + k * D + ch_psi], p_val);
                s_val = fmaf(be, w[L::EVEN + k * D + i_src], s_val);
            }
            if constexpr (USE_CRBN_V8) {
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    p_val = fmaf(t_even_sq[k], w[L::TACT_EVEN + k * D + ch_psi], p_val);
                    s_val = fmaf(t_even_sq[k], w[L::TACT_EVEN + k * D + i_src], s_val);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            ph_val = fmaf(b_even[k * 64 + sq], w[L::PHI + k * D + ch_phi], ph_val);
        }
        if constexpr (USE_CRBN_V8) {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                ph_val = fmaf(t_even_sq[k], w[L::TACT_PHI + k * D + ch_phi], ph_val);
            }
        }
        psi[j] = p_val;
        mem_slow[j] = p_val;
        src_reg[j] = s_val;
        phi_reg[j] = ph_val;
    }
    __syncthreads();

    // Phase 1: K-step Jeffreys two-timescale PDE loop (`b_odd` & `b_even` dead, s[0..5676] reused cleanly!)
    const int q_sq = sq_quad_dev(sq);
    float *s_reg_inj = s + L::REG_INJ_OFF;
    #pragma unroll 1
    for (int step = 0; step < loops; ++step) {
        if constexpr (USE_CRBN_V8) {
            if (step == 2) {
                #pragma unroll
                for (int j = 0; j < H; ++j) s[(g * H + j) * 64 + sq] = psi[j];
                __syncthreads();
                if (tid < D) {
                    float q_in[4], q_out[4], q_adj[4], e_quad[4];
                    pool_quads_ch_dev(s + tid * 64, q_in, q_out, q_adj, e_quad);
                    float g0 = w[L::GREG + 0 * D + tid], g1 = w[L::GREG + 1 * D + tid];
                    float g2 = w[L::GREG + 2 * D + tid], g3 = w[L::GREG + 3 * D + tid];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        s[2816 + q * D + tid] = q_in[q] * g0 + q_out[q] * g1 + q_adj[q] * g2 + e_quad[q] * g3;
                    }
                }
                __syncthreads();
                if (tid < D) {
                    int p = tid / H, j_out = tid % H;
                    const float *w_blk = w + L::WREG + p * H * H;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float *rc = s + 2816 + q * D + p * H;
                        float acc = 0.f;
                        #pragma unroll
                        for (int k = 0; k < H; ++k) acc = fmaf(rc[k], w_blk[k * H + j_out], acc);
                        s_reg_inj[q * D + tid] = acc;
                    }
                }
                __syncthreads();
            }
        }

        float ray[H];
        if (USE_CRBN_V8 && step >= 2) {
            carbon_rays_dev(w + L::UO1, w + L::UE1, w + L::GATE1, w + L::RO1, w + L::RE1, psi, o_tap, e_tap, ray, s, g, sq);
        } else {
            carbon_rays_dev(w + L::UO, w + L::UE, w + L::GATE, w + L::RO, w + L::RE, psi, o_tap, e_tap, ray, s, g, sq);
        }

        float *k_buf = s;                     // [0 .. 2860] (44 * 65)
        loop_vk<H, H>(w + L::VK + g * H * D + H, psi, k_buf + g * H * STRIDE, sq);
        __syncthreads();

        #pragma unroll 1
        for (int col = 0; col < H; col += T) {
            float *v_buf = k_buf + D * STRIDE; // [2860 .. 4290] (22 * 65)
            float *mat = v_buf + 2 * T * STRIDE; // [4290 .. 5258] (44 * 22)
            loop_vk<H, T>(w + L::VK + g * H * D + col, psi, v_buf + g * T * STRIDE, sq);
            __syncthreads();
            loop_memory_carbon<H, T, ZERO_MIX>(w + L::MIX, col, k_buf, v_buf, mat, g, sq);
            __syncthreads();

            float acc[2 * T]{};
            #pragma unroll
            for (int i = 0; i < H; ++i) {
                float p = psi[i];
                #pragma unroll
                for (int j = 0; j < 2 * T; ++j)
                    acc[j] = fmaf(p, mat[(g * H + i) * 2 * T + j], acc[j]);
            }
            __syncthreads();

            // Reuse s[2860 .. 5676] for transposed acc_t[44 * 64]
            float *acc_t = k_buf + D * STRIDE;
            #pragma unroll
            for (int j = 0; j < 2 * T; ++j) acc_t[(g * 2 * T + j) * 64 + sq] = acc[j];
            __syncthreads();

            const int jeff_base = (USE_CRBN_V8 && step >= 2) ? L::JEFF1 : L::JEFF;
            #pragma unroll
            for (int j = 0; j < H; ++j) {
                if (j / T == col / T) {
                    int slot = g * T + j % T;
                    float tmp_val = acc_t[slot * 64 + sq] + acc_t[(2 * T + slot) * 64 + sq];
                    int ch_idx = g * H + j;
                    float prev = psi[j];
                    float rq = (USE_CRBN_V8 && step >= 2) ? s_reg_inj[q_sq * D + ch_idx] : 0.f;
                    float z = src_reg[j] + ray[j] + rq + phi_reg[j] * prev + tmp_val;
                    float target = z * rsqrtf(1.f + z * z);
                    float alpha = w[jeff_base + 0 * D + ch_idx];
                    float beta = w[jeff_base + 1 * D + ch_idx];
                    float gamma = w[jeff_base + 2 * D + ch_idx];
                    float p_new = (1.f - alpha - gamma) * prev + alpha * target + gamma * mem_slow[j];
                    mem_slow[j] = (1.f - beta) * mem_slow[j] + beta * p_new;
                    ray[j] = p_new;
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < H; ++j) psi[j] = ray[j];
    }

    // Phase 2: Value + Optional 318p Bilinear Context Gate + Policy & Bracket Kinematics Readout
    // Stage final psi into s[256 .. 3072]
    float *psi_sm = s + 256;
    #pragma unroll
    for (int j = 0; j < H; ++j) psi_sm[(g * H + j) * 64 + sq] = psi[j];
    if constexpr (USE_CRBN_V10) {
        __syncthreads();
    }

    if (g == 0) {
        float val_sq = 0.f;
        #pragma unroll
        for (int j = 0; j < H; ++j) {
            float o_j = USE_CRBN_V10 ? psi_sm[j * 64 + sq] : psi[j];
            val_sq = fmaf(o_j, w[L::VAL + j], val_sq);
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
            reinterpret_cast<double *>(s)[sq >> 5] = v_lane;
        }
    } else if constexpr (USE_CRBN_V10) {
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
                reinterpret_cast<double *>(s)[2 + (sq >> 5)] = m_lane;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        double v_cold = reinterpret_cast<double *>(s)[0] + reinterpret_cast<double *>(s)[1];
        double m_cold = 0.0;
        if constexpr (USE_CRBN_V10) {
            if (d_margin_out != nullptr) {
                m_cold = reinterpret_cast<double *>(s)[2] + reinterpret_cast<double *>(s)[3];
            }
        }
        constexpr uint64_t CORNERS = 0x8100000000000081ULL;
        if constexpr (USE_CRBN_V9) {
            const uint64_t *v9_sm = reinterpret_cast<const uint64_t *>(s + 9520);
            uint64_t st_b_v9 = v9_sm[0], cg_own_v9 = v9_sm[1], cg_opp_v9 = v9_sm[2];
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
                float(__popcll(st_a) - __popcll(st_b_v9)) * (1.f / 16.f),
                float(__popcll(own & near_emp_pre) - __popcll(opp & near_emp_pre)) * (1.f / 16.f),
                float(__popcll(wdg_own_m) - __popcll(wdg_opp_m)) * 0.25f,
                float(__popcll(cg_opp_v9) - __popcll(cg_own_v9)) * 0.25f,
                float(__popcll(own & CORNERS) - __popcll(opp & CORNERS)) * 0.25f
            };
            float mom_dot = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                mom_dot = fmaf(m8[k], w[L::MOM_COLD + k], mom_dot);
                mom_dot = fmaf(m8[k] * p_end, w[L::MOM_COLD + 8 + k], mom_dot);
            }
            v_cold += double(mom_dot);
            if constexpr (USE_CRBN_V10) {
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
        float val_out = WIN_PROB
            ? tanhf(float(v_cold) + (both_mob ? hot_dot : 0.f))
            : (float(v_cold) + (both_mob ? (6.f * tanhf(hot_dot)) : 0.f));
        out[64] = val_out;
        if constexpr (USE_CRBN_V10) {
            if (d_margin_out != nullptr) {
                float hot_mar_dot = 0.f;
                if (both_mob) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) hot_mar_dot = fmaf(tau[k], w[L::HOT_MAR + k], hot_mar_dot);
                }
                *d_margin_out = float(m_cold) + (both_mob ? (6.f * tanhf(hot_mar_dot)) : 0.f);
            }
        }

        if constexpr (USE_VCTX) {
            float mob_us = float(__popcll(us));
            float mob_them = float(__popcll(them));
            float mob_asym = (mob_us - mob_them) / (mob_us + mob_them + 1.f);
            s[8] = 2.f * p_end - 1.f;
            s[9] = val_out;
            s[10] = mob_asym;
            s[11] = 1.f - 2.f * (val_out * val_out);
            s[12] = par_s * p_end;
            s[13] = (all_even - one_odd) * p_end;
        }
    }
    if constexpr (USE_VCTX) {
        __syncthreads();
        if (tid < D) {
            float c0 = s[8], c1 = s[9], c2 = s[10];
            s[16 + tid] = w[L::POL + tid]
                + c0 * w[L::CTX_POL + 0 * D + tid]
                + c1 * w[L::CTX_POL + 1 * D + tid]
                + c2 * w[L::CTX_POL + 2 * D + tid];
            s[60 + tid] = w[L::BRK + tid]
                + c0 * w[L::CTX_BRK + 0 * D + tid]
                + c1 * w[L::CTX_BRK + 1 * D + tid]
                + c2 * w[L::CTX_BRK + 2 * D + tid];
        } else if (tid < D + 9) {
            int k = tid - D;
            float acc = 0.f;
            #pragma unroll
            for (int c = 0; c < 6; ++c) acc = fmaf(s[8 + c], w[L::CTX_KIN + c * 9 + k], acc);
            s[104 + k] = acc;
        } else if constexpr (USE_CRBN_V8) {
            if (tid >= 64 && tid < 68) {
                int q = tid - 64;
                const int q_in_s[4][4] = {{0, 1, 8, 9}, {6, 7, 14, 15}, {54, 55, 62, 63}, {48, 49, 56, 57}};
                const int q_out_s[4][5] = {{2, 10, 16, 17, 18}, {5, 13, 21, 22, 23}, {45, 46, 47, 53, 61}, {40, 41, 42, 50, 58}};
                const int e_s[4][8] = {
                    {0, 1, 2, 3, 4, 5, 6, 7},
                    {7, 15, 23, 31, 39, 47, 55, 63},
                    {56, 57, 58, 59, 60, 61, 62, 63},
                    {0, 8, 16, 24, 32, 40, 48, 56}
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
                s[120 + q] = acc;
            }
        }
        if constexpr (USE_CRBN_V9) {
            float c0 = s[8], c1 = s[9], c2 = s[10];
            for (int idx = tid; idx < 5 * D; idx += 128) {
                int j = idx / D, c = idx - j * D;
                s[3072 + idx] = w[L::W_CF_BASE + idx]
                    + c0 * w[L::W_CF_CTX + j * 3 * D + 0 * D + c]
                    + c1 * w[L::W_CF_CTX + j * 3 * D + 1 * D + c]
                    + c2 * w[L::W_CF_CTX + j * 3 * D + 2 * D + c];
            }
            if (tid >= 53 && tid < 59) {
                int k = tid - 53;
                float acc = 0.f;
                #pragma unroll
                for (int c = 0; c < 6; ++c) acc = fmaf(s[8 + c], w[L::CTX_KIN_R12 + c * 6 + k], acc);
                s[113 + k] = acc;
            }
        }
        __syncthreads();
    }

    float pol_part = 0.f;
    if (g == 0) {
        float q_part = 0.f;
        const float *pol_w = USE_VCTX ? (s + 16) : (w + L::POL);
        const float *brk_w = USE_VCTX ? (s + 60) : (w + L::BRK);
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            float pv = psi_sm[c * 64 + sq];
            pol_part = fmaf(pv, pol_w[c], pol_part);
            q_part = fmaf(pv, brk_w[c], q_part);
        }
        s[128 + sq] = q_part;
    } else if constexpr (USE_CRBN_V9) {
        const float *w_cf = s + 3072;
        float f0 = w[L::B_CF_ORB + 0 * 10 + orb];
        float f1 = w[L::B_CF_ORB + 1 * 10 + orb];
        float f2 = w[L::B_CF_ORB + 2 * 10 + orb];
        float f3 = w[L::B_CF_ORB + 3 * 10 + orb];
        float f4 = w[L::B_CF_ORB + 4 * 10 + orb];
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            float pv = psi_sm[c * 64 + sq];
            f0 = fmaf(pv, w_cf[0 * D + c], f0);
            f1 = fmaf(pv, w_cf[1 * D + c], f1);
            f2 = fmaf(pv, w_cf[2 * D + c], f2);
            f3 = fmaf(pv, w_cf[3 * D + c], f3);
            f4 = fmaf(pv, w_cf[4 * D + c], f4);
        }
        float *cf_sm = s + 3328;
        cf_sm[0 * 64 + sq] = f0;
        cf_sm[1 * 64 + sq] = f1;
        cf_sm[2 * 64 + sq] = f2;
        cf_sm[3 * 64 + sq] = f3;
        cf_sm[4 * 64 + sq] = f4;
    }
    __syncthreads();

    if (g == 0) {
        float final_pol = pol_part;
        if ((us >> sq) & 1ULL) {
            constexpr uint64_t NA = 0xfefefefefefefefeULL, NH = 0x7f7f7f7f7f7f7f7fULL;
            constexpr uint64_t CORNERS = 0x8100000000000081ULL;
            const uint64_t mv = 1ULL << sq;
            uint64_t flips = 0ULL;
            float axes_cnt = 0.f;

            const int deltas[4] = {1, 7, 8, 9};
            const uint64_t lmasks[4] = {NH, NA, ~0ULL, NH};
            const uint64_t rmasks[4] = {NA, NH, ~0ULL, NA};
            #pragma unroll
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
                q_pulled += s[128 + fsq];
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
            #pragma unroll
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

            uint64_t st_post = exact_stability_dev(cb, ca, st_a);
            float s_gain = float(__popcll(st_post) - __popcll(st_a)) * 0.25f;

            float kin[9] = {
                float(__popcll(flips)) * 0.125f,
                axes_cnt * 0.25f,
                new_c, pers_c, wipe, log_mob, f_delta,
                recap ? 1.f : 0.f,
                s_gain
            };
            const float *wk = w + L::KIN + orb * 9;
            float kin_dot = 0.f;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                float w_eff = USE_VCTX ? (wk[k] + s[104 + k]) : wk[k];
                kin_dot = fmaf(kin[k], w_eff, kin_dot);
            }
            final_pol += q_pulled + kin_dot;
            if constexpr (USE_CRBN_V9) {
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
                    kin12_dot = fmaf(kin12[k], wk12[k] + s[113 + k], kin12_dot);
                }
                const float *cf_sm = s + 3328;
                uint64_t cf_masks[4] = {
                    n_post & (~them),
                    them & (~n_post),
                    m_post & (~us),
                    (us & (~mv)) & (~m_post)
                };
                float cf_sum = 0.f;
                #pragma unroll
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
                final_pol += kin12_dot + cf_acc;
            }
            if constexpr (USE_CRBN_V8) {
                final_pol += s[120 + q_sq];
            }
        }
        out[sq] = final_pol;
    }
}

template<bool WIN_PROB = false, bool ZERO_MIX = false, bool USE_VCTX = false, bool USE_CRBN_V8 = false, bool USE_CRBN_V9 = false, bool USE_CRBN_V10 = false>
__global__ void __launch_bounds__(128, 2) carbon_forward(
    const float *__restrict__ w, int loops, const uint64_t *boards, float *out, float *d_margin = nullptr
) {
    __shared__ __align__(16) float s[CarbonLayout::SMEM];
    const uint64_t *b = boards + 2 * blockIdx.x;
    float *m_out = (USE_CRBN_V10 && d_margin != nullptr) ? (d_margin + blockIdx.x) : nullptr;
    carbon_eval_board_dev<WIN_PROB, ZERO_MIX, USE_VCTX, USE_CRBN_V8, USE_CRBN_V9, USE_CRBN_V10>(w, loops, b[0], b[1], out + 65 * blockIdx.x, s, m_out);
}

template<bool WIN_PROB = false, bool ZERO_MIX = false, bool USE_VCTX = false, bool USE_CRBN_V8 = false, bool USE_CRBN_V9 = false, bool USE_CRBN_V10 = false>
__global__ void __launch_bounds__(128, 2) carbon_forward_mcts(
    const float *__restrict__ w, int loops, const int *__restrict__ d_n_leaves, const uint64_t *boards, float *out
) {
    if (int(blockIdx.x) >= *d_n_leaves) return;
    __shared__ __align__(16) float s[CarbonLayout::SMEM];
    const uint64_t *b = boards + 2 * blockIdx.x;
    carbon_eval_board_dev<WIN_PROB, ZERO_MIX, USE_VCTX, USE_CRBN_V8, USE_CRBN_V9, USE_CRBN_V10>(w, loops, b[0], b[1], out + 65 * blockIdx.x, s, nullptr);
}

