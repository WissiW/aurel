// One block = one position. All spatial planes are channel-major in scratch.
#include "ray.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <new>
#include <vector>

namespace {
constexpr int B = 4096;
constexpr int TILE = 24;   // columns of mix + K^T V / 64 per pass
constexpr int STRIDE = 65; // skew the channel rows to avoid shared bank conflicts

template<int H, int R> struct Layout {
    static constexpr int D=2*H, O=2+4*R, E=4+6*R;
    // Exactly the ten unpadded Rust tensors; vk=[2,H,2H], mix=[2,H,H].
    static constexpr int UO=0, UE=4*R, GATE=12*R, ODD=28*R, EVEN=ODD+O*D,
                         PHI=EVEN+E*D, VK=PHI+E*D, MIX=VK+D*D,
                         VALUE=MIX+D*H, POLICY=VALUE+H, COUNT=POLICY+D;
    static constexpr int SMEM = 12*R*64; // 10R features + write/keep for R/2 channels
    static_assert((D+TILE)*STRIDE+D*TILE <= SMEM);
    static_assert(SMEM*sizeof(float) <= 48*1024);
    static_assert(H%TILE==0 && D%8==0);
};
static_assert(Layout<24,8>::COUNT==10376 && Layout<48,16>::COUNT==39952);

template<int S>
__device__ __forceinline__ uint64_t moves(uint64_t a, uint64_t b) {
    if constexpr(S!=8) b &= 0x7e7e7e7e7e7e7e7eULL;
    uint64_t l=b&(a<<S), r=b&(a>>S);
    #pragma unroll
    for(int i=0;i<5;i++) { l|=b&(l<<S); r|=b&(r>>S); }
    return (l<<S)|(r>>S);
}
__device__ __forceinline__ uint64_t legal(uint64_t a, uint64_t b) {
    return (moves<1>(a,b)|moves<8>(a,b)|moves<7>(a,b)|moves<9>(a,b)) & ~(a|b);
}

// Each lane gathers its own ordered prefix, far edge through the square
// itself. No in-place update races between the two warps. Four channel
// tiles, two barriers per tile, no synchronization inside the eight steps.
template<int C>
__device__ __forceinline__ void scan(const float *field, int sq, int dy, int dx,
                                    float (&state)[2*C]) {
    #pragma unroll 1
    for(int t=7;t>=0;--t) {
        const int y=sq/8-t*dy, x=sq%8-t*dx;
        if(unsigned(y)<8 && unsigned(x)<8) {
            const int p=8*y+x;
            #pragma unroll
            for(int j=0;j<2*C;j++)
                state[j]=fmaf(field[(2*C+j)*64+p],state[j],field[j*64+p]);
        }
    }
}

template<int H,int R>
__device__ __forceinline__ void features(const float *w, float *s, int sq,
                                         const float *odd, const float *even) {
    using L=Layout<H,R>;
    constexpr int C=R/2;
    float *field=s+10*R*64;
    #pragma unroll 1
    for(int tile=0;tile<4;tile++) {
        const int g=tile/2, first=tile*C;
        #pragma unroll
        for(int j=0;j<2*C;j++) {
            const int i=first+j%C, gate=g*2*R+(j/C)*R+(tile%2)*C+j%C;
            float u=0.f, f=0.f;
            #pragma unroll
            for(int k=0;k<4;k++) {
                f=fmaf(even[k],__ldg(w+L::GATE+k*4*R+gate),f);
                if(j>=C) u=fmaf(even[k],__ldg(w+L::UE+k*2*R+i),u);
                else if(k<2) u=fmaf(odd[k],__ldg(w+L::UO+k*2*R+i),u);
            }
            const float gate_value=1.f/(1.f+expf(-f));
            field[j*64+sq]=gate_value*u;
            field[(2*C+j)*64+sq]=1.f-gate_value;
        }
        __syncthreads();
        float sums[5][C]{};
        #pragma unroll 1
        for(int axis=0;axis<2;axis++) {
            const int dy=(g || !axis)?1:0, dx=g?(axis?-1:1):axis;
            float l[2*C]{}, r[2*C]{};
            scan<C>(field,sq,dy,dx,l);
            scan<C>(field,sq,-dy,-dx,r);
            #pragma unroll
            for(int j=0;j<C;j++) {
                float lo=l[j], le=l[C+j], ro=r[j], re=r[C+j];
                sums[0][j]+=lo+ro;
                sums[1][j]+=lo*re+ro*le;
                sums[2][j]+=le+re;
                sums[3][j]+=le*re;
                sums[4][j]+=lo*ro;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int k=0;k<5;k++) {
            #pragma unroll
            for(int j=0;j<C;j++) s[(k*2*R+first+j)*64+sq]=.5f*sums[k][j];
        }
    }
}

// All projection strides and offsets are multiples of four floats. Fetch
// each 8-wide broadcast in two transactions rather than eight scalar loads.
__device__ __forceinline__ void axpy8(float *a, float x, const float *row) {
    #pragma unroll
    for(int q=0;q<8;q+=4) {
        const float4 v=__ldg(reinterpret_cast<const float4*>(row+q));
        a[q]=fmaf(x,v.x,a[q]); a[q+1]=fmaf(x,v.y,a[q+1]);
        a[q+2]=fmaf(x,v.z,a[q+2]); a[q+3]=fmaf(x,v.w,a[q+3]);
    }
}

// Reuse one scalar across eight independent FP32 accumulators. The warp
// reads the same weight vector, while square-varying data are contiguous.
template<int N,int BASE,int D>
__device__ __forceinline__ void project(const float *w, const float *base, const float *x,
                                        int sq, float *out) {
    #pragma unroll 1
    for(int j=0;j<D;j+=8) {
        float a[8]{};
        #pragma unroll 4
        for(int i=0;i<N;i++) {
            const float z=i<BASE?base[i]:x[(i-BASE)*64+sq];
            axpy8(a,z,w+i*D+j);
        }
        #pragma unroll
        for(int q=0;q<8;q++) out[j+q]=a[q];
    }
}

// Project one parity block. For K the right H columns are used, for V
// the left H columns. Only the current TILE of V is materialized.
template<int H,int N>
__device__ __forceinline__ void vk(const float *w, const float *psi, float *out, int sq) {
    #pragma unroll 1
    for(int j=0;j<N;j+=8) {
        float a[8]{};
        #pragma unroll 4
        for(int i=0;i<H;i++) {
            axpy8(a,psi[i],w+i*2*H+j);
        }
        #pragma unroll
        for(int q=0;q<8;q++) out[(j+q)*STRIDE+sq]=a[q];
    }
}

// 8x8 lane grid. Each thread reduces a (D/8)x3 microtile over all 64
// squares. Store M transposed so psi multiplies contiguous output columns.
template<int H>
__device__ __forceinline__ void memory(const float *mix, const float *k, const float *v,
                                       float *w, int col, int sq) {
    constexpr int I=2*H/8, J=TILE/8;
    float a[I][J]{};
    #pragma unroll 4
    for(int t=0;t<64;t++) {
        float y[J];
        #pragma unroll
        for(int j=0;j<J;j++) y[j]=v[(sq%8+8*j)*STRIDE+t];
        #pragma unroll
        for(int i=0;i<I;i++) {
            const float x=k[(sq/8+8*i)*STRIDE+t];
            #pragma unroll
            for(int j=0;j<J;j++) a[i][j]=fmaf(x,y[j],a[i][j]);
        }
    }
    #pragma unroll
    for(int i=0;i<I;i++) {
        const int row=sq/8+8*i;
        #pragma unroll
        for(int j=0;j<J;j++) {
            const int local=sq%8+8*j, dst=col+local;
            float b=row/H==dst/H?__ldg(mix+row*H+dst%H):0.f;
            w[row*TILE+local]=fmaf(a[i][j],1.f/64.f,b);
        }
    }
}

template<int H,int R>
__device__ __forceinline__ void evaluate(const float *__restrict__ w, int loops,
                    const uint64_t *bd, float *out, float *s, int sq) {
    using L=Layout<H,R>;
    constexpr int D=2*H;
    const uint64_t own=bd[0], opp=bd[1];
    const float a=(own>>sq)&1, b=(opp>>sq)&1;
    const float m=(legal(own,opp)>>sq)&1, n=(legal(opp,own)>>sq)&1;
    const float o[2]={a-b,m-n}, e[4]={1.f-a-b,m+n,m*n,1.f};
    features<H,R>(w,s,sq,o,e);
    float psi[D], source[D], phi[D], next[D];
    project<L::O,2,D>(w+L::ODD,o,s,sq,next);
    #pragma unroll
    for(int j=0;j<H;j++) { psi[j]=next[j]; source[j]=next[H+j]; }
    project<L::E,4,D>(w+L::EVEN,e,s+4*R*64,sq,next);
    #pragma unroll
    for(int j=0;j<H;j++) { psi[H+j]=next[j]; source[H+j]=next[H+j]; }
    project<L::E,4,D>(w+L::PHI,e,s+4*R*64,sq,phi);
    __syncthreads(); // features are dead: alias scratch for K, V and W
    float *k=s, *v=k+D*STRIDE, *mat=v+TILE*STRIDE;
    #pragma unroll 1
    for(int step=0;step<loops;step++) {
        #pragma unroll
        for(int g=0;g<2;g++) vk<H,H>(w+L::VK+g*H*D+H,psi+g*H,k+g*H*STRIDE,sq);
        #pragma unroll 1
        for(int col=0;col<D;col+=TILE) {
            const int off=col/H*H;
            vk<H,TILE>(w+L::VK+off*D+col%H,psi+off,v,sq);
            __syncthreads();
            memory<H>(w+L::MIX,k,v,mat,col,sq);
            __syncthreads();
            float acc[TILE]{};
            #pragma unroll 4
            for(int i=0;i<D;i++) {
                #pragma unroll
                for(int j=0;j<TILE;j++) acc[j]=fmaf(psi[i],mat[i*TILE+j],acc[j]);
            }
            #pragma unroll
            for(int j=0;j<TILE;j++) {
                const int t=col+j;
                const float z=fmaf(phi[t],psi[t],source[t])+acc[j];
                const float target=z*rsqrtf(fmaf(z,z,1.f));
                next[t]=fmaf(psi[t]-target,1.f-.6f,target);
            }
            __syncthreads(); // all lanes consumed W before the next tile/loop
        }
        #pragma unroll
        for(int j=0;j<D;j++) psi[j]=next[j];
    }
    float policy=0.f, val=0.f;
    #pragma unroll
    for(int j=0;j<D;j++) {
        policy=fmaf(psi[j],__ldg(w+L::POLICY+j),policy);
        if(j<H) val=fmaf(psi[j],__ldg(w+L::VALUE+j),val);
    }
    out[sq]=policy;
    #pragma unroll
    for(int i=16;i;i/=2) val+=__shfl_down_sync(0xffffffffu,val,i);
    if(sq%32==0) s[sq/32]=val;
    __syncthreads();
    if(sq==0) out[64]=s[0]+s[1];
}

template<int H,int R>
__global__ void __launch_bounds__(64,2) forward(const float *__restrict__ w, int loops,
                                        const uint64_t *boards, float *out) {
    __shared__ float scratch[Layout<H,R>::SMEM];
    evaluate<H,R>(w,loops,boards+2*blockIdx.x,out+65*blockIdx.x,scratch,threadIdx.x);
}

#include "ray_loop.cuh"
#include "carbon_r2.cuh"
#include "carbon_tc.cuh"
#include "gpu_mcts.cuh"

static uint32_t host_pack_h2_rn(float x0, float x1) {
    __half2 h = __floats2half2_rn(x0, x1);
    uint32_t u = 0u;
    std::memcpy(&u, &h, sizeof(uint32_t));
    return u;
}

static float host_clamp_fp16_finite(float x) {
    if (!std::isfinite(x)) return 0.f;
    return std::fmin(std::fmax(x, -65504.f), 65504.f);
}

static void host_split_ozaki2(float x0, float x1, uint32_t &hi2, uint32_t &lo2) {
    const float c0 = host_clamp_fp16_finite(x0);
    const float c1 = host_clamp_fp16_finite(x1);
    __half h0 = __float2half_rn(c0), h1 = __float2half_rn(c1);
    float f0 = __half2float(h0), f1 = __half2float(h1);
    hi2 = host_pack_h2_rn(f0, f1);
    lo2 = host_pack_h2_rn(
        host_clamp_fp16_finite((c0 - f0) * 2048.f),
        host_clamp_fp16_finite((c1 - f1) * 2048.f)
    );
}

static void host_pack_kn_to_tc(const std::vector<float> &W, int K_pad, int N_pad, uint4 *dst) {
    const int nt_cnt = N_pad / 8;
    const int kt_cnt = K_pad / 16;
    for (int nt = 0; nt < nt_cnt; ++nt) {
        for (int kt = 0; kt < kt_cnt; ++kt) {
            for (int lane = 0; lane < 32; ++lane) {
                const int gid = lane >> 2;
                const int t = lane & 3;
                const int n = 8 * nt + gid;
                const int k0 = 16 * kt + 2 * t;
                const int k1 = 16 * kt + 8 + 2 * t;
                uint32_t bhi0, blo0, bhi1, blo1;
                host_split_ozaki2(W[k0 * N_pad + n], W[(k0 + 1) * N_pad + n], bhi0, blo0);
                host_split_ozaki2(W[k1 * N_pad + n], W[(k1 + 1) * N_pad + n], bhi1, blo1);
                dst[(nt * kt_cnt + kt) * 32 + lane] = make_uint4(bhi0, bhi1, blo0, blo1);
            }
        }
    }
}

static void build_carbon_tc_weights_host(const float *w, std::vector<uint4> &slab) {
    using L = CarbonLayout;
    using TL = TcSlabLayout;
    slab.assign(TL::TOTAL_UINT4, make_uint4(0u, 0u, 0u, 0u));

    auto map44 = [](int c) { return (c < 22) ? c : (c + 2); };

    // ODD | TACT_ODD: [16, 48]
    {
        std::vector<float> W(16 * 48, 0.f);
        for (int r = 0; r < 11; ++r)
            for (int c = 0; c < 44; ++c) W[r * 48 + map44(c)] = w[L::ODD + r * 44 + c];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 44; ++c) W[(11 + r) * 48 + map44(c)] = w[L::TACT_ODD + r * 44 + c];
        host_pack_kn_to_tc(W, 16, 48, slab.data() + TL::ODD);
    }
    // EVEN | TACT_EVEN: [32, 48]
    {
        std::vector<float> W(32 * 48, 0.f);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 44; ++c) W[r * 48 + map44(c)] = w[L::EVEN + r * 44 + c];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 44; ++c) W[(16 + r) * 48 + map44(c)] = w[L::TACT_EVEN + r * 44 + c];
        host_pack_kn_to_tc(W, 32, 48, slab.data() + TL::EVEN);
    }
    // PHI | TACT_PHI: [32, 48]
    {
        std::vector<float> W(32 * 48, 0.f);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 44; ++c) W[r * 48 + map44(c)] = w[L::PHI + r * 44 + c];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 44; ++c) W[(16 + r) * 48 + map44(c)] = w[L::TACT_PHI + r * 44 + c];
        host_pack_kn_to_tc(W, 32, 48, slab.data() + TL::PHI);
    }
    // Stage 0 & Stage 1 ray operators
    for (int stg = 0; stg < 2; ++stg) {
        const int stg_off = TL::STG0 + stg * TL::STG_STRIDE;
        const int uo_base = stg ? L::UO1 : L::UO;
        const int ue_base = stg ? L::UE1 : L::UE;
        const int gt_base = stg ? L::GATE1 : L::GATE;
        const int ro_base = stg ? L::RO1 : L::RO;
        const int re_base = stg ? L::RE1 : L::RE;

        // UO: [32, 16] (rows 0..24)
        {
            std::vector<float> W(32 * 16, 0.f);
            for (int r = 0; r < 25; ++r)
                for (int c = 0; c < 16; ++c) W[r * 16 + c] = w[uo_base + r * 16 + c];
            host_pack_kn_to_tc(W, 32, 16, slab.data() + stg_off + TL::STG_UO);
        }
        // UE | GATE: [32, 48] (rows 0..27, cols 0..15 = UE, cols 16..47 = GATE)
        {
            std::vector<float> W(32 * 48, 0.f);
            for (int r = 0; r < 28; ++r) {
                for (int c = 0; c < 16; ++c) W[r * 48 + c] = w[ue_base + r * 16 + c];
                for (int c = 0; c < 32; ++c) W[r * 48 + 16 + c] = w[gt_base + r * 32 + c];
            }
            host_pack_kn_to_tc(W, 32, 48, slab.data() + stg_off + TL::STG_UE_GT);
        }
        // RO & RE 2-tile `C = 4` readouts
        const int g0_ro_t[4] = {0, 2, 4, 6};
        const int g1_ro_t[3] = {1, 3, 5};
        const int g0_re_t[4] = {0, 2, 4, 6};
        const int g1_re_t[5] = {1, 3, 5, 7, 8};
        for (int tl = 0; tl < 2; ++tl) {
            const int ch0 = 4 * tl;
            std::vector<float> W_ro(32 * 24, 0.f);
            for (int ik = 0; ik < 4; ++ik)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < 22; ++c)
                        W_ro[(4 * ik + j) * 24 + c] = w[ro_base + (g0_ro_t[ik] * 8 + ch0 + j) * 22 + c];
            for (int ik = 0; ik < 3; ++ik)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < 22; ++c)
                        W_ro[(16 + 4 * ik + j) * 24 + c] = w[ro_base + (g1_ro_t[ik] * 8 + ch0 + j) * 22 + c];
            host_pack_kn_to_tc(W_ro, 32, 24, slab.data() + stg_off + (tl == 0 ? TL::STG_RO0 : TL::STG_RO1));

            std::vector<float> W_re(48 * 24, 0.f);
            for (int ik = 0; ik < 4; ++ik)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < 22; ++c)
                        W_re[(4 * ik + j) * 24 + c] = w[re_base + (g0_re_t[ik] * 8 + ch0 + j) * 22 + c];
            for (int ik = 0; ik < 5; ++ik)
                for (int j = 0; j < 4; ++j)
                    for (int c = 0; c < 22; ++c)
                        W_re[(16 + 4 * ik + j) * 24 + c] = w[re_base + (g1_re_t[ik] * 8 + ch0 + j) * 22 + c];
            host_pack_kn_to_tc(W_re, 48, 24, slab.data() + stg_off + (tl == 0 ? TL::STG_RE0 : TL::STG_RE1));
        }
    }
    // WV_0, WK_0, WV_1, WK_1: [32, 24]
    for (int p = 0; p < 2; ++p) {
        std::vector<float> W_v(32 * 24, 0.f), W_k(32 * 24, 0.f);
        const int vk_p = L::VK + p * 22 * 44;
        for (int r = 0; r < 22; ++r) {
            for (int c = 0; c < 22; ++c) {
                W_v[r * 24 + c] = w[vk_p + r * 44 + c];
                W_k[r * 24 + c] = w[vk_p + r * 44 + 22 + c];
            }
        }
        host_pack_kn_to_tc(W_v, 32, 24, slab.data() + (p == 0 ? TL::WV0 : TL::WV1));
        host_pack_kn_to_tc(W_k, 32, 24, slab.data() + (p == 0 ? TL::WK0 : TL::WK1));
    }
}

// Column-major (`dst[t * 64 + s]`): warp threads `s = 0..31` load contiguous floats in 1 coalesced L1 transaction!
static void build_green_host(float len, float *dst) {
    const float denom = 2.f * len * len;
    for (int s = 0; s < 64; ++s) {
        int rs = s / 8, cs = s % 8;
        float row[64];
        float sum = 0.f;
        for (int t = 0; t < 64; ++t) {
            int rt = t / 8, ct = t % 8;
            float d2 = float((rs - rt) * (rs - rt) + (cs - ct) * (cs - ct));
            float w = std::exp(-d2 / denom);
            row[t] = w;
            sum += w;
        }
        float inv = 1.f / sum;
        for (int t = 0; t < 64; ++t) dst[t * 64 + s] = row[t] * inv;
    }
}

struct Handle {
    cudaStream_t stream{};
    float *weights{}, *result{}, *host_result{}, *d_margin{}, *host_margin{};
    uint4 *tc_weights{};
    uint64_t *input{}, *host_input{};
    int width{}, loops{}, pending{};
    GpuMctsState *mcts{};
};

static void free_mcts_state(GpuMctsState *m, cudaStream_t stream) {
    if (!m) return;
    if (stream) cudaStreamSynchronize(stream);
    if (m->arenas[0]) cudaFree(m->arenas[0]);
    if (m->arenas[1]) cudaFree(m->arenas[1]);
    if (m->d_len) cudaFree(m->d_len);
    if (m->d_root_idx) cudaFree(m->d_root_idx);
    if (m->d_swapped) cudaFree(m->d_swapped);
    if (m->d_cache) cudaFree(m->d_cache);
    if (m->d_cache_locks) cudaFree(m->d_cache_locks);
    if (m->d_wave_leaves) cudaFree(m->d_wave_leaves);
    if (m->d_leaf_boards) cudaFree(m->d_leaf_boards);
    if (m->d_leaf_paths) cudaFree(m->d_leaf_paths);
    if (m->d_leaf_plens) cudaFree(m->d_leaf_plens);
    if (m->d_eval_out) cudaFree(m->d_eval_out);
    if (m->d_ctrl) cudaFree(m->d_ctrl);
    if (m->h_ctrl) cudaFreeHost(m->h_ctrl);
    delete m;
}
}
extern "C" void ray_free(void *opaque) {
    auto *h=static_cast<Handle*>(opaque);
    if(!h) return;
    cudaSetDevice(0);
    if(h->mcts) free_mcts_state(h->mcts, h->stream);
    if(h->stream) cudaStreamSynchronize(h->stream);
    if(h->weights) cudaFree(h->weights);
    if(h->tc_weights) cudaFree(h->tc_weights);
    if(h->input) cudaFree(h->input);
    if(h->result) cudaFree(h->result);
    if(h->d_margin) cudaFree(h->d_margin);
    if(h->host_input) cudaFreeHost(h->host_input);
    if(h->host_result) cudaFreeHost(h->host_result);
    if(h->host_margin) cudaFreeHost(h->host_margin);
    if(h->stream) cudaStreamDestroy(h->stream);
    delete h;
}
extern "C" int ray_create(void **out,const float *weights,int count,int width,int loops) {
    if(!out) return cudaErrorInvalidValue;
    *out=nullptr;
    int expected;
    switch(width) {
    case 22:
    case 122: expected=CarbonLayout::RAW_COUNT; break;
    case 222: expected=CarbonLayout::RAW_COUNT_V5; break;
    case 322: expected=CarbonLayout::RAW_COUNT_V8; break;
    case 338: expected=CarbonLayout::RAW_COUNT_V9; break;
    case 347:
    case 348: expected=CarbonLayout::RAW_COUNT_V10; break;
    case 24: expected=Layout<24,8>::COUNT; break;
    case 48: expected=Layout<48,16>::COUNT; break;
    case 28: expected=LoopLayout<28,8>::COUNT; break;
    case 54: expected=LoopLayout<54,16>::COUNT; break;
    default: return cudaErrorInvalidValue;
    }
    if(!weights || loops<1 || loops>64 || count!=expected) return cudaErrorInvalidValue;
    const bool is_crbn = (width==22 || width==122 || width==222 || width==322 || width==338 || width==347 || width==348);
    const bool is_tc = (width==338 || width==347 || width==348);
    const bool need_margin = (width==348);
    if(is_crbn && !(weights[0]>0.f && weights[1]>0.f)) return cudaErrorInvalidValue;
    auto *h=new(std::nothrow) Handle;
    if(!h) return cudaErrorMemoryAllocation;
    h->width=width; h->loops=loops;
    std::vector<float> host_w;
    std::vector<uint4> host_tc;
    const float *upload_ptr = weights;
    int upload_count = count;
    if(is_crbn) {
        host_w.assign(CarbonLayout::DEV_COUNT, 0.f);
        std::memcpy(host_w.data(), weights, count * sizeof(float));
        build_green_host(weights[0], host_w.data() + CarbonLayout::G1);
        build_green_host(weights[1], host_w.data() + CarbonLayout::G2);
        upload_ptr = host_w.data();
        upload_count = CarbonLayout::DEV_COUNT;
        if(is_tc) {
            build_carbon_tc_weights_host(host_w.data(), host_tc);
        }
    }
    #define INIT(call) do {auto rc=(call); if(rc!=cudaSuccess){ray_free(h);return rc;}} while(0)
    INIT(cudaSetDevice(0));
    INIT(cudaStreamCreateWithFlags(&h->stream,cudaStreamNonBlocking));
    INIT(cudaMalloc(&h->weights,upload_count*sizeof(float)));
    if(is_tc) {
        INIT(cudaMalloc(&h->tc_weights,host_tc.size()*sizeof(uint4)));
    }
    INIT(cudaMalloc(&h->input,B*2*sizeof(uint64_t)));
    INIT(cudaMalloc(&h->result,B*65*sizeof(float)));
    if(need_margin) {
        INIT(cudaMalloc(&h->d_margin,B*sizeof(float)));
        INIT(cudaMallocHost(&h->host_margin,B*sizeof(float)));
    }
    INIT(cudaMallocHost(&h->host_input,B*2*sizeof(uint64_t)));
    INIT(cudaMallocHost(&h->host_result,B*65*sizeof(float)));
    INIT(cudaMemcpyAsync(h->weights,upload_ptr,upload_count*sizeof(float),cudaMemcpyHostToDevice,h->stream));
    if(is_tc) {
        INIT(cudaMemcpyAsync(h->tc_weights,host_tc.data(),host_tc.size()*sizeof(uint4),cudaMemcpyHostToDevice,h->stream));
    }
    INIT(cudaStreamSynchronize(h->stream));
    #undef INIT
    *out=h;
    return 0;
}
#define CHECK(call) do {auto rc=(call); if(rc!=cudaSuccess) return rc;} while(0)
extern "C" int ray_submit(void *opaque,const uint64_t *boards,int n) {
    auto *h=static_cast<Handle*>(opaque);
    if(!h || !boards || h->pending || n<1 || n>B) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    const auto bytes=n*2*sizeof(uint64_t);
    std::memcpy(h->host_input,boards,bytes);
    CHECK(cudaMemcpyAsync(h->input,h->host_input,bytes,cudaMemcpyHostToDevice,h->stream));
    if(h->width==22) carbon_forward<false,false,false,false,false,false><<<n,128,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else if(h->width==122) carbon_forward<true,true,false,false,false,false><<<n,128,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else if(h->width==222) carbon_forward<true,true,true,false,false,false><<<n,128,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else if(h->width==322) carbon_forward<true,true,true,true,false,false><<<n,128,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else if(h->width==338) carbon_tc_forward<false,false><<<n,128,0,h->stream>>>(h->weights,h->tc_weights,h->loops,h->input,h->result,nullptr);
    else if(h->width==347) carbon_tc_forward<true,false><<<n,128,0,h->stream>>>(h->weights,h->tc_weights,h->loops,h->input,h->result,nullptr);
    else if(h->width==348) carbon_tc_forward<true,true><<<n,128,0,h->stream>>>(h->weights,h->tc_weights,h->loops,h->input,h->result,h->d_margin);
    else if(h->width==24) forward<24,8><<<n,64,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else if(h->width==28) loop_forward<28,8><<<n,128,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else if(h->width==54) loop_forward<54,16><<<n,128,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    else forward<48,16><<<n,64,0,h->stream>>>(h->weights,h->loops,h->input,h->result);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(h->host_result,h->result,n*65*sizeof(float),cudaMemcpyDeviceToHost,h->stream));
    if(h->width==348) {
        CHECK(cudaMemcpyAsync(h->host_margin,h->d_margin,n*sizeof(float),cudaMemcpyDeviceToHost,h->stream));
    }
    h->pending=n;
    return 0;
}
extern "C" int ray_finish(void *opaque,int n,float *out) {
    auto *h=static_cast<Handle*>(opaque);
    if(!h || !out || n<1 || h->pending!=n) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    CHECK(cudaStreamSynchronize(h->stream));
    h->pending=0;
    std::memcpy(out,h->host_result,n*65*sizeof(float));
    return 0;
}
extern "C" int ray_finish_dual(void *opaque,int n,float *out,float *margin_out) {
    auto *h=static_cast<Handle*>(opaque);
    if(!h || !out || !margin_out || n<1 || h->pending!=n || h->width==347) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    CHECK(cudaStreamSynchronize(h->stream));
    h->pending=0;
    std::memcpy(out,h->host_result,n*65*sizeof(float));
    if(h->width==348) {
        std::memcpy(margin_out,h->host_margin,n*sizeof(float));
    } else {
        for(int i=0;i<n;++i) margin_out[i]=h->host_result[i*65+64];
    }
    return 0;
}
extern "C" int ray_occupancy(void *opaque,int *sms,int *blocks) {
    auto *h=static_cast<Handle*>(opaque);
    if(!h || !sms || !blocks) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    CHECK(cudaDeviceGetAttribute(sms,cudaDevAttrMultiProcessorCount,0));
    if(h->width==22) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_forward<false,false,false,false,false,false>,128,0);
    if(h->width==122) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_forward<true,true,false,false,false,false>,128,0);
    if(h->width==222) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_forward<true,true,true,false,false,false>,128,0);
    if(h->width==322) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_forward<true,true,true,true,false,false>,128,0);
    if(h->width==338) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_tc_forward<false,false>,128,0);
    if(h->width==347) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_tc_forward<true,false>,128,0);
    if(h->width==348) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,carbon_tc_forward<true,true>,128,0);
    if(h->width==24) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,forward<24,8>,64,0);
    if(h->width==28) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,loop_forward<28,8>,128,0);
    if(h->width==54) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,loop_forward<54,16>,128,0);
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,forward<48,16>,64,0);
}

extern "C" int ray_mcts_init(void *opaque, void **ctrl_out) {
    auto *h = static_cast<Handle *>(opaque);
    if (!h || !ctrl_out || !(h->width == 22 || h->width == 122 || h->width == 222 || h->width == 322 || h->width == 338 || h->width == 347 || h->width == 348)) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    if (h->mcts) {
        *ctrl_out = h->mcts->h_ctrl;
        return 0;
    }
    auto *m = new(std::nothrow) GpuMctsState;
    if (!m) return cudaErrorMemoryAllocation;
    #define MINIT(call) do { auto rc = (call); if (rc != cudaSuccess) { free_mcts_state(m, h->stream); return rc; } } while(0)
    MINIT(cudaMalloc(&m->arenas[0], size_t(GM_ARENA_CAP) * sizeof(GpuNode)));
    MINIT(cudaMalloc(&m->arenas[1], size_t(GM_ARENA_CAP) * sizeof(GpuNode)));
    MINIT(cudaMalloc(&m->d_len, sizeof(uint32_t)));
    MINIT(cudaMalloc(&m->d_root_idx, sizeof(uint32_t)));
    MINIT(cudaMalloc(&m->d_swapped, sizeof(uint32_t)));
    MINIT(cudaMalloc(&m->d_cache, size_t(GM_CACHE_LEN) * sizeof(GpuEvalSlot)));
    MINIT(cudaMalloc(&m->d_cache_locks, size_t(GM_CACHE_LEN) * sizeof(uint32_t)));
    MINIT(cudaMalloc(&m->d_wave_leaves, sizeof(int)));
    MINIT(cudaMalloc(&m->d_leaf_boards, size_t(GM_MAX_WAVE) * 2 * sizeof(uint64_t)));
    MINIT(cudaMalloc(&m->d_leaf_paths, size_t(GM_MAX_WAVE) * GM_MAX_PATH * sizeof(uint32_t)));
    MINIT(cudaMalloc(&m->d_leaf_plens, size_t(GM_MAX_WAVE) * sizeof(int)));
    MINIT(cudaMalloc(&m->d_eval_out, size_t(GM_MAX_WAVE) * 65 * sizeof(float)));
    MINIT(cudaMalloc(&m->d_ctrl, sizeof(GpuWaveCtrl)));
    MINIT(cudaMallocHost(reinterpret_cast<void **>(&m->h_ctrl), sizeof(GpuWaveCtrl)));
    std::memset(m->h_ctrl, 0, sizeof(GpuWaveCtrl));
    MINIT(cudaMemsetAsync(m->d_ctrl, 0, sizeof(GpuWaveCtrl), h->stream));
    MINIT(cudaMemsetAsync(m->d_cache, 0, size_t(GM_CACHE_LEN) * sizeof(GpuEvalSlot), h->stream));
    MINIT(cudaMemsetAsync(m->d_cache_locks, 0, size_t(GM_CACHE_LEN) * sizeof(uint32_t), h->stream));
    mcts_reset_k<<<1, 1, 0, h->stream>>>(m->arenas[0], m->d_len, m->d_root_idx, m->d_ctrl);
    MINIT(cudaGetLastError());
    MINIT(cudaMemcpyAsync(m->h_ctrl, m->d_ctrl, sizeof(GpuWaveCtrl), cudaMemcpyDeviceToHost, h->stream));
    MINIT(cudaStreamSynchronize(h->stream));
    #undef MINIT
    h->mcts = m;
    *ctrl_out = m->h_ctrl;
    return 0;
}

extern "C" int ray_mcts_new_game(void *opaque) {
    auto *h = static_cast<Handle *>(opaque);
    if (!h || !h->mcts) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    GpuMctsState *m = h->mcts;
    m->cur_arena = 0;
    m->cache_epoch += 1u;
    if (m->cache_epoch == 0u) {
        m->cache_epoch = 1u;
        CHECK(cudaMemsetAsync(m->d_cache, 0, size_t(GM_CACHE_LEN) * sizeof(GpuEvalSlot), h->stream));
    }
    mcts_reset_k<<<1, 1, 0, h->stream>>>(m->arenas[0], m->d_len, m->d_root_idx, m->d_ctrl);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(m->h_ctrl, m->d_ctrl, sizeof(GpuWaveCtrl), cudaMemcpyDeviceToHost, h->stream));
    CHECK(cudaStreamSynchronize(h->stream));
    return 0;
}

extern "C" int ray_mcts_locate(
    void *opaque, int has_prev, uint64_t prev_own, uint64_t prev_opp, uint64_t new_own, uint64_t new_opp
) {
    auto *h = static_cast<Handle *>(opaque);
    if (!h || !h->mcts) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    GpuMctsState *m = h->mcts;
    int cur = m->cur_arena;
    mcts_locate_k<<<1, 1, 0, h->stream>>>(
        m->arenas[cur], m->arenas[1 - cur], m->d_len, m->d_root_idx, m->d_swapped,
        has_prev, prev_own, prev_opp, new_own, new_opp, m->d_ctrl
    );
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(&m->h_swapped_staging, m->d_swapped, sizeof(uint32_t), cudaMemcpyDeviceToHost, h->stream));
    CHECK(cudaMemcpyAsync(m->h_ctrl, m->d_ctrl, sizeof(GpuWaveCtrl), cudaMemcpyDeviceToHost, h->stream));
    CHECK(cudaStreamSynchronize(h->stream));
    if (m->h_swapped_staging != 0u) {
        m->cur_arena = 1 - cur;
    }
    return 0;
}

extern "C" int ray_mcts_seed_cache(void *opaque, const uint64_t *boards, const float *evals65, int n) {
    auto *h = static_cast<Handle *>(opaque);
    if (!h || !h->mcts || !boards || !evals65 || n < 1 || n > B) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    GpuMctsState *m = h->mcts;
    std::memcpy(h->host_input, boards, size_t(n) * 2 * sizeof(uint64_t));
    std::memcpy(h->host_result, evals65, size_t(n) * 65 * sizeof(float));
    CHECK(cudaMemcpyAsync(h->input, h->host_input, size_t(n) * 2 * sizeof(uint64_t), cudaMemcpyHostToDevice, h->stream));
    CHECK(cudaMemcpyAsync(h->result, h->host_result, size_t(n) * 65 * sizeof(float), cudaMemcpyHostToDevice, h->stream));
    mcts_seed_cache_k<<<n, 32, 0, h->stream>>>(m->d_cache, m->cache_epoch, h->input, h->result, n);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(h->stream));
    return 0;
}

extern "C" int ray_mcts_burst_submit(void *opaque, uint64_t root_own, uint64_t root_opp, int n_waves) {
    auto *h = static_cast<Handle *>(opaque);
    if (!h || !h->mcts || h->pending || n_waves < 1 || n_waves > 16) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    GpuMctsState *m = h->mcts;
    GpuNode *nodes = m->arenas[m->cur_arena];
    int grid_cap = int(m->h_ctrl->wave_target);
    if (grid_cap < 1) grid_cap = 1;
    if (grid_cap > GM_MAX_WAVE) grid_cap = GM_MAX_WAVE;

    // Async DMA ONLY the active input slice (`48 B + n_settled_in * 520 B`) to GDDR7 `d_ctrl`,
    // and if playouts == 0 on h_ctrl (start of move), zero the 5 counters on d_ctrl too!
    size_t in_bytes = offsetof(GpuWaveCtrl, settled_in) + size_t(m->h_ctrl->n_settled_in) * sizeof(GpuSettledLeaf);
    CHECK(cudaMemcpyAsync(m->d_ctrl, m->h_ctrl, in_bytes, cudaMemcpyHostToDevice, h->stream));
    if (m->h_ctrl->playouts == 0ULL && m->h_ctrl->evals == 0ULL && m->h_ctrl->gpu_launches == 0ULL) {
        CHECK(cudaMemsetAsync(&m->d_ctrl->playouts, 0, 5 * sizeof(unsigned long long) + 4 * sizeof(uint32_t), h->stream));
    }

    for (int w = 0; w < n_waves; ++w) {
        mcts_select_k<<<1, 256, 0, h->stream>>>(
            nodes, m->d_len, m->d_root_idx, m->d_cache, m->cache_epoch,
            root_own, root_opp, m->d_ctrl, w,
            m->d_wave_leaves, m->d_leaf_boards, m->d_leaf_paths, m->d_leaf_plens
        );
        if (h->width == 22) {
            carbon_forward_mcts<false, false, false, false><<<grid_cap, 128, 0, h->stream>>>(
                h->weights, h->loops, m->d_wave_leaves, m->d_leaf_boards, m->d_eval_out
            );
        } else if (h->width == 122) {
            carbon_forward_mcts<true, true, false, false><<<grid_cap, 128, 0, h->stream>>>(
                h->weights, h->loops, m->d_wave_leaves, m->d_leaf_boards, m->d_eval_out
            );
        } else if (h->width == 222) {
            carbon_forward_mcts<true, true, true, false, false><<<grid_cap, 128, 0, h->stream>>>(
                h->weights, h->loops, m->d_wave_leaves, m->d_leaf_boards, m->d_eval_out
            );
        } else if (h->width == 322) {
            carbon_forward_mcts<true, true, true, true, false, false><<<grid_cap, 128, 0, h->stream>>>(
                h->weights, h->loops, m->d_wave_leaves, m->d_leaf_boards, m->d_eval_out
            );
        } else if (h->width == 338) {
            carbon_tc_forward_mcts<false><<<grid_cap, 128, 0, h->stream>>>(
                h->weights, h->tc_weights, h->loops, m->d_wave_leaves, m->d_leaf_boards, m->d_eval_out
            );
        } else {
            carbon_tc_forward_mcts<true><<<grid_cap, 128, 0, h->stream>>>(
                h->weights, h->tc_weights, h->loops, m->d_wave_leaves, m->d_leaf_boards, m->d_eval_out
            );
        }
        mcts_expand_backup_k<<<grid_cap, 32, 0, h->stream>>>(
            nodes, m->d_len, m->d_cache, m->d_cache_locks, m->cache_epoch,
            m->d_ctrl, m->d_wave_leaves, m->d_leaf_boards, m->d_leaf_paths, m->d_leaf_plens, m->d_eval_out
        );
    }
    mcts_export_k<<<1, 1, 0, h->stream>>>(nodes, m->d_len, m->d_root_idx, m->d_ctrl);
    // Async DMA output region (`n_solve_reqs` through `kids_snap` = ~36 KB) back to pinned `h_ctrl`!
    size_t out_off = offsetof(GpuWaveCtrl, n_solve_reqs);
    CHECK(cudaMemcpyAsync(
        reinterpret_cast<char *>(m->h_ctrl) + out_off,
        reinterpret_cast<const char *>(m->d_ctrl) + out_off,
        sizeof(GpuWaveCtrl) - out_off,
        cudaMemcpyDeviceToHost,
        h->stream
    ));
    CHECK(cudaGetLastError());
    h->pending = -1;
    return 0;
}

extern "C" int ray_mcts_burst_finish(void *opaque) {
    auto *h = static_cast<Handle *>(opaque);
    if (!h || !h->mcts || h->pending != -1) return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(0));
    CHECK(cudaStreamSynchronize(h->stream));
    h->pending = 0;
    return 0;
}

extern "C" int ray_mcts_burst(void *opaque, uint64_t root_own, uint64_t root_opp, int n_waves) {
    int rc = ray_mcts_burst_submit(opaque, root_own, root_opp, n_waves);
    if (rc != 0) return rc;
    return ray_mcts_burst_finish(opaque);
}
#undef CHECK
