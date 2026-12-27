// Included from ray.cu inside the anonymous namespace. A pair of two-warp
// teams owns odd/even state, temporarily becoming straight/diagonal teams
// during the scans. No inter-block communication or global workspace.
template<int H, int R> struct LoopLayout {
    static constexpr int D=2*H, C=2, T=H==28?7:9;
    static constexpr int ODD=0, EVEN=2*D, PHI=EVEN+4*D, UO=PHI+4*D,
        UE=UO+(2+H)*2*R, GATE=UE+(4+H)*2*R, RO=GATE+(4+H)*4*R,
        RE=RO+7*R*H, VK=RE+9*R*H, MIX=VK+D*D, VALUE=MIX+D*H,
        POLICY=VALUE+H, COUNT=POLICY+D;
    // First phase: psi, write/keep, features, odd sums. Second: K, V,
    // then reuse the matrix for the two teams' partial dot products.
    static constexpr int RAYS=(D+26*C)*64, MEM=(D+2*T)*STRIDE+128*2*T;
    static constexpr int SMEM=RAYS>MEM?RAYS:MEM;
    static_assert(R%C==0 && H%T==0 && D<=128);
    static_assert(SMEM*sizeof(float)<=(H==28?32:48)*1024);
};
static_assert(LoopLayout<28,8>::COUNT==10948 && LoopLayout<54,16>::COUNT==39922);

template<int H,int R>
__device__ __forceinline__ void loop_rays(const float *w, float *s, int sq, int g,
        const float *o, const float *e, const float (&psi)[H], float (&ray)[H]) {
    using L=LoopLayout<H,R>;
    constexpr int C=L::C;
    float *field=s+2*H*64+g*4*C*64, *f=s+(2*H+8*C)*64, *sum=f+16*C*64;
    #pragma unroll
    for(int j=0;j<H;j++) { s[(g*H+j)*64+sq]=psi[j]; ray[j]=0.f; }
    __syncthreads();
    #pragma unroll 1
    for(int ch=0;ch<R;ch+=C) {
        #pragma unroll
        for(int j=0;j<C;j++) {
            int u=g*R+ch+j, k=g*2*R+ch+j;
            float a=o[0]*w[L::UO+u]+o[1]*w[L::UO+2*R+u], b=0.f, x=0.f, y=0.f;
            #pragma unroll
            for(int i=0;i<4;i++) {
                b+=e[i]*w[L::UE+i*2*R+u];
                x+=e[i]*w[L::GATE+i*4*R+k]; y+=e[i]*w[L::GATE+i*4*R+k+R];
            }
            #pragma unroll 2
            for(int i=0;i<H;i++) {
                float v=s[(H+i)*64+sq];
                a+=s[i*64+sq]*w[L::UO+(2+i)*2*R+u]; b+=v*w[L::UE+(4+i)*2*R+u];
                x+=v*w[L::GATE+(4+i)*4*R+k]; y+=v*w[L::GATE+(4+i)*4*R+k+R];
            }
            x=1.f/(1.f+expf(-x)); y=1.f/(1.f+expf(-y));
            field[j*64+sq]=tanhf(a)*x; field[(C+j)*64+sq]=tanhf(b)*y;
            field[(2*C+j)*64+sq]=1.f-x; field[(3*C+j)*64+sq]=1.f-y;
        }
        __syncthreads();
        float taps[5][C]{}, o0[C]{}, e0[C]{};
        #pragma unroll
        for(int axis=0;axis<2;axis++) {
            int dy=(g || !axis)?1:0, dx=g?(axis?-1:1):axis;
            float l[2*C]{}, r[2*C]{};
            scan<C>(field,sq,dy,dx,l); scan<C>(field,sq,-dy,-dx,r);
            #pragma unroll
            for(int j=0;j<C;j++) {
                float lo=l[j], le=l[C+j], ro=r[j], re=r[C+j];
                taps[0][j]+=lo+ro; taps[1][j]+=lo*re+ro*le;
                taps[2][j]+=le+re; taps[3][j]+=le*re; taps[4][j]+=lo*ro;
                float a=tanhf(lo+ro), b=tanhf(le+re);
                if(!axis) {o0[j]=a;e0[j]=b;}
                else {
                    int p=(g*C+j)*64+sq;
                    f[p+4*C*64]=o0[j]*b+a*e0[j]; f[p+13*C*64]=e0[j]*b;
                    sum[p]=o0[j]+a;
                    #pragma unroll
                    for(int t=0;t<5;t++) f[p+(2*t+(t>=2?3:0))*C*64]=.5f*taps[t][j];
                }
            }
        }
        __syncthreads();
        // Each team now consumes its own parity. Compute the last cross
        // tap directly rather than writing it back through another barrier.
        #pragma unroll 1
        for(int t=0;t<9;t++) {
            const int n=g?9:7;
            if(t<n) {
                #pragma unroll
                for(int j=0;j<C;j++) {
                    const int p=j*64+sq;
                    float z;
                    if(t==n-1) {
                        float sp=f[p+13*C*64],dp=f[p+14*C*64];
                        z=g?sp*dp:sum[p]*dp+sum[p+C*64]*sp;
                    } else z=f[p+(t+7*g)*C*64];
                    const float *row=w+(g?L::RE:L::RO)+(t*R+ch+j)*H;
                    #pragma unroll
                    for(int i=0;i<H;i++) ray[i]=fmaf(z,row[i],ray[i]);
                }
            }
        }
        __syncthreads();
    }
}

// Each lane owns one square and keeps H state scalars. Unroll over input
// rows so register-resident psi never requires dynamic array indexing.
template<int H, int N>
__device__ __forceinline__ void loop_vk(const float *w,const float (&psi)[H],float *dst,int sq) {
    #pragma unroll 1
    for(int j=0;j<N;j+=2) {
        float a=0.f,b=0.f;
        #pragma unroll
        for(int i=0;i<H;i++) {
            a+=psi[i]*w[i*2*H+j];
            if(j+1<N) b+=psi[i]*w[i*2*H+j+1];
        }
        dst[j*STRIDE+sq]=a;
        if(j+1<N) dst[(j+1)*STRIDE+sq]=b;
    }
}

template<int H,int T>
__device__ __forceinline__ void loop_memory(const float *mix,const float *k,const float *v,
                                            float *mat,int sq,int g,int col) {
    // Each 8x8 team produces H rows of both parity blocks, with a short
    // last microtile. No read of an invalid row or a padded value column.
    constexpr int I=(H+7)/8,J=(2*T+7)/8;
    float a[I][J]{};
    #pragma unroll 2
    for(int t=0;t<64;t++) {
        float y[J];
        #pragma unroll
        for(int j=0;j<J;j++) {
            int c=sq%8+8*j;
            y[j]=c<2*T?v[c*STRIDE+t]:0.f;
        }
        #pragma unroll
        for(int i=0;i<I;i++) {
            int r=sq/8+8*i;
            float x=r<H?k[(g*H+r)*STRIDE+t]:0.f;
            #pragma unroll
            for(int j=0;j<J;j++) a[i][j]+=x*y[j];
        }
    }
    #pragma unroll
    for(int i=0;i<I;i++) {
        int r=sq/8+8*i;
        #pragma unroll
        for(int j=0;j<J;j++) {
            int c=sq%8+8*j;
            if(r<H && c<2*T) {
                float m=c/T==g?mix[(g*H+r)*H+col+c%T]:0.f;
                mat[(g*H+r)*2*T+c]=m+a[i][j]*(1.f/64.f);
            }
        }
    }
}

template<int H,int R>
__global__ void __launch_bounds__(128,2) loop_forward(const float *__restrict__ w,int loops,
                                                   const uint64_t *boards,float *out) {
    using L=LoopLayout<H,R>;
    constexpr int T=L::T, D=2*H;
    __shared__ float s[L::SMEM];
    const int g=threadIdx.x/64, sq=threadIdx.x%64;
    uint64_t own=boards[2*blockIdx.x], opp=boards[2*blockIdx.x+1];
    out+=65*blockIdx.x;
    float a=(own>>sq)&1, b=(opp>>sq)&1;
    float m=(legal(own,opp)>>sq)&1,n=(legal(opp,own)>>sq)&1;
    const float o[2]={a-b,m-n}, e[4]={1.f-a-b,m+n,m*n,1.f};
    const float *base=w+(g?L::EVEN:L::ODD);
    float psi[H],ray[H];
    #pragma unroll
    for(int j=0;j<H;j++) {
        psi[j]=g?e[0]*base[j]+e[1]*base[D+j]+e[2]*base[2*D+j]+base[3*D+j]
                :o[0]*base[j]+o[1]*base[D+j];
    }
    float *k=s,*v=k+D*STRIDE,*mat=v+2*T*STRIDE;
    #pragma unroll 1
    for(int step=0;step<loops;step++) {
        loop_rays<H,R>(w,s,sq,g,o,e,psi,ray);
        const float *vk_block=w+L::VK+g*H*D;
        loop_vk<H,H>(vk_block+H,psi,k+g*H*STRIDE,sq);
        #pragma unroll 1
        for(int col=0;col<H;col+=T) {
            loop_vk<H,T>(vk_block+col,psi,v+g*T*STRIDE,sq);
            __syncthreads();
            loop_memory<H,T>(w+L::MIX,k,v,mat,sq,g,col);
            __syncthreads();
            float acc[2*T]{};
            #pragma unroll
            for(int i=0;i<H;i++) {
                #pragma unroll
                for(int j=0;j<2*T;j++) acc[j]+=psi[i]*mat[(g*H+i)*2*T+j];
            }
            __syncthreads();
            #pragma unroll
            for(int j=0;j<2*T;j++) mat[(g*2*T+j)*64+sq]=acc[j];
            __syncthreads();
            // Source and phi are cheap to rematerialize. Recycle each ray
            // register as its next state after consuming the matching tile.
            #pragma unroll
            for(int j=0;j<H;j++) if(j/T==col/T) {
                int i=H+j;
                const float *ph=w+L::PHI+g*H+j;
                float source=g?e[0]*base[i]+e[1]*base[D+i]+e[2]*base[2*D+i]+base[3*D+i]
                              :o[0]*base[i]+o[1]*base[D+i];
                float phi=e[0]*ph[0]+e[1]*ph[D]+e[2]*ph[2*D]+ph[3*D];
                int p=(g*T+j%T)*64+sq;
                float z=source+ray[j]+phi*psi[j]+(mat[p]+mat[p+2*T*64]);
                float target=z*rsqrtf(1.f+z*z);
                ray[j]=fmaf(psi[j]-target,1.f-.6f,target);
            }
            __syncthreads();
        }
        #pragma unroll
        for(int j=0;j<H;j++) psi[j]=ray[j];
    }
    float policy=0.f,val=0.f;
    #pragma unroll
    for(int j=0;j<H;j++) {
        policy+=psi[j]*w[L::POLICY+g*H+j];
        if(!g) val+=psi[j]*w[L::VALUE+j];
    }
    if(g) s[sq]=policy;
    #pragma unroll
    for(int i=16;i;i/=2) val+=__shfl_down_sync(0xffffffffu,val,i);
    if(!g && sq%32==0) s[64+sq/32]=val;
    __syncthreads();
    if(!g) out[sq]=policy+s[sq];
    if(threadIdx.x==0) out[64]=s[64]+s[65];
}
