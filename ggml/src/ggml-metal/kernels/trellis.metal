#include "common.h"

// slots per unit, at most GGML_METAL_TRELLIS_NS
constant int  FC_trellis_ns    [[function_constant(FC_TRELLIS + 0)]];
// the ops of the output rotation after the matmul, GGML_METAL_TRELLIS_EPI_* bits
constant int  FC_trellis_epi   [[function_constant(FC_TRELLIS + 1)]];
// the decode paths of a one-token matmul pipeline, GGML_METAL_TRELLIS_PATH_* bits
constant int  FC_trellis_paths [[function_constant(FC_TRELLIS + 2)]];

#define TRELLIS_KIND_HASH  0
#define TRELLIS_KIND_NVFP4 2
#define TRELLIS_KIND_VHASH 3

// rows of the radix-12 and radix-20 Hadamard factors, bit j set = +1
constant uint ktrellis_h12[12] = {
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45, 0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
};
constant uint ktrellis_h20[20] = {
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5,
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69,
};

static inline float trellis_sign(device const uchar * bits, int i) {
    return (bits[i >> 3] >> (7 - (i & 7))) & 1 ? 1.0f : -1.0f;
}

template <int R>
static inline void trellis_radix(threadgroup float * y, int p2, float s, constant uint * H) {
    float v[R];
    FOR_UNROLL (int c = 0; c < R; ++c) {
        v[c] = y[c*p2];
    }
    FOR_UNROLL (int a = 0; a < R; ++a) {
        const uint h = H[a];
        float acc = 0.0f;
        FOR_UNROLL (int c = 0; c < R; ++c) {
            acc += (h >> c) & 1 ? v[c] : -v[c];
        }
        y[a*p2] = acc*s;
    }
}

template <int R>
static inline void trellis_radix_store(threadgroup const float * y, device float * dst, int p2, float s, constant uint * H) {
    float v[R];
    FOR_UNROLL (int c = 0; c < R; ++c) {
        v[c] = y[c*p2];
    }
    FOR_UNROLL (int a = 0; a < R; ++a) {
        const uint h = H[a];
        float acc = 0.0f;
        FOR_UNROLL (int c = 0; c < R; ++c) {
            acc += (h >> c) & 1 ? v[c] : -v[c];
        }
        dst[a*p2] = acc*s;
    }
}

static inline float trellis_fwht_sg32(float v, ushort lane) {
    FOR_UNROLL (int h = 1; h < 32; h <<= 1) {
        const float o = simd_shuffle_xor(v, (ushort) h);
        v = (lane & h) ? (o - v) : (v + o);
    }
    return v;
}

// finish FWHT from stage h0 onward (x must be synchronized before the call and is after it)
static void trellis_fwht_tg_tail(threadgroup float * x, int len, int blk, int radix, int p2, int h0, float s, ushort tid, ushort nth) {
    int h = h0;
    for (; h*2 < p2; h <<= 2) {
        const int h2 = h << 1;
        for (int i = tid; i < len/4; i += nth) {
            const int j  = ((i & ~(h - 1)) << 2) | (i & (h - 1));
            const float a0 = x[j];
            const float a1 = x[j + h];
            const float a2 = x[j + h2];
            const float a3 = x[j + h2 + h];
            const float b0 = a0 + a1;
            const float b1 = a0 - a1;
            const float b2 = a2 + a3;
            const float b3 = a2 - a3;
            x[j]          = b0 + b2;
            x[j + h]      = b1 + b3;
            x[j + h2]     = b0 - b2;
            x[j + h2 + h] = b1 - b3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (; h < p2; h <<= 1) {
        for (int i = tid; i < len/2; i += nth) {
            const int j = ((i & ~(h - 1)) << 1) | (i & (h - 1));
            const float a = x[j];
            const float b = x[j + h];
            x[j]     = a + b;
            x[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (radix == 12) {
        for (int i = tid; i < len/12; i += nth) {
            trellis_radix<12>(x + (i/p2)*blk + i%p2, p2, s, ktrellis_h12);
        }
    } else if (radix == 20) {
        for (int i = tid; i < len/20; i += nth) {
            trellis_radix<20>(x + (i/p2)*blk + i%p2, p2, s, ktrellis_h20);
        }
    } else {
        for (int i = tid; i < len; i += nth) {
            x[i] *= s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// orthonormal Walsh-Hadamard transform of x[0, len) in blocks of blk (2^k, 12*2^k or 20*2^k), s = 1/sqrt(blk); x must be synchronized before the call and is after it
static void trellis_fwht_tg(threadgroup float * x, int len, int blk, float s, ushort tid, ushort nth) {
    const int radix = blk % 12 == 0 ? 12 : blk % 20 == 0 ? 20 : 1;
    const int p2    = blk/radix;
    int h0 = 1;
    if (p2 >= 64 && (nth & 31) == 0) {
        const ushort lane = tid & 31;
        const int    sg   = tid >> 5;
        const int    nsg  = nth >> 5;
        for (int base = sg*64; base < len; base += nsg*64) {
            float v0 = trellis_fwht_sg32(x[base + lane], lane);
            float v1 = trellis_fwht_sg32(x[base + 32 + lane], lane);
            x[base + lane]      = v0 + v1;
            x[base + 32 + lane] = v0 - v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h0 = 64;
    } else if (p2 >= 32 && (nth & 31) == 0) {
        const ushort lane = tid & 31;
        const int    sg   = tid >> 5;
        const int    nsg  = nth >> 5;
        for (int base = sg*32; base < len; base += nsg*32) {
            x[base + lane] = trellis_fwht_sg32(x[base + lane], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h0 = 32;
    }
    trellis_fwht_tg_tail(x, len, blk, radix, p2, h0, s, tid, nth);
}

static inline int trellis_expert(constant ggml_metal_kargs_trellis_mm & args, device const char * ids, int slot) {
    if (!args.has_ids) {
        return 0;
    }
    return *(device const int32_t *) (ids + (slot % args.n_used)*args.nb_ids0 + (slot / args.n_used)*args.nb_ids1);
}

// the 32 bits of a lane's stream window that start at bit o of word hi (words MSB first, lo follows hi)
static inline uint trellis_win(uint hi, uint lo, uint o) {
    return (hi << o) | ((lo >> 1) >> (31 - o));
}

// kind 0: the 8 weights of a lane from its 64-bit window A:B, state k at bit k*B0
template <int B0>
static inline void trellis_hash8(uint A, uint B, uint a0, uint a1, threadgroup const float * sl, thread float4 & wa, thread float4 & wb) {
    const uint M = (A << 16) | (B >> 16);
    float w[8];
    FOR_UNROLL (int k = 0; k < 8; ++k) {
        const int  t = k*B0;
        const uint s = t <= 16 ? extract_bits(A, 16 - t, 16) : extract_bits(M, 32 - t, 16);
        w[k] = sl[extract_bits(s*a0, 10, 6) + extract_bits(s*a1, 10, 6)];
    }
    wa = float4(w[0], w[1], w[2], w[3]);
    wb = float4(w[4], w[5], w[6], w[7]);
}

// dual-pipe kind 0: wa from TG SRAM sl[], wb from L1D (float) t[] (0-ULP identical since sl[i] == (float) t[i])
template <int B0>
static inline void trellis_hash8_dual(uint A, uint B, uint a0, uint a1, threadgroup const float * sl, device const half * tl, thread float4 & wa, thread float4 & wb) {
    const uint M = (A << 16) | (B >> 16);
    float w[8];
    FOR_UNROLL (int k = 0; k < 8; ++k) {
        const int  sh  = k*B0;
        const uint s   = sh <= 16 ? extract_bits(A, 16 - sh, 16) : extract_bits(M, 32 - sh, 16);
        const uint idx = extract_bits(s*a0, 10, 6) + extract_bits(s*a1, 10, 6);
        w[k] = k < 4 ? sl[idx] : (float) tl[idx];
    }
    wa = float4(w[0], w[1], w[2], w[3]);
    wb = float4(w[4], w[5], w[6], w[7]);
}

// slot lists of the experts in use, cut into units of at most ns slots: [n_units, 3 pad, units (e, first, count, 0), sorted slots]
kernel void kernel_trellis_map(
        constant ggml_metal_kargs_trellis_mm & args,
        device const char * ids,
        device       char * scr,
        threadgroup  int  * shm [[threadgroup(0)]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int n_exp  = args.n_exp;
    threadgroup atomic_int * cnt = (threadgroup atomic_int *) shm;
    threadgroup atomic_int * cur = (threadgroup atomic_int *) (shm + n_exp);
    device int  * mp    = (device int *) (scr + args.o_map);
    device int4 * units = (device int4 *) (mp + 4);
    device int  * order = mp + 4 + 4*args.n_slot;

    for (int e = tid; e < n_exp; e += nth) {
        atomic_store_explicit(cnt + e, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = tid; s < args.n_slot; s += nth) {
        atomic_fetch_add_explicit(cnt + trellis_expert(args, ids, s), 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int off = 0;
        int nu  = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = atomic_load_explicit(cnt + e, memory_order_relaxed);
            for (int i = 0; i < c; i += args.ns) {
                units[nu++] = int4(e, off + i, min(args.ns, c - i), 0);
            }
            atomic_store_explicit(cur + e, off, memory_order_relaxed);
            off += c;
        }
        mp[0] = nu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = tid; s < args.n_slot; s += nth) {
        order[atomic_fetch_add_explicit(cur + trellis_expert(args, ids, s), 1, memory_order_relaxed)] = s;
    }
}

// xr = H_in(su * in * x) per slot and part, one block of the rotation per threadgroup; with a gate, x = sigmoid(x)*xb
kernel void kernel_trellis_rot_in(
        constant ggml_metal_kargs_trellis_mm & args,
        device const int32_t * desc,
        device const uchar   * signs,
        device const char    * x,
        device const char    * ids,
        device const float   * io,
        device       char    * scr,
        device const float   * xb,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int n    = args.n;
    const int m    = args.m;
    const int slot = args.shared_xr ? (int) tgpig.y : (int) (tgpig.y / args.n_part);
    const int p    = args.shared_xr ? 0 : (int) (tgpig.y % args.n_part);
    const int e    = args.shared_xr ? 0 : trellis_expert(args, ids, slot);
    const int im   = e*args.n_part + p;
    const int blk  = args.blk_in;
    const int c0   = tgpig.x*blk;
    const bool rot = desc[im*8] != TRELLIS_KIND_NVFP4;

    device const float * xs = args.shared_xr
        ? (device const float *) (x + (int64_t) slot*args.nb_x2)
        : (device const float *) (x + (slot % args.n_used % args.n_x)*args.nb_x1 + (slot / args.n_used)*args.nb_x2);
    device const float * si = io + (int64_t) e*(n + m*args.n_part);
    device const uchar * su = signs + (int64_t) im*(n/8 + m/8);
    device       float * xo = (device float *) (scr + args.o_xr) + (args.shared_xr ? (int64_t) slot*n : ((int64_t) slot*args.n_part + p)*n);

    if (!rot || args.rot_in <= 1) {
        for (int c = c0 + tid; c < min(c0 + blk, n); c += nth) {
            float v = xs[c];
            if (args.gate_in) {
                v = (1.0f/(1.0f + exp(-v)))*xb[c];
            }
            if (args.has_io) {
                v *= si[c];
            }
            xo[c] = rot ? v*trellis_sign(su, c) : v;
        }
        return;
    }
    const int radix = blk % 12 == 0 ? 12 : blk % 20 == 0 ? 20 : 1;
    const int p2    = blk/radix;
    #define TRELLIS_LOAD_IN(c) ({ \
        const int _c = (c); \
        float _v = xs[_c]; \
        if (args.gate_in) { _v = (1.0f/(1.0f + exp(-_v)))*xb[_c]; } \
        if (args.has_io)  { _v *= si[_c]; } \
        _v*trellis_sign(su, _c); \
    })
    int h0 = 1;
    if (p2 >= 64 && (nth & 31) == 0) {
        const ushort lane = tid & 31;
        const int    sg   = tid >> 5;
        const int    nsg  = nth >> 5;
        for (int base = sg*64; base < blk; base += nsg*64) {
            const float v0 = trellis_fwht_sg32(TRELLIS_LOAD_IN(c0 + base + lane), lane);
            const float v1 = trellis_fwht_sg32(TRELLIS_LOAD_IN(c0 + base + 32 + lane), lane);
            shm[base + lane]      = v0 + v1;
            shm[base + 32 + lane] = v0 - v1;
        }
        h0 = 64;
    } else if (p2 >= 32 && (nth & 31) == 0) {
        const ushort lane = tid & 31;
        const int    sg   = tid >> 5;
        const int    nsg  = nth >> 5;
        for (int base = sg*32; base < blk; base += nsg*32) {
            shm[base + lane] = trellis_fwht_sg32(TRELLIS_LOAD_IN(c0 + base + lane), lane);
        }
        h0 = 32;
    } else {
        for (int i = tid; i < blk; i += nth) {
            shm[i] = TRELLIS_LOAD_IN(c0 + i);
        }
    }
    #undef TRELLIS_LOAD_IN
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int h = h0;
    for (; h*2 < p2; h <<= 2) {
        const int h2 = h << 1;
        for (int i = tid; i < blk/4; i += nth) {
            const int j  = ((i & ~(h - 1)) << 2) | (i & (h - 1));
            const float a0 = shm[j];
            const float a1 = shm[j + h];
            const float a2 = shm[j + h2];
            const float a3 = shm[j + h2 + h];
            const float b0 = a0 + a1;
            const float b1 = a0 - a1;
            const float b2 = a2 + a3;
            const float b3 = a2 - a3;
            shm[j]          = b0 + b2;
            shm[j + h]      = b1 + b3;
            shm[j + h2]     = b0 - b2;
            shm[j + h2 + h] = b1 - b3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (; h < p2; h <<= 1) {
        for (int i = tid; i < blk/2; i += nth) {
            const int j = ((i & ~(h - 1)) << 1) | (i & (h - 1));
            const float a = shm[j];
            const float b = shm[j + h];
            shm[j]     = a + b;
            shm[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (radix == 12) {
        for (int i = tid; i < p2; i += nth) {
            trellis_radix_store<12>(shm + i, xo + c0 + i, p2, args.s_in, ktrellis_h12);
        }
    } else if (radix == 20) {
        for (int i = tid; i < p2; i += nth) {
            trellis_radix_store<20>(shm + i, xo + c0 + i, p2, args.s_in, ktrellis_h20);
        }
    } else {
        for (int i = tid; i < blk; i += nth) {
            xo[c0 + i] = shm[i]*args.s_in;
        }
    }
}

// elementwise part of the epilogue on a single channel c with input value o
static inline float trellis_epi_elem(
        constant ggml_metal_kargs_trellis_epi & e,
        int c, float o,
        device const float * past,
        device const float * cw,
        device const float * dyn,
        device const float * res,
        device const float * gate,
        device       float * state) {
    const int F = FC_trellis_epi;
    if (F & GGML_METAL_TRELLIS_EPI_CONV) {
        const int K = e.K;
        float x[GGML_METAL_TRELLIS_EPI_MAX_K];
        for (int j = 0; j < K - 1; ++j) {
            x[j] = past[c*e.past_s1 + j];
        }
        x[K - 1] = o;
        float y = 0.0f;
        for (int j = 0; j < K; ++j) {
            y += x[j]*cw[c*K + j];
        }
        if (F & GGML_METAL_TRELLIS_EPI_DYN) {
            device const float * d = dyn + (c/e.dyn_hs)*K;
            for (int lag = 0; lag < K; ++lag) {
                y += x[K - 1 - lag]*d[lag];
            }
        }
        o = e.cscale*(o + y) + e.cbias;
        if (F & GGML_METAL_TRELLIS_EPI_RES) {
            o = res[c] + o;
        }
        for (int j = 0; j < K - 1; ++j) {
            state[c*e.state_s1 + j] = x[j + 1];
        }
    }
    if (F & GGML_METAL_TRELLIS_EPI_GATE) {
        o = gate[c]*(1.0f/(1.0f + exp(-o)));
    }
    return o;
}

// row-wise norm part of the epilogue (shm[0, blk) holds post-elem/rw values, synchronized before the call)
static void trellis_epi_rows(
        constant ggml_metal_kargs_trellis_epi & e,
        threadgroup const float * shm, int blk, int r0,
        device       float * out,
        device const float * f,
        ushort tid, ushort nth) {
    const int   F    = FC_trellis_epi;
    const int   rlen = e.rlen;
    const int   lane = tid % 32;
    const int   nsg  = nth/32;
    const float fc   = (F & GGML_METAL_TRELLIS_EPI_F) ? f[0] : 1.0f;
    for (int row = tid/32; row < blk/rlen; row += nsg) {
        threadgroup const float * v = shm + row*rlen;
        float sum = 0.0f;
        for (int j = lane; j < rlen; j += 32) {
            sum += v[j]*v[j];
        }
        sum = simd_sum(sum);
        const float s = (F & GGML_METAL_TRELLIS_EPI_L2) ? rsqrt(max(sum, e.eps*e.eps)) : rsqrt(sum/rlen + e.eps);
        for (int j = lane; j < rlen; j += 32) {
            float y = s*v[j];
            if (F & GGML_METAL_TRELLIS_EPI_L2) {
                y = (e.rscale*y + e.rbias)*fc;
            }
            out[r0 + row*rlen + j] = y;
        }
    }
}

// where the output rotation of one slot and part reads z and its signs, scale and io
struct trellis_out_src {
    device const float * zo;
    device const uchar * sv;
    device const float * so;
    float sc;
    bool  rot;
};

static inline trellis_out_src trellis_out_at(
        constant ggml_metal_kargs_trellis_mm & args,
        device const int32_t * desc,
        device const uchar   * signs,
        device const float   * scale,
        device const char    * ids,
        device const float   * io,
        device const char    * scr,
        int slot, int p) {
    const int e  = trellis_expert(args, ids, slot);
    const int im = e*args.n_part + p;

    trellis_out_src o;
    o.zo  = (device const float *) (scr + args.o_z) + ((int64_t) slot*args.n_part + p)*args.m;
    o.sv  = signs + (int64_t) im*(args.n/8 + args.m/8) + args.n/8;
    o.so  = io + (int64_t) e*(args.n + args.m*args.n_part) + args.n + p*args.m;
    o.sc  = scale[im];
    o.rot = desc[im*8] != TRELLIS_KIND_NVFP4;
    return o;
}

// row r of the output, y = its block after the Hadamard transform
static inline float trellis_out_val(constant ggml_metal_kargs_trellis_mm & args, thread const trellis_out_src & o, threadgroup const float * y, int i, int r) {
    float v = o.rot ? o.sc*(args.rot_out > 1 ? y[i] : o.zo[r])*trellis_sign(o.sv, r) : o.sc*o.zo[r];
    if (args.has_io) {
        v *= o.so[r];
    }
    return v;
}

// a threadgroup per block of the rotation and: one part of one slot, both parts of a slot (situ) or every slot (combine)
kernel void kernel_trellis_rot_out(
        constant ggml_metal_kargs_trellis_mm  & args,
        constant ggml_metal_kargs_trellis_epi & epi,
        device const int32_t * desc,
        device const uchar   * signs,
        device const float   * scale,
        device const char    * ids,
        device const float   * io,
        device const char    * scr,
        device       char    * dst,
        device const float   * past,
        device const float   * cw,
        device const float   * dyn,
        device const float   * res,
        device const float   * gate,
        device const float   * rw,
        device const float   * f,
        device       float   * state,
        device const float   * ew,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int  F    = FC_trellis_epi;
    const bool situ = (F & GGML_METAL_TRELLIS_EPI_SITU) != 0;
    const bool comb = (F & GGML_METAL_TRELLIS_EPI_COMB) != 0;
    const int  m    = args.m;
    const int  blk  = args.blk_out;
    const int  r0   = tgpig.x*blk;
    const int  nb   = situ ? args.n_part : comb ? args.n_used : 1;
    const int  sl   = situ ? (int) tgpig.y : comb ? (int) tgpig.y*args.n_used : (int) tgpig.y / args.n_part;
    const int  p1   = situ || comb ? 0 : (int) tgpig.y % args.n_part;

    // block b: part b of slot sl (situ), slot sl+b (combine) or part p1 of slot sl
    #define TRELLIS_OUT_AT(b) trellis_out_at(args, desc, signs, scale, ids, io, scr, comb ? (sl + (b)) : sl, situ ? (b) : p1)

    if (args.rot_out > 1 && (nb > 1 || TRELLIS_OUT_AT(0).rot)) {
        const int radix = blk % 12 == 0 ? 12 : blk % 20 == 0 ? 20 : 1;
        const int p2    = blk/radix;
        int h0 = 1;
        if (p2 >= 64 && (nth & 31) == 0) {
            const ushort lane = tid & 31;
            const int    sg   = tid >> 5;
            const int    nsg  = nth >> 5;
            for (int b = 0; b < nb; ++b) {
                device const float * zo = TRELLIS_OUT_AT(b).zo + r0;
                threadgroup  float * sb = shm + b*blk;
                for (int base = sg*64; base < blk; base += nsg*64) {
                    const float v0 = trellis_fwht_sg32(zo[base + lane], lane);
                    const float v1 = trellis_fwht_sg32(zo[base + 32 + lane], lane);
                    sb[base + lane]      = v0 + v1;
                    sb[base + 32 + lane] = v0 - v1;
                }
            }
            h0 = 64;
        } else if (p2 >= 32 && (nth & 31) == 0) {
            const ushort lane = tid & 31;
            const int    sg   = tid >> 5;
            const int    nsg  = nth >> 5;
            for (int b = 0; b < nb; ++b) {
                device const float * zo = TRELLIS_OUT_AT(b).zo + r0;
                threadgroup  float * sb = shm + b*blk;
                for (int base = sg*32; base < blk; base += nsg*32) {
                    sb[base + lane] = trellis_fwht_sg32(zo[base + lane], lane);
                }
            }
            h0 = 32;
        } else {
            for (int b = 0; b < nb; ++b) {
                device const float * zo = TRELLIS_OUT_AT(b).zo;
                for (int i = tid; i < blk; i += nth) {
                    shm[b*blk + i] = zo[r0 + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        trellis_fwht_tg_tail(shm, nb*blk, blk, radix, p2, h0, args.s_out, tid, nth);
    }

    if (situ) {
        const trellis_out_src og = TRELLIS_OUT_AT(0);
        const trellis_out_src ou = TRELLIS_OUT_AT(1);
        device float * out = (device float *) dst + (int64_t) sl*m;
        for (int i = tid; i < blk; i += nth) {
            const int   r = r0 + i;
            const float g = trellis_out_val(args, og, shm, i, r);
            const float u = trellis_out_val(args, ou, shm + blk, i, r);
            const float a = epi.ss[1]*precise::tanh(epi.ss[0]*g + epi.sb[0]) + epi.sb[1];
            const float c = epi.ss[3]*precise::tanh(epi.ss[2]*u + epi.sb[2]) + epi.sb[3];
            out[r] = (a*(1.0f/(1.0f + exp(-g))))*c;
        }
        return;
    }

    const bool rows = (F & (GGML_METAL_TRELLIS_EPI_L2 | GGML_METAL_TRELLIS_EPI_RMS)) != 0;
    device float * out = (device float *) dst + (comb ? (int64_t) tgpig.y*m : 0);

    if (comb) {
        for (int i = tid; i < blk; i += nth) {
            const int r = r0 + i;
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float v = trellis_out_val(args, TRELLIS_OUT_AT(b), shm + b*blk, i, r)*ew[(int64_t) tgpig.y*epi.ew_s2 + b*epi.ew_s1];
                acc = b == 0 ? v : acc + v;
            }
            const float o = trellis_epi_elem(epi, r, acc, past, cw, dyn, res, gate, state);
            if (!rows) {
                out[r] = o;
            } else {
                shm[i] = (F & GGML_METAL_TRELLIS_EPI_RW) ? o*rw[r % epi.rw_n] : o;
            }
        }
    } else {
        const trellis_out_src o = TRELLIS_OUT_AT(0);
        device float * yo = (device float *) (dst + (sl % args.n_used)*args.nb_d1 + (sl / args.n_used)*args.nb_d2) + p1*m;
        for (int i = tid; i < blk && r0 + i < m; i += nth) {
            const int   r = r0 + i;
            const float v = trellis_out_val(args, o, shm, i, r);
            if (F) {
                const float eo = trellis_epi_elem(epi, r, v, past, cw, dyn, res, gate, state);
                if (!rows) {
                    out[r] = eo;
                } else {
                    shm[i] = (F & GGML_METAL_TRELLIS_EPI_RW) ? eo*rw[r % epi.rw_n] : eo;
                }
            } else {
                yo[r] = v;
            }
        }
    }
    #undef TRELLIS_OUT_AT

    if (rows) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        trellis_epi_rows(epi, shm, blk, r0, out, f, tid, nth);
    }
}

// weighted combine + elementwise epilogue after 24-TG in-place rot_out into z
kernel void kernel_trellis_comb_epi(
        constant ggml_metal_kargs_trellis_mm  & args,
        constant ggml_metal_kargs_trellis_epi & epi,
        device const float * z,
        device       float * out,
        device const float * past,
        device const float * cw,
        device const float * dyn,
        device const float * res,
        device const float * gate,
        device       float * state,
        device const float * ew,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int r = (int) tgpig.x*ntg3.x + tid;
    const int m = args.m;
    if (r >= m) {
        return;
    }
    const int nb = args.n_used;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float v = z[(int64_t) b*m + r]*ew[b*epi.ew_s1];
        acc = b == 0 ? v : acc + v;
    }
    out[r] = trellis_epi_elem(epi, r, acc, past, cw, dyn, res, gate, state);
}

// shared-sv pre-FWHT combine (n_tok > 1): H(sum_{b in rot} (sc_b*w_b)*z_b) * sv + sum_{b in nvfp4} (sc_b*w_b)*z_b
// runs 1 FWHT per (block, token) instead of n_used (3 KiB shm)
kernel void kernel_trellis_rot_out_comb_sv(
        constant ggml_metal_kargs_trellis_mm  & args,
        constant ggml_metal_kargs_trellis_epi & epi,
        device const int32_t * desc,
        device const uchar   * signs,
        device const float   * scale,
        device const char    * ids,
        device const char    * scr,
        device       char    * dst,
        device const float   * ew,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    m    = args.m;
    const int    blk  = args.blk_out;
    const int    r0   = (int) tgpig.x*blk;
    const int    tok  = (int) tgpig.y;
    const int    nb   = args.n_used;
    const int    sl0  = tok*nb;

    float cw_b[GGML_METAL_MOE_REDUCE_MAX_EXPERTS];
    bool  rot_b[GGML_METAL_MOE_REDUCE_MAX_EXPERTS];
    bool  any_rot = false;
    bool  any_nv  = false;
    for (int b = 0; b < nb; ++b) {
        const int e = trellis_expert(args, ids, sl0 + b);
        cw_b[b]  = scale[e]*ew[(int64_t) tok*epi.ew_s2 + b*epi.ew_s1];
        rot_b[b] = desc[e*8] != TRELLIS_KIND_NVFP4;
        any_rot |= rot_b[b];
        any_nv  |= !rot_b[b];
    }

    device const float * z0 = (device const float *) (scr + args.o_z) + (int64_t) sl0*m + r0;

    if (any_rot) {
        const int radix = blk % 12 == 0 ? 12 : blk % 20 == 0 ? 20 : 1;
        const int p2    = blk/radix;
        #define TRELLIS_COMB_ROT_LOAD(idx) ({ \
            const int _idx = (idx); \
            float _v = 0.0f; \
            for (int _b = 0; _b < nb; ++_b) { \
                if (rot_b[_b]) { _v += cw_b[_b]*z0[(int64_t) _b*m + _idx]; } \
            } \
            _v; \
        })
        int h0 = 1;
        if (p2 >= 64 && (nth & 31) == 0) {
            const ushort lane = tid & 31;
            const int    sg   = tid >> 5;
            const int    nsg  = nth >> 5;
            for (int base = sg*64; base < blk; base += nsg*64) {
                const float v0 = trellis_fwht_sg32(TRELLIS_COMB_ROT_LOAD(base + lane), lane);
                const float v1 = trellis_fwht_sg32(TRELLIS_COMB_ROT_LOAD(base + 32 + lane), lane);
                shm[base + lane]      = v0 + v1;
                shm[base + 32 + lane] = v0 - v1;
            }
            h0 = 64;
        } else if (p2 >= 32 && (nth & 31) == 0) {
            const ushort lane = tid & 31;
            const int    sg   = tid >> 5;
            const int    nsg  = nth >> 5;
            for (int base = sg*32; base < blk; base += nsg*32) {
                shm[base + lane] = trellis_fwht_sg32(TRELLIS_COMB_ROT_LOAD(base + lane), lane);
            }
            h0 = 32;
        } else {
            for (int i = tid; i < blk; i += nth) {
                shm[i] = TRELLIS_COMB_ROT_LOAD(i);
            }
        }
        #undef TRELLIS_COMB_ROT_LOAD
        threadgroup_barrier(mem_flags::mem_threadgroup);
        trellis_fwht_tg_tail(shm, blk, blk, radix, p2, h0, args.s_out, tid, nth);
    }

    device const uchar * sv  = signs + (int64_t) epi.sv_idx*(args.n/8 + m/8) + args.n/8;
    device       float * out = (device float *) dst + (int64_t) tok*m;
    for (int i = tid; i < blk; i += nth) {
        const int r = r0 + i;
        float acc = any_rot ? shm[i]*trellis_sign(sv, r) : 0.0f;
        if (any_nv) {
            for (int b = 0; b < nb; ++b) {
                if (!rot_b[b]) {
                    acc += cw_b[b]*z0[(int64_t) b*m + i];
                }
            }
        }
        out[r] = acc;
    }
}

// z = T xr for more than one token: one simdgroup per 16-row strip and k-split, a lane takes row lane/2 and 8 columns of each tile
kernel void kernel_trellis_mm(
        constant ggml_metal_kargs_trellis_mm & args,
        device const uint    * codes,
        device const int32_t * desc,
        device const half    * gamma,
        device const half    * lut,
        device const char    * ids,
        device const float   * rbs,
        device       char    * scr,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int NS = FC_trellis_ns;
    const int PM = FC_trellis_paths ? FC_trellis_paths :
        (GGML_METAL_TRELLIS_PATH_HASH | GGML_METAL_TRELLIS_PATH_VHASH | GGML_METAL_TRELLIS_PATH_ANY | GGML_METAL_TRELLIS_PATH_NVFP4);
    const int n  = args.n;
    const int m  = args.m;
    const int Mb = m/16;
    const int Nb = n/16;
    const int np = args.n_part;
    const int p  = tgpig.z;
    const int u  = tgpig.y;

    device const int * mp = (device const int *) (scr + args.o_map);

    int e   = 0;
    int cnt = 1;
    int slot[GGML_METAL_TRELLIS_NS];
    if (args.mapped) {
        if (u >= mp[0]) {
            return;
        }
        const int4 un = ((device const int4 *) (mp + 4))[u];
        device const int * order = mp + 4 + 4*args.n_slot;
        e   = un.x;
        cnt = un.z;
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            slot[j] = order[un.y + min(j, cnt - 1)];
        }
    } else if (args.has_ids) {
        e = trellis_expert(args, ids, u);
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            slot[j] = u;
        }
    } else {
        cnt = min(NS, args.n_slot - u*NS);
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            slot[j] = u*NS + min(j, cnt - 1);
        }
    }

    const int im = e*np + p;
    device const int32_t * d = desc + im*8;
    const int  kind = d[0];
    const int  bits = d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const bool colg = d[6] == 1;

    threadgroup float * sl = shm;
    threadgroup float * sr = shm + 256;

    if (kind == TRELLIS_KIND_HASH || kind == TRELLIS_KIND_VHASH) {
        device const half * t = lut + (uint) d[3];
        for (int i = tid; i < (kind == TRELLIS_KIND_HASH ? 127 : 256); i += nth) {
            sl[i] = (float) t[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int  rsi    = sgitg % args.rs;
    const int  ksi    = sgitg / args.rs;
    const int  a      = tgpig.x*args.rs + rsi;
    const bool active = a < Mb;
    const int  b0     = ksi*Nb/args.ks;
    const int  b1     = (ksi + 1)*Nb/args.ks;
    const int  ri     = lane >> 1;
    const int  ci     = (lane & 1)*8;

    float acc[GGML_METAL_TRELLIS_NS];
    FOR_UNROLL (int j = 0; j < NS; ++j) {
        acc[j] = 0.0f;
    }

    // uniform per-slot float offsets from (scr + o_xr), keeping lane-varying ci in a single base pointer
    device const float * xr_base = (device const float *) (scr + args.o_xr) + ci;
    uint xo[GGML_METAL_TRELLIS_NS];
    FOR_UNROLL (int j = 0; j < NS; ++j) {
        xo[j] = (uint) (args.shared_xr ? (int64_t) (slot[j]/args.n_used)*n : ((int64_t) slot[j]*np + p)*n);
    }

    device const half  * g   = gamma + (int64_t) im*(Mb + Nb);
    device const uint  * cw  = codes + ((uint) d[2] >> 1);
    device const float * rbr = rbs + (int64_t) (a*16 + ri)*args.n_rbs;
    const int gw = args.n_rbs ? n/args.n_rbs : 1;

// acc[j] += gs * <(wa, wb), x[16 b + ci, +8)> for the unit's slots
#define TRELLIS_ACC(wa, wb, gs, b)                                                            \
    do {                                                                                      \
        device const float * xr_b = xr_base + 16*(b);                                         \
        FOR_UNROLL (int j = 0; j < NS; ++j) {                                                 \
            if (j < cnt) {                                                                    \
                device const float * xj = xr_b + xo[j];                                       \
                const float4 xa = *(device const float4 *) (xj);                              \
                const float4 xb = *(device const float4 *) (xj + 4);                          \
                acc[j] += (gs)*(dot((wa), xa) + dot((wb), xb));                               \
            }                                                                                 \
        }                                                                                     \
    } while (0)

// the tile scale: wave or column gamma, times the row-group scale
#define TRELLIS_GS(b) ((float) g[colg ? (b) : (a + (b) <= Nb - 1 ? Mb + Nb - 1 - (a + (b)) : Mb + Nb - 2 - (a + (b)))]* \
        (args.n_rbs ? rbr[(16*(b))/gw] : 1.0f))

    if ((PM & (GGML_METAL_TRELLIS_PATH_VHASH | GGML_METAL_TRELLIS_PATH_ANY)) && active && kind == TRELLIS_KIND_VHASH) {
        const int W32 = 2*bits;
        const int pb  = 2*lane*bits;
        const int j0  = pb >> 5;
        const int j1  = j0 + 1 == W32 ? 0 : j0 + 1;
        const uint o  = pb & 31;
        device const uint * tw = cw + (int64_t) a*Nb*W32 + lane;
        uint vn = lane < W32 ? tw[b0*W32] : 0;
        for (int b = b0; b < b1; ++b) {
            uint v = vn;
            if (b + 1 < b1 && lane < W32) {
                vn = tw[(b + 1)*W32];
            }
            v = (v << 16) | (v >> 16);
            const uint hi = simd_shuffle(v, (ushort) j0);
            const uint lo = simd_shuffle(v, (ushort) j1);
            const uint A  = trellis_win(hi, lo, o);
            const uint s0 = A >> 16;
            const uint s1 = (A >> (16 - bits)) & 0xFFFF;
            const uint h0 = ((s0*a0) >> 16) | ((s0*a1) & 0xFFFF0000u);
            const uint h1 = ((s1*a0) >> 16) | ((s1*a1) & 0xFFFF0000u);
            const float4 wa = float4(sl[h0 & 255], sl[(h0 >> 8) & 255], sl[(h0 >> 16) & 255], sl[h0 >> 24]);
            const float4 wb = float4(sl[h1 & 255], sl[(h1 >> 8) & 255], sl[(h1 >> 16) & 255], sl[h1 >> 24]);
            const float gs = TRELLIS_GS(b);
            TRELLIS_ACC(wa, wb, gs, b);
        }
    } else if ((PM & GGML_METAL_TRELLIS_PATH_HASH) && active && kind == TRELLIS_KIND_HASH && bits <= 4) {
        const int W32 = 8*bits;
        const int pb  = 8*lane*bits;
        const int j0  = pb >> 5;
        const int j1  = j0 + 1 == W32 ? 0 : j0 + 1;
        const uint o  = pb & 31;
        device const uint * tw = cw + (int64_t) a*Nb*W32 + lane;
        uint vn = lane < W32 ? tw[b0*W32] : 0;
// one tile loop per state width, the state offsets are constants
#define TRELLIS_HASH_LOOP(B0)                                                                \
        for (int b = b0; b < b1; ++b) {                                                      \
            uint v = vn;                                                                     \
            if (b + 1 < b1 && lane < W32) {                                                  \
                vn = tw[(b + 1)*W32];                                                        \
            }                                                                                \
            v = (v << 16) | (v >> 16);                                                       \
            const uint hi = simd_shuffle(v, (ushort) j0);                                    \
            const uint lo = simd_shuffle(v, (ushort) j1);                                    \
            float4 wa, wb;                                                                   \
            trellis_hash8<B0>(trellis_win(hi, lo, o), lo << o, a0, a1, sl, wa, wb);          \
            const float gs = TRELLIS_GS(b);                                                  \
            TRELLIS_ACC(wa, wb, gs, b);                                                      \
        }
        switch (bits) {
            case 1:  TRELLIS_HASH_LOOP(1); break;
            case 2:  TRELLIS_HASH_LOOP(2); break;
            case 3:  TRELLIS_HASH_LOOP(3); break;
            default: TRELLIS_HASH_LOOP(4); break;
        }
#undef TRELLIS_HASH_LOOP
    } else if ((PM & GGML_METAL_TRELLIS_PATH_ANY) && active && kind == TRELLIS_KIND_HASH) {
        const int W16 = 16*bits;
        for (int b = b0; b < b1; ++b) {
            device const ushort * tw = (device const ushort *) (cw + ((int64_t) a*Nb + b)*8*bits);
            float w[8];
            FOR_UNROLL (int k = 0; k < 8; ++k) {
                const int  q  = (8*lane + k)*bits;
                const int  wi = q >> 4;
                const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                const uint s  = (ww >> (16 - (q & 15))) & 0xFFFF;
                w[k] = sl[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)];
            }
            const float4 wa = float4(w[0], w[1], w[2], w[3]);
            const float4 wb = float4(w[4], w[5], w[6], w[7]);
            const float gs = TRELLIS_GS(b);
            TRELLIS_ACC(wa, wb, gs, b);
        }
    } else if ((PM & GGML_METAL_TRELLIS_PATH_NVFP4) && active && kind == TRELLIS_KIND_NVFP4) {
        device const uchar * q8 = (device const uchar *) codes + ((uint64_t) (uint) d[2] << 1);
        const int64_t rb = (int64_t) (a*16 + ri)*n;
        for (int b = b0; b < b1; ++b) {
            const int64_t c  = rb + 16*b + ci;
            const uint    qv = as_type<uint>(*(device const packed_ushort2 *) (q8 + c/2));
            const float   sc = f8_e4m3_to_fp32(q8[(int64_t) m*n/2 + c/16]);
            const float4 wa = sc*float4(kvalues_mxfp4_f[qv & 15], kvalues_mxfp4_f[(qv >> 4) & 15],
                                        kvalues_mxfp4_f[(qv >> 8) & 15], kvalues_mxfp4_f[(qv >> 12) & 15]);
            const float4 wb = sc*float4(kvalues_mxfp4_f[(qv >> 16) & 15], kvalues_mxfp4_f[(qv >> 20) & 15],
                                        kvalues_mxfp4_f[(qv >> 24) & 15], kvalues_mxfp4_f[qv >> 28]);
            TRELLIS_ACC(wa, wb, 1.0f, b);
        }
    }

#undef TRELLIS_GS
#undef TRELLIS_ACC

    FOR_UNROLL (int j = 0; j < NS; ++j) {
        acc[j] += simd_shuffle_xor(acc[j], 1);
    }

    device float * z = (device float *) (scr + args.o_z);
    if (args.ks == 1) {
        if (active && (lane & 1) == 0) {
            FOR_UNROLL (int j = 0; j < NS; ++j) {
                if (j < cnt) {
                    z[((int64_t) slot[j]*np + p)*m + a*16 + ri] = acc[j];
                }
            }
        }
        return;
    }
    if ((lane & 1) == 0) {
        FOR_UNROLL (int j = 0; j < NS; ++j) {
            sr[((ksi*args.rs + rsi)*NS + j)*16 + ri] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < args.rs*NS*16; i += nth) {
        const int r  = i % 16;
        const int j  = (i/16) % NS;
        const int rr = i/(16*NS);
        const int aa = tgpig.x*args.rs + rr;
        if (aa >= Mb || j >= cnt) {
            continue;
        }
        float sum = 0.0f;
        for (int k = 0; k < args.ks; ++k) {
            sum += sr[((k*args.rs + rr)*NS + j)*16 + r];
        }
        int sj = slot[0];
        FOR_UNROLL (int jj = 1; jj < NS; ++jj) {
            sj = jj == j ? slot[jj] : sj;
        }
        z[((int64_t) sj*np + p)*m + aa*16 + r] = sum;
    }
}

// z = T xr for batched prefill (NS = 32): BM=64 (4 x 16-row strips), BN=32 slots, BK=16 using Apple7 simdgroup_float8x8 MMA
// 9,344 B TG SRAM (sl + s_slot + per-SG sa + double-buffered sb0/sb1 -> 1 TG barrier/K-tile; 3 TGs/core = 384 thr/core on 32 KiB Apple7/8)
// FC_trellis_ns (FC_TRELLIS + 0): fixed bits when homogeneous (0 = runtime d[1]); FC_trellis_epi (FC_TRELLIS + 1):
// HAS_RBS | COLG_ON | COLG_OFF specialization flags (the same order as kernel_trellis_mv)
kernel void kernel_trellis_mm_mma(
        constant ggml_metal_kargs_trellis_mm & args,
        device const uint    * codes,
        device const int32_t * desc,
        device const half    * gamma,
        device const half    * lut,
        device const char    * ids,
        device const float   * rbs,
        device       char    * scr,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int  PM   = FC_trellis_paths ? FC_trellis_paths :
        (GGML_METAL_TRELLIS_PATH_HASH | GGML_METAL_TRELLIS_PATH_VHASH | GGML_METAL_TRELLIS_PATH_ANY | GGML_METAL_TRELLIS_PATH_NVFP4);
    const int  n    = args.n;
    const int  m    = args.m;
    const int  Mb   = m/16;
    const int  Nb   = n/16;
    const int  np   = args.n_part;
    const int  p    = tgpig.z;
    const int  u    = tgpig.y;

    device const int * mp = (device const int *) (scr + args.o_map);

    threadgroup float * sl     = shm;                            // [256] floats
    threadgroup int   * s_slot = (threadgroup int *) (shm + 256);// [32] ints
    threadgroup float * sa     = shm + 288;                      // [64 * 16] floats
    threadgroup float * sb0    = sa + 1024;                      // [32 * 16] floats (ping)
    threadgroup float * sb1    = sb0 + 512;                      // [32 * 16] floats (pong)

    int e   = 0;
    int cnt = 1;
    if (args.mapped) {
        if (u >= mp[0]) {
            return;
        }
        const int4 un = ((device const int4 *) (mp + 4))[u];
        device const int * order = mp + 4 + 4*args.n_slot;
        e   = un.x;
        cnt = un.z;
        if (tid < 32) {
            s_slot[tid] = order[un.y + min((int) tid, cnt - 1)];
        }
    } else {
        // the MMA kernel only dispatches mapped or without ids
        cnt = min(32, args.n_slot - u*32);
        if (tid < 32) {
            s_slot[tid] = u*32 + min((int) tid, cnt - 1);
        }
    }

    const int im = e*np + p;
    device const int32_t * d = desc + im*8;
    const int  kind = d[0];
    const int  bits = FC_trellis_ns ? FC_trellis_ns : d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const bool has_rbs = (FC_trellis_epi & GGML_METAL_TRELLIS_MV_HAS_RBS) != 0;
    const bool colg = (FC_trellis_epi & GGML_METAL_TRELLIS_MV_COLG_ON)  ? true  :
                      (FC_trellis_epi & GGML_METAL_TRELLIS_MV_COLG_OFF) ? false : (d[6] == 1);
    device const half * t = lut + (uint) d[3];

    if (kind == TRELLIS_KIND_HASH || kind == TRELLIS_KIND_VHASH) {
        for (int i = tid; i < (kind == TRELLIS_KIND_HASH ? 127 : 256); i += nth) {
            sl[i] = (float) t[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int  a      = tgpig.x*4 + sgitg;
    const bool active = a < Mb;
    const int  ri     = lane >> 1;
    const int  ci     = (lane & 1)*8;

    device const half  * g   = gamma + (int64_t) im*(Mb + Nb);
    device const uint  * cw  = codes + ((uint) d[2] >> 1);
    device const float * rbr = has_rbs ? rbs + (int64_t) (a*16 + ri)*args.n_rbs : nullptr;
    const int gw = has_rbs ? n/args.n_rbs : 1;

    device const float * xr_base = (device const float *) (scr + args.o_xr);
    const int   bj      = tid >> 2;         // 0..31 slot index for cooperative sb load
    const int   bk4     = (tid & 3) << 2;   // 0, 4, 8, 12
    const int64_t xr_j_off = bj < cnt
        ? (args.shared_xr ? (int64_t) (s_slot[bj]/args.n_used)*n : ((int64_t) s_slot[bj]*np + p)*n) + bk4 : 0;

    threadgroup float * sa_sg_f = sa + sgitg*256;

    simdgroup_float8x8 mc[4][2];
    FOR_UNROLL (int cn = 0; cn < 4; ++cn) {
        FOR_UNROLL (int rm = 0; rm < 2; ++rm) {
            mc[cn][rm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

#define TRELLIS_MMA_GS(b) ((float) g[colg ? (b) : (a + (b) <= Nb - 1 ? Mb + Nb - 1 - (a + (b)) : Mb + Nb - 2 - (a + (b)))]* \
        (has_rbs ? rbr[(16*(b))/gw] : 1.0f))

#define TRELLIS_MMA_STEP(wa, wb, gs, b)                                                                \
    do {                                                                                               \
        threadgroup float * sbc = ((b) & 1) ? sb1 : sb0;                                               \
        if (active) {                                                                                  \
            *(threadgroup float4 *) (sa_sg_f + ri*16 + ci + 0) = (wa)*(gs);                            \
            *(threadgroup float4 *) (sa_sg_f + ri*16 + ci + 4) = (wb)*(gs);                            \
        }                                                                                              \
        *(threadgroup float4 *) (sbc + bj*16 + bk4) = bj < cnt ? *(device const float4 *) (xr_base + xr_j_off + 16*(b)) : float4(0.0f); \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        if (active) {                                                                                  \
            FOR_UNROLL (int ks = 0; ks < 16; ks += 8) {                                                \
                simdgroup_float8x8 ma0, ma1, mb0, mb1;                                                 \
                simdgroup_load(ma0, sa_sg_f + 0*16 + ks, 16, 0, true);                                 \
                simdgroup_load(ma1, sa_sg_f + 8*16 + ks, 16, 0, true);                                 \
                simdgroup_load(mb0, sbc +  0*16 + ks, 16, 0, false);                                   \
                simdgroup_load(mb1, sbc +  8*16 + ks, 16, 0, false);                                   \
                simdgroup_multiply_accumulate(mc[0][0], mb0, ma0, mc[0][0]);                           \
                simdgroup_multiply_accumulate(mc[0][1], mb0, ma1, mc[0][1]);                           \
                simdgroup_multiply_accumulate(mc[1][0], mb1, ma0, mc[1][0]);                           \
                simdgroup_multiply_accumulate(mc[1][1], mb1, ma1, mc[1][1]);                           \
                if (cnt > 16) {                                                                        \
                    simdgroup_float8x8 mb2, mb3;                                                       \
                    simdgroup_load(mb2, sbc + 16*16 + ks, 16, 0, false);                               \
                    simdgroup_load(mb3, sbc + 24*16 + ks, 16, 0, false);                               \
                    simdgroup_multiply_accumulate(mc[2][0], mb2, ma0, mc[2][0]);                       \
                    simdgroup_multiply_accumulate(mc[2][1], mb2, ma1, mc[2][1]);                       \
                    simdgroup_multiply_accumulate(mc[3][0], mb3, ma0, mc[3][0]);                       \
                    simdgroup_multiply_accumulate(mc[3][1], mb3, ma1, mc[3][1]);                       \
                }                                                                                      \
            }                                                                                          \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                             \
        }                                                                                              \
    } while (0)

    if ((PM & (GGML_METAL_TRELLIS_PATH_VHASH | GGML_METAL_TRELLIS_PATH_ANY)) && kind == TRELLIS_KIND_VHASH) {
        const int W32 = 2*bits;
        const int pb  = 2*lane*bits;
        const int j0  = pb >> 5;
        const int j1  = j0 + 1 == W32 ? 0 : j0 + 1;
        const uint o  = pb & 31;
        device const uint * tw = cw + (int64_t) a*Nb*W32 + lane;
        uint vn = (active && lane < W32) ? tw[0] : 0;
        for (int b = 0; b < Nb; ++b) {
            uint v = vn;
            if (active && b + 1 < Nb && lane < W32) {
                vn = tw[(b + 1)*W32];
            }
            float4 wa = float4(0.0f), wb = float4(0.0f);
            float  gs = 0.0f;
            if (active) {
                v = (v << 16) | (v >> 16);
                const uint hi = simd_shuffle(v, (ushort) j0);
                const uint lo = simd_shuffle(v, (ushort) j1);
                const uint A  = trellis_win(hi, lo, o);
                const uint s0 = A >> 16;
                const uint s1 = (A >> (16 - bits)) & 0xFFFF;
                const uint m0 = s0*a0, m1 = s0*a1;
                const uint m2 = s1*a0, m3 = s1*a1;
                wa = float4(sl[extract_bits(m0, 16, 8)], sl[extract_bits(m0, 24, 8)],
                            sl[extract_bits(m1, 16, 8)], sl[extract_bits(m1, 24, 8)]);
                wb = float4((float) t[extract_bits(m2, 16, 8)], (float) t[extract_bits(m2, 24, 8)],
                            (float) t[extract_bits(m3, 16, 8)], (float) t[extract_bits(m3, 24, 8)]);
                gs = TRELLIS_MMA_GS(b);
            }
            TRELLIS_MMA_STEP(wa, wb, gs, b);
        }
    } else if ((PM & GGML_METAL_TRELLIS_PATH_HASH) && kind == TRELLIS_KIND_HASH && bits <= 4) {
        const int W32 = 8*bits;
        const int pb  = 8*lane*bits;
        const int j0  = pb >> 5;
        const int j1  = j0 + 1 == W32 ? 0 : j0 + 1;
        const uint o  = pb & 31;
        device const uint * tw = cw + (int64_t) a*Nb*W32 + lane;
        uint vn = (active && lane < W32) ? tw[0] : 0;
#define TRELLIS_MMA_HASH_LOOP(B0)                                                                      \
        for (int b = 0; b < Nb; ++b) {                                                                 \
            uint v = vn;                                                                               \
            if (active && b + 1 < Nb && lane < W32) {                                                  \
                vn = tw[(b + 1)*W32];                                                                  \
            }                                                                                          \
            float4 wa = float4(0.0f), wb = float4(0.0f);                                               \
            float  gs = 0.0f;                                                                          \
            if (active) {                                                                              \
                v = (v << 16) | (v >> 16);                                                             \
                const uint hi = simd_shuffle(v, (ushort) j0);                                          \
                const uint lo = simd_shuffle(v, (ushort) j1);                                          \
                trellis_hash8_dual<B0>(trellis_win(hi, lo, o), lo << o, a0, a1, sl, t, wa, wb);        \
                gs = TRELLIS_MMA_GS(b);                                                                \
            }                                                                                          \
            TRELLIS_MMA_STEP(wa, wb, gs, b);                                                           \
        }
        switch (bits) {
            case 1:  TRELLIS_MMA_HASH_LOOP(1); break;
            case 2:  TRELLIS_MMA_HASH_LOOP(2); break;
            case 3:  TRELLIS_MMA_HASH_LOOP(3); break;
            default: TRELLIS_MMA_HASH_LOOP(4); break;
        }
#undef TRELLIS_MMA_HASH_LOOP
    } else if ((PM & GGML_METAL_TRELLIS_PATH_ANY) && kind == TRELLIS_KIND_HASH) {
        const int W16 = 16*bits;
        for (int b = 0; b < Nb; ++b) {
            float4 wa = float4(0.0f), wb = float4(0.0f);
            float  gs = 0.0f;
            if (active) {
                device const ushort * tw = (device const ushort *) (cw + ((int64_t) a*Nb + b)*8*bits);
                float w[8];
                FOR_UNROLL (int k = 0; k < 8; ++k) {
                    const int  q  = (8*lane + k)*bits;
                    const int  wi = q >> 4;
                    const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                    const uint s  = (ww >> (16 - (q & 15))) & 0xFFFF;
                    w[k] = sl[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)];
                }
                wa = float4(w[0], w[1], w[2], w[3]);
                wb = float4(w[4], w[5], w[6], w[7]);
                gs = TRELLIS_MMA_GS(b);
            }
            TRELLIS_MMA_STEP(wa, wb, gs, b);
        }
    } else if ((PM & GGML_METAL_TRELLIS_PATH_NVFP4) && kind == TRELLIS_KIND_NVFP4) {
        device const uchar * q8 = (device const uchar *) codes + ((uint64_t) (uint) d[2] << 1);
        const int64_t rb = (int64_t) (a*16 + ri)*n;
        for (int b = 0; b < Nb; ++b) {
            float4 wa = float4(0.0f), wb = float4(0.0f);
            if (active) {
                const int64_t c  = rb + 16*b + ci;
                const uint    qv = as_type<uint>(*(device const packed_ushort2 *) (q8 + c/2));
                const float   sc = f8_e4m3_to_fp32(q8[(int64_t) m*n/2 + c/16]);
                wa = sc*float4(kvalues_mxfp4_f[qv & 15], kvalues_mxfp4_f[(qv >> 4) & 15],
                               kvalues_mxfp4_f[(qv >> 8) & 15], kvalues_mxfp4_f[(qv >> 12) & 15]);
                wb = sc*float4(kvalues_mxfp4_f[(qv >> 16) & 15], kvalues_mxfp4_f[(qv >> 20) & 15],
                               kvalues_mxfp4_f[(qv >> 24) & 15], kvalues_mxfp4_f[qv >> 28]);
            }
            TRELLIS_MMA_STEP(wa, wb, 1.0f, b);
        }
    }

#undef TRELLIS_MMA_GS
#undef TRELLIS_MMA_STEP

    // Epilogue: store each 8x16 tile via sa_sg_f (128 floats per sg) and write coalesced float4s to z
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * z = (device float *) (scr + args.o_z);
    if (!active) {
        return;
    }
    threadgroup float * out_sg = sa + sgitg*128; // 8 rows x 16 cols = 128 floats per sg (fits in 512 floats even for fp16 mode)
    const int j_off = lane >> 2;        // 0..7
    const int r_off = (lane & 3) << 2;  // 0, 4, 8, 12
    FOR_UNROLL (int cn = 0; cn < 4; ++cn) {
        const int j_base = cn*8;
        if (j_base >= cnt) {
            break;
        }
        simdgroup_store(mc[cn][0], out_sg + 0, 16, 0, false);
        simdgroup_store(mc[cn][1], out_sg + 8, 16, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int jj = j_base + j_off;
        if (jj < cnt) {
            *(device float4 *) (z + ((int64_t) s_slot[jj]*np + p)*m + a*16 + r_off) =
                *(threadgroup const float4 *) (out_sg + j_off*16 + r_off);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define TRELLIS_MV_LUT_FLOATS 256

static inline uint trellis_swap16(uint v) {
    return (v << 16) | (v >> 16);
}

template <int B>
static inline void trellis_vhash_2row(
        device const uint * wt, int wi0, uint o0, uint a0, uint a1,
        threadgroup const float * sl, device const half * t,
        float4 x0, float4 x1, float4 x2, float4 x3,
        thread float & pv0, thread float & pv1) {
    constexpr int W32 = 2*B;
    constexpr int MAX_O = (B % 4 == 0) ? 0 : (B % 2 == 0) ? 16 : 24;
    constexpr int NW = (MAX_O + 7*B + 16 + 31)/32;

    const uint w0 = trellis_swap16(wt[wi0]);
    const uint w1 = trellis_swap16(wt[wi0 + 1 < W32 ? wi0 + 1 : 0]);
    const uint w2 = NW >= 3 ? trellis_swap16(wt[wi0 + 2 < W32 ? wi0 + 2 : wi0 + 2 - W32]) : 0;
    const uint w3 = NW >= 4 ? trellis_swap16(wt[wi0 + 3 < W32 ? wi0 + 3 : wi0 + 3 - W32]) : 0;

    const uint A0 = (MAX_O == 0) ? w0 : trellis_win(w0, w1, o0);
    const uint A1 = (MAX_O == 0) ? w1 : (NW >= 3 ? trellis_win(w1, w2, o0) : (w1 << o0));
    const uint A2 = (MAX_O == 0) ? w2 : (NW >= 4 ? trellis_win(w2, w3, o0) : (w2 << o0));

    float p0 = 0.0f;
    float p1 = 0.0f;
    FOR_UNROLL (int k = 0; k < 8; ++k) {
        const int tb = k*B;
        uint s;
        if (tb <= 16) {
            s = (A0 >> (16 - tb)) & 0xFFFF;
        } else if (tb < 32) {
            s = ((A0 << (tb - 16)) | (A1 >> (48 - tb))) & 0xFFFF;
        } else if (tb <= 48) {
            s = (A1 >> (48 - tb)) & 0xFFFF;
        } else if (tb < 64) {
            s = ((A1 << (tb - 48)) | (A2 >> (80 - tb))) & 0xFFFF;
        } else {
            s = (A2 >> (80 - tb)) & 0xFFFF;
        }
        const uint m0 = s*a0;
        const uint m1 = s*a1;
        const float4 x = (k & 3) == 0 ? x0 : (k & 3) == 1 ? x1 : (k & 3) == 2 ? x2 : x3;
        float d;
        if ((k & 1) == 0) {
            d = dot(float4(sl[extract_bits(m0, 16, 8)], sl[extract_bits(m0, 24, 8)],
                           sl[extract_bits(m1, 16, 8)], sl[extract_bits(m1, 24, 8)]), x);
        } else {
            d = dot(float4((float) t[extract_bits(m0, 16, 8)], (float) t[extract_bits(m0, 24, 8)],
                           (float) t[extract_bits(m1, 16, 8)], (float) t[extract_bits(m1, 24, 8)]), x);
        }
        if (k < 4) {
            p0 += d;
        } else {
            p1 += d;
        }
    }
    pv0 = p0;
    pv1 = p1;
}

// z = T xr at one token per unit: 8 threads per 16 x 16 tile (two rows per thread r0 = 2*(lane&7), r1 = r0+1;
// four tiles per simdgroup), two scalar register accumulators per thread, zero red[] threadgroup memory
kernel void kernel_trellis_mv(
        constant ggml_metal_kargs_trellis_mm & args,
        device const uint    * codes,
        device const int32_t * desc,
        device const half    * gamma,
        device const half    * lut,
        device const char    * ids,
        device const float   * rbs,
        device       char    * scr,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nth = ntg3.x;
    const int n   = args.n;
    const int m   = args.m;
    const int Mb  = m/16;
    const int Nb  = n/16;
    const int np  = args.n_part;
    const int p   = tgpig.z;
    const int u   = tgpig.y;

    const bool has_ids = (FC_trellis_epi & GGML_METAL_TRELLIS_MV_HAS_IDS) != 0;
    const bool has_rbs = (FC_trellis_epi & GGML_METAL_TRELLIS_MV_HAS_RBS) != 0;
    const int  e    = has_ids ? trellis_expert(args, ids, u) : 0;
    const int  im   = e*np + p;
    device const int32_t * d = desc + im*8;
    const int  kind = d[0];
    const int  bits = FC_trellis_ns ? FC_trellis_ns : d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const bool colg = (FC_trellis_epi & GGML_METAL_TRELLIS_MV_COLG_ON)  ? true  :
                      (FC_trellis_epi & GGML_METAL_TRELLIS_MV_COLG_OFF) ? false : (d[6] == 1);
    const int  PM   = FC_trellis_paths;
    const bool is_vhash = kind == TRELLIS_KIND_VHASH && bits >= 2 && bits <= 10;
    const bool is_hash  = kind == TRELLIS_KIND_HASH  && bits >= 1 && bits <= 4;
    const bool is_nvfp4 = kind == TRELLIS_KIND_NVFP4;
    if (!(PM & (is_vhash ? GGML_METAL_TRELLIS_PATH_VHASH :
                is_hash  ? GGML_METAL_TRELLIS_PATH_HASH  :
                is_nvfp4 ? GGML_METAL_TRELLIS_PATH_NVFP4 :
                           GGML_METAL_TRELLIS_PATH_ANY))) {
        return;
    }

    threadgroup float * sl = shm;
    threadgroup float * sr = shm + TRELLIS_MV_LUT_FLOATS;
    device const half * t  = lut + (uint) d[3];

    if (kind == TRELLIS_KIND_HASH || kind == TRELLIS_KIND_VHASH) {
        for (int i = tid; i < (kind == TRELLIS_KIND_HASH ? 127 : 256); i += nth) {
            sl[i] = (float) t[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int  rsi    = sgitg % args.rs;
    const int  ksi    = sgitg / args.rs;
    const int  a      = tgpig.x*args.rs + rsi;
    const bool active = a < Mb;
    const int  r0     = (lane & 7) << 1;
    const int  r1     = r0 + 1;
    const int  ts     = lane >> 3; // 0..3: four tiles per simdgroup
    const int  tpb    = 4*args.ks;
    const int  lt     = ksi*4 + ts;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (active) {
        device const half  * g    = gamma + (int64_t) im*(Mb + Nb);
        device const uint  * cw   = codes + ((uint) d[2] >> 1);
        device const float * xr   = (device const float *) (scr + args.o_xr) + (args.shared_xr ? (int64_t) (u/args.n_used)*n : ((int64_t) u*np + p)*n);
        device const float * rbr0 = has_rbs ? rbs + (int64_t) (a*16 + r0)*args.n_rbs : nullptr;
        device const float * rbr1 = has_rbs ? rbs + (int64_t) (a*16 + r1)*args.n_rbs : nullptr;
        const int gw = has_rbs ? n/args.n_rbs : 1;

        if ((PM & GGML_METAL_TRELLIS_PATH_VHASH) && is_vhash) {
            const int  bp0 = 4*r0*bits;
            const int  wi0 = bp0 >> 5;
            const uint o0  = bp0 & 31;
#define TRELLIS_MV_VHASH8_LOOP(B0)                                                                     \
            for (int b = lt; b < Nb; b += tpb) {                                                       \
                device const float4 * x4 = (device const float4 *) (xr + 16*b);                        \
                const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];                           \
                const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))]; \
                const int   rc = has_rbs ? (16*b)/gw : 0;                                              \
                device const uint * wt = cw + ((int64_t) a*Nb + b)*(2*(B0));                           \
                float pv0, pv1;                                                                        \
                trellis_vhash_2row<B0>(wt, wi0, o0, a0, a1, sl, t, x0, x1, x2, x3, pv0, pv1);          \
                acc0 += pv0*gt*(has_rbs ? rbr0[rc] : 1.0f);                                            \
                acc1 += pv1*gt*(has_rbs ? rbr1[rc] : 1.0f);                                            \
            }
            switch (bits) {
                case  2: TRELLIS_MV_VHASH8_LOOP(2);  break;
                case  3: TRELLIS_MV_VHASH8_LOOP(3);  break;
                case  4: TRELLIS_MV_VHASH8_LOOP(4);  break;
                case  5: TRELLIS_MV_VHASH8_LOOP(5);  break;
                case  6: TRELLIS_MV_VHASH8_LOOP(6);  break;
                case  7: TRELLIS_MV_VHASH8_LOOP(7);  break;
                case  8: TRELLIS_MV_VHASH8_LOOP(8);  break;
                case  9: TRELLIS_MV_VHASH8_LOOP(9);  break;
                case 10: TRELLIS_MV_VHASH8_LOOP(10); break;
            }
#undef TRELLIS_MV_VHASH8_LOOP
        } else if ((PM & GGML_METAL_TRELLIS_PATH_HASH) && is_hash) {
            const int    wi0       = (lane & 7)*bits;
            const ushort next_lane = (ushort) ((lane & ~7) | ((lane + 1) & 7));
#define TRELLIS_HASH8_T(B0, A_in, B_in, wa, wb)                                                        \
            {                                                                                          \
                const uint _M = ((A_in) << 16) | ((B_in) >> 16);                                       \
                float _w[8];                                                                           \
                FOR_UNROLL (int _k = 0; _k < 8; ++_k) {                                                \
                    const int  _t0 = _k*(B0);                                                          \
                    const uint _s  = _t0 <= 16 ? extract_bits((A_in), 16 - _t0, 16) : extract_bits(_M, 32 - _t0, 16); \
                    _w[_k] = (float) t[extract_bits(_s*a0, 10, 6) + extract_bits(_s*a1, 10, 6)];       \
                }                                                                                      \
                (wa) = float4(_w[0], _w[1], _w[2], _w[3]);                                             \
                (wb) = float4(_w[4], _w[5], _w[6], _w[7]);                                             \
            }
#define TRELLIS_HASH_EVAL(B0, A0, B0w, A1, B1w, A2, B2w, A3, B3w)                                      \
            {                                                                                          \
                float4 wa, wb, wc, wd;                                                                 \
                trellis_hash8<B0>((A0), (B0w), a0, a1, sl, wa, wb);                                    \
                TRELLIS_HASH8_T(B0, (A1), (B1w), wc, wd);                                              \
                acc0 += (dot(wa, x0) + dot(wb, x1) + dot(wc, x2) + dot(wd, x3))*gt*(has_rbs ? rbr0[rc] : 1.0f); \
                trellis_hash8<B0>((A2), (B2w), a0, a1, sl, wa, wb);                                    \
                TRELLIS_HASH8_T(B0, (A3), (B3w), wc, wd);                                              \
                acc1 += (dot(wa, x0) + dot(wb, x1) + dot(wc, x2) + dot(wd, x3))*gt*(has_rbs ? rbr1[rc] : 1.0f); \
            }
            if (bits == 1) {
                for (int b = lt; b < Nb; b += tpb) {
                    device const float4 * x4 = (device const float4 *) (xr + 16*b);
                    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                    const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
                    const int   rc = has_rbs ? (16*b)/gw : 0;
                    device const uint * wt = cw + ((int64_t) a*Nb + b)*8;
                    const uint w0 = trellis_swap16(wt[wi0]);
                    const uint w1 = simd_shuffle(w0, next_lane);
                    TRELLIS_HASH_EVAL(1,
                        w0, w1,
                        (w0 << 8)  | (w1 >> 24), w1 << 8,
                        (w0 << 16) | (w1 >> 16), w1 << 16,
                        (w0 << 24) | (w1 >> 8),  w1 << 24);
                }
            } else if (bits == 2) {
                for (int b = lt; b < Nb; b += tpb) {
                    device const float4 * x4 = (device const float4 *) (xr + 16*b);
                    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                    const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
                    const int   rc = has_rbs ? (16*b)/gw : 0;
                    device const uint * wt = cw + ((int64_t) a*Nb + b)*16;
                    const uint2 w01 = uint2(*(device const packed_uint2 *) (wt + wi0));
                    const uint  w0  = trellis_swap16(w01.x);
                    const uint  w1  = trellis_swap16(w01.y);
                    const uint  w2  = simd_shuffle(w0, next_lane);
                    TRELLIS_HASH_EVAL(2,
                        w0, w1,
                        (w0 << 16) | (w1 >> 16), (w1 << 16) | (w2 >> 16),
                        w1, w2,
                        (w1 << 16) | (w2 >> 16), w2 << 16);
                }
            } else if (bits == 3) {
                const int wi1 = wi0 + 1;
                const int wi2 = wi0 + 2;
                for (int b = lt; b < Nb; b += tpb) {
                    device const float4 * x4 = (device const float4 *) (xr + 16*b);
                    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                    const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
                    const int   rc = has_rbs ? (16*b)/gw : 0;
                    device const uint * wt = cw + ((int64_t) a*Nb + b)*24;
                    const uint w0 = trellis_swap16(wt[wi0]);
                    const uint w1 = trellis_swap16(wt[wi1]);
                    const uint w2 = trellis_swap16(wt[wi2]);
                    const uint w3 = simd_shuffle(w0, next_lane);
                    TRELLIS_HASH_EVAL(3,
                        w0, w1,
                        (w0 << 24) | (w1 >> 8),  (w1 << 24) | (w2 >> 8),
                        (w1 << 16) | (w2 >> 16), (w2 << 16) | (w3 >> 16),
                        (w2 << 8)  | (w3 >> 24), w3 << 8);
                }
            } else {
                for (int b = lt; b < Nb; b += tpb) {
                    device const float4 * x4 = (device const float4 *) (xr + 16*b);
                    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                    const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
                    const int   rc = has_rbs ? (16*b)/gw : 0;
                    device const uint * wt = cw + ((int64_t) a*Nb + b)*32;
                    const uint4 wv = uint4(*(device const packed_uint4 *) (wt + wi0));
                    const uint  w0 = trellis_swap16(wv.x);
                    const uint  w1 = trellis_swap16(wv.y);
                    const uint  w2 = trellis_swap16(wv.z);
                    const uint  w3 = trellis_swap16(wv.w);
                    const uint  w4 = simd_shuffle(w0, next_lane);
                    TRELLIS_HASH_EVAL(4,
                        w0, w1,
                        w1, w2,
                        w2, w3,
                        w3, w4);
                }
            }
#undef TRELLIS_HASH_EVAL
#undef TRELLIS_HASH8_T
        } else if ((PM & GGML_METAL_TRELLIS_PATH_ANY) && kind == TRELLIS_KIND_HASH) {
            const int W16 = 16*bits;
            for (int b = lt; b < Nb; b += tpb) {
                device const float4 * x4 = (device const float4 *) (xr + 16*b);
                const float4 xq[4] = { x4[0], x4[1], x4[2], x4[3] };
                const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
                const int   rc = has_rbs ? (16*b)/gw : 0;
                device const ushort * tw = (device const ushort *) (cw + ((int64_t) a*Nb + b)*8*bits);
                FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
                    const int ri = r0 + dr;
                    float pv = 0.0f;
                    FOR_UNROLL (int q = 0; q < 16; ++q) {
                        const int  bp = (16*ri + q)*bits;
                        const int  wi = bp >> 4;
                        const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                        const uint s  = (ww >> (16 - (bp & 15))) & 0xFFFF;
                        pv += sl[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)]*xq[q >> 2][q & 3];
                    }
                    const float sc = pv*gt*(has_rbs ? (dr == 0 ? rbr0[rc] : rbr1[rc]) : 1.0f);
                    if (dr == 0) acc0 += sc; else acc1 += sc;
                }
            }
        } else if ((PM & GGML_METAL_TRELLIS_PATH_ANY) && kind == TRELLIS_KIND_VHASH) {
            const int W16 = 4*bits;
            for (int b = lt; b < Nb; b += tpb) {
                device const float4 * x4 = (device const float4 *) (xr + 16*b);
                const float4 xq[4] = { x4[0], x4[1], x4[2], x4[3] };
                const float gt = (float) g[colg ? b : (a + b <= Nb - 1 ? Mb + Nb - 1 - (a + b) : Mb + Nb - 2 - (a + b))];
                const int   rc = has_rbs ? (16*b)/gw : 0;
                device const ushort * tw = (device const ushort *) (cw + ((int64_t) a*Nb + b)*2*bits);
                FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
                    const int ri = r0 + dr;
                    float pv = 0.0f;
                    FOR_UNROLL (int q = 0; q < 4; ++q) {
                        const int  bp = (4*ri + q)*bits;
                        const int  wi = bp >> 4;
                        const uint ww = ((uint) tw[wi] << 16) | tw[wi + 1 == W16 ? 0 : wi + 1];
                        const uint s  = (ww >> (16 - (bp & 15))) & 0xFFFF;
                        const uint m0 = s*a0;
                        const uint m1 = s*a1;
                        pv += dot(float4(sl[extract_bits(m0, 16, 8)], sl[extract_bits(m0, 24, 8)],
                                         sl[extract_bits(m1, 16, 8)], sl[extract_bits(m1, 24, 8)]), xq[q]);
                    }
                    const float sc = pv*gt*(has_rbs ? (dr == 0 ? rbr0[rc] : rbr1[rc]) : 1.0f);
                    if (dr == 0) acc0 += sc; else acc1 += sc;
                }
            }
        } else if ((PM & GGML_METAL_TRELLIS_PATH_NVFP4) && is_nvfp4) {
            device const uchar * q8 = (device const uchar *) codes + ((uint64_t) (uint) d[2] << 1);
            for (int b = lt; b < Nb; b += tpb) {
                device const float4 * x4 = (device const float4 *) (xr + 16*b);
                const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
                    const int64_t c  = (int64_t) (a*16 + r0 + dr)*n + 16*b;
                    const uint2   qv = as_type<uint2>(*(device const packed_ushort4 *) (q8 + c/2));
                    const float   sc = f8_e4m3_to_fp32(q8[(int64_t) m*n/2 + c/16]);
                    float sv = 0.0f;
                    sv += dot(float4(kvalues_mxfp4_f[qv.x & 15], kvalues_mxfp4_f[(qv.x >> 4) & 15],
                                     kvalues_mxfp4_f[(qv.x >> 8) & 15], kvalues_mxfp4_f[(qv.x >> 12) & 15]), x0);
                    sv += dot(float4(kvalues_mxfp4_f[(qv.x >> 16) & 15], kvalues_mxfp4_f[(qv.x >> 20) & 15],
                                     kvalues_mxfp4_f[(qv.x >> 24) & 15], kvalues_mxfp4_f[qv.x >> 28]), x1);
                    sv += dot(float4(kvalues_mxfp4_f[qv.y & 15], kvalues_mxfp4_f[(qv.y >> 4) & 15],
                                     kvalues_mxfp4_f[(qv.y >> 8) & 15], kvalues_mxfp4_f[(qv.y >> 12) & 15]), x2);
                    sv += dot(float4(kvalues_mxfp4_f[(qv.y >> 16) & 15], kvalues_mxfp4_f[(qv.y >> 20) & 15],
                                     kvalues_mxfp4_f[(qv.y >> 24) & 15], kvalues_mxfp4_f[qv.y >> 28]), x3);
                    if (dr == 0) acc0 += sc*sv; else acc1 += sc*sv;
                }
            }
        }
    }

    acc0 += simd_shuffle_xor(acc0, 8);
    acc0 += simd_shuffle_xor(acc0, 16);
    acc1 += simd_shuffle_xor(acc1, 8);
    acc1 += simd_shuffle_xor(acc1, 16);

    device float * z = (device float *) (scr + args.o_z) + ((int64_t) u*np + p)*m;
    if (args.ks == 1) {
        if (active && ts == 0) {
            z[a*16 + r0] = acc0;
            z[a*16 + r1] = acc1;
        }
        return;
    }

    if (active && ts == 0) {
        sr[(ksi*args.rs + rsi)*16 + r0] = acc0;
        sr[(ksi*args.rs + rsi)*16 + r1] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = tid; i < args.rs*16; i += nth) {
        const int r  = i & 15;
        const int rr = i >> 4;
        const int aa = tgpig.x*args.rs + rr;
        if (aa >= Mb) {
            continue;
        }
        float sum = 0.0f;
        for (int k = 0; k < args.ks; ++k) {
            sum += sr[(k*args.rs + rr)*16 + r];
        }
        z[aa*16 + r] = sum;
    }
}

// one token per threadgroup: chunk states per stream, scale, DCT-III across chunks, Walsh-Hadamard within each chunk, signs
kernel void kernel_trellis_get_rows(
        constant ggml_metal_kargs_trellis_get_rows & args,
        device const ushort  * codes,
        device const int32_t * rows,
        device const int32_t * desc,
        device const half    * scale,
        device const uchar   * signs,
        device const half    * lut,
        device const int32_t * ids,
        device const float   * dct,
        device       char    * dst,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth = ntg3.x;
    const int n     = args.n;
    const int chunk = args.chunk;
    const int nc    = n/chunk;
    const int v     = *(device const int32_t *) ((device const char *) ids + tgpig.x*args.nb_ids0);

    device const int32_t * ri = rows + 2*v;
    device const int32_t * d  = desc + ri[1]*8;
    const int  bits = d[1];
    const uint a0   = d[4];
    const uint a1   = d[5];
    const int  W16  = chunk*bits/16;
    const float rs  = (float) scale[v];
    device const half * t = lut + (uint) d[3];

    threadgroup float * hat = shm;
    threadgroup float * y   = shm + n;

    for (int i = tid; i < n; i += nth) {
        const int c = i / chunk;
        const int k = i % chunk;
        device const ushort * w = codes + (uint) ri[0] + (int64_t) c*W16;
        const int  q  = k*bits;
        const int  wi = q >> 4;
        const uint ww = ((uint) w[wi] << 16) | w[wi + 1 == W16 ? 0 : wi + 1];
        const uint s  = (ww >> (16 - (q & 15))) & 0xFFFF;
        hat[i] = (float) t[((s*a0 & 0xFFFF) >> 10) + ((s*a1 & 0xFFFF) >> 10)]*rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < n; i += nth) {
        const int j = i / chunk;
        const int k = i % chunk;
        float acc = 0.0f;
        for (int c = 0; c < nc; ++c) {
            acc += dct[c*nc + j]*hat[c*chunk + k];
        }
        y[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trellis_fwht_tg(y, n, chunk, args.s_chunk, tid, nth);
    device float * yo = (device float *) (dst + tgpig.x*args.nb_d1);
    for (int i = tid; i < n; i += nth) {
        yo[i] = y[i]*trellis_sign(signs, i);
    }
}

// get_rows of rows of one float (a permutation of a vector), a thread per row
kernel void kernel_trellis_gather(
        constant ggml_metal_kargs_get_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int i = tgpig.x*ntg3.x + tid;
    if (i < args.ne10) {
        const int32_t r = *((device const int32_t *) (src1 + i*args.nb10));
        *((device float *) (dst + i*args.nb1)) = *((device const float *) (src0 + r*args.nb01));
    }
}

// loop controller, first half: down = wd [rms_norm(cur); rms_norm(msg)], a simdgroup per output, the normalized input in
// threadgroup memory; FC_trellis_ns == 1 selects BF16 weights (exact 0-ULP expansion via uint << 16)
kernel void kernel_loop_ctrl_down(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const float * cur,
        device const float * msg,
        device const void  * wd_v,
        device       float * down,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    n    = args.n;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;

    threadgroup float * g   = shm;
    threadgroup float * red = shm + 2*n;

    float sc = 0.0f;
    float sm = 0.0f;
    for (int k = tid; k < n; k += nth) {
        const float c = cur[k*args.cs];
        const float v = msg[k*args.ms];
        g[k]     = c;
        g[n + k] = v;
        sc += c*c;
        sm += v*v;
    }
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    if (lane == 0) {
        red[sg]      = sc;
        red[32 + sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sc = 0.0f;
    sm = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        sc += red[s];
        sm += red[32 + s];
    }
    const float rc = 1.0f/sqrt(sc/n + args.eps);
    const float rm = 1.0f/sqrt(sm/n + args.eps);
    for (int k = tid; k < n; k += nth) {
        g[k]     *= rc;
        g[n + k] *= rm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int j = tgpig.x*nsg + sg;
    if (j >= args.r) {
        return;
    }
    float acc = 0.0f;
    if (FC_trellis_ns == 1) {
        device const ushort * w = (device const ushort *) wd_v + (int64_t) j*2*n;
        if (n % 2 == 0) {
            device const ushort4 * w4 = (device const ushort4 *) w;
            threadgroup const float4 * g4 = (threadgroup const float4 *) g;
            float4 a0 = 0.0f;
            float4 a1 = 0.0f;
            int k = lane;
            for (; k + 32 < n/2; k += 64) {
                a0 += as_type<float4>(uint4(w4[k]) << 16)*g4[k];
                a1 += as_type<float4>(uint4(w4[k + 32]) << 16)*g4[k + 32];
            }
            if (k < n/2) {
                a0 += as_type<float4>(uint4(w4[k]) << 16)*g4[k];
            }
            a0 += a1;
            acc = (a0.x + a0.y) + (a0.z + a0.w);
        } else {
            for (int k = lane; k < 2*n; k += 32) {
                acc += as_type<float>((uint) w[k] << 16)*g[k];
            }
        }
    } else {
        device const float * w = (device const float *) wd_v + (int64_t) j*2*n;
        if (n % 2 == 0) {
            device const float4 * w4 = (device const float4 *) w;
            threadgroup const float4 * g4 = (threadgroup const float4 *) g;
            float4 a0 = 0.0f;
            float4 a1 = 0.0f;
            int k = lane;
            for (; k + 32 < n/2; k += 64) {
                a0 += w4[k]*g4[k];
                a1 += w4[k + 32]*g4[k + 32];
            }
            if (k < n/2) {
                a0 += w4[k]*g4[k];
            }
            a0 += a1;
            acc = (a0.x + a0.y) + (a0.z + a0.w);
        } else {
            for (int k = lane; k < 2*n; k += 32) {
                acc += w[k]*g[k];
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        down[j] = acc;
    }
}

// loop controller, second half: dst = cur - tanh(wf down)*cur + tanh(wg down)*msg, a simdgroup per output row, 4 rows per
// simdgroup; FC_trellis_ns == 1 selects BF16 weights
kernel void kernel_loop_ctrl_up(
        constant ggml_metal_kargs_loop_ctrl & args,
        device const float * cur,
        device const float * msg,
        device const void  * wf_v,
        device const void  * wg_v,
        device const float * down,
        device       float * dst,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    r    = args.r;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;

    for (int j = tid; j < r; j += nth) {
        shm[j] = down[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int i1 = min(args.n, (int) (tgpig.x + 1)*nsg*4);
    for (int i = tgpig.x*nsg*4 + sg; i < i1; i += nsg) {
        float af = 0.0f;
        float ag = 0.0f;
        if (FC_trellis_ns == 1) {
            device const ushort * f = (device const ushort *) wf_v + (int64_t) i*r;
            device const ushort * h = (device const ushort *) wg_v + (int64_t) i*r;
            for (int j = lane; j < r; j += 32) {
                const float dj = shm[j];
                af += as_type<float>((uint) f[j] << 16)*dj;
                ag += as_type<float>((uint) h[j] << 16)*dj;
            }
        } else {
            device const float * f = (device const float *) wf_v + (int64_t) i*r;
            device const float * h = (device const float *) wg_v + (int64_t) i*r;
            for (int j = lane; j < r; j += 32) {
                const float dj = shm[j];
                af += f[j]*dj;
                ag += h[j]*dj;
            }
        }
        af = simd_sum(af);
        ag = simd_sum(ag);
        if (lane == 0) {
            const float c = cur[i*args.cs];
            dst[i] = (c - precise::tanh(af)*c) + precise::tanh(ag)*msg[i*args.ms];
        }
    }
}

// batched (T >= 2) loop_ctrl pre: strided dual RMSNorm + concat into contiguous [2*n, T] gate_in
kernel void kernel_loop_ctrl_batched_pre(
        constant ggml_metal_kargs_loop_ctrl_batched & args,
        device const float * cur,
        device const float * msg,
        device       float * gate,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const ushort lane = tid & 31;
    const ushort sg   = tid >> 5;
    const ushort nsg  = nth >> 5;
    const int    n    = args.n;
    const int    t    = (int) tgpig.x;

    device const float * cp = cur  + (int64_t) t*args.ct;
    device const float * mp = msg  + (int64_t) t*args.mt;
    device       float * go = gate + (int64_t) t*2*n;

    float sc = 0.0f;
    float sm = 0.0f;
    for (int i = tid; i < n; i += nth) {
        const float c = cp[(int64_t) i*args.cs];
        const float m = mp[(int64_t) i*args.ms];
        sc += c*c;
        sm += m*m;
    }
    sc = simd_sum(sc);
    sm = simd_sum(sm);
    if (lane == 0) {
        shm[sg]     = sc;
        shm[8 + sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tc = 0.0f;
    float tm = 0.0f;
    for (int s = 0; s < nsg; ++s) {
        tc += shm[s];
        tm += shm[8 + s];
    }
    const float ic = rsqrt(tc/n + args.eps);
    const float im = rsqrt(tm/n + args.eps);

    for (int i = tid; i < n; i += nth) {
        go[i]     = cp[(int64_t) i*args.cs]*ic;
        go[n + i] = mp[(int64_t) i*args.ms]*im;
    }
}

// batched (T >= 2) loop_ctrl post: (cur - tanh(f_raw)*cur) + tanh(g_raw)*msg -> dst
kernel void kernel_loop_ctrl_batched_post(
        constant ggml_metal_kargs_loop_ctrl_batched & args,
        device const float * cur,
        device const float * msg,
        device const float * f_raw,
        device const float * g_raw,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const int i = (int) tgpig.x*ntg3.x + tid;
    const int t = (int) tgpig.y;
    const int n = args.n;
    if (i >= n) {
        return;
    }
    const int64_t idx = (int64_t) t*n + i;
    const float c = cur[(int64_t) t*args.ct + (int64_t) i*args.cs];
    const float m = msg[(int64_t) t*args.mt + (int64_t) i*args.ms];
    const float f = precise::tanh(f_raw[idx]);
    const float g = precise::tanh(g_raw[idx]);
    dst[idx] = (c - f*c) + g*m;
}

// single-TG-per-token fused depth_mix for all n_tokens >= 1 (eliminates transpose copy on prefill and 284->120 decode dispatches)
// FC_trellis_epi: bit 0 = norm, bit 1 = tail (post-RMSNorm * w)
kernel void kernel_depth_mix(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * stack,
        device const float * cur,
        device const float * query,
        device const float * w,
        device       float * dst,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const ushort lane = tid & 31;
    const ushort sg   = tid >> 5;
    const ushort nsg  = nth >> 5;
    const int    n    = args.n;
    const int    B    = args.B;
    const int    B0   = B - 1;
    const int    Q    = args.Q;
    const int    t    = (int) tgpig.x;
    const bool   do_norm = (FC_trellis_epi & GGML_METAL_DEPTH_MIX_NORM) != 0;
    const bool   do_tail = (FC_trellis_epi & GGML_METAL_DEPTH_MIX_TAIL) != 0;

    device const float * stack_t = stack + (int64_t) t*B0*n;
    device const float * cur_t   = cur   + (int64_t) t*n;
    device       float * dst_t   = dst   + (int64_t) t*Q*n;

    constexpr int NS = GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q;
    threadgroup float * scores = shm;        // [NS]
    threadgroup float * red    = shm + NS;   // [nsg * MAX_Q]
    threadgroup float * scalar = red + nsg*GGML_METAL_DEPTH_MIX_MAX_Q; // [2]

    // 1. Optional pre-RMSNorm scale of cur_t
    float rc = 1.0f;
    if (do_norm) {
        float ss = 0.0f;
        for (int i = tid; i < n; i += nth) {
            const float v = cur_t[i];
            ss += v*v;
        }
        ss = simd_sum(ss);
        if (lane == 0) {
            red[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int s = 0; s < nsg; ++s) {
                tot += red[s];
            }
            scalar[0] = 1.0f/sqrt(tot/n + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rc = scalar[0];
    }

    // 2. Dot products of each state b in [0, B) against each query q in [0, Q)
    for (int b = 0; b < B; ++b) {
        device const float * xb = (b == B0) ? cur_t : (stack_t + (int64_t) b*n);
        float dq[GGML_METAL_DEPTH_MIX_MAX_Q];
        FOR_UNROLL (int q = 0; q < GGML_METAL_DEPTH_MIX_MAX_Q; ++q) {
            dq[q] = 0.0f;
        }
        for (int i = tid; i < n; i += nth) {
            const float v = xb[i];
            FOR_UNROLL (int q = 0; q < GGML_METAL_DEPTH_MIX_MAX_Q; ++q) if (q < Q) {
                dq[q] += v*query[q*n + i];
            }
        }
        FOR_UNROLL (int q = 0; q < GGML_METAL_DEPTH_MIX_MAX_Q; ++q) if (q < Q) {
            const float s = simd_sum(dq[q]);
            if (lane == 0) {
                red[q*nsg + sg] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Q) {
            float tot = 0.0f;
            for (int s = 0; s < nsg; ++s) {
                tot += red[tid*nsg + s];
            }
            scores[b*Q + tid] = args.scale*(b == B0 ? rc*tot : tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Softmax over b in [0, B) per query q
    if (tid < Q) {
        const int q = tid;
        float mx = -INFINITY;
        for (int b = 0; b < B; ++b) {
            mx = max(mx, scores[b*Q + q]);
        }
        float sum = 0.0f;
        for (int b = 0; b < B; ++b) {
            const float e = exp(scores[b*Q + q] - mx);
            scores[b*Q + q] = e;
            sum += e;
        }
        const float inv = 1.0f/sum;
        for (int b = 0; b < B; ++b) {
            scores[b*Q + q] *= inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Weighted sum + optional post-RMSNorm * w
    if (do_tail) {
        float sq = 0.0f;
        if (n <= 4*nth) {
            float reg_o[4];
            int k = 0;
            for (int i = tid; i < n; i += nth, ++k) {
                float o = 0.0f;
                for (int b = 0; b < B0; ++b) {
                    o += scores[b]*stack_t[(int64_t) b*n + i];
                }
                o += scores[B0]*(rc*cur_t[i]);
                reg_o[k] = o;
                sq += o*o;
            }
            sq = simd_sum(sq);
            if (lane == 0) {
                red[sg] = sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = 0.0f;
                for (int s = 0; s < nsg; ++s) {
                    tot += red[s];
                }
                scalar[1] = 1.0f/sqrt(tot/n + args.eps_tail);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float rc_tail = scalar[1];
            k = 0;
            for (int i = tid; i < n; i += nth, ++k) {
                dst_t[i] = (reg_o[k]*rc_tail)*w[i];
            }
        } else {
            for (int i = tid; i < n; i += nth) {
                float o = 0.0f;
                for (int b = 0; b < B0; ++b) {
                    o += scores[b]*stack_t[(int64_t) b*n + i];
                }
                o += scores[B0]*(rc*cur_t[i]);
                dst_t[i] = o;
                sq += o*o;
            }
            sq = simd_sum(sq);
            if (lane == 0) {
                red[sg] = sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = 0.0f;
                for (int s = 0; s < nsg; ++s) {
                    tot += red[s];
                }
                scalar[1] = 1.0f/sqrt(tot/n + args.eps_tail);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float rc_tail = scalar[1];
            for (int i = tid; i < n; i += nth) {
                dst_t[i] = (dst_t[i]*rc_tail)*w[i];
            }
        }
    } else {
        for (int i = tid; i < n; i += nth) {
            const float c = rc*cur_t[i];
            for (int q = 0; q < Q; ++q) {
                float o = 0.0f;
                for (int b = 0; b < B0; ++b) {
                    o += scores[b*Q + q]*stack_t[(int64_t) b*n + i];
                }
                o += scores[B0*Q + q]*c;
                dst_t[i*Q + q] = o;
            }
        }
    }
}

// channel-chunked T == 1 depth_mix for GPUs with many cores: a threadgroup per chunk of nth channels in three steps
// over the CONCAT memory used as scratch (n_tg*(B*Q + 2) floats, indexed with the runtime ns = B*Q + 1): the partial
// scores of each chunk at b*Q + q and the sum of squares of cur at ns - 1, the mix of each chunk with its sum of squares
// of the tail, then the norm of the tail. FC_trellis_epi: GGML_METAL_DEPTH_MIX_Q1 selects the Q == 1 variant with
// B + 1 accumulators instead of 4*B + 1
kernel void kernel_depth_mix_part(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * stack,
        device const float * cur,
        device const float * query,
        device       float * scr,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    n    = args.n;
    const int    B    = args.B;
    const int    B0   = B - 1;
    const int    Q    = args.Q;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;
    const int    NS   = B*Q + 1;
    const int    i    = tgpig.x*nth + tid;

    if (FC_trellis_epi & GGML_METAL_DEPTH_MIX_Q1) {
        float acc[GGML_METAL_DEPTH_MIX_MAX_B + 1];
        FOR_UNROLL (int k = 0; k <= GGML_METAL_DEPTH_MIX_MAX_B; ++k) {
            acc[k] = 0.0f;
        }
        if (i < n) {
            const float c  = cur[i];
            const float qv = query[i];
            acc[B] = c*c;
            FOR_UNROLL (int b = 0; b < GGML_METAL_DEPTH_MIX_MAX_B; ++b) if (b <= B0) {
                acc[b] = (b == B0 ? c : stack[b*n + i])*qv;
            }
        }
        FOR_UNROLL (int k = 0; k <= GGML_METAL_DEPTH_MIX_MAX_B; ++k) {
            if (k < NS) {
                const float v = simd_sum(acc[k]);
                if (lane == 0) {
                    shm[k*nsg + sg] = v;
                }
            }
        }
    } else {
        float acc[GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q + 1];
        FOR_UNROLL (int k = 0; k < GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q + 1; ++k) {
            acc[k] = 0.0f;
        }
        if (i < n) {
            const float c = cur[i];
            acc[GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q] = c*c;
            FOR_UNROLL (int q = 0; q < GGML_METAL_DEPTH_MIX_MAX_Q; ++q) if (q < Q) {
                const float qv = query[q*n + i];
                FOR_UNROLL (int b = 0; b < GGML_METAL_DEPTH_MIX_MAX_B; ++b) if (b <= B0) {
                    acc[b*GGML_METAL_DEPTH_MIX_MAX_Q + q] = (b == B0 ? c : stack[b*n + i])*qv;
                }
            }
        }
        FOR_UNROLL (int k = 0; k < GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q + 1; ++k) {
            const int kb = k/GGML_METAL_DEPTH_MIX_MAX_Q;
            const int kq = k%GGML_METAL_DEPTH_MIX_MAX_Q;
            if ((kb <= B0 && kq < Q) || k == GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q) {
                const float v = simd_sum(acc[k]);
                if (lane == 0) {
                    shm[(k == GGML_METAL_DEPTH_MIX_MAX_B*GGML_METAL_DEPTH_MIX_MAX_Q ? NS - 1 : kb*Q + kq)*nsg + sg] = v;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NS) {
        float v = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            v += shm[tid*nsg + s];
        }
        scr[tgpig.x*NS + tid] = v;
    }
}

// the scores from the partials of every chunk, their softmax and the mix of chunk tgpig.x; with tail its sum of squares
kernel void kernel_depth_mix_out(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * stack,
        device const float * cur,
        device       float * scr,
        device       float * dst,
        threadgroup  float * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const ushort nth  = ntg3.x;
    const int    n    = args.n;
    const int    B    = args.B;
    const int    Q    = args.Q;
    const int    B0   = B - 1;
    const ushort lane = tid % 32;
    const ushort sg   = tid / 32;
    const ushort nsg  = nth / 32;
    const int    NS   = B*Q + 1;
    const int    i    = tgpig.x*nth + tid;

    threadgroup float * tot = shm;
    if (tid < NS) {
        float v = 0.0f;
        for (int g = 0; g < args.n_tg; ++g) {
            v += scr[g*NS + tid];
        }
        tot[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // softmax over the rows per query, the score of cur scaled by its norm
    const float rc = args.norm ? 1.0f/sqrt(tot[NS - 1]/n + args.eps) : 1.0f;
    if (tid < Q) {
        const int q = tid;
        float mx = -INFINITY;
        for (int b = 0; b < B; ++b) {
            const float v = args.scale*(b == B0 ? rc*tot[b*Q + q] : tot[b*Q + q]);
            tot[b*Q + q] = v;
            mx = max(mx, v);
        }
        float sum = 0.0f;
        for (int b = 0; b < B; ++b) {
            const float e = exp(tot[b*Q + q] - mx);
            tot[b*Q + q] = e;
            sum += e;
        }
        for (int b = 0; b < B; ++b) {
            tot[b*Q + q] /= sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sq = 0.0f;
    if (i < n) {
        const float c = rc*cur[i];
        for (int q = 0; q < Q; ++q) {
            float o = 0.0f;
            for (int b = 0; b < B0; ++b) {
                o += tot[b*Q + q]*stack[b*n + i];
            }
            o += tot[B0*Q + q]*c;
            dst[i*Q + q] = o;
            sq += o*o;
        }
    }
    if (!args.tail) {
        return;
    }
    sq = simd_sum(sq);
    threadgroup float * part = shm + NS;
    if (lane == 0) {
        part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            v += part[s];
        }
        scr[args.n_tg*NS + tgpig.x] = v;
    }
}

// the tail: the rms norm of the one-query mix from the sums of squares of every chunk, times w
kernel void kernel_depth_mix_norm(
        constant ggml_metal_kargs_depth_mix & args,
        device const float * w,
        device const float * scr,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid  [[thread_index_in_threadgroup]],
        ushort3 ntg3 [[threads_per_threadgroup]]) {
    const int NS = args.B*args.Q + 1;
    const int i  = tgpig.x*ntg3.x + tid;
    float sq = 0.0f;
    for (int g = 0; g < args.n_tg; ++g) {
        sq += scr[args.n_tg*NS + g];
    }
    if (i < args.n) {
        dst[i] = (dst[i]*(1.0f/sqrt(sq/args.n + args.eps_tail)))*w[i];
    }
}

// one-token attention of the R query heads of kv head g over the cells c*C .. c*C + C, the bias of a cell taken from a
// table at its relative position or, with rb, computed as w[pos]*rr - rs (0 - rs past the n_pw rows of w); one chunk
typedef struct {
    half   d;
    int8_t qs[32];
} trellis_q8_0;

static inline void trellis_quantize_q8_0_lane(device trellis_q8_0 & blk, float v0, ushort lane) {
#pragma METAL fp math_mode(safe)
    const float amax = simd_max(fabs(v0));
    const float d    = amax/127.0f;
    const float id   = d != 0.0f ? 1.0f/d : 0.0f;
    if (lane == 0) {
        blk.d = (half) d;
    }
    blk.qs[lane] = (int8_t) round(v0*id);
}

// writes the output, more write partial sums for kernel_rel_attn_merge
kernel void kernel_rel_attn(
        constant ggml_metal_kargs_rel_attn & args,
        device const char    * q,
        device const char    * k,
        device const char    * v,
        device const char    * tab,
        device const int32_t * pos,
        device const float   * mask,
        device const float   * sinks,
        device       float   * dst,
        device       float   * part,
        device       float   * fill,
        device const char    * w,
        device const float   * rr,
        device const float   * rs,
        device const float   * kcur,
        device const int64_t * kidx,
        device const float   * vcur,
        device const int64_t * vidx,
        device       char    * kc,
        device       char    * vc,
        threadgroup  float   * shm [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int    c       = tgpig.x;
    const int    g       = tgpig.y;
    const ushort nth     = ntg3.x;
    const ushort lane    = tid % 32;
    const ushort sg      = tid / 32;
    const ushort nsg     = nth / 32;
    const int    R       = FC_trellis_ns;
    const int    DL      = FC_trellis_epi;
    const int    D       = DL*32;
    const bool   has_rb   = (FC_trellis_paths &  1) != 0;
    const bool   v_rows   = (FC_trellis_paths &  2) != 0;
    const bool   has_sr   = (FC_trellis_paths &  4) != 0;
    const bool   one      = (FC_trellis_paths &  8) != 0;
    const bool   mask_f16 = (FC_trellis_paths & 16) != 0;
    const bool   kv_q8_0  = (FC_trellis_paths & 32) != 0;
    const int    C       = args.C;
    const int    j0      = c*C;
    const int    n       = min(C, args.n_kv - j0);

    if (args.fill_n > 0 && c == 0 && g == 0) {
        for (int i = tid; i < args.fill_n; i += nth) {
            fill[i] = args.fill;
        }
    }

    // with sr, the new cell of kv head g into the K and V caches first, by the chunk that reads it (or the last one)
    if (has_sr) {
        const int64_t pk = kidx[0];
        if (c == min((int) (pk/C), args.n_c - 1)) {
            if (kv_q8_0) {
                device trellis_q8_0 * kd = (device trellis_q8_0 *) (kc + pk*args.nb_k1) + g*(D/32);
                for (int ib = sg; ib < D/32; ib += nsg) {
                    trellis_quantize_q8_0_lane(kd[ib], kcur[g*D + ib*32 + lane], lane);
                }
            } else {
                device half * kd = (device half *) (kc + pk*args.nb_k1) + g*D;
                for (int e = tid; e < D; e += nth) {
                    kd[e] = (half) kcur[g*D + e];
                }
            }
        }
        if (v_rows) {
            const int64_t pv = vidx[0];
            if (c == min((int) (pv/C), args.n_c - 1)) {
                if (kv_q8_0) {
                    device trellis_q8_0 * vd = (device trellis_q8_0 *) (vc + pv*args.sv_nb1) + g*(D/32);
                    for (int ib = sg; ib < D/32; ib += nsg) {
                        trellis_quantize_q8_0_lane(vd[ib], vcur[g*D + ib*32 + lane], lane);
                    }
                } else {
                    device half * vd = (device half *) (vc + pv*args.sv_nb1) + g*D;
                    for (int e = tid; e < D; e += nth) {
                        vd[e] = (half) vcur[g*D + e];
                    }
                }
            }
        } else {
            const int64_t pv = (vidx[g*D]*(int64_t) args.sv_nb1 + args.sv_off - g*(int64_t) args.nb_v2)/2;
            if (c == min((int) (pv/C), args.n_c - 1)) {
                for (int d = tid; d < D; d += nth) {
                    *((device half *) (vc + vidx[g*D + d]*args.sv_nb1)) = (half) vcur[g*D + d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    float4 qr4[GGML_METAL_REL_ATTN_MAX_R];
    float  qr[GGML_METAL_REL_ATTN_MAX_R][8];
    if (DL == 4) {
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            qr4[h] = float4(*((device const packed_float4 *) (q + (g*R + h)*args.nb_q2) + lane));
        }
    } else {
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            device const float * qh = (device const float *) (q + (g*R + h)*args.nb_q2) + lane*DL;
            FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                qr[h][e] = qh[e];
            }
        }
    }

    float rh[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
    float rs_r[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
    if (has_rb) {
        if (lane < args.n_rel) {
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                rh[h] = rr[(g*R + h)*args.n_rel + lane];
            }
        }
        if (lane == 0) {
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                rs_r[h] = rs[g*R + h];
            }
        }
    }

    // the scores, one cell per simdgroup at a time: kq*scale + (bias + mask)
    threadgroup float * sc      = shm;
    threadgroup float * red_mx  = shm + R*C;
    threadgroup float * red_sum = red_mx + nsg*R;
    for (int jj = sg; jj < n; jj += nsg) {
        const int   j = j0 + jj;
        const float m = mask_f16 ? (float) ((device const half *) mask)[j] : mask[j];
        if (as_type<uint>(m) == 0xFF800000u) {
            if (lane == 0) {
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    sc[h*C + jj] = -INFINITY;
                }
            }
            continue;
        }
        const int p = pos[j];
        float s[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
        if (DL == 4) {
            float4 kv;
            if (kv_q8_0) {
                device const trellis_q8_0 * kb = (device const trellis_q8_0 *) (k + j*args.nb_k1 + g*args.nb_k2) + (lane >> 3);
                const float kd = (float) kb->d;
                const int   iq = (lane & 7) << 2;
                kv = kd*float4(*(device const packed_char4 *) (kb->qs + iq));
            } else {
                kv = float4(*((device const packed_half4 *) (k + j*args.nb_k1 + g*args.nb_k2) + lane));
            }
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                s[h] = dot(kv, qr4[h]);
            }
        } else {
            if (kv_q8_0) {
                device const trellis_q8_0 * kb = (device const trellis_q8_0 *) (k + j*args.nb_k1 + g*args.nb_k2);
                FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                    const int idx = lane*DL + e;
                    const float kv = (float) kb[idx >> 5].d*(float) kb[idx >> 5].qs[idx & 31];
                    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                        s[h] += kv*qr[h][e];
                    }
                }
            } else {
                device const half * kr = (device const half *) (k + j*args.nb_k1 + g*args.nb_k2) + lane*DL;
                FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                    const float kv = kr[e];
                    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                        s[h] += kv*qr[h][e];
                    }
                }
            }
        }
        float t[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
        if (has_rb && (uint) p < (uint) args.n_pw) {
            const float wv = lane < args.n_rel ? ((device const float *) (w + p*args.nb_w1))[lane] : 0.0f;
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                t[h] = simd_sum(wv*rh[h]);
            }
        }
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            s[h] = simd_sum(s[h]);
        }
        if (lane == 0) {
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                const float b = has_rb ? t[h] - rs_r[h] : *((device const float *) (tab + (g*R + h)*args.nb_t0 + p*args.nb_t1));
                sc[h*C + jj] = s[h]*args.scale + (b + m);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // softmax: the sinks join the max and the sum when one chunk has every cell; a chunk with every cell masked sums 0
    float mx[GGML_METAL_REL_ATTN_MAX_R];
    float sum[GGML_METAL_REL_ATTN_MAX_R];
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        mx[h] = -INFINITY;
        for (int jj = tid; jj < n; jj += nth) {
            mx[h] = max(mx[h], sc[h*C + jj]);
        }
        mx[h] = simd_max(mx[h]);
        if (lane == 0) {
            red_mx[sg*R + h] = mx[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        const float sk = args.sinks_fill ? args.fill : sinks[g*R + h];
        mx[h] = one ? sk : -INFINITY;
        for (int s = 0; s < nsg; ++s) {
            mx[h] = max(mx[h], red_mx[s*R + h]);
        }
        sum[h] = 0.0f;
        const float m0 = mx[h] == -INFINITY ? 0.0f : mx[h];
        for (int jj = tid; jj < n; jj += nth) {
            const float e = exp(sc[h*C + jj] - m0);
            sc[h*C + jj] = e;
            sum[h] += e;
        }
        sum[h] = simd_sum(sum[h]);
        if (lane == 0) {
            red_sum[sg*R + h] = sum[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[GGML_METAL_REL_ATTN_MAX_R];
    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
        sum[h] = 0.0f;
        for (int s = 0; s < nsg; ++s) {
            sum[h] += red_sum[s*R + h];
        }
        if (one) {
            sum[h] += exp((args.sinks_fill ? args.fill : sinks[g*R + h]) - mx[h]);
            inv[h] = 1.0f/sum[h];
        }
    }

    if (!one) {
        bool any_active = false;
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            any_active = any_active || (as_type<uint>(mx[h]) != 0xFF800000u);
        }
        if (!any_active) {
            for (int i = tid; i < R*D; i += nth) {
                const int h = i/D;
                const int d = i - h*D;
                part[((g*R + h)*args.n_c + c)*(D + 2) + d] = 0.0f;
            }
            if (tid == 0) {
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    part[((g*R + h)*args.n_c + c)*(D + 2) + D]     = -INFINITY;
                    part[((g*R + h)*args.n_c + c)*(D + 2) + D + 1] = 0.0f;
                }
            }
            return;
        }
    }

    // the values of rows of cells: one cell per simdgroup at a time and the dims over the lanes, then head-by-head
    // reduction aliasing shm (keeping SRAM <= 3.2-4.0 KiB for 32 SGs/core occupancy across long KV)
    if (v_rows) {
        float  o[GGML_METAL_REL_ATTN_MAX_R][8] = { { 0.0f } };
        float4 o4[GGML_METAL_REL_ATTN_MAX_R]   = { float4(0.0f) };
        if (DL == 4) {
            for (int jj = sg; jj < n; jj += nsg) {
                bool nz = false;
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    nz = nz || (sc[h*C + jj] != 0.0f);
                }
                if (!nz) {
                    continue;
                }
                float4 vv;
                if (kv_q8_0) {
                    device const trellis_q8_0 * vb = (device const trellis_q8_0 *) (v + (j0 + jj)*args.nb_v0 + g*args.nb_v2) + (lane >> 3);
                    const float vd = (float) vb->d;
                    const int   iq = (lane & 7) << 2;
                    vv = vd*float4(*(device const packed_char4 *) (vb->qs + iq));
                } else {
                    vv = float4(*((device const packed_half4 *) (v + (j0 + jj)*args.nb_v0 + g*args.nb_v2) + lane));
                }
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    o4[h] += sc[h*C + jj]*vv;
                }
            }
        } else {
            for (int jj = sg; jj < n; jj += nsg) {
                bool nz = false;
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    nz = nz || (sc[h*C + jj] != 0.0f);
                }
                if (!nz) {
                    continue;
                }
                if (kv_q8_0) {
                    device const trellis_q8_0 * vb = (device const trellis_q8_0 *) (v + (j0 + jj)*args.nb_v0 + g*args.nb_v2);
                    FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                        const int idx = lane*DL + e;
                        const float vv = (float) vb[idx >> 5].d*(float) vb[idx >> 5].qs[idx & 31];
                        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                            o[h][e] += sc[h*C + jj]*vv;
                        }
                    }
                } else {
                    device const half * vr = (device const half *) (v + (j0 + jj)*args.nb_v0 + g*args.nb_v2) + lane*DL;
                    FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                        const float vv = vr[e];
                        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                            o[h][e] += sc[h*C + jj]*vv;
                        }
                    }
                }
            }
        }
        threadgroup float * ov = shm;
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (DL == 4) {
                *((threadgroup float4 *) (ov + sg*D) + lane) = o4[h];
            } else {
                FOR_UNROLL (int e = 0; e < 8; ++e) if (e < DL) {
                    ov[sg*D + lane*DL + e] = o[h][e];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = tid; d < D; d += nth) {
                float t = 0.0f;
                for (int s = 0; s < nsg; ++s) {
                    t += ov[s*D + d];
                }
                if (one) {
                    dst[(g*R + h)*D + d] = t*inv[h];
                } else {
                    part[((g*R + h)*args.n_c + c)*(D + 2) + d] = t;
                }
            }
        }
    } else {
        // the values of transposed V: one dim per simdgroup at a time and the cells over the lanes
        const bool vec4 = ((j0 & 3) == 0) && ((args.nb_v1 & 7) == 0) && ((args.nb_v2 & 7) == 0) && ((C & 3) == 0);
        const int n4 = n & ~3;
        for (int d = sg; d < D; d += nsg) {
            device const half * vr = (device const half *) (v + d*args.nb_v1 + g*args.nb_v2) + j0;
            float o[GGML_METAL_REL_ATTN_MAX_R] = { 0.0f };
            if (vec4) {
                for (int jj = lane*4; jj < n4; jj += 128) {
                    const float4 vv = float4(*((device const packed_half4 *) (vr + jj)));
                    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                        const float4 sv = *((threadgroup const float4 *) (sc + h*C + jj));
                        o[h] += dot(sv, vv);
                    }
                }
                if (n4 + lane < n) {
                    const int jj = n4 + lane;
                    const float vv = vr[jj];
                    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                        o[h] += sc[h*C + jj]*vv;
                    }
                }
            } else {
                for (int jj = lane; jj < n; jj += 32) {
                    const float vv = vr[jj];
                    FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                        o[h] += sc[h*C + jj]*vv;
                    }
                }
            }
            FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                o[h] = simd_sum(o[h]);
            }
            if (lane == 0) {
                FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
                    if (one) {
                        dst[(g*R + h)*D + d] = o[h]*inv[h];
                    } else {
                        part[((g*R + h)*args.n_c + c)*(D + 2) + d] = o[h];
                    }
                }
            }
        }
    }
    if (!one && tid == 0) {
        FOR_UNROLL (int h = 0; h < GGML_METAL_REL_ATTN_MAX_R; ++h) if (h < R) {
            part[((g*R + h)*args.n_c + c)*(D + 2) + D]     = mx[h];
            part[((g*R + h)*args.n_c + c)*(D + 2) + D + 1] = sum[h];
        }
    }
}

// the output of a query head from the partial sums of its chunks and its sink
kernel void kernel_rel_attn_merge(
        constant ggml_metal_kargs_rel_attn & args,
        device const float * sinks,
        device const float * part,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tid[[thread_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int D   = args.D;
    const int hh  = tgpig.x;
    const int n_c = args.n_c;
    device const float * ph = part + hh*n_c*(D + 2);

    const float sk = args.sinks_fill ? args.fill : sinks[hh];
    float m = sk;
    for (int c = 0; c < n_c; ++c) {
        m = max(m, ph[c*(D + 2) + D]);
    }
    float l = exp(sk - m);
    for (int c = 0; c < n_c; ++c) {
        l += ph[c*(D + 2) + D + 1]*exp(ph[c*(D + 2) + D] - m);
    }
    for (int d = tid; d < D; d += ntg3.x) {
        float o = 0.0f;
        for (int c = 0; c < n_c; ++c) {
            o += ph[c*(D + 2) + d]*exp(ph[c*(D + 2) + D] - m);
        }
        dst[hh*D + d] = o/l;
    }
}

// standalone PAD + MUL_MAT + SUB relative-position bias table materialization (K <= 16)
kernel void kernel_rel_bias(
        constant ggml_metal_kargs_rel_bias & args,
        device const float * w,
        device const float * r,
        device const float * s,
        device       float * dst,
        uint3   tgpig [[threadgroup_position_in_grid]],
        uint3   ntgpig[[threadgroups_per_grid]],
        ushort  tid   [[thread_index_in_threadgroup]],
        ushort3 ntg3  [[threads_per_threadgroup]]) {
    constexpr int MAX_K = 16;
    constexpr int COLS  = 16;
    threadgroup float r_tile[COLS][MAX_K];
    threadgroup float s_tile[COLS];

    const int     K       = FC_trellis_ns ? FC_trellis_ns : args.K;
    const int     nrows_w = args.nrows_w;
    const int     nrows   = args.nrows;
    const int64_t ncols   = args.ncols;
    const int     j       = tgpig.x*ntg3.x + tid;

    float wj[MAX_K];
    if (FC_trellis_ns == 16) {
        if (j < nrows_w) {
            device const packed_float4 * w4 = (device const packed_float4 *) (w + (int64_t) j*16);
            const float4 v0 = float4(w4[0]), v1 = float4(w4[1]), v2 = float4(w4[2]), v3 = float4(w4[3]);
            wj[ 0] = v0.x; wj[ 1] = v0.y; wj[ 2] = v0.z; wj[ 3] = v0.w;
            wj[ 4] = v1.x; wj[ 5] = v1.y; wj[ 6] = v1.z; wj[ 7] = v1.w;
            wj[ 8] = v2.x; wj[ 9] = v2.y; wj[10] = v2.z; wj[11] = v2.w;
            wj[12] = v3.x; wj[13] = v3.y; wj[14] = v3.z; wj[15] = v3.w;
        } else {
            FOR_UNROLL (int k = 0; k < 16; ++k) {
                wj[k] = 0.0f;
            }
        }
    } else {
        FOR_UNROLL (int k = 0; k < MAX_K; ++k) {
            wj[k] = (k < K && j < nrows_w) ? w[(int64_t) j*K + k] : 0.0f;
        }
    }

    const float4 w0 = float4(wj[ 0], wj[ 1], wj[ 2], wj[ 3]);
    const float4 w1 = float4(wj[ 4], wj[ 5], wj[ 6], wj[ 7]);
    const float4 w2 = float4(wj[ 8], wj[ 9], wj[10], wj[11]);
    const float4 w3 = float4(wj[12], wj[13], wj[14], wj[15]);

    for (int64_t c0 = (int64_t) tgpig.y*COLS; c0 < ncols; c0 += (int64_t) ntgpig.y*COLS) {
        const int nc = (int) min((int64_t) COLS, ncols - c0);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = tid; t < nc*K; t += ntg3.x) {
            r_tile[t/K][t%K] = r[c0*K + t];
        }
        if (tid < nc) {
            s_tile[tid] = s[c0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j >= nrows) {
            continue;
        }
        if (FC_trellis_ns == 16) {
            for (int c = 0; c < nc; ++c) {
                threadgroup const float4 * r4 = (threadgroup const float4 *) r_tile[c];
                const float acc = dot(w0, r4[0]) + dot(w1, r4[1]) + dot(w2, r4[2]) + dot(w3, r4[3]);
                dst[(c0 + c)*nrows + j] = acc - s_tile[c];
            }
        } else {
            for (int c = 0; c < nc; ++c) {
                float acc = 0.0f;
                FOR_UNROLL (int k = 0; k < MAX_K; ++k) {
                    if (k < K) {
                        acc += wj[k]*r_tile[c][k];
                    }
                }
                dst[(c0 + c)*nrows + j] = acc - s_tile[c];
            }
        }
    }
}
