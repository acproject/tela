#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::kernels {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t pack_f16x2_scaled(float2 f, float s) {
  const __half2 h = __floats2half2_rn(f.x * s, f.y * s);
  return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
// shortcut: scalar/shuffle fallback for sm_70; use native m16n8k8/ldmatrix when raising the minimum to sm_75.
__device__ __forceinline__ float f16_word_elem(uint32_t word, int i) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> (16 * i))));
}

static __device__ __noinline__ void mma_m16n8k8_f16_volta(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int pair = lane & 3;
  float a_lo = 0.f, a_hi = 0.f, b[2] = {0.f, 0.f};
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int q = k >> 1;
    const uint32_t wa0 = __shfl_sync(0xffffffffu, a0, group * 4 + q);
    const uint32_t wa1 = __shfl_sync(0xffffffffu, a1, group * 4 + q);
    a_lo = f16_word_elem(wa0, k & 1);
    a_hi = f16_word_elem(wa1, k & 1);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int n = 2 * pair + j;
      const uint32_t wb = __shfl_sync(0xffffffffu, b0, n * 4 + q);
      b[j] = f16_word_elem(wb, k & 1);
    }
    d[0] = fmaf(a_lo, b[0], d[0]);
    d[1] = fmaf(a_lo, b[1], d[1]);
    d[2] = fmaf(a_hi, b[0], d[2]);
    d[3] = fmaf(a_hi, b[1], d[3]);
  }
}
#endif

__device__ __forceinline__ void mma_m16n8k8_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
#else
  mma_m16n8k8_f16_volta(d, a0, a1, b0);
#endif
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  mma_m16n8k8_f16(d, a[0], a[1], b0);
  mma_m16n8k8_f16(d, a[2], a[3], b1);
#endif
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  // Turing lacks BF16 MMA; warp-scale operands above 16384 so BF16->FP16 avoids Inf/NaN overflow (>65504).
  const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[0]));
  const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[1]));
  const float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[2]));
  const float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[3]));
  const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0));
  const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1));
  float amax_a = fmaxf(fmaxf(fmaxf(fabsf(fa0.x), fabsf(fa0.y)), fmaxf(fabsf(fa1.x), fabsf(fa1.y))),
                       fmaxf(fmaxf(fabsf(fa2.x), fabsf(fa2.y)), fmaxf(fabsf(fa3.x), fabsf(fa3.y))));
  float amax_b = fmaxf(fmaxf(fabsf(fb0.x), fabsf(fb0.y)), fmaxf(fabsf(fb1.x), fabsf(fb1.y)));
  if (__any_sync(0xffffffffu, amax_a > 16384.f || amax_b > 16384.f)) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, mask));
      amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, mask));
    }
    const bool sca = amax_a > 16384.f;
    const bool scb = amax_b > 16384.f;
    const float sa = sca ? (16384.f / amax_a) : 1.f;
    const float sb = scb ? (16384.f / amax_b) : 1.f;
    const float inv_a = sca ? (amax_a * (1.f / 16384.f)) : 1.f;
    const float inv_b = scb ? (amax_b * (1.f / 16384.f)) : 1.f;
    const uint32_t ha[4] = {pack_f16x2_scaled(fa0, sa), pack_f16x2_scaled(fa1, sa),
                            pack_f16x2_scaled(fa2, sa), pack_f16x2_scaled(fa3, sa)};
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k16_f16(t, ha, pack_f16x2_scaled(fb0, sb), pack_f16x2_scaled(fb1, sb));
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = fmaf(t[i] * inv_a, inv_b, d[i]);
    return;
  }
  const uint32_t ha[4] = {pack_f16x2_scaled(fa0, 1.f), pack_f16x2_scaled(fa1, 1.f),
                          pack_f16x2_scaled(fa2, 1.f), pack_f16x2_scaled(fa3, 1.f)};
  mma_m16n8k16_f16(d, ha, pack_f16x2_scaled(fb0, 1.f), pack_f16x2_scaled(fb1, 1.f));
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
__device__ __forceinline__ int signed_byte(uint32_t w, int i) {
  return static_cast<int>(static_cast<int8_t>((w >> (8 * i)) & 0xffu));
}

template <bool U8A, bool Saturate>
static __device__ __noinline__ void mma_m8n8k16_volta(int32_t& d0, int32_t& d1, uint32_t a, uint32_t b) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int pair = lane & 3;
  if constexpr (Saturate) {
    int64_t acc[2] = {d0, d1};
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
      const uint32_t wa = __shfl_sync(0xffffffffu, a, group * 4 + q);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t wb = __shfl_sync(0xffffffffu, b, (2 * pair + j) * 4 + q);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int av = U8A ? int((wa >> (8 * i)) & 0xffu) : signed_byte(wa, i);
          acc[j] += int64_t(av) * signed_byte(wb, i);
        }
      }
    }
    d0 = acc[0] < INT32_MIN ? INT32_MIN : acc[0] > INT32_MAX ? INT32_MAX : int32_t(acc[0]);
    d1 = acc[1] < INT32_MIN ? INT32_MIN : acc[1] > INT32_MAX ? INT32_MAX : int32_t(acc[1]);
  } else {
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
      uint32_t wa = __shfl_sync(0xffffffffu, a, group * 4 + q);
      if constexpr (U8A) wa ^= 0x80808080u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t wb = __shfl_sync(0xffffffffu, b, (2 * pair + j) * 4 + q);
        int32_t& d = j == 0 ? d0 : d1;
        d = __dp4a(int(wa), int(wb), d);
        if constexpr (U8A) d += 128 * __dp4a(int(wb), 0x01010101, 0);
      }
    }
  }
}
#endif

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); volatile stops sm_120 fragment hoisting spills.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(b1));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[2]), "+r"(d[3]) : "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[2]), "+r"(d[3]) : "r"(a[3]), "r"(b1));
#else
  mma_m8n8k16_volta<false, false>(d[0], d[1], a[0], b0);
  mma_m8n8k16_volta<false, false>(d[0], d[1], a[2], b1);
  mma_m8n8k16_volta<false, false>(d[2], d[3], a[1], b0);
  mma_m8n8k16_volta<false, false>(d[2], d[3], a[3], b1);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_sat(int32_t (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3]) : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3]) : "r"(a[3]), "r"(b1));
#else
  mma_m8n8k16_volta<false, true>(d[0], d[1], a[0], b0);
  mma_m8n8k16_volta<false, true>(d[0], d[1], a[2], b1);
  mma_m8n8k16_volta<false, true>(d[2], d[3], a[1], b0);
  mma_m8n8k16_volta<false, true>(d[2], d[3], a[3], b1);
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
__device__ __forceinline__ uint32_t ldmatrix_row_addr(uint32_t addr, int matrix, int row) {
  return __shfl_sync(0xffffffffu, addr, matrix * 8 + row);
}

__device__ __forceinline__ uint32_t ldmatrix_load_pair(uint32_t addr, int col_pair) {
  const auto* p = reinterpret_cast<const uint16_t*>(__cvta_shared_to_generic(addr + col_pair * 4));
  return uint32_t(p[0]) | (uint32_t(p[1]) << 16);
}

static __device__ __noinline__ void ldmatrix_volta(uint32_t* r, int count, uint32_t addr, bool trans) {
  const int lane = threadIdx.x & 31;
  const int row = lane >> 2;
  const int pair = lane & 3;
#pragma unroll 1
  for (int m = 0; m < 4; ++m) {
    if (m >= count) break;
    if (!trans) {
      const uint32_t base = ldmatrix_row_addr(addr, m, row);
      r[m] = ldmatrix_load_pair(base, pair);
    } else {
      const uint32_t base0 = ldmatrix_row_addr(addr, m, 2 * pair);
      const uint32_t base1 = ldmatrix_row_addr(addr, m, 2 * pair + 1);
      const auto* p0 = reinterpret_cast<const uint16_t*>(__cvta_shared_to_generic(base0 + row * 2));
      const auto* p1 = reinterpret_cast<const uint16_t*>(__cvta_shared_to_generic(base1 + row * 2));
      r[m] = uint32_t(*p0) | (uint32_t(*p1) << 16);
    }
  }
}
#endif

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr)
               : "memory");
#else
  ldmatrix_volta(r, 2, addr, false);
#endif
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  ldmatrix_volta(r, 4, addr, false);
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#else
  ldmatrix_volta(r, 4, addr, true);
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t load_u32_partial(const void* gmem_src, int off, int src_bytes) {
  const auto* s = static_cast<const uint8_t*>(gmem_src);
  uint32_t w = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (off + i < src_bytes) w |= static_cast<uint32_t>(s[off + i]) << (i * 8);
  }
  return w;
}
#endif

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (src_bytes >= 16) {
    v = *static_cast<const uint4*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint4(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes),
                   load_u32_partial(gmem_src, 8, src_bytes), load_u32_partial(gmem_src, 12, src_bytes));
  }
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
  cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes = 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint32_t v = 0u;
  if (src_bytes >= 4) v = *static_cast<const uint32_t*>(gmem_src);
  else if (src_bytes > 0) v = load_u32_partial(gmem_src, 0, src_bytes);
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_dst), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(uint32_t smem_dst, const void* gmem_src, int src_bytes = 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint2 v = make_uint2(0u, 0u);
  if (src_bytes >= 8) {
    v = *static_cast<const uint2*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint2(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes));
  }
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(smem_dst), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
               :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
               : "memory");
#else
  *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
#endif
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
  return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace tela::kernels
