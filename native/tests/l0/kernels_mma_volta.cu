#include "check.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/conv/conv.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/int8_sm75.h"
#include "test_gpu_utils.h"

#include <cuda_fp16.h>

#include <cstdint>
#include <vector>

namespace {

using tela::kernels::ldmatrix_x4;
using tela::kernels::ldmatrix_x4_trans;
using tela::kernels::mma_m16n8k32_s8;
using tela::kernels::mma_m16n8k32_s8_sat;
using tela::kernels::mma_m16n8k16_f16;

__device__ std::uint32_t pack_halves(__half a, __half b) {
  const __half2 h = __halves2half2(a, b);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ std::uint32_t pack_bytes(const std::int8_t* p) {
  return std::uint32_t(static_cast<std::uint8_t>(p[0])) |
         (std::uint32_t(static_cast<std::uint8_t>(p[1])) << 8) |
         (std::uint32_t(static_cast<std::uint8_t>(p[2])) << 16) |
         (std::uint32_t(static_cast<std::uint8_t>(p[3])) << 24);
}

__global__ void mma_kernel(const __half* a16, const __half* b16, const std::int8_t* a8,
                           const std::int8_t* b8, float* f16_out, std::int32_t* s8_out,
                           std::uint32_t* ld_out, std::uint32_t* ldt_out) {
  const int lane = threadIdx.x;
  const int group = lane >> 2, pair = lane & 3;
  const __half* ar0 = a16 + group * 16;
  const __half* ar8 = ar0 + 8 * 16;
  const __half* br = b16 + group * 16;
  std::uint32_t af[4] = {pack_halves(ar0[2 * pair], ar0[2 * pair + 1]),
                         pack_halves(ar8[2 * pair], ar8[2 * pair + 1]),
                         pack_halves(ar0[2 * pair + 8], ar0[2 * pair + 9]),
                         pack_halves(ar8[2 * pair + 8], ar8[2 * pair + 9])};
  const std::uint32_t bf0 = pack_halves(br[2 * pair], br[2 * pair + 1]);
  const std::uint32_t bf1 = pack_halves(br[2 * pair + 8], br[2 * pair + 9]);
  float fd[4] = {};
  mma_m16n8k16_f16(fd, af, bf0, bf1);
  for (int i = 0; i < 4; ++i) f16_out[lane * 4 + i] = fd[i];

  const std::int8_t* ai0 = a8 + group * 32;
  const std::int8_t* ai8 = ai0 + 8 * 32;
  const std::int8_t* bi = b8 + group * 32;
  const std::uint32_t a8w[4] = {pack_bytes(ai0 + 4 * pair), pack_bytes(ai8 + 4 * pair),
                                pack_bytes(ai0 + 16 + 4 * pair), pack_bytes(ai8 + 16 + 4 * pair)};
  const std::uint32_t b8w0 = pack_bytes(bi + 4 * pair);
  const std::uint32_t b8w1 = pack_bytes(bi + 16 + 4 * pair);
  std::int32_t id[4] = {};
  mma_m16n8k32_s8(id, a8w, b8w0, b8w1);
  for (int i = 0; i < 4; ++i) s8_out[lane * 4 + i] = id[i];
  std::int32_t ud[4] = {};
  tela::attn::ptx::mma_u8s8(ud, a8w, b8w0, b8w1);
  for (int i = 0; i < 4; ++i) s8_out[128 + lane * 4 + i] = ud[i];

  const std::uint32_t positive[4] = {0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu};
  std::int32_t sat[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
  mma_m16n8k32_s8_sat(sat, positive, 0x01010101u, 0x01010101u);
  s8_out[256 + lane * 4] = sat[0];

  __shared__ std::uint16_t tiles[4][8][8];
  for (int m = 0; m < 4; ++m)
    for (int r = lane; r < 8; r += 8)
      for (int c = 0; c < 8; ++c) tiles[m][r][c] = std::uint16_t(0x1000 + m * 0x100 + r * 0x10 + c);
  __syncthreads();
  const auto* row = reinterpret_cast<const std::uint8_t*>(tiles) + (lane / 8) * 128 + (lane % 8) * 16;
  const std::uint32_t addr = tela::kernels::smem_addr(row);
  std::uint32_t r[4], rt[4];
  ldmatrix_x4(r, addr);
  ldmatrix_x4_trans(rt, addr);
  for (int m = 0; m < 4; ++m) {
    ld_out[lane * 4 + m] = r[m];
    ldt_out[lane * 4 + m] = rt[m];
  }
}

void test_f16(const std::vector<__half>& a, const std::vector<__half>& b, const std::vector<float>& out) {
  for (int lane = 0; lane < 32; ++lane) {
    const int r = lane >> 2, c = 2 * (lane & 3);
    for (int half = 0; half < 2; ++half) {
      for (int j = 0; j < 2; ++j) {
        float want = 0.f;
        for (int k = 0; k < 16; ++k)
          want += __half2float(a[(r + 8 * half) * 16 + k]) * __half2float(b[(c + j) * 16 + k]);
        check::require(out[lane * 4 + half * 2 + j] == want,
                       "f16 fragment lane=" + std::to_string(lane) + " row_half=" + std::to_string(half) +
                           " col=" + std::to_string(c + j));
      }
    }
  }
}

void test_s8(const std::vector<std::int8_t>& a, const std::vector<std::int8_t>& b,
             const std::vector<std::int32_t>& out) {
  for (int lane = 0; lane < 32; ++lane) {
    const int r = lane >> 2, c = 2 * (lane & 3);
    for (int half = 0; half < 2; ++half) {
      for (int j = 0; j < 2; ++j) {
        std::int32_t want = 0;
        for (int k = 0; k < 32; ++k)
          want += std::int32_t(a[(r + 8 * half) * 32 + k]) * std::int32_t(b[(c + j) * 32 + k]);
        check::require(out[lane * 4 + half * 2 + j] == want,
                       "s8 fragment lane=" + std::to_string(lane) + " row_half=" + std::to_string(half) +
                           " col=" + std::to_string(c + j));
      }
    }
  }
}

void test_int8_gemm() {
  if (tela::kernels::device_cc() >= 80) return;
  constexpr int m = 37, n = 136, k = 80;
  std::vector<std::int8_t> x(m * k), w(n * k);
  std::vector<float> xs(m), ws(n);
  std::vector<__nv_bfloat16> bias(n);
  for (int r = 0; r < m; ++r) {
    xs[r] = 0.01f * (r + 1);
    for (int c = 0; c < k; ++c) x[r * k + c] = std::int8_t(((r * 7 + c * 3) % 17) - 8);
  }
  for (int r = 0; r < n; ++r) {
    ws[r] = 0.002f * (r + 1);
    bias[r] = __float2bfloat16(0.25f - 0.01f * r);
    for (int c = 0; c < k; ++c) w[r * k + c] = std::int8_t(((r * 5 + c * 11) % 19) - 9);
  }
  test_gpu::DeviceBuf<std::int8_t> dx(x), dw(w);
  test_gpu::DeviceBuf<float> dxs(xs), dws(ws);
  test_gpu::DeviceBuf<__nv_bfloat16> db(bias), dy(m * n);
  const tela::linear::Coded coded{.codes = dx.ptr, .scale = dxs.ptr, .rows = m, .cols = k};
  const tela::linear::Weight weight{.codes = dw.ptr,
                                    .scale = dws.ptr,
                                    .bias = db.ptr,
                                    .rows = n,
                                    .cols = k};
  tela::linear::int8_sm75::multiply(coded, weight, dy.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out = dy.download();
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < n; ++c) {
      std::int32_t dot = 0;
      for (int q = 0; q < k; ++q) dot += std::int32_t(x[r * k + q]) * w[c * k + q];
      const float want = float(dot) * xs[r] * ws[c] + __bfloat162float(bias[c]);
      const float got = __bfloat162float(out[r * n + c]);
      check::require(std::fabs(got - want) <= std::max(0.03f, std::fabs(want) * 0.01f),
                     "int8 GEMM mismatch at " + std::to_string(r) + "," + std::to_string(c) + ": got " +
                         std::to_string(got) + " want " + std::to_string(want));
    }
}

void test_bf16_gemm() {
  if (tela::kernels::device_cc() >= 80) return;
  constexpr int m = 65, n = 130, k = 64;
  std::vector<__nv_bfloat16> x(m * k), w(n * k), bias(n);
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < k; ++c) x[r * k + c] = __float2bfloat16(0.02f * (((r * 7 + c * 3) % 17) - 8));
  for (int r = 0; r < n; ++r) {
    bias[r] = __float2bfloat16(0.1f);
    for (int c = 0; c < k; ++c) w[r * k + c] = __float2bfloat16(0.01f * (((r * 5 + c * 11) % 19) - 9));
  }
  test_gpu::DeviceBuf<__nv_bfloat16> dx(x), dw(w), db(bias), dy(m * n);
  const tela::linear::DenseGemm g{.w = dw.ptr,
                                  .x = dx.ptr,
                                  .y = dy.ptr,
                                  .bias = db.ptr,
                                  .m = m,
                                  .n = n,
                                  .k = k,
                                  .ab_type = CUDA_R_16BF,
                                  .cd_type = CUDA_R_16BF,
                                  .compute = CUBLAS_COMPUTE_32F,
                                  .ldx = k,
                                  .ldy = n,
                                  .alpha = 1.f,
                                  .beta = 0.f,
                                  .ldw = k};
  tela::linear::sm75_bf16_dense_gemm(g, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out = dy.download();
  double worst = 0.0;
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < n; ++c) {
      float want = 0.1f;
      for (int q = 0; q < k; ++q) want += __bfloat162float(x[r * k + q]) * __bfloat162float(w[c * k + q]);
      const float got = __bfloat162float(out[r * n + c]);
      worst = std::max(worst, double(std::fabs(got - want)));
      check::require(std::isfinite(got) && std::fabs(got - want) <= std::max(0.15f, std::fabs(want) * 0.03f),
                     "BF16 GEMM mismatch at " + std::to_string(r) + "," + std::to_string(c) + ": got " +
                         std::to_string(got) + " want " + std::to_string(want));
    }
  std::printf("  bf16 gemm worst absolute difference vs FP32 accumulation: %.4f\n", worst);
}

void test_volta_conv() {
  if (tela::kernels::device_cc() >= 75) return;
  constexpr int n = 1, d = 1, h = 5, w = 7, c = 8, k = 16, r = 3, s = 3;
  constexpr int oh = h - r + 1, ow = w - s + 1;
  std::vector<__half> x(n * d * h * w * c), wt(k * r * s * c), residual(n * oh * ow * k), y(n * oh * ow * k);
  std::vector<float> bias(k);
  for (int i = 0; i < int(x.size()); ++i) x[i] = __float2half(0.05f * ((i % 11) - 5));
  for (int i = 0; i < int(wt.size()); ++i) wt[i] = __float2half(0.02f * ((i % 7) - 3));
  for (int i = 0; i < k; ++i) bias[i] = 0.1f * i;
  for (int i = 0; i < int(residual.size()); ++i) residual[i] = __float2half(0.01f * (i % 5));
  test_gpu::DeviceBuf<__half> dx(x), dw(wt), dr(residual), dy(y.size());
  test_gpu::DeviceBuf<float> db(bias);
  const tela::conv::Input in{.codes = dx.ptr, .shape = {n, d, h, w, c}};
  const tela::conv::Weight weight{.codes = dw.ptr,
                                  .bias = db.ptr,
                                  .k = k,
                                  .t = 1,
                                  .r = r,
                                  .s = s,
                                  .c = c};
  tela::conv::convolve(tela::conv::Path::base, tela::conv::Format::fp16, in, weight, 1, 1, dr.ptr, dy.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out = dy.download();
  for (int py = 0; py < oh; ++py)
    for (int px = 0; px < ow; ++px)
      for (int oc = 0; oc < k; ++oc) {
        float want = bias[oc];
        for (int ry = 0; ry < r; ++ry)
          for (int rx = 0; rx < s; ++rx)
            for (int ch = 0; ch < c; ++ch) {
              const int xi = (((py + ry) * w + px + rx) * c) + ch;
              const int wi = (((oc * r + ry) * s + rx) * c) + ch;
              want += __half2float(x[xi]) * __half2float(wt[wi]);
            }
        const int at = (py * ow + px) * k + oc;
        want += __half2float(residual[at]);
        const float got = __half2float(out[at]);
        check::require(std::isfinite(got) && std::fabs(got - want) <= std::max(0.08f, std::fabs(want) * 0.02f),
                       "Volta conv mismatch at " + std::to_string(py) + "," + std::to_string(px) + "," +
                           std::to_string(oc) + ": got " + std::to_string(got) + " want " + std::to_string(want));
      }
}

}

int main() {
  return test_gpu::run("kernels_mma_volta", [] {
    std::vector<__half> a16(16 * 16), b16(8 * 16);
    std::vector<std::int8_t> a8(16 * 32), b8(8 * 32);
    for (int r = 0; r < 16; ++r)
      for (int k = 0; k < 16; ++k) a16[r * 16 + k] = __float2half(float(((r * 5 + k * 3) % 5) - 2));
    for (int n = 0; n < 8; ++n)
      for (int k = 0; k < 16; ++k) b16[n * 16 + k] = __float2half(float(((n * 7 + k * 2) % 5) - 2));
    for (int r = 0; r < 16; ++r)
      for (int k = 0; k < 32; ++k) a8[r * 32 + k] = std::int8_t(((r * 13 + k * 7) % 9) - 4);
    for (int n = 0; n < 8; ++n)
      for (int k = 0; k < 32; ++k) b8[n * 32 + k] = std::int8_t(((n * 11 + k * 5) % 9) - 4);

    test_gpu::DeviceBuf<__half> da(a16), db(b16);
    test_gpu::DeviceBuf<std::int8_t> da8(a8), db8(b8);
    test_gpu::DeviceBuf<float> df(128);
    test_gpu::DeviceBuf<std::int32_t> di(384);
    test_gpu::DeviceBuf<std::uint32_t> dl(128), dlt(128);
    mma_kernel<<<1, 32>>>(da.ptr, db.ptr, da8.ptr, db8.ptr, df.ptr, di.ptr, dl.ptr, dlt.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    test_f16(a16, b16, df.download());
    const auto si = di.download();
    test_s8(a8, b8, si);
    for (int lane = 0; lane < 32; ++lane) {
      const int r = lane >> 2, c = 2 * (lane & 3);
      for (int half = 0; half < 2; ++half)
        for (int j = 0; j < 2; ++j) {
          std::int32_t want = 0;
          for (int k = 0; k < 32; ++k)
            want += std::int32_t(static_cast<std::uint8_t>(a8[(r + 8 * half) * 32 + k])) *
                    std::int32_t(b8[(c + j) * 32 + k]);
          check::require(si[128 + lane * 4 + half * 2 + j] == want, "u8.s8 fragment");
        }
    }
    check::require(si[256] == INT32_MAX, "satfinite must clamp a positive int32 overflow");

    const auto ld = dl.download(), ldt = dlt.download();
    auto elem = [](std::uint32_t w, int i) { return std::uint16_t(w >> (16 * i)); };
    for (int lane = 0; lane < 32; ++lane) {
      const int row = lane >> 2, col = 2 * (lane & 3);
      for (int m = 0; m < 4; ++m) {
        for (int i = 0; i < 2; ++i) {
          const std::uint16_t want = 0x1000 + m * 0x100 + row * 0x10 + col + i;
          check::require(elem(ld[lane * 4 + m], i) == want, "ldmatrix row/col mapping");
          const std::uint16_t want_t = 0x1000 + m * 0x100 + (col + i) * 0x10 + row;
          check::require(elem(ldt[lane * 4 + m], i) == want_t, "ldmatrix.trans row/col mapping");
        }
      }
    }
    test_int8_gemm();
    test_bf16_gemm();
    test_volta_conv();
  });
}
