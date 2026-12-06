#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

// ---------------------------------------------------------------------------
// Register-tiled + shared-memory-tiled NHWC 7x7 depthwise convolution (+ bias)
// for BF16 and FP32 via typed JAX FFI (api_version=1).
//
// Hardware-coupled tile constants (J-DOCUMENTED-MAGIC):
// - K=7, PAD=3: ConvNeXt 7x7 depthwise conv with symmetric padding=3, stride=1.
// - TH=16, TW=8, OH=4, TC=32, VEC=4 (256 threads/block = (8, 8, 4)):
//   * Input tile + halo: (16+6) x (8+6) x 32 = 22 x 14 x 32 elements:
//     - BF16: 19,712 B SMEM + 6,272 B FP32 filter SMEM = 25,984 B -> >= 3 blocks/SM
//       on Ampere/Hopper/Blackwell (exceeding 48 KB would halve occupancy).
//     - FP32: 39,424 B SMEM + 6,272 B FP32 filter SMEM = 45,696 B -> fits <= 48 KB
//       default static SMEM limit without dynamic opt-in.
//   * Each thread owns OH=4 vertically adjacent outputs across VEC=4 contiguous NHWC
//     channels (16 FP32 accumulators), loading 10 vertical input pixels into registers
//     once per kw=0..6 column (2.8x fewer SMEM loads & bf16->fp32 casts; 4x weight reuse).
//   * All accumulation runs in FP32 to match cuDNN / XLA reference accuracy.
// ---------------------------------------------------------------------------

constexpr int K = 7;
constexpr int PAD = 3;
constexpr int OH = 4;
constexpr int TH = 16;
constexpr int TW = 8;
constexpr int SH = TH + K - 1;       // 22
constexpr int SW = TW + K - 1;       // 14
constexpr int TC = 32;               // 32 contiguous NHWC channels per block
constexpr int VEC = 4;               // 4 channels per thread (64B BF16 / 128B FP32)
constexpr int C_THREADS = TC / VEC;  // 8

struct __align__(8) bf16x4 {
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
};

__device__ __forceinline__ float4 bf16x4_to_float4(bf16x4 v) {
  float2 f0 = __bfloat1622float2(v.lo);
  float2 f1 = __bfloat1622float2(v.hi);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ bf16x4 float4_to_bf16x4(float a0, float a1, float a2, float a3) {
  bf16x4 out;
  out.lo = __floats2bfloat162_rn(a0, a1);
  out.hi = __floats2bfloat162_rn(a2, a3);
  return out;
}

__global__ void __launch_bounds__(256, 3) dwconv7x7_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ kernel,  // (7, 7, 1, C) contiguous (49, C)
    const __nv_bfloat16* __restrict__ bias,    // (C,)
    __nv_bfloat16* __restrict__ output,
    int B, int H, int W, int C,
    int tiles_w, int tiles_h, int tiles_c) {
  const int b = blockIdx.z;
  const int tile_h = blockIdx.y;
  const int tile_w = blockIdx.x % tiles_w;
  const int tile_c = blockIdx.x / tiles_w;

  const int c0 = tile_c * TC;
  const int h0 = tile_h * TH;
  const int w0 = tile_w * TW;

  const int tx = threadIdx.x;  // 0..7
  const int ty = threadIdx.y;  // 0..7
  const int tz = threadIdx.z;  // 0..3
  const int tid = (tz * TW + ty) * C_THREADS + tx;

  __shared__ bf16x4 smem_in[SH * SW][C_THREADS];
  __shared__ float4 smem_w[K * K][C_THREADS];

  const int c_vecs = C / VEC;
  const int c_vec = c0 / VEC + tx;

  for (int idx = tid; idx < K * K * C_THREADS; idx += 256) {
    const int k_idx = idx / C_THREADS;
    const int cv = idx % C_THREADS;
    const int g_cv = c0 / VEC + cv;
    float4 wf = make_float4(0.f, 0.f, 0.f, 0.f);
    if (g_cv < c_vecs) {
      wf = bf16x4_to_float4(reinterpret_cast<const bf16x4*>(kernel)[k_idx * c_vecs + g_cv]);
    }
    smem_w[k_idx][cv] = wf;
  }

  const int64_t batch_base = static_cast<int64_t>(b) * H * W * c_vecs;
  const bf16x4* in_vec = reinterpret_cast<const bf16x4*>(input) + batch_base;
  bf16x4 zero4;
  zero4.lo = __float2bfloat162_rn(0.f);
  zero4.hi = __float2bfloat162_rn(0.f);

  for (int idx = tid; idx < SH * SW * C_THREADS; idx += 256) {
    const int cv = idx % C_THREADS;
    const int spatial = idx / C_THREADS;
    const int sh = spatial / SW;
    const int sw = spatial % SW;
    const int ih = h0 + sh - PAD;
    const int iw = w0 + sw - PAD;
    const int g_cv = c0 / VEC + cv;
    bf16x4 val = zero4;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W && g_cv < c_vecs) {
      val = in_vec[(static_cast<int64_t>(ih) * W + iw) * c_vecs + g_cv];
    }
    smem_in[spatial][cv] = val;
  }

  __syncthreads();

  if (c_vec >= c_vecs) return;

  const float4 bv = bf16x4_to_float4(reinterpret_cast<const bf16x4*>(bias)[c_vec]);
  float acc[OH][4];
  #pragma unroll
  for (int r = 0; r < OH; ++r) {
    acc[r][0] = bv.x;
    acc[r][1] = bv.y;
    acc[r][2] = bv.z;
    acc[r][3] = bv.w;
  }

  const int oh_base = tz * OH;
  const int ow_local = ty;

  #pragma unroll
  for (int kw = 0; kw < K; ++kw) {
    const int col = ow_local + kw;
    float4 pix[OH + K - 1];
    #pragma unroll
    for (int s = 0; s < OH + K - 1; ++s) {
      pix[s] = bf16x4_to_float4(smem_in[(oh_base + s) * SW + col][tx]);
    }
    #pragma unroll
    for (int kh = 0; kh < K; ++kh) {
      const float4 wf = smem_w[kh * K + kw][tx];
      #pragma unroll
      for (int r = 0; r < OH; ++r) {
        const float4 p = pix[r + kh];
        acc[r][0] = fmaf(p.x, wf.x, acc[r][0]);
        acc[r][1] = fmaf(p.y, wf.y, acc[r][1]);
        acc[r][2] = fmaf(p.z, wf.z, acc[r][2]);
        acc[r][3] = fmaf(p.w, wf.w, acc[r][3]);
      }
    }
  }

  const int ow = w0 + ow_local;
  if (ow < W) {
    bf16x4* out_vec = reinterpret_cast<bf16x4*>(output) + batch_base;
    #pragma unroll
    for (int r = 0; r < OH; ++r) {
      const int oh = h0 + oh_base + r;
      if (oh < H) {
        out_vec[(static_cast<int64_t>(oh) * W + ow) * c_vecs + c_vec] =
            float4_to_bf16x4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
      }
    }
  }
}

__global__ void __launch_bounds__(256, 2) dwconv7x7_nhwc_f32_kernel(
    const float* __restrict__ input,
    const float* __restrict__ kernel,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int B, int H, int W, int C,
    int tiles_w, int tiles_h, int tiles_c) {
  const int b = blockIdx.z;
  const int tile_h = blockIdx.y;
  const int tile_w = blockIdx.x % tiles_w;
  const int tile_c = blockIdx.x / tiles_w;

  const int c0 = tile_c * TC;
  const int h0 = tile_h * TH;
  const int w0 = tile_w * TW;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tz = threadIdx.z;
  const int tid = (tz * TW + ty) * C_THREADS + tx;

  __shared__ float4 smem_in[SH * SW][C_THREADS];
  __shared__ float4 smem_w[K * K][C_THREADS];

  const int c_vecs = C / VEC;
  const int c_vec = c0 / VEC + tx;
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int idx = tid; idx < K * K * C_THREADS; idx += 256) {
    const int k_idx = idx / C_THREADS;
    const int cv = idx % C_THREADS;
    const int g_cv = c0 / VEC + cv;
    smem_w[k_idx][cv] = (g_cv < c_vecs)
        ? reinterpret_cast<const float4*>(kernel)[k_idx * c_vecs + g_cv]
        : zero4;
  }

  const int64_t batch_base = static_cast<int64_t>(b) * H * W * c_vecs;
  const float4* in_vec = reinterpret_cast<const float4*>(input) + batch_base;

  for (int idx = tid; idx < SH * SW * C_THREADS; idx += 256) {
    const int cv = idx % C_THREADS;
    const int spatial = idx / C_THREADS;
    const int sh = spatial / SW;
    const int sw = spatial % SW;
    const int ih = h0 + sh - PAD;
    const int iw = w0 + sw - PAD;
    const int g_cv = c0 / VEC + cv;
    float4 val = zero4;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W && g_cv < c_vecs) {
      val = in_vec[(static_cast<int64_t>(ih) * W + iw) * c_vecs + g_cv];
    }
    smem_in[spatial][cv] = val;
  }

  __syncthreads();

  if (c_vec >= c_vecs) return;

  const float4 bv = reinterpret_cast<const float4*>(bias)[c_vec];
  float acc[OH][4];
  #pragma unroll
  for (int r = 0; r < OH; ++r) {
    acc[r][0] = bv.x;
    acc[r][1] = bv.y;
    acc[r][2] = bv.z;
    acc[r][3] = bv.w;
  }

  const int oh_base = tz * OH;
  const int ow_local = ty;

  #pragma unroll
  for (int kw = 0; kw < K; ++kw) {
    const int col = ow_local + kw;
    float4 pix[OH + K - 1];
    #pragma unroll
    for (int s = 0; s < OH + K - 1; ++s) {
      pix[s] = smem_in[(oh_base + s) * SW + col][tx];
    }
    #pragma unroll
    for (int kh = 0; kh < K; ++kh) {
      const float4 wf = smem_w[kh * K + kw][tx];
      #pragma unroll
      for (int r = 0; r < OH; ++r) {
        const float4 p = pix[r + kh];
        acc[r][0] = fmaf(p.x, wf.x, acc[r][0]);
        acc[r][1] = fmaf(p.y, wf.y, acc[r][1]);
        acc[r][2] = fmaf(p.z, wf.z, acc[r][2]);
        acc[r][3] = fmaf(p.w, wf.w, acc[r][3]);
      }
    }
  }

  const int ow = w0 + ow_local;
  if (ow < W) {
    float4* out_vec = reinterpret_cast<float4*>(output) + batch_base;
    #pragma unroll
    for (int r = 0; r < OH; ++r) {
      const int oh = h0 + oh_base + r;
      if (oh < H) {
        out_vec[(static_cast<int64_t>(oh) * W + ow) * c_vecs + c_vec] =
            make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
      }
    }
  }
}

// FFI boundary handlers (J-FFI-BOUNDARY: validate descriptors, bind stream, dispatch kernel).
template <ffi::DataType Dtype>
ffi::Error ValidateDims(
    ffi::Buffer<Dtype> x,
    ffi::Buffer<Dtype> w,
    ffi::Buffer<Dtype> b,
    ffi::ResultBuffer<Dtype> out,
    int& B, int& H, int& W, int& C) {
  auto xd = x.dimensions();
  auto wd = w.dimensions();
  auto bd = b.dimensions();
  auto od = out->dimensions();
  if (xd.size() != 4 || od.size() != 4) {
    return ffi::Error::InvalidArgument("x and out must be rank-4 NHWC tensors.");
  }
  for (int i = 0; i < 4; ++i) {
    if (xd[i] != od[i]) {
      return ffi::Error::InvalidArgument("x and out shapes must match.");
    }
  }
  B = static_cast<int>(xd[0]);
  H = static_cast<int>(xd[1]);
  W = static_cast<int>(xd[2]);
  C = static_cast<int>(xd[3]);
  if ((C % VEC) != 0) {
    return ffi::Error::InvalidArgument("Channel count C must be a multiple of 4.");
  }
  if (wd.size() != 4 || wd[0] != K || wd[1] != K || wd[2] != 1 || wd[3] != C) {
    return ffi::Error::InvalidArgument("kernel must have shape (7, 7, 1, C).");
  }
  if (bd.size() != 1 || bd[0] != C) {
    return ffi::Error::InvalidArgument("bias must have shape (C,).");
  }
  return ffi::Error::Success();
}

ffi::Error DwConv7x7NhwcBf16Handler(
    cudaStream_t stream,
    ffi::Buffer<ffi::BF16> x,
    ffi::Buffer<ffi::BF16> w,
    ffi::Buffer<ffi::BF16> b,
    ffi::ResultBuffer<ffi::BF16> out) {
  int B = 0, H = 0, W = 0, C = 0;
  if (auto err = ValidateDims(x, w, b, out, B, H, W, C); err.failure()) {
    return err;
  }
  if (B == 0 || H == 0 || W == 0 || C == 0) {
    return ffi::Error::Success();
  }
  const int tiles_h = (H + TH - 1) / TH;
  const int tiles_w = (W + TW - 1) / TW;
  const int tiles_c = (C + TC - 1) / TC;
  dim3 grid(tiles_c * tiles_w, tiles_h, B);
  dim3 block(C_THREADS, TW, TH / OH);  // (8, 8, 4) = 256 threads

  dwconv7x7_nhwc_bf16_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.typed_data()),
      reinterpret_cast<const __nv_bfloat16*>(w.typed_data()),
      reinterpret_cast<const __nv_bfloat16*>(b.typed_data()),
      reinterpret_cast<__nv_bfloat16*>(out->typed_data()),
      B, H, W, C, tiles_w, tiles_h, tiles_c);

  cudaError_t cuda_err = cudaGetLastError();
  return (cuda_err == cudaSuccess)
      ? ffi::Error::Success()
      : ffi::Error::Internal(cudaGetErrorString(cuda_err));
}

ffi::Error DwConv7x7NhwcF32Handler(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> x,
    ffi::Buffer<ffi::F32> w,
    ffi::Buffer<ffi::F32> b,
    ffi::ResultBuffer<ffi::F32> out) {
  int B = 0, H = 0, W = 0, C = 0;
  if (auto err = ValidateDims(x, w, b, out, B, H, W, C); err.failure()) {
    return err;
  }
  if (B == 0 || H == 0 || W == 0 || C == 0) {
    return ffi::Error::Success();
  }
  const int tiles_h = (H + TH - 1) / TH;
  const int tiles_w = (W + TW - 1) / TW;
  const int tiles_c = (C + TC - 1) / TC;
  dim3 grid(tiles_c * tiles_w, tiles_h, B);
  dim3 block(C_THREADS, TW, TH / OH);

  dwconv7x7_nhwc_f32_kernel<<<grid, block, 0, stream>>>(
      x.typed_data(),
      w.typed_data(),
      b.typed_data(),
      out->typed_data(),
      B, H, W, C, tiles_w, tiles_h, tiles_c);

  cudaError_t cuda_err = cudaGetLastError();
  return (cuda_err == cudaSuccess)
      ? ffi::Error::Success()
      : ffi::Error::Internal(cudaGetErrorString(cuda_err));
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    DwConv7x7NhwcBf16, DwConv7x7NhwcBf16Handler,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Arg<ffi::Buffer<ffi::BF16>>()
        .Ret<ffi::Buffer<ffi::BF16>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    DwConv7x7NhwcF32, DwConv7x7NhwcF32Handler,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>());
