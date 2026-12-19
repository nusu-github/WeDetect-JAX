// Pure C++20 image I/O (libjpeg + libpng), PIL-compatible Bilinear/Bicubic resize,
// letterbox & Qwen3-VL smart_resize/patchify/M-RoPE, .npy loader, and unshifted NMS.
// Zero Python, OpenCV, Torch, or TensorFlow dependencies.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <jpeglib.h>
#include <png.h>

namespace wedetect_cpp {

// --------------------------------------------------------------------------- //
//  IEEE-754 Float32 <-> Float16 / BFloat16 Conversions                        //
// --------------------------------------------------------------------------- //

inline uint16_t f32_to_bf16_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(uint32_t));
  if ((u & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<uint16_t>((u >> 16) | 0x0040U);  // quiet NaN
  }
  uint32_t rounding_bias = 0x00007fffU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
}

inline uint16_t f32_to_f16_bits(float v) {
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(uint32_t));
  uint32_t sign = (f >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xffU) - 127 + 15;
  uint32_t mant = f & 0x007fffffU;

  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000U;
    int32_t shift = 14 - exp;
    uint32_t half_way = 1U << (shift - 1);
    uint32_t mask = (1U << shift) - 1U;
    uint32_t frac = mant & mask;
    uint32_t res = mant >> shift;
    if (frac > half_way || (frac == half_way && (res & 1U))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  if (exp >= 31) {
    if ((f & 0x7fffffffU) > 0x7f800000U) {
      return static_cast<uint16_t>(sign | 0x7e00U);  // NaN
    }
    return static_cast<uint16_t>(sign | 0x7c00U);    // Inf
  }
  uint32_t frac = mant & 0x1fffU;
  uint32_t res = mant >> 13;
  if (frac > 0x1000U || (frac == 0x1000U && (res & 1U))) {
    ++res;
    if (res == 0x0400U) {
      res = 0;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00U);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | res);
}

inline float f16_bits_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  uint32_t exp = (h >> 10) & 0x1fU;
  uint32_t mant = h & 0x03ffU;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400U) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffU;
      u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7f800000U | (mant << 13);
  } else {
    u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(float));
  return out;
}

// --------------------------------------------------------------------------- //
//  Image Loading (JPEG + PNG with RGBA -> White Composite)                    //
// --------------------------------------------------------------------------- //

struct RgbImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // H * W * 3
};

struct JpegErrorMgr {
  jpeg_error_mgr pub;
  std::jmp_buf setjmp_buffer;
  char last_msg[JMSG_LENGTH_MAX];
};

inline void jpeg_custom_error_exit(j_common_ptr cinfo) {
  auto* myerr = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, myerr->last_msg);
  std::longjmp(myerr->setjmp_buffer, 1);
}

inline RgbImage load_jpeg_rgb(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("Failed to open JPEG: " + path);

  jpeg_decompress_struct cinfo{};
  JpegErrorMgr jerr{};
  jerr.last_msg[0] = '\0';
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = jpeg_custom_error_exit;

  // Plain raw buffer pointer declared volatile before setjmp per [csetjmp.syn].
  uint8_t* volatile raw_rgb = nullptr;
  int out_w = 0;
  int out_h = 0;

  if (setjmp(jerr.setjmp_buffer)) {
    std::string detail(jerr.last_msg);
    std::free(raw_rgb);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    throw std::runtime_error("libjpeg error decoding '" + path + "': " + detail);
  }

  jpeg_create_decompress(&cinfo);
  jpeg_stdio_src(&cinfo, fp);
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    throw std::runtime_error("Invalid JPEG header: " + path);
  }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);

  out_w = static_cast<int>(cinfo.output_width);
  out_h = static_cast<int>(cinfo.output_height);
  if (out_w <= 0 || out_h <= 0 || cinfo.output_width > 65535u || cinfo.output_height > 65535u) {
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    throw std::runtime_error("Unsupported JPEG dimensions in: " + path);
  }
  const size_t row_stride = static_cast<size_t>(out_w) * 3;
  const size_t total_bytes = static_cast<size_t>(out_h) * row_stride;
  if (total_bytes > 0) {
    raw_rgb = static_cast<uint8_t*>(std::malloc(total_bytes));
    if (!raw_rgb) {
      jpeg_destroy_decompress(&cinfo);
      std::fclose(fp);
      throw std::runtime_error("Out of memory decoding JPEG: " + path);
    }
  }

  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row_ptr = raw_rgb + static_cast<size_t>(cinfo.output_scanline) * row_stride;
    jpeg_read_scanlines(&cinfo, &row_ptr, 1);
  }

  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  std::fclose(fp);

  RgbImage img;
  img.width = out_w;
  img.height = out_h;
  if (raw_rgb && total_bytes > 0) {
    img.rgb.assign(raw_rgb, raw_rgb + total_bytes);
  }
  std::free(raw_rgb);
  return img;
}

inline RgbImage load_png_rgb(const std::string& path, uint8_t bg_value = 255) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("Failed to open PNG: " + path);

  uint8_t sig[8];
  if (std::fread(sig, 1, 8, fp) != 8 || png_sig_cmp(sig, 0, 8) != 0) {
    std::fclose(fp);
    throw std::runtime_error("Invalid PNG signature: " + path);
  }

  png_structp png_ptr = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png_ptr) {
    std::fclose(fp);
    throw std::runtime_error("png_create_read_struct failed");
  }
  png_infop info_ptr = png_create_info_struct(png_ptr);
  if (!info_ptr) {
    png_destroy_read_struct(&png_ptr, nullptr, nullptr);
    std::fclose(fp);
    throw std::runtime_error("png_create_info_struct failed");
  }

  // Keep only volatile POD pointers across setjmp/longjmp ([csetjmp.syn] UB-free cleanup).
  uint8_t* volatile rgba_raw = nullptr;
  png_bytep* volatile row_ptrs_raw = nullptr;
  int width = 0;
  int height = 0;

  if (setjmp(png_jmpbuf(png_ptr))) {
    std::free(row_ptrs_raw);
    std::free(rgba_raw);
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    std::fclose(fp);
    throw std::runtime_error("libpng error while decoding: " + path);
  }

  png_init_io(png_ptr, fp);
  png_set_sig_bytes(png_ptr, 8);
  png_read_info(png_ptr, info_ptr);

  const png_uint_32 raw_w = png_get_image_width(png_ptr, info_ptr);
  const png_uint_32 raw_h = png_get_image_height(png_ptr, info_ptr);
  if (raw_w == 0 || raw_h == 0 || raw_w > 65535u || raw_h > 65535u) {
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    std::fclose(fp);
    throw std::runtime_error("Unsupported PNG dimensions in: " + path);
  }
  width = static_cast<int>(raw_w);
  height = static_cast<int>(raw_h);
  png_byte color_type = png_get_color_type(png_ptr, info_ptr);
  png_byte bit_depth = png_get_bit_depth(png_ptr, info_ptr);

  if (bit_depth == 16) png_set_strip_16(png_ptr);
  if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png_ptr);
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png_ptr);
  if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png_ptr);
  if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
    png_set_gray_to_rgb(png_ptr);
  }
  png_set_filler(png_ptr, 0xFF, PNG_FILLER_AFTER);
  png_read_update_info(png_ptr, info_ptr);

  const size_t rgba_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 4;
  rgba_raw = static_cast<uint8_t*>(std::malloc(std::max<size_t>(rgba_bytes, 1)));
  row_ptrs_raw = static_cast<png_bytep*>(
      std::malloc(std::max<size_t>(static_cast<size_t>(height), 1) * sizeof(png_bytep)));
  if (!rgba_raw || !row_ptrs_raw) {
    std::free(row_ptrs_raw);
    std::free(rgba_raw);
    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    std::fclose(fp);
    throw std::runtime_error("Out of memory decoding PNG: " + path);
  }
  for (int y = 0; y < height; ++y) {
    row_ptrs_raw[static_cast<size_t>(y)] =
        rgba_raw + static_cast<size_t>(y) * static_cast<size_t>(width) * 4;
  }
  png_read_image(png_ptr, row_ptrs_raw);
  std::free(row_ptrs_raw);
  row_ptrs_raw = nullptr;
  png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
  std::fclose(fp);

  RgbImage img;
  img.width = width;
  img.height = height;
  img.rgb.resize(static_cast<size_t>(height) * static_cast<size_t>(width) * 3);
  const size_t n_px = static_cast<size_t>(height) * static_cast<size_t>(width);
  for (size_t i = 0; i < n_px; ++i) {
    uint32_t r = rgba_raw[i * 4 + 0];
    uint32_t g = rgba_raw[i * 4 + 1];
    uint32_t b = rgba_raw[i * 4 + 2];
    uint32_t a = rgba_raw[i * 4 + 3];
    if (a == 255) {
      img.rgb[i * 3 + 0] = static_cast<uint8_t>(r);
      img.rgb[i * 3 + 1] = static_cast<uint8_t>(g);
      img.rgb[i * 3 + 2] = static_cast<uint8_t>(b);
    } else {
      // Alpha-composite onto background (white 255 matching Python _to_rgb_pil).
      img.rgb[i * 3 + 0] = static_cast<uint8_t>((r * a + bg_value * (255U - a) + 127U) / 255U);
      img.rgb[i * 3 + 1] = static_cast<uint8_t>((g * a + bg_value * (255U - a) + 127U) / 255U);
      img.rgb[i * 3 + 2] = static_cast<uint8_t>((b * a + bg_value * (255U - a) + 127U) / 255U);
    }
  }
  std::free(rgba_raw);
  return img;
}

inline RgbImage load_image_rgb(const std::string& path, uint8_t rgba_bg = 255) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("Image file not found: " + path);
  uint8_t magic[8]{};
  size_t n = std::fread(magic, 1, 8, fp);
  std::fclose(fp);
  if (n >= 2 && magic[0] == 0xFF && magic[1] == 0xD8) {
    return load_jpeg_rgb(path);
  }
  if (n >= 8 && png_sig_cmp(magic, 0, 8) == 0) {
    return load_png_rgb(path, rgba_bg);
  }
  throw std::runtime_error("Unsupported image format (expected JPEG or PNG): " + path);
}

// --------------------------------------------------------------------------- //
//  PIL-Compatible Separable Anti-Aliased Bilinear & Bicubic Resizers          //
// --------------------------------------------------------------------------- //

enum class ResampleMode { kBilinear, kBicubic };

inline double resample_kernel(double x, ResampleMode mode) {
  x = std::fabs(x);
  if (mode == ResampleMode::kBilinear) {
    return (x < 1.0) ? (1.0 - x) : 0.0;
  }
  // PIL Catmull-Rom Bicubic (a = -0.5)
  constexpr double a = -0.5;
  if (x < 1.0) {
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  }
  if (x < 2.0) {
    return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  }
  return 0.0;
}

struct TapSpan {
  int first = 0;
  std::vector<float> weights;
};

inline std::vector<TapSpan> build_axis_taps(int in_size, int out_size, ResampleMode mode) {
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double filter_scale = std::max(1.0, scale);
  const double support = ((mode == ResampleMode::kBilinear) ? 1.0 : 2.0) * filter_scale;

  std::vector<TapSpan> spans(static_cast<size_t>(out_size));
  for (int o = 0; o < out_size; ++o) {
    const double center = (static_cast<double>(o) + 0.5) * scale - 0.5;
    int xmin = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
    int xmax = std::min(in_size - 1, static_cast<int>(std::floor(center + support + 0.5)));
    TapSpan sp;
    sp.first = xmin;
    sp.weights.resize(static_cast<size_t>(xmax - xmin + 1));
    double wsum = 0.0;
    for (int x = xmin; x <= xmax; ++x) {
      double w = resample_kernel((static_cast<double>(x) - center) / filter_scale, mode);
      sp.weights[static_cast<size_t>(x - xmin)] = static_cast<float>(w);
      wsum += w;
    }
    if (wsum != 0.0) {
      const float inv = static_cast<float>(1.0 / wsum);
      for (float& w : sp.weights) w *= inv;
    }
    spans[static_cast<size_t>(o)] = std::move(sp);
  }
  return spans;
}

inline RgbImage resize_rgb(const RgbImage& src, int out_w, int out_h, ResampleMode mode) {
  if (src.width == out_w && src.height == out_h) return src;
  const auto x_taps = build_axis_taps(src.width, out_w, mode);
  const auto y_taps = build_axis_taps(src.height, out_h, mode);

  // Horizontal pass -> float intermediate (src.height x out_w x 3)
  std::vector<float> horiz(static_cast<size_t>(src.height) * static_cast<size_t>(out_w) * 3);
#pragma omp parallel for schedule(static) num_threads(4) \
    if (static_cast<int64_t>(src.height) * static_cast<int64_t>(out_w) >= 262144)
  for (int y = 0; y < src.height; ++y) {
    const uint8_t* srow = src.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(src.width) * 3;
    float* drow = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3;
    for (int ox = 0; ox < out_w; ++ox) {
      const auto& sp = x_taps[static_cast<size_t>(ox)];
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (size_t k = 0; k < sp.weights.size(); ++k) {
        const float w = sp.weights[k];
        const uint8_t* px = srow + static_cast<size_t>(sp.first + static_cast<int>(k)) * 3;
        r += w * static_cast<float>(px[0]);
        g += w * static_cast<float>(px[1]);
        b += w * static_cast<float>(px[2]);
      }
      drow[ox * 3 + 0] = r;
      drow[ox * 3 + 1] = g;
      drow[ox * 3 + 2] = b;
    }
  }

  // Vertical pass -> uint8 RGB (out_h x out_w x 3)
  RgbImage dst;
  dst.width = out_w;
  dst.height = out_h;
  dst.rgb.resize(static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3);
#pragma omp parallel for schedule(static) num_threads(4) \
    if (static_cast<int64_t>(out_h) * static_cast<int64_t>(out_w) >= 262144)
  for (int oy = 0; oy < out_h; ++oy) {
    const auto& sp = y_taps[static_cast<size_t>(oy)];
    uint8_t* drow = dst.rgb.data() + static_cast<size_t>(oy) * static_cast<size_t>(out_w) * 3;
    for (int ox = 0; ox < out_w; ++ox) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (size_t k = 0; k < sp.weights.size(); ++k) {
        const float w = sp.weights[k];
        const float* px = horiz.data() +
                          (static_cast<size_t>(sp.first + static_cast<int>(k)) *
                               static_cast<size_t>(out_w) +
                           static_cast<size_t>(ox)) *
                              3;
        r += w * px[0];
        g += w * px[1];
        b += w * px[2];
      }
      auto clamp_u8 = [](float v) -> uint8_t {
        int iv = static_cast<int>(std::floor(v + 0.5f));
        return static_cast<uint8_t>(std::clamp(iv, 0, 255));
      };
      drow[ox * 3 + 0] = clamp_u8(r);
      drow[ox * 3 + 1] = clamp_u8(g);
      drow[ox * 3 + 2] = clamp_u8(b);
    }
  }
  return dst;
}

// --------------------------------------------------------------------------- //
//  Detector Letterbox & Rescale (Matches postprocess.py)                      //
// --------------------------------------------------------------------------- //

struct LetterboxResult {
  std::vector<float> nhwc_f32;  // 1 * target_h * target_w * 3 in [0, 1]
  float ratio = 1.0f;
  float pad_left = 0.0f;
  float pad_top = 0.0f;
  int ori_w = 0;
  int ori_h = 0;
};

inline LetterboxResult letterbox_image(
    const RgbImage& src, int target_h, int target_w, uint8_t pad_val = 114) {
  LetterboxResult res;
  res.ori_w = src.width;
  res.ori_h = src.height;
  res.ratio = std::min(
      static_cast<float>(target_h) / static_cast<float>(src.height),
      static_cast<float>(target_w) / static_cast<float>(src.width));
  const int new_w = std::clamp(
      static_cast<int>(std::lround(static_cast<double>(src.width) * res.ratio)), 1, target_w);
  const int new_h = std::clamp(
      static_cast<int>(std::lround(static_cast<double>(src.height) * res.ratio)), 1, target_h);
  const int dw = target_w - new_w;
  const int dh = target_h - new_h;
  const int left = dw / 2;
  const int top = dh / 2;
  res.pad_left = static_cast<float>(left);
  res.pad_top = static_cast<float>(top);

  RgbImage resized = resize_rgb(src, new_w, new_h, ResampleMode::kBilinear);

  const float fill = static_cast<float>(pad_val) / 255.0f;
  res.nhwc_f32.assign(static_cast<size_t>(target_h) * static_cast<size_t>(target_w) * 3, fill);
  constexpr float inv255 = 1.0f / 255.0f;
  for (int y = 0; y < new_h; ++y) {
    const uint8_t* srow = resized.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(new_w) * 3;
    float* drow = res.nhwc_f32.data() +
                  (static_cast<size_t>(top + y) * static_cast<size_t>(target_w) +
                   static_cast<size_t>(left)) *
                      3;
    for (int x = 0; x < new_w * 3; ++x) {
      drow[x] = static_cast<float>(srow[x]) * inv255;
    }
  }
  return res;
}

inline void rescale_bboxes_inplace(
    std::vector<float>& boxes_xyxy,
    float ratio,
    float pad_left,
    float pad_top,
    int ori_w,
    int ori_h) {
  const float inv_r = 1.0f / ratio;
  const float max_w = static_cast<float>(ori_w);
  const float max_h = static_cast<float>(ori_h);
  const size_t n = boxes_xyxy.size() / 4;
  for (size_t i = 0; i < n; ++i) {
    boxes_xyxy[i * 4 + 0] = std::clamp((boxes_xyxy[i * 4 + 0] - pad_left) * inv_r, 0.0f, max_w);
    boxes_xyxy[i * 4 + 1] = std::clamp((boxes_xyxy[i * 4 + 1] - pad_top) * inv_r, 0.0f, max_h);
    boxes_xyxy[i * 4 + 2] = std::clamp((boxes_xyxy[i * 4 + 2] - pad_left) * inv_r, 0.0f, max_w);
    boxes_xyxy[i * 4 + 3] = std::clamp((boxes_xyxy[i * 4 + 3] - pad_top) * inv_r, 0.0f, max_h);
  }
}

// --------------------------------------------------------------------------- //
//  Unshifted Class-Aware NMS (Matches Fixed host_batched_nms)                 //
// --------------------------------------------------------------------------- //

struct NmsDetections {
  std::vector<float> bboxes;   // M * 4
  std::vector<float> scores;   // M
  std::vector<int32_t> labels; // M
};

inline NmsDetections host_batched_nms_cpp(
    const float* boxes_xyxy,  // (N, 4)
    const float* scores,      // (N, K)
    int num_anchors,
    int num_classes,
    float score_thr = 0.05f,
    float iou_thr = 0.7f,
    int pre_nms_topk = 30000,
    int max_dets = 300) {
  struct Cand {
    float score;
    int anchor;
    int cls;
  };
  const size_t total_elems = static_cast<size_t>(num_anchors) * static_cast<size_t>(num_classes);
  float eff_thr = score_thr;
  // Exact IEEE-754 radix-2048 histogram lower bound over positive float32 bit patterns:
  // monotonic across the full 1e-38..3e38 dynamic range, shrinking 2.15M Uni anchors -> ~30k
  // in ~0.8 ms without dropping a single element from the true top pre_nms_topk.
  if (total_elems > static_cast<size_t>(pre_nms_topk) * 4 && score_thr >= 0.0f) {
    constexpr int kBins = 2048;  // top 11 bits of non-negative IEEE-754 float32 (bits >> 20)
    std::array<int, kBins> hist{};
    for (size_t idx = 0; idx < total_elems; ++idx) {
      float s = scores[idx];
      if (s > score_thr) {
        uint32_t bits = 0;
        std::memcpy(&bits, &s, sizeof(bits));
        uint32_t b = bits >> 20;
        if (b < static_cast<uint32_t>(kBins)) ++hist[b];
      }
    }
    int accum = 0;
    int cut_bin = 0;
    for (int b = kBins - 1; b >= 0; --b) {
      accum += hist[static_cast<size_t>(b)];
      if (accum >= pre_nms_topk) {
        cut_bin = b;
        break;
      }
    }
    if (cut_bin > 0) {
      uint32_t low_bits = static_cast<uint32_t>(cut_bin) << 20;
      float bin_low = 0.0f;
      std::memcpy(&bin_low, &low_bits, sizeof(bin_low));
      if (bin_low > eff_thr) eff_thr = std::nextafter(bin_low, 0.0f);
    }
  }

  std::vector<Cand> cands;
  cands.reserve(static_cast<size_t>(std::min<size_t>(total_elems, static_cast<size_t>(pre_nms_topk) * 2)));
  for (int i = 0; i < num_anchors; ++i) {
    const float* srow = scores + static_cast<size_t>(i) * static_cast<size_t>(num_classes);
    for (int c = 0; c < num_classes; ++c) {
      if (srow[c] > eff_thr) {
        cands.push_back(Cand{srow[c], i, c});
      }
    }
  }
  NmsDetections out;
  if (cands.empty()) return out;

  if (static_cast<int>(cands.size()) > pre_nms_topk) {
    std::nth_element(
        cands.begin(),
        cands.begin() + pre_nms_topk,
        cands.end(),
        [](const Cand& a, const Cand& b) { return a.score > b.score; });
    cands.resize(static_cast<size_t>(pre_nms_topk));
  }
  std::stable_sort(
      cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

  std::vector<uint8_t> suppressed(cands.size(), 0);
  for (size_t i = 0; i < cands.size(); ++i) {
    if (suppressed[i]) continue;
    const Cand& ci = cands[i];
    const float* bi = boxes_xyxy + static_cast<size_t>(ci.anchor) * 4;
    out.bboxes.insert(out.bboxes.end(), {bi[0], bi[1], bi[2], bi[3]});
    out.scores.push_back(ci.score);
    out.labels.push_back(ci.cls);
    if (static_cast<int>(out.scores.size()) >= max_dets) break;

    const float area_i = std::max(0.0f, bi[2] - bi[0]) * std::max(0.0f, bi[3] - bi[1]);
    for (size_t j = i + 1; j < cands.size(); ++j) {
      if (suppressed[j] || cands[j].cls != ci.cls) continue;
      const float* bj = boxes_xyxy + static_cast<size_t>(cands[j].anchor) * 4;
      const float xx1 = std::max(bi[0], bj[0]);
      const float yy1 = std::max(bi[1], bj[1]);
      const float xx2 = std::min(bi[2], bj[2]);
      const float yy2 = std::min(bi[3], bj[3]);
      const float w = std::max(0.0f, xx2 - xx1);
      const float h = std::max(0.0f, yy2 - yy1);
      const float inter = w * h;
      if (inter <= 0.0f) continue;
      const float area_j = std::max(0.0f, bj[2] - bj[0]) * std::max(0.0f, bj[3] - bj[1]);
      const float iou = inter / std::max(area_i + area_j - inter, 1e-6f);
      if (iou > iou_thr) suppressed[j] = 1;
    }
  }
  return out;
}

// --------------------------------------------------------------------------- //
//  Qwen3-VL / WeDetect-Ref Vision Preprocessing & 3D M-RoPE                   //
// --------------------------------------------------------------------------- //

inline std::pair<int, int> smart_resize_cpp(
    int height,
    int width,
    int factor = 32,
    int64_t min_pixels = 900LL * 32 * 32,
    int64_t max_pixels = 1600LL * 32 * 32) {
  auto round_by = [](double v, int f) -> int {
    return static_cast<int>(std::nearbyint(v / static_cast<double>(f))) * f;
  };
  int h_bar = std::max(factor, round_by(static_cast<double>(height), factor));
  int w_bar = std::max(factor, round_by(static_cast<double>(width), factor));
  int64_t prod = static_cast<int64_t>(h_bar) * static_cast<int64_t>(w_bar);
  if (prod > max_pixels) {
    double beta = std::sqrt((static_cast<double>(height) * width) / static_cast<double>(max_pixels));
    h_bar = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
  } else if (prod < min_pixels) {
    double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
    h_bar = static_cast<int>(std::ceil(height * beta / factor)) * factor;
    w_bar = static_cast<int>(std::ceil(width * beta / factor)) * factor;
  }
  return {h_bar, w_bar};
}

// Patchify resized RGB (h_bar, w_bar, 3) -> (grid_h * grid_w, 1536) float32
// matching patchify_image_np: (gh//2, gw//2, 2, 2, 3, T=2, 16, 16).
inline std::vector<float> patchify_image_cpp(
    const RgbImage& resized, int patch_size = 16, int merge_size = 2, int temporal_patch_size = 2) {
  const int h_bar = resized.height;
  const int w_bar = resized.width;
  const int grid_h = h_bar / patch_size;
  const int grid_w = w_bar / patch_size;
  const int dim = 3 * temporal_patch_size * patch_size * patch_size;  // 1536
  std::vector<float> out(static_cast<size_t>(grid_h * grid_w) * static_cast<size_t>(dim));

  size_t patch_idx = 0;
  for (int bh = 0; bh < grid_h / merge_size; ++bh) {
    for (int bw = 0; bw < grid_w / merge_size; ++bw) {
      for (int mh = 0; mh < merge_size; ++mh) {
        for (int mw = 0; mw < merge_size; ++mw) {
          const int gh = bh * merge_size + mh;
          const int gw = bw * merge_size + mw;
          float* dst = out.data() + patch_idx * static_cast<size_t>(dim);
          size_t off = 0;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < temporal_patch_size; ++t) {
              (void)t;
              for (int py = 0; py < patch_size; ++py) {
                const int y = gh * patch_size + py;
                const uint8_t* row =
                    resized.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w_bar) * 3;
                for (int px = 0; px < patch_size; ++px) {
                  const int x = gw * patch_size + px;
                  const float v = static_cast<float>(row[x * 3 + c]);
                  dst[off++] = (v * (1.0f / 255.0f) - 0.5f) / 0.5f;
                }
              }
            }
          }
          ++patch_idx;
        }
      }
    }
  }
  return out;
}

struct VisionGridTables {
  std::vector<int32_t> interp_indices;  // (N_patches, 4)
  std::vector<float> interp_weights;    // (N_patches, 4)
  std::vector<int32_t> vision_pos_ids;  // (N_patches, 2)
};

inline VisionGridTables precompute_vision_grid_cpp(
    int grid_h, int grid_w, int num_position_embeddings = 2304, int merge = 2) {
  const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(num_position_embeddings))));
  const int n_patches = grid_h * grid_w;
  const int blocks_w = grid_w / merge;

  VisionGridTables tab;
  tab.interp_indices.resize(static_cast<size_t>(n_patches) * 4);
  tab.interp_weights.resize(static_cast<size_t>(n_patches) * 4);
  tab.vision_pos_ids.resize(static_cast<size_t>(n_patches) * 2);

  auto axis_taps = [side](int idx, int size, int t_out[2], float w_out[2]) {
    const float src = static_cast<float>(idx) * static_cast<float>(side - 1) /
                      static_cast<float>(std::max(size - 1, 1));
    const float fl = std::floor(src);
    const int base = static_cast<int>(fl);
    for (int k = 0; k < 2; ++k) {
      t_out[k] = std::clamp(base + k, 0, side - 1);
      float dist = std::fabs(src - fl - static_cast<float>(k));
      w_out[k] = std::max(0.0f, 1.0f - dist);
    }
  };

  for (int within = 0; within < n_patches; ++within) {
    const int in_col = within % merge;
    const int in_row = (within / merge) % merge;
    const int block_col = (within / (merge * merge)) % blocks_w;
    const int block_row = within / (merge * merge * blocks_w);
    const int row = block_row * merge + in_row;
    const int col = block_col * merge + in_col;

    tab.vision_pos_ids[static_cast<size_t>(within) * 2 + 0] = row;
    tab.vision_pos_ids[static_cast<size_t>(within) * 2 + 1] = col;

    int ht[2], wt[2];
    float hw[2], ww[2];
    axis_taps(row, grid_h, ht, hw);
    axis_taps(col, grid_w, wt, ww);
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 2; ++c) {
        tab.interp_indices[static_cast<size_t>(within) * 4 + static_cast<size_t>(r * 2 + c)] =
            ht[r] * side + wt[c];
        tab.interp_weights[static_cast<size_t>(within) * 4 + static_cast<size_t>(r * 2 + c)] =
            hw[r] * ww[c];
      }
    }
  }
  return tab;
}

// Compute Qwen3-VL 3D M-RoPE position_ids of shape (3, 1, S_pad) for a single image + right padding.
inline std::vector<int32_t> compute_mrope_position_ids_cpp(
    const int32_t* input_ids,
    int valid_seq_len,
    int seq_pad,
    int grid_h,
    int grid_w,
    int32_t image_token_id = 151655,
    int spatial_merge_size = 2) {
  std::vector<int32_t> pos(3 * static_cast<size_t>(seq_pad), 0);
  const int llm_h = grid_h / spatial_merge_size;
  const int llm_w = grid_w / spatial_merge_size;
  const int expected_img_toks = llm_h * llm_w;

  int current_pos = 0;
  int i = 0;
  while (i < valid_seq_len) {
    if (input_ids[i] == image_token_id) {
      int j = i;
      while (j < valid_seq_len && input_ids[j] == image_token_id) ++j;
      if (j - i != expected_img_toks) {
        throw std::runtime_error(
            "Image token count mismatch in M-RoPE: got " + std::to_string(j - i) +
            ", expected " + std::to_string(expected_img_toks));
      }
      int idx = i;
      for (int h = 0; h < llm_h; ++h) {
        for (int w = 0; w < llm_w; ++w) {
          pos[0 * static_cast<size_t>(seq_pad) + static_cast<size_t>(idx)] = current_pos;
          pos[1 * static_cast<size_t>(seq_pad) + static_cast<size_t>(idx)] = current_pos + h;
          pos[2 * static_cast<size_t>(seq_pad) + static_cast<size_t>(idx)] = current_pos + w;
          ++idx;
        }
      }
      current_pos += std::max(llm_h, llm_w);
      i = j;
    } else {
      pos[0 * static_cast<size_t>(seq_pad) + static_cast<size_t>(i)] = current_pos;
      pos[1 * static_cast<size_t>(seq_pad) + static_cast<size_t>(i)] = current_pos;
      pos[2 * static_cast<size_t>(seq_pad) + static_cast<size_t>(i)] = current_pos;
      ++current_pos;
      ++i;
    }
  }
  return pos;
}

// --------------------------------------------------------------------------- //
//  Minimal NumPy .npy Float32 2D Matrix Loader (for prompt_free*.npy)         //
// --------------------------------------------------------------------------- //

inline std::pair<std::vector<float>, std::pair<int, int>> load_npy_f32_2d(
    const std::string& path, bool l2_normalize_rows = true) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Failed to open .npy file: " + path);

  char magic[6]{};
  ifs.read(magic, 6);
  if (!ifs || ifs.gcount() != 6 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("Invalid .npy magic header: " + path);
  }
  uint8_t major = 0, minor = 0;
  ifs.read(reinterpret_cast<char*>(&major), 1);
  ifs.read(reinterpret_cast<char*>(&minor), 1);
  if (!ifs) throw std::runtime_error("Truncated .npy version header: " + path);
  uint32_t hdr_len = 0;
  if (major == 1) {
    uint16_t h16 = 0;
    ifs.read(reinterpret_cast<char*>(&h16), 2);
    hdr_len = h16;
  } else {
    ifs.read(reinterpret_cast<char*>(&hdr_len), 4);
  }
  if (!ifs || hdr_len > (1u << 20)) {
    throw std::runtime_error("Invalid or oversized .npy header: " + path);
  }
  std::string hdr(hdr_len, '\0');
  if (hdr_len > 0) ifs.read(hdr.data(), hdr_len);
  if (!ifs) throw std::runtime_error("Truncated .npy header: " + path);

  if (hdr.find("<f4") == std::string::npos && hdr.find("float32") == std::string::npos) {
    throw std::runtime_error("Expected little-endian float32 (<f4) .npy file: " + path);
  }
  if (hdr.find("'fortran_order': True") != std::string::npos ||
      hdr.find("\"fortran_order\": true") != std::string::npos) {
    throw std::runtime_error("Fortran-order .npy files are not supported: " + path);
  }
  auto sp = hdr.find("'shape'");
  if (sp == std::string::npos) sp = hdr.find("\"shape\"");
  auto lp = (sp == std::string::npos) ? std::string::npos : hdr.find('(', sp);
  auto rp = (lp == std::string::npos) ? std::string::npos : hdr.find(')', lp);
  if (sp == std::string::npos || lp == std::string::npos || rp == std::string::npos) {
    throw std::runtime_error("Failed to parse .npy shape header: " + path);
  }
  std::string shape_sub = hdr.substr(lp + 1, rp - lp - 1);
  auto comma = shape_sub.find(',');
  if (comma == std::string::npos) {
    throw std::runtime_error("Expected 2D .npy shape: " + path);
  }
  int rows = std::stoi(shape_sub.substr(0, comma));
  int cols = std::stoi(shape_sub.substr(comma + 1));
  if (rows <= 0 || cols <= 0) {
    throw std::runtime_error("Invalid non-positive 2D .npy shape: " + path);
  }

  std::vector<float> data(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!ifs) throw std::runtime_error("Truncated .npy payload: " + path);

  if (l2_normalize_rows) {
    for (int r = 0; r < rows; ++r) {
      float* row = data.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
      double ss = 0.0;
      for (int c = 0; c < cols; ++c) ss += static_cast<double>(row[c]) * row[c];
      const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-12));
      for (int c = 0; c < cols; ++c) row[c] *= inv;
    }
  }
  return {std::move(data), {rows, cols}};
}

}  // namespace wedetect_cpp
