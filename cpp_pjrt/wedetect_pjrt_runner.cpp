// Zero-Python Direct PJRT C API GPU engine for WeDetect, WeDetect-Anything, & WeDetect-Ref.
//
// Engineering contract (J-FFI-BOUNDARY):
//   - Zero Python, PyTorch, TensorFlow, or HuggingFace build/runtime dependencies.
//   - All neural network compute runs inside exported StableHLO (.vhlo) or AOT (.pjrt) graphs.
//   - Every Safetensors offset, tensor shape, dtype, and host buffer byte length is strictly
//     validated with overflow-safe arithmetic before crossing the PJRT C API boundary.
//   - Supports both single-manifest benchmarking and true end-to-end zero-Python pipelines:
//       * `--pipeline ref`      (Image JPEG/PNG -> WeDetect-Uni -> NMS -> BPE/M-RoPE -> WeDetect-Ref)
//       * `--pipeline wedetect` (Prompts Unigram -> Text Tower -> Image -> Vision Tower -> NMS)
//       * `--pipeline anything` (Image -> WeDetect-Uni -> NMS + 4,585-class .npy cosine match)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "image_io.hpp"
#include "tokenizers.hpp"
#include "xla/pjrt/c/pjrt_c_api.h"

namespace {

namespace fs = std::filesystem;
using namespace wedetect_cpp;

void check_pjrt(const PJRT_Api* api, PJRT_Error* err, const char* where) {
  if (!err) return;
  PJRT_Error_Message_Args msg_args{};
  msg_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  msg_args.error = err;
  api->PJRT_Error_Message(&msg_args);
  std::string msg(msg_args.message, msg_args.message_size);

  PJRT_Error_Destroy_Args destroy_args{};
  destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy_args.error = err;
  api->PJRT_Error_Destroy(&destroy_args);
  throw std::runtime_error(std::string("PJRT error at ") + where + ": " + msg);
}

void await_and_destroy_event(const PJRT_Api* api, PJRT_Event* ev, const char* where) {
  if (!ev) return;
  PJRT_Event_Await_Args await_args{};
  await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  await_args.event = ev;
  PJRT_Error* err = api->PJRT_Event_Await(&await_args);

  PJRT_Event_Destroy_Args destroy_args{};
  destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  destroy_args.event = ev;
  api->PJRT_Event_Destroy(&destroy_args);

  check_pjrt(api, err, where);
}

PJRT_Buffer_Type parse_dtype(const std::string& s) {
  if (s == "F64" || s == "float64") return PJRT_Buffer_Type_F64;
  if (s == "F32" || s == "float32") return PJRT_Buffer_Type_F32;
  if (s == "F16" || s == "float16") return PJRT_Buffer_Type_F16;
  if (s == "BF16" || s == "bfloat16") return PJRT_Buffer_Type_BF16;
  if (s == "I16" || s == "S16" || s == "int16") return PJRT_Buffer_Type_S16;
  if (s == "I32" || s == "S32" || s == "int32") return PJRT_Buffer_Type_S32;
  if (s == "I64" || s == "S64" || s == "int64") return PJRT_Buffer_Type_S64;
  if (s == "U8" || s == "uint8") return PJRT_Buffer_Type_U8;
  if (s == "U16" || s == "uint16") return PJRT_Buffer_Type_U16;
  if (s == "U32" || s == "uint32") return PJRT_Buffer_Type_U32;
  if (s == "U64" || s == "uint64") return PJRT_Buffer_Type_U64;
  if (s == "I8" || s == "S8" || s == "int8") return PJRT_Buffer_Type_S8;
  if (s == "BOOL" || s == "bool" || s == "PRED") return PJRT_Buffer_Type_PRED;
  if (s == "F8_E4M3" || s == "float8_e4m3fn") return PJRT_Buffer_Type_F8E4M3FN;
  if (s == "F8_E5M2" || s == "float8_e5m2") return PJRT_Buffer_Type_F8E5M2;
  if (s == "F8_E8M0" || s == "float8_e8m0fnu") return PJRT_Buffer_Type_F8E8M0FNU;
  if (s == "S4" || s == "I4" || s == "int4") return PJRT_Buffer_Type_S4;
  if (s == "U4" || s == "uint4") return PJRT_Buffer_Type_U4;
  if (s == "F4_E2M1" || s == "float4_e2m1fn") return PJRT_Buffer_Type_F4E2M1FN;
  throw std::runtime_error("Unsupported dtype string: " + s);
}

bool is_subbyte_4bit_dtype(PJRT_Buffer_Type dt) {
  return dt == PJRT_Buffer_Type_S4 || dt == PJRT_Buffer_Type_U4 ||
         dt == PJRT_Buffer_Type_F4E2M1FN;
}

size_t dtype_byte_size(PJRT_Buffer_Type dt) {
  switch (dt) {
    case PJRT_Buffer_Type_F64:
    case PJRT_Buffer_Type_S64:
    case PJRT_Buffer_Type_U64:
      return 8;
    case PJRT_Buffer_Type_F32:
    case PJRT_Buffer_Type_S32:
    case PJRT_Buffer_Type_U32:
      return 4;
    case PJRT_Buffer_Type_F16:
    case PJRT_Buffer_Type_BF16:
    case PJRT_Buffer_Type_S16:
    case PJRT_Buffer_Type_U16:
      return 2;
    case PJRT_Buffer_Type_U8:
    case PJRT_Buffer_Type_S8:
    case PJRT_Buffer_Type_PRED:
    case PJRT_Buffer_Type_F8E4M3FN:
    case PJRT_Buffer_Type_F8E5M2:
    case PJRT_Buffer_Type_F8E8M0FNU:
      return 1;
    default:
      throw std::runtime_error("Unsupported PJRT_Buffer_Type enum in dtype_byte_size");
  }
}

// Overflow-checked byte size calculation (J-FFI-BOUNDARY).
size_t checked_expected_bytes(PJRT_Buffer_Type dt, const std::vector<int64_t>& dims) {
  size_t numel = 1;
  for (int64_t d : dims) {
    if (d < 0) {
      throw std::runtime_error("Negative tensor dimension in manifest/safetensors: " +
                               std::to_string(d));
    }
    size_t ud = static_cast<size_t>(d);
    if (__builtin_mul_overflow(numel, ud, &numel)) {
      throw std::runtime_error("Integer overflow computing tensor element count");
    }
  }
  if (is_subbyte_4bit_dtype(dt)) {
    return (numel + 1) / 2;
  }
  size_t total = 0;
  if (__builtin_mul_overflow(numel, dtype_byte_size(dt), &total)) {
    throw std::runtime_error("Integer overflow computing tensor byte size");
  }
  return total;
}

std::vector<char> read_binary_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Failed to open file: " + path);
  std::streamsize sz = ifs.tellg();
  if (sz < 0) throw std::runtime_error("Failed to stat file size: " + path);
  ifs.seekg(0, std::ios::beg);
  std::vector<char> buf(static_cast<size_t>(sz));
  if (sz > 0 && !ifs.read(buf.data(), sz)) {
    throw std::runtime_error("Failed to read file: " + path);
  }
  return buf;
}

void write_binary_file(const std::string& path, const void* data, size_t nbytes) {
  fs::path p(path);
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) throw std::runtime_error("Failed to open for write: " + path);
  ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
}

std::string resolve_manifest_relpath(const fs::path& base_dir, const std::string& raw) {
  if (raw.empty()) return raw;
  fs::path p(raw);
  if (p.is_absolute()) return p.string();
  return (base_dir / p).lexically_normal().string();
}

std::vector<char> convert_f32_to_dtype_bytes(
    const float* src, size_t count, PJRT_Buffer_Type dst_dtype) {
  if (dst_dtype == PJRT_Buffer_Type_F32) {
    std::vector<char> out(count * sizeof(float));
    std::memcpy(out.data(), src, out.size());
    return out;
  }
  if (dst_dtype == PJRT_Buffer_Type_F16) {
    std::vector<char> out(count * sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(out.data());
#pragma omp parallel for schedule(static) num_threads(4) if (count >= 1000000)
    for (size_t i = 0; i < count; ++i) dst[i] = f32_to_f16_bits(src[i]);
    return out;
  }
  if (dst_dtype == PJRT_Buffer_Type_BF16) {
    std::vector<char> out(count * sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(out.data());
#pragma omp parallel for schedule(static) num_threads(4) if (count >= 1000000)
    for (size_t i = 0; i < count; ++i) dst[i] = f32_to_bf16_bits(src[i]);
    return out;
  }
  throw std::runtime_error("Unsupported float target dtype in convert_f32_to_dtype_bytes");
}

std::vector<float> convert_dtype_bytes_to_f32(
    const std::vector<char>& raw, PJRT_Buffer_Type src_dtype) {
  if (src_dtype == PJRT_Buffer_Type_F32) {
    if (raw.size() % sizeof(float) != 0) throw std::runtime_error("Unaligned F32 output buffer");
    std::vector<float> out(raw.size() / sizeof(float));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (src_dtype == PJRT_Buffer_Type_F16) {
    if (raw.size() % sizeof(uint16_t) != 0) throw std::runtime_error("Unaligned F16 output buffer");
    const size_t n = raw.size() / sizeof(uint16_t);
    const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
    std::vector<float> out(n);
#pragma omp parallel for schedule(static) num_threads(4) if (n >= 1000000)
    for (size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(src[i]);
    return out;
  }
  if (src_dtype == PJRT_Buffer_Type_BF16) {
    if (raw.size() % sizeof(uint16_t) != 0) throw std::runtime_error("Unaligned BF16 output buffer");
    const size_t n = raw.size() / sizeof(uint16_t);
    const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
    std::vector<float> out(n);
#pragma omp parallel for schedule(static) num_threads(4) if (n >= 1000000)
    for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(src[i]);
    return out;
  }
  throw std::runtime_error("Unsupported float source dtype in convert_dtype_bytes_to_f32");
}

template <typename T>
std::vector<char> vec_to_bytes(const std::vector<T>& v) {
  std::vector<char> out(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

bool extract_json_string_field(
    const std::string& line, const std::string& key, std::string& out) {
  auto skip_ws = [&](size_t& p) {
    while (p < line.size() &&
           (line[p] == ' ' || line[p] == '\t' || line[p] == '\r' || line[p] == '\n')) {
      ++p;
    }
  };
  size_t p = 0;
  skip_ws(p);
  if (p >= line.size() || line[p] != '{') return false;
  ++p;

  try {
    while (p < line.size()) {
      skip_ws(p);
      if (p >= line.size() || line[p] == '}') return false;
      if (line[p] == ',') {
        ++p;
        skip_ws(p);
      }
      if (p >= line.size() || line[p] != '"') return false;
      // Full RFC-8259 string decode (including \uXXXX and UTF-16 surrogate pairs).
      std::string parsed_key = parse_json_string(line, p);
      skip_ws(p);
      if (p >= line.size() || line[p] != ':') return false;
      ++p;
      skip_ws(p);
      if (p >= line.size()) return false;

      if (parsed_key == key) {
        if (line[p] != '"') return false;
        out = parse_json_string(line, p);
        return true;
      }

      // Skip arbitrary JSON value (string, nested object/array, or literal/number) properly
      // so quoted keys inside string values can never cause false-positive matches.
      if (line[p] == '"') {
        (void)parse_json_string(line, p);
      } else if (line[p] == '{' || line[p] == '[') {
        int depth = 0;
        while (p < line.size()) {
          if (line[p] == '"') {
            (void)parse_json_string(line, p);
            continue;
          }
          if (line[p] == '{' || line[p] == '[') ++depth;
          else if (line[p] == '}' || line[p] == ']') {
            --depth;
            if (depth == 0) {
              ++p;
              break;
            }
          }
          ++p;
        }
      } else {
        while (p < line.size() && line[p] != ',' && line[p] != '}') ++p;
      }
    }
  } catch (const std::exception&) {
    return false;
  }
  return false;
}

std::vector<std::string> split_csv(const std::string& csv) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= csv.size()) {
    auto pos = csv.find(',', start);
    std::string item = (pos == std::string::npos) ? csv.substr(start) : csv.substr(start, pos - start);
    while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
    while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
    if (!item.empty()) out.push_back(std::move(item));
    if (pos == std::string::npos) break;
    start = pos + 1;
  }
  return out;
}

std::vector<float> parse_float_csv(const std::string& csv) {
  std::vector<float> out;
  for (const auto& s : split_csv(csv)) out.push_back(std::stof(s));
  return out;
}

std::vector<int> parse_int_csv(const std::string& csv) {
  std::vector<int> out;
  for (const auto& s : split_csv(csv)) out.push_back(std::stoi(s));
  return out;
}

std::vector<std::string> load_json_string_array(const std::string& path) {
  std::string txt = read_text_file(path);
  size_t pos = txt.find('[');
  if (pos == std::string::npos) throw std::runtime_error("Expected JSON array in " + path);
  ++pos;
  std::vector<std::string> out;
  while (pos < txt.size()) {
    while (pos < txt.size() &&
           (txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t' ||
            txt[pos] == ',')) {
      ++pos;
    }
    if (pos >= txt.size() || txt[pos] == ']') break;
    out.push_back(parse_json_string(txt, pos));
  }
  return out;
}

// --------------------------------------------------------------------------- //
//  Minimal, Zero-Dependency Safetensors Header Parser with Bounds Checks      //
// --------------------------------------------------------------------------- //

struct SafeTensorEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
};

struct SafeTensorsFile {
  std::string path;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, SafeTensorEntry> entries;

  static SafeTensorsFile open(const std::string& file_path) {
    SafeTensorsFile st;
    st.path = file_path;
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open safetensors: " + file_path);
    const std::streamoff raw_sz = ifs.tellg();
    if (raw_sz < static_cast<std::streamoff>(sizeof(uint64_t))) {
      throw std::runtime_error("Truncated safetensors file (< 8 bytes): " + file_path);
    }
    const auto file_sz = static_cast<uint64_t>(raw_sz);
    ifs.seekg(0, std::ios::beg);

    uint64_t header_len = 0;
    ifs.read(reinterpret_cast<char*>(&header_len), sizeof(uint64_t));
    if (header_len > file_sz - sizeof(uint64_t) || header_len > (128ULL << 20)) {
      throw std::runtime_error("Invalid safetensors header_len in: " + file_path);
    }
    std::string hdr(header_len, '\0');
    if (header_len > 0 && !ifs.read(hdr.data(), static_cast<std::streamsize>(header_len))) {
      throw std::runtime_error("Failed to read safetensors JSON header: " + file_path);
    }
    st.data_offset = 8 + header_len;

    size_t pos = 0;
    auto skip_ws = [&]() {
      while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' ||
                                  hdr[pos] == '\t' || hdr[pos] == ',')) {
        ++pos;
      }
    };
    auto parse_uint = [&]() -> uint64_t {
      skip_ws();
      size_t start = pos;
      while (pos < hdr.size() && (hdr[pos] >= '0' && hdr[pos] <= '9')) ++pos;
      if (start == pos) throw std::runtime_error("Safetensors JSON: expected integer");
      return std::stoull(hdr.substr(start, pos - start));
    };
    auto skip_json_value = [&]() {
      skip_ws();
      if (pos >= hdr.size()) return;
      if (hdr[pos] == '"') {
        (void)parse_json_string(hdr, pos);
      } else if (hdr[pos] == '{' || hdr[pos] == '[') {
        int depth = 0;
        while (pos < hdr.size()) {
          if (hdr[pos] == '"') {
            (void)parse_json_string(hdr, pos);
            continue;
          }
          if (hdr[pos] == '{' || hdr[pos] == '[') ++depth;
          else if (hdr[pos] == '}' || hdr[pos] == ']') {
            if (--depth == 0) {
              ++pos;
              break;
            }
          }
          ++pos;
        }
      } else {
        while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') {
          ++pos;
        }
      }
    };

    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '{') {
      throw std::runtime_error("Safetensors JSON: expected root '{' in: " + file_path);
    }
    ++pos;
    const uint64_t payload_bytes = file_sz - st.data_offset;
    bool closed_root = false;
    while (pos < hdr.size()) {
      skip_ws();
      if (pos >= hdr.size()) break;
      if (hdr[pos] == '}') {
        closed_root = true;
        ++pos;
        break;
      }
      std::string key = parse_json_string(hdr, pos);
      skip_ws();
      if (pos >= hdr.size() || hdr[pos] != ':') {
        throw std::runtime_error("Safetensors JSON: expected ':' after key " + key);
      }
      ++pos;
      skip_ws();
      if (key == "__metadata__") {
        skip_json_value();
        continue;
      }
      if (pos >= hdr.size() || hdr[pos] != '{') {
        throw std::runtime_error("Safetensors JSON: expected '{' for tensor " + key);
      }
      ++pos;
      SafeTensorEntry entry;
      bool has_dtype = false;
      bool has_offsets = false;
      bool closed_entry = false;
      while (pos < hdr.size()) {
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == '}') {
          closed_entry = true;
          ++pos;
          break;
        }
        std::string field = parse_json_string(hdr, pos);
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != ':') {
          throw std::runtime_error("Safetensors JSON: expected ':' in tensor " + key);
        }
        ++pos;
        skip_ws();
        if (field == "dtype") {
          entry.dtype = parse_json_string(hdr, pos);
          has_dtype = true;
        } else if (field == "shape") {
          if (pos >= hdr.size() || hdr[pos] != '[') {
            throw std::runtime_error("Safetensors JSON: expected '[' for shape of " + key);
          }
          ++pos;
          while (pos < hdr.size()) {
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ']') {
              ++pos;
              break;
            }
            uint64_t dim_u = parse_uint();
            if (dim_u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
              throw std::runtime_error("Safetensors dimension exceeds INT64_MAX for " + key);
            }
            entry.shape.push_back(static_cast<int64_t>(dim_u));
          }
        } else if (field == "data_offsets") {
          if (pos >= hdr.size() || hdr[pos] != '[') {
            throw std::runtime_error("Safetensors JSON: expected '[' for data_offsets of " + key);
          }
          ++pos;
          entry.begin = parse_uint();
          skip_ws();
          entry.end = parse_uint();
          skip_ws();
          if (pos >= hdr.size() || hdr[pos] != ']') {
            throw std::runtime_error("Safetensors JSON: expected ']' for data_offsets of " + key);
          }
          ++pos;
          has_offsets = true;
        } else {
          skip_json_value();
        }
      }
      if (!closed_entry || !has_dtype || !has_offsets) {
        throw std::runtime_error("Malformed safetensors entry for " + key);
      }
      if (entry.end < entry.begin) {
        throw std::runtime_error("Corrupt safetensors offsets (end < begin) for " + key);
      }
      if (entry.end > payload_bytes) {
        throw std::runtime_error("Safetensors offset out of file bounds for " + key);
      }
      const PJRT_Buffer_Type dt = parse_dtype(entry.dtype);
      const size_t expected_bytes = checked_expected_bytes(dt, entry.shape);
      if ((entry.end - entry.begin) != expected_bytes) {
        throw std::runtime_error("Safetensors byte size mismatch for " + key);
      }
      st.entries[key] = std::move(entry);
    }
    if (!closed_root) {
      throw std::runtime_error("Unterminated safetensors JSON header in: " + file_path);
    }
    return st;
  }
};

struct TensorSpec {
  std::string kind;  // "WEIGHT", "INPUT", "OUTPUT"
  std::string name;
  PJRT_Buffer_Type dtype;
  std::vector<int64_t> dims;
  std::string path;  // resolved .bin path for INPUT / OUTPUT
};

struct Manifest {
  fs::path base_dir;
  std::string weights_safetensors;
  std::unordered_map<std::string, std::string> meta;
  std::vector<TensorSpec> weights;
  std::vector<TensorSpec> inputs;
  std::vector<TensorSpec> outputs;
};

Manifest load_manifest(const std::string& path, const std::string& weights_override = "") {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Failed to open manifest: " + path);
  Manifest m;
  m.base_dir = fs::absolute(fs::path(path)).parent_path();
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag == "SAFETENSORS") {
      std::string raw_sf;
      iss >> raw_sf;
      m.weights_safetensors = resolve_manifest_relpath(m.base_dir, raw_sf);
    } else if (tag == "META") {
      std::string mk, mv;
      iss >> mk >> mv;
      if (!mk.empty()) m.meta[mk] = mv;
    } else if (tag == "WEIGHT" || tag == "INPUT" || tag == "OUTPUT") {
      TensorSpec ts;
      ts.kind = tag;
      std::string dtype_s, shape_s;
      iss >> ts.name >> dtype_s >> shape_s;
      if (tag != "WEIGHT") {
        std::string raw_p;
        iss >> raw_p;
        ts.path = resolve_manifest_relpath(m.base_dir, raw_p);
      }
      ts.dtype = parse_dtype(dtype_s);
      if (shape_s != "scalar" && shape_s != "-") {
        std::istringstream ss(shape_s);
        std::string dim;
        while (std::getline(ss, dim, 'x')) {
          if (!dim.empty()) ts.dims.push_back(std::stoll(dim));
        }
      }
      if (tag == "WEIGHT") m.weights.push_back(std::move(ts));
      else if (tag == "INPUT") m.inputs.push_back(std::move(ts));
      else m.outputs.push_back(std::move(ts));
    }
  }
  if (!weights_override.empty()) {
    m.weights_safetensors = weights_override;
  }
  return m;
}

Manifest validate_manifest_artifacts(
    const std::string& manifest_path,
    const std::string& vhlo_path = "",
    const std::string& aot_path = "",
    const std::string& aot_cache_path = "",
    const std::string& weights_override = "",
    bool require_exec_artifact = false,
    bool check_inputs = false) {
  Manifest m = load_manifest(manifest_path, weights_override);
  for (const auto& w : m.weights) (void)checked_expected_bytes(w.dtype, w.dims);
  for (const auto& inp : m.inputs) (void)checked_expected_bytes(inp.dtype, inp.dims);
  for (const auto& out : m.outputs) (void)checked_expected_bytes(out.dtype, out.dims);

  if (require_exec_artifact) {
    const bool has_cached_aot = !aot_cache_path.empty() && fs::exists(aot_cache_path);
    if (vhlo_path.empty() && aot_path.empty() && !has_cached_aot) {
      throw std::runtime_error("Must supply --aot, --vhlo, or an existing --aot-cache for " +
                               manifest_path);
    }
  }
  if (!vhlo_path.empty()) {
    if (!fs::is_regular_file(vhlo_path) || fs::file_size(vhlo_path) == 0) {
      throw std::runtime_error("Missing or empty --vhlo file: " + vhlo_path);
    }
  }
  if (!aot_path.empty()) {
    if (!fs::is_regular_file(aot_path) || fs::file_size(aot_path) == 0) {
      throw std::runtime_error("Missing or empty --aot file: " + aot_path);
    }
  }

  if (!m.weights.empty() || !m.weights_safetensors.empty()) {
    if (m.weights_safetensors.empty()) {
      throw std::runtime_error("Manifest declares WEIGHT entries without SAFETENSORS path: " +
                               manifest_path);
    }
    SafeTensorsFile st = SafeTensorsFile::open(m.weights_safetensors);
    for (const auto& w : m.weights) {
      auto it = st.entries.find(w.name);
      if (it == st.entries.end()) {
        throw std::runtime_error("Weight key missing in safetensors: " + w.name);
      }
      const auto& e = it->second;
      if (parse_dtype(e.dtype) != w.dtype) {
        throw std::runtime_error("Safetensors dtype mismatch for " + w.name + ": file=" + e.dtype);
      }
      if (e.shape != w.dims) {
        throw std::runtime_error("Safetensors shape mismatch for " + w.name);
      }
      const size_t expected_bytes = checked_expected_bytes(w.dtype, w.dims);
      if ((e.end - e.begin) != expected_bytes) {
        throw std::runtime_error("Safetensors byte size mismatch for " + w.name);
      }
    }
  }

  if (check_inputs) {
    for (const auto& inp : m.inputs) {
      if (!fs::is_regular_file(inp.path)) {
        throw std::runtime_error("Missing required input binary file: " + inp.path);
      }
      const size_t expected = checked_expected_bytes(inp.dtype, inp.dims);
      const auto actual = static_cast<size_t>(fs::file_size(inp.path));
      if (actual != expected) {
        throw std::runtime_error("Input file '" + inp.path + "' byte size mismatch: got " +
                                 std::to_string(actual) + ", expected " +
                                 std::to_string(expected));
      }
    }
  }
  return m;
}

struct MappedFile {
  void* ptr = MAP_FAILED;
  size_t size = 0;
  int fd = -1;

  explicit MappedFile(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open() failed: " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw std::runtime_error("fstat() failed: " + path);
    }
    size = static_cast<size_t>(st.st_size);
    if (size > 0) {
      ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
      if (ptr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap() failed: " + path);
      }
      ::madvise(ptr, size, MADV_SEQUENTIAL);
    }
  }
  ~MappedFile() {
    if (ptr != MAP_FAILED && size > 0) ::munmap(ptr, size);
    if (fd >= 0) ::close(fd);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
};

PJRT_Buffer* upload_buffer_async(
    const PJRT_Api* api,
    PJRT_Client* client,
    PJRT_Device* device,
    const void* data,
    PJRT_Buffer_Type dtype,
    const std::vector<int64_t>& dims,
    PJRT_Event** out_done_event) {
  PJRT_Client_BufferFromHostBuffer_Args args{};
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client = client;
  args.data = data;
  args.type = dtype;
  args.dims = dims.empty() ? nullptr : dims.data();
  args.num_dims = dims.size();
  args.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  args.device = device;
  check_pjrt(api, api->PJRT_Client_BufferFromHostBuffer(&args), "BufferFromHostBuffer");
  *out_done_event = args.done_with_host_buffer;
  return args.buffer;
}

PJRT_Buffer* upload_buffer(
    const PJRT_Api* api,
    PJRT_Client* client,
    PJRT_Device* device,
    const void* data,
    PJRT_Buffer_Type dtype,
    const std::vector<int64_t>& dims) {
  PJRT_Event* ev = nullptr;
  PJRT_Buffer* buf = upload_buffer_async(api, client, device, data, dtype, dims, &ev);
  await_and_destroy_event(api, ev, "BufferFromHostBuffer.await");
  return buf;
}

void destroy_buffer(const PJRT_Api* api, PJRT_Buffer* buf) {
  if (!buf) return;
  PJRT_Buffer_Destroy_Args args{};
  args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  args.buffer = buf;
  check_pjrt(api, api->PJRT_Buffer_Destroy(&args), "Buffer_Destroy");
}

void destroy_error_noexcept(const PJRT_Api* api, PJRT_Error* err) noexcept {
  if (!api || !err) return;
  PJRT_Error_Destroy_Args da{};
  da.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  da.error = err;
  api->PJRT_Error_Destroy(&da);
}

void destroy_buffer_noexcept(const PJRT_Api* api, PJRT_Buffer* buf) noexcept {
  if (!api || !buf) return;
  PJRT_Buffer_Destroy_Args args{};
  args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  args.buffer = buf;
  destroy_error_noexcept(api, api->PJRT_Buffer_Destroy(&args));
}

struct PjrtBufferVecGuard {
  const PJRT_Api* api = nullptr;
  std::vector<PJRT_Buffer*> bufs;
  ~PjrtBufferVecGuard() {
    for (PJRT_Buffer* b : bufs) destroy_buffer_noexcept(api, b);
  }
};

void drain_events_noexcept(const PJRT_Api* api, std::vector<PJRT_Event*>& events) noexcept {
  if (!api) return;
  for (PJRT_Event* ev : events) {
    if (!ev) continue;
    PJRT_Event_Await_Args aw{};
    aw.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    aw.event = ev;
    if (PJRT_Error* err = api->PJRT_Event_Await(&aw)) {
      PJRT_Error_Destroy_Args da{};
      da.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
      da.error = err;
      api->PJRT_Error_Destroy(&da);
    }
    PJRT_Event_Destroy_Args ed{};
    ed.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
    ed.event = ev;
    if (PJRT_Error* err = api->PJRT_Event_Destroy(&ed)) {
      PJRT_Error_Destroy_Args da{};
      da.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
      da.error = err;
      api->PJRT_Error_Destroy(&da);
    }
  }
  events.clear();
}

std::vector<char> download_buffer_to_host(const PJRT_Api* api, PJRT_Buffer* buf) {
  PJRT_Buffer_ToHostBuffer_Args q_args{};
  q_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  q_args.src = buf;
  q_args.dst = nullptr;
  check_pjrt(api, api->PJRT_Buffer_ToHostBuffer(&q_args), "ToHostBuffer.query");

  std::vector<char> host_out(q_args.dst_size);
  PJRT_Buffer_ToHostBuffer_Args c_args{};
  c_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  c_args.src = buf;
  c_args.dst = host_out.data();
  c_args.dst_size = host_out.size();
  check_pjrt(api, api->PJRT_Buffer_ToHostBuffer(&c_args), "ToHostBuffer.copy");
  await_and_destroy_event(api, c_args.event, "ToHostBuffer.await");
  return host_out;
}

// --------------------------------------------------------------------------- //
//  Reusable PJRT Context & Loaded Model Session                               //
// --------------------------------------------------------------------------- //

struct PjrtClientOptions {
  // Default preallocate=false prevents xla_cuda_plugin.so from grabbing 75% of GPU VRAM
  // (e.g. 73.5 GB on a 98 GB RTX PRO 6000) when running a 75 MB–3 GB inference model.
  bool preallocate = false;
  std::string allocator = "default";  // "default" (BFC on-demand), "cuda_async", "platform"
  float memory_fraction = -1.0f;      // > 0 sets memory_fraction create_option
};

PJRT_NamedValue make_nv_str(const char* name, const std::string& val) {
  PJRT_NamedValue nv{};
  nv.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  nv.name = name;
  nv.name_size = std::strlen(name);
  nv.type = PJRT_NamedValue_kString;
  nv.string_value = val.c_str();
  nv.value_size = val.size();
  return nv;
}

PJRT_NamedValue make_nv_bool(const char* name, bool val) {
  PJRT_NamedValue nv{};
  nv.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  nv.name = name;
  nv.name_size = std::strlen(name);
  nv.type = PJRT_NamedValue_kBool;
  nv.bool_value = val;
  nv.value_size = 1;
  return nv;
}

PJRT_NamedValue make_nv_float(const char* name, float val) {
  PJRT_NamedValue nv{};
  nv.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  nv.name = name;
  nv.name_size = std::strlen(name);
  nv.type = PJRT_NamedValue_kFloat;
  nv.float_value = val;
  nv.value_size = 1;
  return nv;
}

struct PjrtContext {
  void* handle = nullptr;
  const PJRT_Api* api = nullptr;
  PJRT_Client* client = nullptr;
  PJRT_Device* device = nullptr;

  explicit PjrtContext(const std::string& plugin_path, const PjrtClientOptions& opts = {}) {
    handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
    using GetPjRtApiFn = const PJRT_Api* (*)();
    auto get_api = reinterpret_cast<GetPjRtApiFn>(dlsym(handle, "GetPjrtApi"));
    if (!get_api) get_api = reinterpret_cast<GetPjRtApiFn>(dlsym(handle, "GetPjRtApi"));
    if (!get_api) throw std::runtime_error("dlsym(GetPjrtApi/GetPjRtApi) failed");
    api = get_api();

    PJRT_Plugin_Initialize_Args init_args{};
    init_args.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    check_pjrt(api, api->PJRT_Plugin_Initialize(&init_args), "Plugin_Initialize");

    // Forward explicit GPU allocator options via PJRT_Client_Create_Args.create_options
    // because xla_cuda_plugin.so ignores XLA_PYTHON_CLIENT_* env vars unless translated here.
    std::string platform_name = "cuda";
    std::string allocator_name = opts.allocator;
    bool prealloc = opts.preallocate;
    float mem_frac = opts.memory_fraction;
    if (const char* env_alloc = std::getenv("XLA_PYTHON_CLIENT_ALLOCATOR")) {
      if (allocator_name == "default" && std::strlen(env_alloc) > 0) {
        allocator_name = env_alloc;
      }
    }
    if (const char* env_pre = std::getenv("XLA_PYTHON_CLIENT_PREALLOCATE")) {
      std::string v(env_pre);
      if (v == "true" || v == "1" || v == "TRUE") prealloc = true;
      else if (v == "false" || v == "0" || v == "FALSE") prealloc = false;
    }

    std::vector<PJRT_NamedValue> create_opts;
    create_opts.reserve(5);
    create_opts.push_back(make_nv_str("platform_name", platform_name));
    create_opts.push_back(make_nv_str("allocator", allocator_name));
    create_opts.push_back(make_nv_bool("preallocate", prealloc));
    if (mem_frac > 0.0f) {
      create_opts.push_back(make_nv_float("memory_fraction", mem_frac));
    }
    create_opts.push_back(make_nv_bool("abort_collectives_on_failure", false));

    PJRT_Client_Create_Args client_args{};
    client_args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    client_args.create_options = create_opts.data();
    client_args.num_options = create_opts.size();
    check_pjrt(api, api->PJRT_Client_Create(&client_args), "Client_Create");
    client = client_args.client;

    try {
      PJRT_Client_AddressableDevices_Args dev_args{};
      dev_args.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
      dev_args.client = client;
      check_pjrt(api, api->PJRT_Client_AddressableDevices(&dev_args), "AddressableDevices");
      if (dev_args.num_addressable_devices == 0) {
        throw std::runtime_error("No addressable PJRT GPU devices found");
      }
      device = dev_args.addressable_devices[0];
    } catch (...) {
      PJRT_Client_Destroy_Args cd_args{};
      cd_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      cd_args.client = client;
      destroy_error_noexcept(api, api->PJRT_Client_Destroy(&cd_args));
      client = nullptr;
      throw;
    }
  }

  ~PjrtContext() {
    if (api && client) {
      PJRT_Client_Destroy_Args cd_args{};
      cd_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      cd_args.client = client;
      destroy_error_noexcept(api, api->PJRT_Client_Destroy(&cd_args));
    }
  }
  PjrtContext(const PjrtContext&) = delete;
  PjrtContext& operator=(const PjrtContext&) = delete;
};

struct PjrtModelSession {
  const PjrtContext* ctx = nullptr;
  Manifest manifest;
  PJRT_LoadedExecutable* loaded_exec = nullptr;
  PJRT_Executable* raw_exec = nullptr;
  std::vector<PJRT_Buffer*> weight_buffers;
  size_t num_outputs = 0;
  std::string load_mode;
  double load_ms = 0.0;
  double weight_ms = 0.0;

  PjrtModelSession(
      const PjrtContext& context,
      const std::string& manifest_path,
      const std::string& vhlo_path,
      const std::string& aot_path,
      const std::string& aot_cache_path = "",
      const std::string& save_aot_path = "",
      const std::string& weights_override = "")
      : ctx(&context), manifest(load_manifest(manifest_path, weights_override)) {
    if (vhlo_path.empty() && aot_path.empty() &&
        (aot_cache_path.empty() || !fs::exists(aot_cache_path))) {
      throw std::runtime_error("Must supply --aot, --vhlo, or an existing --aot-cache for " +
                               manifest_path);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string effective_aot = aot_path;
    bool compiled_from_vhlo = false;
    if (effective_aot.empty() && !aot_cache_path.empty() && fs::exists(aot_cache_path)) {
      effective_aot = aot_cache_path;
      load_mode = "AOT-cache";
    } else if (!effective_aot.empty()) {
      load_mode = "AOT";
    } else {
      load_mode = "VHLO-compile";
      compiled_from_vhlo = true;
    }

    if (!compiled_from_vhlo) {
      auto aot_bytes = read_binary_file(effective_aot);
      PJRT_Executable_DeserializeAndLoad_Args d_args{};
      d_args.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
      d_args.client = ctx->client;
      d_args.serialized_executable = aot_bytes.data();
      d_args.serialized_executable_size = aot_bytes.size();
      check_pjrt(ctx->api, ctx->api->PJRT_Executable_DeserializeAndLoad(&d_args), "DeserializeAndLoad");
      loaded_exec = d_args.loaded_executable;
    } else {
      auto mlir_bytes = read_binary_file(vhlo_path);
      PJRT_Program prog{};
      prog.struct_size = PJRT_Program_STRUCT_SIZE;
      prog.code = mlir_bytes.data();
      prog.code_size = mlir_bytes.size();
      const char* fmt = "mlir";
      prog.format = fmt;
      prog.format_size = std::strlen(fmt);

      // Protobuf wire encoding of xla::CompileOptionsProto:
      //   field 3 (executable_build_options, length-delimited 4 bytes: 0x1a, 0x04) {
      //     field 4 (num_replicas = 1:   0x20, 0x01)
      //     field 5 (num_partitions = 1: 0x28, 0x01)
      //   }
      static const unsigned char kSingleGpuCompileOpts[] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};
      PJRT_Client_Compile_Args c_args{};
      c_args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
      c_args.client = ctx->client;
      c_args.program = &prog;
      c_args.compile_options = reinterpret_cast<const char*>(kSingleGpuCompileOpts);
      c_args.compile_options_size = sizeof(kSingleGpuCompileOpts);
      check_pjrt(ctx->api, ctx->api->PJRT_Client_Compile(&c_args), "Client_Compile");
      loaded_exec = c_args.executable;
    }
    auto t1 = std::chrono::steady_clock::now();
    load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    try {
      PJRT_LoadedExecutable_GetExecutable_Args get_exec_args{};
      get_exec_args.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
      get_exec_args.loaded_executable = loaded_exec;
      check_pjrt(ctx->api, ctx->api->PJRT_LoadedExecutable_GetExecutable(&get_exec_args), "GetExecutable");
      raw_exec = get_exec_args.executable;

      std::string serialize_target = !save_aot_path.empty()
                                         ? save_aot_path
                                         : (compiled_from_vhlo ? aot_cache_path : std::string());
      if (!serialize_target.empty()) {
        PJRT_Executable_Serialize_Args ser_args{};
        ser_args.struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE;
        ser_args.executable = raw_exec;
        check_pjrt(ctx->api, ctx->api->PJRT_Executable_Serialize(&ser_args), "Executable_Serialize");
        try {
          write_binary_file(
              serialize_target, ser_args.serialized_bytes, ser_args.serialized_bytes_size);
        } catch (...) {
          if (ser_args.serialized_executable_deleter && ser_args.serialized_executable) {
            ser_args.serialized_executable_deleter(ser_args.serialized_executable);
          }
          throw;
        }
        std::cerr << "[PJRT] Saved AOT executable -> " << serialize_target << " ("
                  << (ser_args.serialized_bytes_size / 1e6) << " MB)\n";
        if (ser_args.serialized_executable_deleter && ser_args.serialized_executable) {
          ser_args.serialized_executable_deleter(ser_args.serialized_executable);
        }
      }

      PJRT_Executable_NumOutputs_Args nout_args{};
      nout_args.struct_size = PJRT_Executable_NumOutputs_Args_STRUCT_SIZE;
      nout_args.executable = raw_exec;
      check_pjrt(ctx->api, ctx->api->PJRT_Executable_NumOutputs(&nout_args), "Executable_NumOutputs");
      num_outputs = nout_args.num_outputs;
      if (num_outputs != manifest.outputs.size()) {
        throw std::runtime_error("Output count mismatch: executable=" + std::to_string(num_outputs) +
                                 " manifest=" + std::to_string(manifest.outputs.size()));
      }

      // Strict J-FFI-BOUNDARY weight upload from Safetensors (RAII-guarded against async DMA UAF).
      auto tw0 = std::chrono::steady_clock::now();
      weight_buffers.reserve(manifest.weights.size());
      if (!manifest.weights.empty()) {
        SafeTensorsFile st = SafeTensorsFile::open(manifest.weights_safetensors);
        MappedFile mf(st.path);
        const char* base = static_cast<const char*>(mf.ptr);
        std::vector<PJRT_Event*> pending_events;
        std::vector<std::vector<char>> aligned_staging;
        pending_events.reserve(manifest.weights.size());

        try {
          for (const auto& w : manifest.weights) {
            auto it = st.entries.find(w.name);
            if (it == st.entries.end()) {
              throw std::runtime_error("Weight key missing in safetensors: " + w.name);
            }
            const auto& e = it->second;
            if (e.end < e.begin) {
              throw std::runtime_error("Corrupt safetensors offsets (end < begin) for " + w.name);
            }
            if (st.data_offset > mf.size || e.end > mf.size - st.data_offset) {
              throw std::runtime_error("Safetensors offset out of file bounds for " + w.name);
            }
            if (parse_dtype(e.dtype) != w.dtype) {
              throw std::runtime_error("Safetensors dtype mismatch for " + w.name +
                                       ": file=" + e.dtype);
            }
            if (e.shape != w.dims) {
              throw std::runtime_error("Safetensors shape mismatch for " + w.name);
            }
            const size_t expected_bytes = checked_expected_bytes(w.dtype, w.dims);
            if ((e.end - e.begin) != expected_bytes) {
              throw std::runtime_error("Safetensors byte size mismatch for " + w.name);
            }

            const void* tensor_ptr = base + st.data_offset + e.begin;
            const size_t align_req = is_subbyte_4bit_dtype(w.dtype) ? 1 : dtype_byte_size(w.dtype);
            if (align_req > 1 &&
                (reinterpret_cast<uintptr_t>(tensor_ptr) % align_req) != 0 &&
                expected_bytes > 0) {
              aligned_staging.emplace_back(expected_bytes);
              std::memcpy(aligned_staging.back().data(), tensor_ptr, expected_bytes);
              tensor_ptr = aligned_staging.back().data();
            }

            PJRT_Event* ev = nullptr;
            weight_buffers.push_back(upload_buffer_async(
                ctx->api, ctx->client, ctx->device, tensor_ptr, w.dtype, w.dims, &ev));
            if (ev) pending_events.push_back(ev);
          }
          for (PJRT_Event* ev : pending_events) {
            await_and_destroy_event(ctx->api, ev, "WeightUpload.await");
          }
          pending_events.clear();
        } catch (...) {
          // Must drain in-flight H2D DMA events BEFORE MappedFile/aligned_staging unwinds!
          drain_events_noexcept(ctx->api, pending_events);
          throw;
        }
      }
      auto tw1 = std::chrono::steady_clock::now();
      weight_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    } catch (...) {
      for (PJRT_Buffer* b : weight_buffers) destroy_buffer_noexcept(ctx->api, b);
      weight_buffers.clear();
      if (raw_exec) {
        PJRT_Executable_Destroy_Args ed_args{};
        ed_args.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE;
        ed_args.executable = raw_exec;
        destroy_error_noexcept(ctx->api, ctx->api->PJRT_Executable_Destroy(&ed_args));
        raw_exec = nullptr;
      }
      if (loaded_exec) {
        PJRT_LoadedExecutable_Destroy_Args led_args{};
        led_args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
        led_args.executable = loaded_exec;
        destroy_error_noexcept(ctx->api, ctx->api->PJRT_LoadedExecutable_Destroy(&led_args));
        loaded_exec = nullptr;
      }
      throw;
    }
  }

  ~PjrtModelSession() {
    if (!ctx || !ctx->api) return;
    for (PJRT_Buffer* b : weight_buffers) destroy_buffer_noexcept(ctx->api, b);
    if (raw_exec) {
      PJRT_Executable_Destroy_Args ed_args{};
      ed_args.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE;
      ed_args.executable = raw_exec;
      destroy_error_noexcept(ctx->api, ctx->api->PJRT_Executable_Destroy(&ed_args));
    }
    if (loaded_exec) {
      PJRT_LoadedExecutable_Destroy_Args led_args{};
      led_args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
      led_args.executable = loaded_exec;
      destroy_error_noexcept(ctx->api, ctx->api->PJRT_LoadedExecutable_Destroy(&led_args));
    }
  }
  PjrtModelSession(const PjrtModelSession&) = delete;
  PjrtModelSession& operator=(const PjrtModelSession&) = delete;

  // Execute once with pre-uploaded runtime PJRT_Buffer*s.
  void execute_device_inputs(
      const std::vector<PJRT_Buffer*>& rt_inputs,
      bool keep_outputs,
      std::vector<PJRT_Buffer*>& out_bufs) const {
    if (rt_inputs.size() != manifest.inputs.size()) {
      throw std::runtime_error("Runtime input count mismatch");
    }
    std::vector<PJRT_Buffer*> all_args;
    all_args.reserve(weight_buffers.size() + rt_inputs.size());
    all_args.insert(all_args.end(), weight_buffers.begin(), weight_buffers.end());
    all_args.insert(all_args.end(), rt_inputs.begin(), rt_inputs.end());

    out_bufs.assign(num_outputs, nullptr);
    PJRT_Buffer* const* arg_lists[1] = {all_args.data()};
    PJRT_Buffer** out_lists[1] = {out_bufs.data()};
    PJRT_Event* complete_events[1] = {nullptr};

    PJRT_ExecuteOptions exec_opts{};
    exec_opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

    PJRT_LoadedExecutable_Execute_Args ex_args{};
    ex_args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ex_args.executable = loaded_exec;
    ex_args.options = &exec_opts;
    ex_args.argument_lists = arg_lists;
    ex_args.num_devices = 1;
    ex_args.num_args = all_args.size();
    ex_args.output_lists = out_lists;
    ex_args.device_complete_events = complete_events;

    check_pjrt(ctx->api, ctx->api->PJRT_LoadedExecutable_Execute(&ex_args), "LoadedExecutable_Execute");
    await_and_destroy_event(ctx->api, complete_events[0], "Execute.await");

    if (!keep_outputs) {
      for (PJRT_Buffer* b : out_bufs) destroy_buffer(ctx->api, b);
      out_bufs.clear();
    }
  }

  // Execute from named host byte buffers, validating every byte size (J-FFI-BOUNDARY).
  // Optional ``skip_output_name`` avoids PCIe D2H copies for unused outputs (e.g. Uni ``embeds``).
  std::unordered_map<std::string, std::vector<char>> execute_named_host(
      const std::unordered_map<std::string, std::vector<char>>& named_inputs,
      double* out_exec_ms = nullptr,
      std::string_view skip_output_name = "") const {
    std::vector<PJRT_Buffer*> rt_bufs;
    std::vector<PJRT_Buffer*> out_bufs;
    std::vector<PJRT_Event*> up_events;
    rt_bufs.reserve(manifest.inputs.size());
    up_events.reserve(manifest.inputs.size());
    try {
      for (const auto& inp : manifest.inputs) {
        auto it = named_inputs.find(inp.name);
        if (it == named_inputs.end()) {
          throw std::runtime_error("Missing required runtime input '" + inp.name + "'");
        }
        const size_t expected = checked_expected_bytes(inp.dtype, inp.dims);
        if (it->second.size() != expected) {
          throw std::runtime_error("Runtime input '" + inp.name + "' byte size mismatch: got " +
                                   std::to_string(it->second.size()) + ", expected " +
                                   std::to_string(expected));
        }
        PJRT_Event* ev = nullptr;
        rt_bufs.push_back(upload_buffer_async(
            ctx->api, ctx->client, ctx->device, it->second.data(), inp.dtype, inp.dims, &ev));
        if (ev) up_events.push_back(ev);
      }
      for (PJRT_Event* ev : up_events) {
        await_and_destroy_event(ctx->api, ev, "RuntimeInputUpload.await");
      }
      up_events.clear();

      auto t0 = std::chrono::steady_clock::now();
      execute_device_inputs(rt_bufs, true, out_bufs);
      auto t1 = std::chrono::steady_clock::now();
      if (out_exec_ms) {
        *out_exec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      }

      std::unordered_map<std::string, std::vector<char>> host_outs;
      for (size_t i = 0; i < out_bufs.size(); ++i) {
        const auto& out_name = manifest.outputs[i].name;
        if (skip_output_name.empty() || out_name != skip_output_name) {
          host_outs[out_name] = download_buffer_to_host(ctx->api, out_bufs[i]);
        }
        destroy_buffer(ctx->api, out_bufs[i]);
        out_bufs[i] = nullptr;
      }
      for (PJRT_Buffer* b : rt_bufs) destroy_buffer(ctx->api, b);
      return host_outs;
    } catch (...) {
      // Drain in-flight H2D DMA transfers before caller frees named_inputs host memory.
      drain_events_noexcept(ctx->api, up_events);
      for (PJRT_Buffer* b : out_bufs) destroy_buffer_noexcept(ctx->api, b);
      for (PJRT_Buffer* b : rt_bufs) destroy_buffer_noexcept(ctx->api, b);
      throw;
    }
  }
};

const TensorSpec& find_spec(const std::vector<TensorSpec>& specs, std::string_view name) {
  for (const auto& s : specs) {
    if (s.name == name) return s;
  }
  throw std::runtime_error("Tensor spec not found in manifest: " + std::string(name));
}

bool has_spec(const std::vector<TensorSpec>& specs, std::string_view name) {
  for (const auto& s : specs) {
    if (s.name == name) return true;
  }
  return false;
}

// --------------------------------------------------------------------------- //
//  Pipeline 1: Zero-Python 2-Stage Referring Grounding (Uni -> NMS -> Ref)    //
// --------------------------------------------------------------------------- //

int run_pipeline_ref(
    const PjrtContext& ctx,
    const std::string& image_path,
    const std::string& query,
    const std::string& caption,
    const std::string& uni_manifest,
    const std::string& uni_vhlo,
    const std::string& uni_aot,
    const std::string& uni_aot_cache,
    const std::string& ref_manifest,
    const std::string& ref_vhlo,
    const std::string& ref_aot,
    const std::string& ref_aot_cache,
    const std::string& tokenizer_dir,
    float score_thr,
    const std::string& json_out_path,
    const std::string& batch_jsonl_path = "",
    int batch_warmup = 1,
    bool sequential_vram = false) {
  Qwen3VLTokenizer qwen_tok(tokenizer_dir);
  int cached_grid_h = -1, cached_grid_w = -1;
  VisionGridTables cached_vg;

  auto run_stage1_uni = [&](PjrtModelSession& uni,
                            const RgbImage& rgb,
                            int max_uni_props,
                            double& uni_gpu_ms) -> NmsDetections {
    const auto& uni_img_spec = uni.manifest.inputs.at(0);
    if (uni_img_spec.dims.size() != 4 || uni_img_spec.dims[0] != 1 || uni_img_spec.dims[3] != 3) {
      throw std::runtime_error("Expected Uni input shape 1xHxWx3");
    }
    const int uni_h = static_cast<int>(uni_img_spec.dims[1]);
    const int uni_w = static_cast<int>(uni_img_spec.dims[2]);
    LetterboxResult lb = letterbox_image(rgb, uni_h, uni_w);

    std::unordered_map<std::string, std::vector<char>> uni_in;
    uni_in[uni_img_spec.name] =
        convert_f32_to_dtype_bytes(lb.nhwc_f32.data(), lb.nhwc_f32.size(), uni_img_spec.dtype);

    auto uni_outs = uni.execute_named_host(uni_in, &uni_gpu_ms, /*skip_output_name=*/"embeds");
    const auto& sc_spec = find_spec(uni.manifest.outputs, "scores");
    const auto& bx_spec = find_spec(uni.manifest.outputs, "bboxes");
    std::vector<float> uni_scores = convert_dtype_bytes_to_f32(uni_outs.at("scores"), sc_spec.dtype);
    std::vector<float> uni_boxes = convert_dtype_bytes_to_f32(uni_outs.at("bboxes"), bx_spec.dtype);

    const int num_anchors = static_cast<int>(sc_spec.dims.at(1));
    const int num_prompts_uni = static_cast<int>(sc_spec.dims.at(2));

    NmsDetections props = host_batched_nms_cpp(
        uni_boxes.data(),
        uni_scores.data(),
        num_anchors,
        num_prompts_uni,
        /*score_thr=*/0.0f,
        /*iou_thr=*/0.7f,
        /*pre_nms_topk=*/30000,
        /*max_dets=*/max_uni_props);
    rescale_bboxes_inplace(props.bboxes, lb.ratio, lb.pad_left, lb.pad_top, rgb.width, rgb.height);
    return props;
  };

  auto run_stage2_ref = [&](PjrtModelSession& ref,
                            const RgbImage& rgb,
                            const NmsDetections& props,
                            const std::string& item_query,
                            const std::string& item_caption,
                            double uni_gpu_ms,
                            std::chrono::steady_clock::time_point t_all0,
                            double& ref_gpu_ms,
                            double& e2e_ms) -> std::string {
    const auto& ref_bbox_spec = find_spec(ref.manifest.inputs, "bboxes");
    const int r_pad = static_cast<int>(ref_bbox_spec.dims.at(0));
    const int num_valid_props = std::min(static_cast<int>(props.scores.size()), r_pad);

    const auto& ids_spec = find_spec(ref.manifest.inputs, "input_ids");
    const auto& pv_spec = find_spec(ref.manifest.inputs, "pixel_values");
    const auto& img_idx_spec = find_spec(ref.manifest.inputs, "image_token_indices");
    const int s_pad = static_cast<int>(ids_spec.dims.at(1));
    const int n_patches = static_cast<int>(pv_spec.dims.at(0));
    const int n_img_toks = static_cast<int>(img_idx_spec.dims.at(0));

    int grid_hm = 0;
    int grid_wm = 0;
    if (ref.manifest.meta.count("grid_hm") && ref.manifest.meta.count("grid_wm")) {
      grid_hm = std::stoi(ref.manifest.meta.at("grid_hm"));
      grid_wm = std::stoi(ref.manifest.meta.at("grid_wm"));
    } else {
      auto [sh, sw] = smart_resize_cpp(rgb.height, rgb.width);
      if ((sh / 32) * (sw / 32) == n_img_toks) {
        grid_hm = sh / 32;
        grid_wm = sw / 32;
      } else {
        int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(n_img_toks))));
        if (side * side != n_img_toks) {
          throw std::runtime_error(
              "Ref manifest requires META grid_hm / grid_wm for non-square grid");
        }
        grid_hm = side;
        grid_wm = side;
      }
    }
    const int grid_h = grid_hm * 2;
    const int grid_w = grid_wm * 2;
    if (grid_h * grid_w != n_patches || grid_hm * grid_wm != n_img_toks) {
      throw std::runtime_error("Ref manifest grid_hm/grid_wm inconsistent with pixel_values shape");
    }

    RgbImage ref_resized = resize_rgb(rgb, grid_w * 16, grid_h * 16, ResampleMode::kBicubic);
    std::vector<float> pv_f32 = patchify_image_cpp(ref_resized);
    if (grid_h != cached_grid_h || grid_w != cached_grid_w) {
      cached_vg = precompute_vision_grid_cpp(grid_h, grid_w);
      cached_grid_h = grid_h;
      cached_grid_w = grid_w;
    }
    const VisionGridTables& vg = cached_vg;

    const bool has_valid_masks = has_spec(ref.manifest.inputs, "attention_mask") &&
                                 has_spec(ref.manifest.inputs, "proposal_valid_mask");
    const int prompt_obj_count = has_valid_masks ? num_valid_props : r_pad;

    std::string prompt_str = Qwen3VLTokenizer::format_referring_prompt(
        item_query, n_img_toks, prompt_obj_count, item_caption);
    std::vector<int32_t> raw_ids = qwen_tok.encode(prompt_str);
    const int valid_seq_len = static_cast<int>(raw_ids.size());
    const int num_dummy_obj = r_pad - prompt_obj_count;
    if (valid_seq_len + num_dummy_obj > s_pad) {
      throw std::runtime_error(
          "Tokenized prompt length (" + std::to_string(valid_seq_len + num_dummy_obj) +
          ") exceeds compiled Ref sequence bucket S_pad=" + std::to_string(s_pad));
    }
    if (!has_valid_masks && valid_seq_len != s_pad) {
      throw std::runtime_error(
          "Unbucketed Ref manifest requires attention_mask + proposal_valid_mask for variable prompts");
    }

    std::vector<int32_t> input_ids(static_cast<size_t>(s_pad), Qwen3VLTokenizer::kPadTokenId);
    std::copy(raw_ids.begin(), raw_ids.end(), input_ids.begin());

    std::vector<uint8_t> attention_mask(static_cast<size_t>(s_pad), 0);
    for (int i = 0; i < valid_seq_len; ++i) attention_mask[static_cast<size_t>(i)] = 1;

    std::vector<int32_t> image_token_indices;
    image_token_indices.reserve(static_cast<size_t>(n_img_toks));
    std::vector<int32_t> real_obj_locs;
    real_obj_locs.reserve(static_cast<size_t>(prompt_obj_count));
    for (int i = 0; i < valid_seq_len; ++i) {
      if (raw_ids[static_cast<size_t>(i)] == Qwen3VLTokenizer::kImageTokenId) {
        image_token_indices.push_back(i);
      } else if (raw_ids[static_cast<size_t>(i)] == Qwen3VLTokenizer::kObjectTokenId) {
        real_obj_locs.push_back(i);
      }
    }
    if (static_cast<int>(image_token_indices.size()) != n_img_toks ||
        static_cast<int>(real_obj_locs.size()) != prompt_obj_count) {
      throw std::runtime_error("Special token count mismatch after Qwen3-VL BPE encode");
    }

    std::vector<int32_t> object_token_indices(static_cast<size_t>(r_pad), 0);
    for (int i = 0; i < prompt_obj_count; ++i) {
      object_token_indices[static_cast<size_t>(i)] = real_obj_locs[static_cast<size_t>(i)];
    }
    for (int i = 0; i < num_dummy_obj; ++i) {
      object_token_indices[static_cast<size_t>(prompt_obj_count + i)] = s_pad - num_dummy_obj + i;
    }

    std::vector<float> bboxes_padded(static_cast<size_t>(r_pad) * 4, 0.0f);
    std::vector<uint8_t> proposal_valid_mask(static_cast<size_t>(r_pad), 0);
    for (int i = 0; i < r_pad; ++i) {
      if (i < num_valid_props) {
        bboxes_padded[static_cast<size_t>(i) * 4 + 0] = props.bboxes[static_cast<size_t>(i) * 4 + 0];
        bboxes_padded[static_cast<size_t>(i) * 4 + 1] = props.bboxes[static_cast<size_t>(i) * 4 + 1];
        bboxes_padded[static_cast<size_t>(i) * 4 + 2] = props.bboxes[static_cast<size_t>(i) * 4 + 2];
        bboxes_padded[static_cast<size_t>(i) * 4 + 3] = props.bboxes[static_cast<size_t>(i) * 4 + 3];
        proposal_valid_mask[static_cast<size_t>(i)] = 1;
      } else {
        bboxes_padded[static_cast<size_t>(i) * 4 + 2] = static_cast<float>(rgb.width);
        bboxes_padded[static_cast<size_t>(i) * 4 + 3] = static_cast<float>(rgb.height);
      }
    }

    std::vector<int32_t> text_pos_ids =
        compute_mrope_position_ids_cpp(input_ids.data(), valid_seq_len, s_pad, grid_h, grid_w);
    std::vector<float> ori_wh = {static_cast<float>(rgb.width), static_cast<float>(rgb.height)};

    std::unordered_map<std::string, std::vector<char>> ref_in;
    ref_in["input_ids"] = vec_to_bytes(input_ids);
    ref_in["pixel_values"] = convert_f32_to_dtype_bytes(pv_f32.data(), pv_f32.size(), pv_spec.dtype);
    ref_in["interp_indices"] = vec_to_bytes(vg.interp_indices);
    ref_in["interp_weights"] = vec_to_bytes(vg.interp_weights);
    ref_in["vision_pos_ids"] = vec_to_bytes(vg.vision_pos_ids);
    ref_in["text_pos_ids"] = vec_to_bytes(text_pos_ids);
    ref_in["bboxes"] = vec_to_bytes(bboxes_padded);
    ref_in["ori_wh"] = vec_to_bytes(ori_wh);
    ref_in["image_token_indices"] = vec_to_bytes(image_token_indices);
    ref_in["object_token_indices"] = vec_to_bytes(object_token_indices);
    if (has_spec(ref.manifest.inputs, "attention_mask")) {
      ref_in["attention_mask"] = vec_to_bytes(attention_mask);
    }
    if (has_spec(ref.manifest.inputs, "proposal_valid_mask")) {
      ref_in["proposal_valid_mask"] = vec_to_bytes(proposal_valid_mask);
    }

    auto ref_outs = ref.execute_named_host(ref_in, &ref_gpu_ms);
    const auto& ref_sc_spec = ref.manifest.outputs.at(0);
    std::vector<float> ref_scores =
        convert_dtype_bytes_to_f32(ref_outs.at(ref_sc_spec.name), ref_sc_spec.dtype);

    struct GroundedDet {
      float score;
      float box[4];
      int prop_idx;
    };
    std::vector<GroundedDet> dets;
    for (int i = 0; i < num_valid_props; ++i) {
      float s = ref_scores[static_cast<size_t>(i)];
      if (s >= score_thr) {
        GroundedDet gd{};
        gd.score = s;
        gd.prop_idx = i;
        for (int k = 0; k < 4; ++k) gd.box[k] = bboxes_padded[static_cast<size_t>(i) * 4 + k];
        dets.push_back(gd);
      }
    }
    std::stable_sort(dets.begin(), dets.end(), [](const GroundedDet& a, const GroundedDet& b) {
      return a.score > b.score;
    });

    e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0)
                 .count();

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\"pipeline\":\"ref\",\"query\":\"" << json_escape(item_query) << "\""
       << ",\"image_size\":[" << rgb.width << "," << rgb.height << "]"
       << ",\"num_proposals\":" << num_valid_props
       << ",\"uni_gpu_ms\":" << uni_gpu_ms
       << ",\"ref_gpu_ms\":" << ref_gpu_ms
       << ",\"e2e_ms\":" << e2e_ms
       << ",\"detections\":[";
    for (size_t i = 0; i < dets.size(); ++i) {
      if (i > 0) js << ",";
      js << "{\"score\":" << dets[i].score << ",\"proposal_index\":" << dets[i].prop_idx
         << ",\"bbox\":[" << dets[i].box[0] << "," << dets[i].box[1] << "," << dets[i].box[2]
         << "," << dets[i].box[3] << "]}";
    }
    js << "]}";
    return js.str();
  };

  if (batch_jsonl_path.empty()) {
    // Single-shot mode (supports --sequential-vram to unload Uni before loading Ref).
    RgbImage rgb = load_image_rgb(image_path, /*rgba_bg=*/255);
    double uni_gpu_ms = 0.0;
    double ref_gpu_ms = 0.0;
    double e2e_ms = 0.0;
    std::string json_str;
    if (sequential_vram) {
      Manifest ref_meta = load_manifest(ref_manifest);
      const int r_pad = static_cast<int>(find_spec(ref_meta.inputs, "bboxes").dims.at(0));
      auto t_all0 = std::chrono::steady_clock::now();
      NmsDetections props;
      {
        PjrtModelSession uni(ctx, uni_manifest, uni_vhlo, uni_aot, uni_aot_cache);
        props = run_stage1_uni(uni, rgb, std::min(100, r_pad), uni_gpu_ms);
      }  // uni GPU buffers & executable released before loading Ref!
      PjrtModelSession ref(ctx, ref_manifest, ref_vhlo, ref_aot, ref_aot_cache);
      json_str = run_stage2_ref(ref, rgb, props, query, caption, uni_gpu_ms, t_all0, ref_gpu_ms, e2e_ms);
    } else {
      PjrtModelSession uni(ctx, uni_manifest, uni_vhlo, uni_aot, uni_aot_cache);
      PjrtModelSession ref(ctx, ref_manifest, ref_vhlo, ref_aot, ref_aot_cache);
      const int r_pad = static_cast<int>(find_spec(ref.manifest.inputs, "bboxes").dims.at(0));
      auto t_all0 = std::chrono::steady_clock::now();
      NmsDetections props = run_stage1_uni(uni, rgb, std::min(100, r_pad), uni_gpu_ms);
      json_str = run_stage2_ref(ref, rgb, props, query, caption, uni_gpu_ms, t_all0, ref_gpu_ms, e2e_ms);
    }
    if (!json_out_path.empty()) write_binary_file(json_out_path, json_str.data(), json_str.size());
    std::cout << json_str << "\n";
    return 0;
  }

  // Persistent streaming batch mode: load both models once, warm up CUDA Graphs once, stream JSONL.
  PjrtModelSession uni(ctx, uni_manifest, uni_vhlo, uni_aot, uni_aot_cache);
  PjrtModelSession ref(ctx, ref_manifest, ref_vhlo, ref_aot, ref_aot_cache);
  const int r_pad = static_cast<int>(find_spec(ref.manifest.inputs, "bboxes").dims.at(0));
  const int max_uni_props = std::min(100, r_pad);

  std::ifstream file_in;
  std::istream* in_stream = &std::cin;
  if (batch_jsonl_path != "-") {
    file_in.open(batch_jsonl_path);
    if (!file_in) throw std::runtime_error("Failed to open --batch-jsonl: " + batch_jsonl_path);
    in_stream = &file_in;
  }
  std::ofstream file_out;
  if (!json_out_path.empty()) {
    fs::path p(json_out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    file_out.open(json_out_path);
    if (!file_out) throw std::runtime_error("Failed to open --json-out: " + json_out_path);
  }

  bool warmed = false;
  std::vector<double> uni_ms_all, ref_ms_all, e2e_ms_all;
  std::string line;
  while (std::getline(*in_stream, line)) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    std::string item_img = image_path;
    std::string item_q = query;
    std::string item_cap = caption;
    extract_json_string_field(line, "image", item_img);
    extract_json_string_field(line, "query", item_q);
    extract_json_string_field(line, "caption", item_cap);
    if (item_img.empty()) throw std::runtime_error("JSONL item missing \"image\" field");

    RgbImage rgb = load_image_rgb(item_img, /*rgba_bg=*/255);
    if (!warmed && batch_warmup > 0) {
      for (int w = 0; w < batch_warmup; ++w) {
        double dummy_u = 0.0, dummy_r = 0.0, dummy_e = 0.0;
        auto tw0 = std::chrono::steady_clock::now();
        NmsDetections wp = run_stage1_uni(uni, rgb, max_uni_props, dummy_u);
        (void)run_stage2_ref(ref, rgb, wp, item_q, item_cap, dummy_u, tw0, dummy_r, dummy_e);
      }
      warmed = true;
    }

    auto t_all0 = std::chrono::steady_clock::now();
    double uni_gpu_ms = 0.0, ref_gpu_ms = 0.0, e2e_ms = 0.0;
    NmsDetections props = run_stage1_uni(uni, rgb, max_uni_props, uni_gpu_ms);
    std::string json_str =
        run_stage2_ref(ref, rgb, props, item_q, item_cap, uni_gpu_ms, t_all0, ref_gpu_ms, e2e_ms);
    uni_ms_all.push_back(uni_gpu_ms);
    ref_ms_all.push_back(ref_gpu_ms);
    e2e_ms_all.push_back(e2e_ms);
    if (file_out.is_open()) file_out << json_str << "\n";
    std::cout << json_str << "\n" << std::flush;
  }
  if (!e2e_ms_all.empty()) {
    std::sort(uni_ms_all.begin(), uni_ms_all.end());
    std::sort(ref_ms_all.begin(), ref_ms_all.end());
    std::sort(e2e_ms_all.begin(), e2e_ms_all.end());
    size_t mid = e2e_ms_all.size() / 2;
    std::cerr << "[PJRT-C++ BATCH ref] n=" << e2e_ms_all.size()
              << " | uni_p50=" << uni_ms_all[mid] << "ms"
              << " | ref_p50=" << ref_ms_all[mid] << "ms"
              << " | gpu_sum=" << (uni_ms_all[mid] + ref_ms_all[mid]) << "ms"
              << " | e2e_p50=" << e2e_ms_all[mid] << "ms ("
              << (1000.0 / e2e_ms_all[mid]) << " FPS)\n";
  }
  return 0;
}

// --------------------------------------------------------------------------- //
//  Pipeline 2: Zero-Python Open-Vocabulary WeDetect (Text + Vision + NMS)     //
// --------------------------------------------------------------------------- //

int run_pipeline_wedetect(
    const PjrtContext& ctx,
    const std::string& image_path,
    const std::string& prompts_csv,
    const std::string& text_manifest,
    const std::string& text_vhlo,
    const std::string& text_aot,
    const std::string& text_aot_cache,
    const std::string& vis_manifest,
    const std::string& vis_vhlo,
    const std::string& vis_aot,
    const std::string& vis_aot_cache,
    const std::string& tokenizer_dir,
    float score_thr,
    float iou_thr,
    const std::string& json_out_path,
    const std::string& batch_jsonl_path = "",
    int batch_warmup = 1,
    bool sequential_vram = false) {
  XLMRobertaTokenizer xlmr_tok(tokenizer_dir);

  auto encode_text = [&](PjrtModelSession& txt_sess,
                         const std::string& p_csv,
                         std::vector<std::string>& raw_prompts,
                         int& k_compiled,
                         double& txt_gpu_ms) -> std::vector<float> {
    raw_prompts = split_csv(p_csv);
    if (raw_prompts.empty()) throw std::runtime_error("--prompts must contain at least 1 class");
    const auto& ids_spec = find_spec(txt_sess.manifest.inputs, "input_ids");
    k_compiled = static_cast<int>(ids_spec.dims.at(0));
    const int l_compiled = static_cast<int>(ids_spec.dims.at(1));
    if (static_cast<int>(raw_prompts.size()) > k_compiled) {
      throw std::runtime_error("Number of prompts (" + std::to_string(raw_prompts.size()) +
                               ") exceeds compiled Text Tower K=" + std::to_string(k_compiled));
    }
    std::vector<std::string> padded_prompts = raw_prompts;
    while (static_cast<int>(padded_prompts.size()) < k_compiled) padded_prompts.push_back("");
    auto enc = xlmr_tok.encode_batch(padded_prompts, /*fixed_length=*/l_compiled);
    std::unordered_map<std::string, std::vector<char>> txt_in;
    txt_in["input_ids"] = vec_to_bytes(enc.input_ids);
    txt_in["attention_mask"] = vec_to_bytes(enc.attention_mask);
    auto txt_outs = txt_sess.execute_named_host(txt_in, &txt_gpu_ms);
    const auto& tf_out_spec = txt_sess.manifest.outputs.at(0);
    return convert_dtype_bytes_to_f32(txt_outs.at(tf_out_spec.name), tf_out_spec.dtype);
  };

  auto run_vision_one = [&](PjrtModelSession& vis_sess,
                            const RgbImage& rgb,
                            const std::vector<float>& txt_f32,
                            const std::vector<std::string>& raw_prompts,
                            int k_compiled,
                            double txt_gpu_ms,
                            std::chrono::steady_clock::time_point t_all0,
                            double& vis_gpu_ms,
                            double& e2e_ms) -> std::string {
    const auto& img_spec = find_spec(vis_sess.manifest.inputs, "image");
    const auto& vis_tf_spec = find_spec(vis_sess.manifest.inputs, "txt_feats");
    const int img_h = static_cast<int>(img_spec.dims.at(1));
    const int img_w = static_cast<int>(img_spec.dims.at(2));
    LetterboxResult lb = letterbox_image(rgb, img_h, img_w);

    std::unordered_map<std::string, std::vector<char>> vis_in;
    vis_in["image"] = convert_f32_to_dtype_bytes(lb.nhwc_f32.data(), lb.nhwc_f32.size(), img_spec.dtype);
    vis_in["txt_feats"] =
        convert_f32_to_dtype_bytes(txt_f32.data(), txt_f32.size(), vis_tf_spec.dtype);

    auto vis_outs = vis_sess.execute_named_host(vis_in, &vis_gpu_ms);
    const auto& bx_spec = find_spec(vis_sess.manifest.outputs, "bboxes");
    const auto& sc_spec = find_spec(vis_sess.manifest.outputs, "scores");
    std::vector<float> boxes = convert_dtype_bytes_to_f32(vis_outs.at("bboxes"), bx_spec.dtype);
    std::vector<float> scores = convert_dtype_bytes_to_f32(vis_outs.at("scores"), sc_spec.dtype);

    const int num_anchors = static_cast<int>(sc_spec.dims.at(1));
    const int num_user_prompts = static_cast<int>(raw_prompts.size());
    if (num_user_prompts < k_compiled) {
      for (int a = 0; a < num_anchors; ++a) {
        for (int c = num_user_prompts; c < k_compiled; ++c) {
          scores[static_cast<size_t>(a) * static_cast<size_t>(k_compiled) +
                 static_cast<size_t>(c)] = 0.0f;
        }
      }
    }

    NmsDetections dets = host_batched_nms_cpp(
        boxes.data(), scores.data(), num_anchors, k_compiled, score_thr, iou_thr, 30000, 300);
    rescale_bboxes_inplace(dets.bboxes, lb.ratio, lb.pad_left, lb.pad_top, rgb.width, rgb.height);

    e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0)
                 .count();

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\"pipeline\":\"wedetect\",\"image_size\":[" << rgb.width << "," << rgb.height << "]"
       << ",\"text_gpu_ms\":" << txt_gpu_ms
       << ",\"vision_gpu_ms\":" << vis_gpu_ms
       << ",\"e2e_ms\":" << e2e_ms
       << ",\"detections\":[";
    for (size_t i = 0; i < dets.scores.size(); ++i) {
      if (i > 0) js << ",";
      int lbl = dets.labels[i];
      js << "{\"label_id\":" << lbl << ",\"label\":\""
         << json_escape(raw_prompts[static_cast<size_t>(lbl)]) << "\""
         << ",\"score\":" << dets.scores[i]
         << ",\"bbox\":[" << dets.bboxes[i * 4 + 0] << "," << dets.bboxes[i * 4 + 1] << ","
         << dets.bboxes[i * 4 + 2] << "," << dets.bboxes[i * 4 + 3] << "]}";
    }
    js << "]}";
    return js.str();
  };

  if (batch_jsonl_path.empty()) {
    std::vector<std::string> raw_prompts;
    int k_compiled = 0;
    double txt_gpu_ms = 0.0, vis_gpu_ms = 0.0, e2e_ms = 0.0;
    std::vector<float> txt_f32;
    RgbImage rgb = load_image_rgb(image_path, /*rgba_bg=*/255);
    std::string json_str;
    if (sequential_vram) {
      auto t_all0 = std::chrono::steady_clock::now();
      {
        PjrtModelSession txt_sess(ctx, text_manifest, text_vhlo, text_aot, text_aot_cache);
        txt_f32 = encode_text(txt_sess, prompts_csv, raw_prompts, k_compiled, txt_gpu_ms);
      }  // release Text Tower VRAM before loading Vision Tower!
      PjrtModelSession vis_sess(ctx, vis_manifest, vis_vhlo, vis_aot, vis_aot_cache);
      json_str = run_vision_one(
          vis_sess, rgb, txt_f32, raw_prompts, k_compiled, txt_gpu_ms, t_all0, vis_gpu_ms, e2e_ms);
    } else {
      PjrtModelSession txt_sess(ctx, text_manifest, text_vhlo, text_aot, text_aot_cache);
      PjrtModelSession vis_sess(ctx, vis_manifest, vis_vhlo, vis_aot, vis_aot_cache);
      auto t_all0 = std::chrono::steady_clock::now();
      txt_f32 = encode_text(txt_sess, prompts_csv, raw_prompts, k_compiled, txt_gpu_ms);
      json_str = run_vision_one(
          vis_sess, rgb, txt_f32, raw_prompts, k_compiled, txt_gpu_ms, t_all0, vis_gpu_ms, e2e_ms);
    }
    if (!json_out_path.empty()) write_binary_file(json_out_path, json_str.data(), json_str.size());
    std::cout << json_str << "\n";
    return 0;
  }

  // Persistent streaming batch mode with prompt embedding cache (0ms text overhead on repeated prompts).
  PjrtModelSession txt_sess(ctx, text_manifest, text_vhlo, text_aot, text_aot_cache);
  PjrtModelSession vis_sess(ctx, vis_manifest, vis_vhlo, vis_aot, vis_aot_cache);

  std::ifstream file_in;
  std::istream* in_stream = &std::cin;
  if (batch_jsonl_path != "-") {
    file_in.open(batch_jsonl_path);
    if (!file_in) throw std::runtime_error("Failed to open --batch-jsonl: " + batch_jsonl_path);
    in_stream = &file_in;
  }
  std::ofstream file_out;
  if (!json_out_path.empty()) {
    fs::path p(json_out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    file_out.open(json_out_path);
    if (!file_out) throw std::runtime_error("Failed to open --json-out: " + json_out_path);
  }

  std::string cached_prompts_csv;
  std::vector<std::string> cached_raw_prompts;
  std::vector<float> cached_txt_f32;
  int cached_k_compiled = 0;
  bool warmed = false;
  std::vector<double> vis_ms_all, e2e_ms_all;

  std::string line;
  while (std::getline(*in_stream, line)) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    std::string item_img = image_path;
    std::string item_prompts = prompts_csv;
    extract_json_string_field(line, "image", item_img);
    extract_json_string_field(line, "prompts", item_prompts);
    if (item_img.empty()) throw std::runtime_error("JSONL item missing \"image\" field");

    RgbImage rgb = load_image_rgb(item_img, /*rgba_bg=*/255);
    if (!warmed && batch_warmup > 0) {
      double dummy_t = 0.0, dummy_v = 0.0, dummy_e = 0.0;
      cached_txt_f32 =
          encode_text(txt_sess, item_prompts, cached_raw_prompts, cached_k_compiled, dummy_t);
      cached_prompts_csv = item_prompts;
      for (int w = 0; w < batch_warmup; ++w) {
        auto tw0 = std::chrono::steady_clock::now();
        (void)run_vision_one(
            vis_sess, rgb, cached_txt_f32, cached_raw_prompts, cached_k_compiled, 0.0, tw0, dummy_v, dummy_e);
      }
      warmed = true;
    }

    auto t_all0 = std::chrono::steady_clock::now();
    double txt_gpu_ms = 0.0, vis_gpu_ms = 0.0, e2e_ms = 0.0;
    if (item_prompts != cached_prompts_csv || cached_txt_f32.empty()) {
      cached_txt_f32 =
          encode_text(txt_sess, item_prompts, cached_raw_prompts, cached_k_compiled, txt_gpu_ms);
      cached_prompts_csv = item_prompts;
    }
    std::string json_str = run_vision_one(
        vis_sess, rgb, cached_txt_f32, cached_raw_prompts, cached_k_compiled, txt_gpu_ms, t_all0, vis_gpu_ms, e2e_ms);
    vis_ms_all.push_back(vis_gpu_ms);
    e2e_ms_all.push_back(e2e_ms);
    if (file_out.is_open()) file_out << json_str << "\n";
    std::cout << json_str << "\n" << std::flush;
  }
  if (!e2e_ms_all.empty()) {
    std::sort(vis_ms_all.begin(), vis_ms_all.end());
    std::sort(e2e_ms_all.begin(), e2e_ms_all.end());
    size_t mid = e2e_ms_all.size() / 2;
    std::cerr << "[PJRT-C++ BATCH wedetect] n=" << e2e_ms_all.size()
              << " | vision_p50=" << vis_ms_all[mid] << "ms"
              << " | e2e_p50=" << e2e_ms_all[mid] << "ms ("
              << (1000.0 / e2e_ms_all[mid]) << " FPS)\n";
  }
  return 0;
}

// --------------------------------------------------------------------------- //
//  Pipeline 3: Zero-Python Prompt-Free WeDetect-Anything (4,585 Vocab Bank)   //
// --------------------------------------------------------------------------- //

int run_pipeline_anything(
    const PjrtContext& ctx,
    const std::string& image_path,
    const std::string& uni_manifest,
    const std::string& uni_vhlo,
    const std::string& uni_aot,
    const std::string& uni_aot_cache,
    const std::string& vocab_npy_path,
    const std::string& vocab_json_path,
    float obj_thr,
    float match_thr,
    float iou_thr,
    const std::string& json_out_path) {
  PjrtModelSession uni(ctx, uni_manifest, uni_vhlo, uni_aot, uni_aot_cache);
  auto [vocab_bank, vocab_shape] = load_npy_f32_2d(vocab_npy_path, /*l2_normalize_rows=*/true);
  const int vocab_rows = vocab_shape.first;
  const int vocab_dim = vocab_shape.second;
  std::vector<std::string> vocab_names;
  if (!vocab_json_path.empty() && fs::exists(vocab_json_path)) {
    vocab_names = load_json_string_array(vocab_json_path);
  }

  auto t_all0 = std::chrono::steady_clock::now();
  RgbImage rgb = load_image_rgb(image_path, /*rgba_bg=*/255);
  const auto& img_spec = uni.manifest.inputs.at(0);
  const int img_h = static_cast<int>(img_spec.dims.at(1));
  const int img_w = static_cast<int>(img_spec.dims.at(2));
  LetterboxResult lb = letterbox_image(rgb, img_h, img_w);

  std::unordered_map<std::string, std::vector<char>> uni_in;
  uni_in[img_spec.name] =
      convert_f32_to_dtype_bytes(lb.nhwc_f32.data(), lb.nhwc_f32.size(), img_spec.dtype);
  double uni_gpu_ms = 0.0;
  auto uni_outs = uni.execute_named_host(uni_in, &uni_gpu_ms);

  const auto& sc_spec = find_spec(uni.manifest.outputs, "scores");
  const auto& bx_spec = find_spec(uni.manifest.outputs, "bboxes");
  const auto& em_spec = find_spec(uni.manifest.outputs, "embeds");
  std::vector<float> scores = convert_dtype_bytes_to_f32(uni_outs.at("scores"), sc_spec.dtype);
  std::vector<float> boxes = convert_dtype_bytes_to_f32(uni_outs.at("bboxes"), bx_spec.dtype);
  std::vector<float> embeds = convert_dtype_bytes_to_f32(uni_outs.at("embeds"), em_spec.dtype);

  const int num_anchors = static_cast<int>(sc_spec.dims.at(1));
  const int num_prompts = static_cast<int>(sc_spec.dims.at(2));
  const int embed_dim = static_cast<int>(em_spec.dims.at(2));
  if (num_prompts <= 0) {
    throw std::runtime_error("Uni scores num_prompts must be > 0");
  }
  if (embed_dim != vocab_dim) {
    throw std::runtime_error("Uni embed dim != vocab_npy dim");
  }

  // Per-level multiplicative exp(logit_scale) and additive bias from manifest META
  // (WeDetectProposalTower.get_level_scale_bias() already stores exp(logit_scale) in level_scales).
  std::vector<int> grid_sizes = {(img_h / 8) * (img_w / 8), (img_h / 16) * (img_w / 16),
                                 (img_h / 32) * (img_w / 32)};
  std::vector<float> level_scales = {1.0f, 1.0f, 1.0f};
  std::vector<float> level_biases = {0.0f, 0.0f, 0.0f};
  if (uni.manifest.meta.count("grid_sizes")) {
    grid_sizes = parse_int_csv(uni.manifest.meta.at("grid_sizes"));
  }
  if (uni.manifest.meta.count("level_scales")) {
    level_scales = parse_float_csv(uni.manifest.meta.at("level_scales"));
  }
  if (uni.manifest.meta.count("level_biases")) {
    level_biases = parse_float_csv(uni.manifest.meta.at("level_biases"));
  }
  std::vector<float> anchor_exp_scale(static_cast<size_t>(num_anchors), 1.0f);
  std::vector<float> anchor_bias(static_cast<size_t>(num_anchors), 0.0f);
  int offset_a = 0;
  for (size_t lvl = 0;
       lvl < grid_sizes.size() && lvl < level_scales.size() && lvl < level_biases.size();
       ++lvl) {
    float es = level_scales[lvl];
    float bs = level_biases[lvl];
    for (int k = 0; k < grid_sizes[lvl] && offset_a < num_anchors; ++k, ++offset_a) {
      anchor_exp_scale[static_cast<size_t>(offset_a)] = es;
      anchor_bias[static_cast<size_t>(offset_a)] = bs;
    }
  }

  // Class-agnostic objectness + anchor tracking
  std::vector<float> obj_scores(static_cast<size_t>(num_anchors));
  for (int a = 0; a < num_anchors; ++a) {
    const float* srow = scores.data() + static_cast<size_t>(a) * static_cast<size_t>(num_prompts);
    obj_scores[static_cast<size_t>(a)] = *std::max_element(srow, srow + num_prompts);
  }
  // Encode anchor index by running NMS directly over anchors
  struct ObjCand {
    float obj;
    int anchor;
  };
  std::vector<ObjCand> cands;
  for (int a = 0; a < num_anchors; ++a) {
    if (obj_scores[static_cast<size_t>(a)] > obj_thr) cands.push_back({obj_scores[static_cast<size_t>(a)], a});
  }
  std::stable_sort(cands.begin(), cands.end(), [](const ObjCand& x, const ObjCand& y) {
    return x.obj > y.obj;
  });
  std::vector<int> kept_anchors;
  std::vector<uint8_t> sup(cands.size(), 0);
  for (size_t i = 0; i < cands.size() && kept_anchors.size() < 100; ++i) {
    if (sup[i]) continue;
    int ai = cands[i].anchor;
    kept_anchors.push_back(ai);
    const float* bi = boxes.data() + static_cast<size_t>(ai) * 4;
    float area_i = std::max(0.0f, bi[2] - bi[0]) * std::max(0.0f, bi[3] - bi[1]);
    for (size_t j = i + 1; j < cands.size(); ++j) {
      if (sup[j]) continue;
      const float* bj = boxes.data() + static_cast<size_t>(cands[j].anchor) * 4;
      float xx1 = std::max(bi[0], bj[0]), yy1 = std::max(bi[1], bj[1]);
      float xx2 = std::min(bi[2], bj[2]), yy2 = std::min(bi[3], bj[3]);
      float inter = std::max(0.0f, xx2 - xx1) * std::max(0.0f, yy2 - yy1);
      if (inter <= 0.0f) continue;
      float area_j = std::max(0.0f, bj[2] - bj[0]) * std::max(0.0f, bj[3] - bj[1]);
      if (inter / std::max(area_i + area_j - inter, 1e-6f) > iou_thr) sup[j] = 1;
    }
  }

  struct AnyDet {
    int label_id;
    float score;
    float obj;
    float box[4];
  };
  std::vector<AnyDet> final_dets;
  for (int a : kept_anchors) {
    const float* emb = embeds.data() + static_cast<size_t>(a) * static_cast<size_t>(embed_dim);
    int best_c = 0;
    float best_cos = -1e9f;
    for (int v = 0; v < vocab_rows; ++v) {
      const float* vrow = vocab_bank.data() + static_cast<size_t>(v) * static_cast<size_t>(vocab_dim);
      float dot = 0.0f;
      for (int d = 0; d < embed_dim; ++d) dot += emb[d] * vrow[d];
      if (dot > best_cos) {
        best_cos = dot;
        best_c = v;
      }
    }
    float logit = best_cos * anchor_exp_scale[static_cast<size_t>(a)] +
                  anchor_bias[static_cast<size_t>(a)];
    float prob = 1.0f / (1.0f + std::exp(-logit));
    if (prob > match_thr) {
      std::vector<float> b1(boxes.data() + static_cast<size_t>(a) * 4,
                            boxes.data() + static_cast<size_t>(a) * 4 + 4);
      rescale_bboxes_inplace(b1, lb.ratio, lb.pad_left, lb.pad_top, rgb.width, rgb.height);
      final_dets.push_back(
          AnyDet{best_c, prob, obj_scores[static_cast<size_t>(a)], {b1[0], b1[1], b1[2], b1[3]}});
    }
  }
  std::stable_sort(final_dets.begin(), final_dets.end(), [](const AnyDet& x, const AnyDet& y) {
    return x.score > y.score;
  });

  double e2e_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();

  std::ostringstream js;
  js << std::fixed << std::setprecision(4);
  js << "{\"pipeline\":\"anything\",\"image_size\":[" << rgb.width << "," << rgb.height << "]"
     << ",\"uni_gpu_ms\":" << uni_gpu_ms
     << ",\"e2e_ms\":" << e2e_ms
     << ",\"detections\":[";
  for (size_t i = 0; i < final_dets.size(); ++i) {
    if (i > 0) js << ",";
    int lid = final_dets[i].label_id;
    std::string lname =
        (lid >= 0 && static_cast<size_t>(lid) < vocab_names.size()) ? vocab_names[static_cast<size_t>(lid)] : std::to_string(lid);
    js << "{\"label_id\":" << lid << ",\"label\":\"" << json_escape(lname) << "\""
       << ",\"score\":" << final_dets[i].score << ",\"objectness\":" << final_dets[i].obj
       << ",\"bbox\":[" << final_dets[i].box[0] << "," << final_dets[i].box[1] << ","
       << final_dets[i].box[2] << "," << final_dets[i].box[3] << "]}";
  }
  js << "]}";
  std::string json_str = js.str();
  if (!json_out_path.empty()) write_binary_file(json_out_path, json_str.data(), json_str.size());
  std::cout << json_str << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string pipeline;
    std::string plugin_path;
    std::string manifest_path;
    std::string vhlo_path;
    std::string aot_path;
    std::string aot_cache_path;
    std::string save_aot_path;
    std::string weights_override;
    int warmup = 3;
    int iters = 20;

    // End-to-end pipeline flags
    std::string image_path;
    std::string query;
    std::string caption;
    std::string prompts_csv;
    std::string uni_manifest, uni_vhlo, uni_aot, uni_aot_cache;
    std::string ref_manifest, ref_vhlo, ref_aot, ref_aot_cache;
    std::string text_manifest, text_vhlo, text_aot, text_aot_cache;
    std::string vis_manifest, vis_vhlo, vis_aot, vis_aot_cache;
    std::string tokenizer_dir;
    std::string qwen_dir, xlmr_dir, test_text;
    std::string vocab_npy, vocab_json;
    std::string json_out;
    std::string batch_jsonl;
    int batch_warmup = 1;
    bool sequential_vram = false;
    bool check_artifacts = false;
    bool check_inputs = false;
    float score_thr = -1.0f;
    float match_thr = 0.4f;
    float iou_thr = 0.7f;
    PjrtClientOptions client_opts{};

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto need = [&](const std::string& flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
      };
      if (arg == "--pipeline") pipeline = need(arg);
      else if (arg == "--plugin") plugin_path = need(arg);
      else if (arg == "--check-artifacts") check_artifacts = true;
      else if (arg == "--check-inputs") check_inputs = true;
      else if (arg == "--preallocate") client_opts.preallocate = true;
      else if (arg == "--no-preallocate") client_opts.preallocate = false;
      else if (arg == "--allocator") client_opts.allocator = need(arg);
      else if (arg == "--memory-fraction") client_opts.memory_fraction = std::stof(need(arg));
      else if (arg == "--manifest") manifest_path = need(arg);
      else if (arg == "--vhlo") vhlo_path = need(arg);
      else if (arg == "--aot") aot_path = need(arg);
      else if (arg == "--aot-cache") aot_cache_path = need(arg);
      else if (arg == "--save-aot") save_aot_path = need(arg);
      else if (arg == "--weights") weights_override = need(arg);
      else if (arg == "--warmup") warmup = std::stoi(need(arg));
      else if (arg == "--iters") iters = std::stoi(need(arg));
      else if (arg == "--image") image_path = need(arg);
      else if (arg == "--query") query = need(arg);
      else if (arg == "--caption") caption = need(arg);
      else if (arg == "--prompts") prompts_csv = need(arg);
      else if (arg == "--uni-manifest") uni_manifest = need(arg);
      else if (arg == "--uni-vhlo") uni_vhlo = need(arg);
      else if (arg == "--uni-aot") uni_aot = need(arg);
      else if (arg == "--uni-aot-cache") uni_aot_cache = need(arg);
      else if (arg == "--ref-manifest") ref_manifest = need(arg);
      else if (arg == "--ref-vhlo") ref_vhlo = need(arg);
      else if (arg == "--ref-aot") ref_aot = need(arg);
      else if (arg == "--ref-aot-cache") ref_aot_cache = need(arg);
      else if (arg == "--text-manifest") text_manifest = need(arg);
      else if (arg == "--text-vhlo") text_vhlo = need(arg);
      else if (arg == "--text-aot") text_aot = need(arg);
      else if (arg == "--text-aot-cache") text_aot_cache = need(arg);
      else if (arg == "--vision-manifest") vis_manifest = need(arg);
      else if (arg == "--vision-vhlo") vis_vhlo = need(arg);
      else if (arg == "--vision-aot") vis_aot = need(arg);
      else if (arg == "--vision-aot-cache") vis_aot_cache = need(arg);
      else if (arg == "--tokenizer-dir") tokenizer_dir = need(arg);
      else if (arg == "--qwen-dir") qwen_dir = need(arg);
      else if (arg == "--xlmr-dir") xlmr_dir = need(arg);
      else if (arg == "--text") test_text = need(arg);
      else if (arg == "--vocab-npy") vocab_npy = need(arg);
      else if (arg == "--vocab-json") vocab_json = need(arg);
      else if (arg == "--json-out") json_out = need(arg);
      else if (arg == "--batch-jsonl") batch_jsonl = need(arg);
      else if (arg == "--batch-warmup") batch_warmup = std::stoi(need(arg));
      else if (arg == "--sequential-vram") sequential_vram = true;
      else if (arg == "--score-thr") score_thr = std::stof(need(arg));
      else if (arg == "--match-thr") match_thr = std::stof(need(arg));
      else if (arg == "--iou-thr") iou_thr = std::stof(need(arg));
      else throw std::runtime_error("Unknown argument: " + arg);
    }

    // Fast CPU-only artifact & bounds verification CLI (no GPU plugin required).
    if (check_artifacts) {
      if (manifest_path.empty() && weights_override.empty()) {
        throw std::runtime_error("--check-artifacts requires --manifest and/or --weights");
      }
      if (!manifest_path.empty()) {
        const bool req_exec = !vhlo_path.empty() || !aot_path.empty() || !aot_cache_path.empty();
        Manifest m = validate_manifest_artifacts(
            manifest_path,
            vhlo_path,
            aot_path,
            aot_cache_path,
            weights_override,
            req_exec,
            check_inputs);
        std::cout << "{\"status\":\"ok\",\"weights\":" << m.weights.size()
                  << ",\"inputs\":" << m.inputs.size()
                  << ",\"outputs\":" << m.outputs.size() << "}\n";
      } else {
        SafeTensorsFile st = SafeTensorsFile::open(weights_override);
        std::cout << "{\"status\":\"ok\",\"tensors\":" << st.entries.size()
                  << ",\"data_offset\":" << st.data_offset << "}\n";
      }
      return 0;
    }

    // Fast CPU-only tokenizer verification CLI (no GPU plugin required).
    if (pipeline == "test-tokenizers") {
      std::ostringstream os;
      os << "{";
      bool first = true;
      if (!qwen_dir.empty()) {
        Qwen3VLTokenizer qt(qwen_dir);
        auto qids = qt.encode(test_text);
        os << "\"qwen_ids\":[";
        for (size_t i = 0; i < qids.size(); ++i) os << (i ? "," : "") << qids[i];
        os << "]";
        first = false;
      }
      if (!xlmr_dir.empty()) {
        XLMRobertaTokenizer xt(xlmr_dir);
        auto xids = xt.encode_single(test_text);
        if (!first) os << ",";
        os << "\"xlmr_ids\":[";
        for (size_t i = 0; i < xids.size(); ++i) os << (i ? "," : "") << xids[i];
        os << "]";
      }
      os << "}";
      std::cout << os.str() << "\n";
      return 0;
    }

    // Fast CPU-only host preprocessing & NMS parity verification CLI (no GPU plugin required).
    if (pipeline == "test-host-helpers") {
      auto sr1 = smart_resize_cpp(333, 500);
      auto sr2 = smart_resize_cpp(120, 180);
      auto sr3 = smart_resize_cpp(2400, 3600);

      // Odd-padding letterbox & rescale test on deterministic 18x30 RGB image -> 32x32
      RgbImage lb_src;
      lb_src.height = 18;
      lb_src.width = 30;
      lb_src.rgb.resize(static_cast<size_t>(18 * 30 * 3));
      for (int y = 0; y < lb_src.height; ++y) {
        for (int x = 0; x < lb_src.width; ++x) {
          for (int c = 0; c < 3; ++c) {
            lb_src.rgb[static_cast<size_t>((y * lb_src.width + x) * 3 + c)] =
                static_cast<uint8_t>((y * 7 + x * 13 + c * 53) & 0xFF);
          }
        }
      }
      LetterboxResult lb = letterbox_image(lb_src, 32, 32);
      std::vector<float> boxes_to_rescale = {2.0f, 7.0f, 28.0f, 24.0f, 0.0f, 0.0f, 32.0f, 32.0f};
      rescale_bboxes_inplace(
          boxes_to_rescale, lb.ratio, lb.pad_left, lb.pad_top, lb_src.width, lb_src.height);

      // Qwen3-VL patchify test on deterministic 32x64 RGB image (grid_h=2, grid_w=4 -> 8x1536)
      RgbImage patch_src;
      patch_src.height = 32;
      patch_src.width = 64;
      patch_src.rgb.resize(static_cast<size_t>(32 * 64 * 3));
      for (int y = 0; y < patch_src.height; ++y) {
        for (int x = 0; x < patch_src.width; ++x) {
          for (int c = 0; c < 3; ++c) {
            patch_src.rgb[static_cast<size_t>((y * patch_src.width + x) * 3 + c)] =
                static_cast<uint8_t>((y * 11 + x * 17 + c * 31) & 0xFF);
          }
        }
      }
      std::vector<float> patches = patchify_image_cpp(patch_src);

      // Vision grid bilinear taps & M-RoPE 3D positions for grid_h=4, grid_w=6 (llm_h=2, llm_w=3)
      VisionGridTables vg = precompute_vision_grid_cpp(4, 6);
      const std::vector<int32_t> mrope_ids = {
          101, 102, 151655, 151655, 151655, 151655, 151655, 151655, 201, 202, 151643, 151643};
      std::vector<int32_t> mrope_pos =
          compute_mrope_position_ids_cpp(mrope_ids.data(), /*valid_seq_len=*/10, /*seq_pad=*/12, 4, 6);

      // Class-aware NMS with overlapping same-class suppression + cross-class retention
      const std::vector<float> nms_boxes = {
          10.0f, 10.0f, 50.0f, 50.0f,
          12.0f, 12.0f, 48.0f, 48.0f,
          10.0f, 10.0f, 50.0f, 50.0f,
          100.0f, 100.0f, 140.0f, 140.0f,
          102.0f, 102.0f, 138.0f, 138.0f,
          200.0f, 200.0f, 220.0f, 220.0f,
      };
      const std::vector<float> nms_scores = {
          0.92f, 0.10f,
          0.85f, 0.05f,
          0.15f, 0.88f,
          0.02f, 0.76f,
          0.01f, 0.60f,
          0.03f, 0.04f,
      };
      NmsDetections nms = host_batched_nms_cpp(
          nms_boxes.data(), nms_scores.data(), /*num_anchors=*/6, /*num_classes=*/2,
          /*score_thr=*/0.1f, /*iou_thr=*/0.5f, /*pre_nms_topk=*/100, /*max_dets=*/10);

      auto emit_fvec = [](std::ostringstream& os, const std::vector<float>& v) {
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) os << (i ? "," : "") << v[i];
        os << "]";
      };
      auto emit_ivec = [](std::ostringstream& os, const std::vector<int32_t>& v) {
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) os << (i ? "," : "") << v[i];
        os << "]";
      };

      std::ostringstream os;
      os << std::setprecision(9);
      os << "{\"smart_resize\":[[" << sr1.first << "," << sr1.second << "],["
         << sr2.first << "," << sr2.second << "],[" << sr3.first << "," << sr3.second << "]]"
         << ",\"letterbox\":{\"ratio\":" << lb.ratio << ",\"pad_left\":" << lb.pad_left
         << ",\"pad_top\":" << lb.pad_top << ",\"nhwc\":";
      emit_fvec(os, lb.nhwc_f32);
      os << "},\"rescaled_bboxes\":";
      emit_fvec(os, boxes_to_rescale);
      os << ",\"patches\":";
      emit_fvec(os, patches);
      os << ",\"vision_grid\":{\"interp_indices\":";
      emit_ivec(os, vg.interp_indices);
      os << ",\"interp_weights\":";
      emit_fvec(os, vg.interp_weights);
      os << ",\"vision_pos_ids\":";
      emit_ivec(os, vg.vision_pos_ids);
      os << "},\"mrope_pos\":";
      emit_ivec(os, mrope_pos);
      os << ",\"nms\":{\"bboxes\":";
      emit_fvec(os, nms.bboxes);
      os << ",\"scores\":";
      emit_fvec(os, nms.scores);
      os << ",\"labels\":";
      emit_ivec(os, nms.labels);
      os << "}}";
      std::cout << os.str() << "\n";
      return 0;
    }

    if (!pipeline.empty()) {
      if (plugin_path.empty() || (image_path.empty() && batch_jsonl.empty())) {
        throw std::runtime_error("--pipeline requires --plugin and (--image or --batch-jsonl)");
      }
      // Validate pipeline manifests & safetensors BEFORE dlopen(plugin_path) (J-FFI-BOUNDARY).
      if (pipeline == "ref") {
        (void)validate_manifest_artifacts(
            uni_manifest, uni_vhlo, uni_aot, uni_aot_cache, "", /*require_exec_artifact=*/true);
        (void)validate_manifest_artifacts(
            ref_manifest, ref_vhlo, ref_aot, ref_aot_cache, "", /*require_exec_artifact=*/true);
      } else if (pipeline == "wedetect") {
        (void)validate_manifest_artifacts(
            text_manifest, text_vhlo, text_aot, text_aot_cache, "", /*require_exec_artifact=*/true);
        (void)validate_manifest_artifacts(
            vis_manifest, vis_vhlo, vis_aot, vis_aot_cache, "", /*require_exec_artifact=*/true);
      } else if (pipeline == "anything") {
        (void)validate_manifest_artifacts(
            uni_manifest, uni_vhlo, uni_aot, uni_aot_cache, "", /*require_exec_artifact=*/true);
      } else {
        throw std::runtime_error("Unsupported --pipeline mode: " + pipeline);
      }

      PjrtContext ctx(plugin_path, client_opts);
      if (pipeline == "ref") {
        return run_pipeline_ref(
            ctx,
            image_path,
            query,
            caption,
            uni_manifest,
            uni_vhlo,
            uni_aot,
            uni_aot_cache,
            ref_manifest,
            ref_vhlo,
            ref_aot,
            ref_aot_cache,
            tokenizer_dir,
            score_thr < 0.0f ? 0.3f : score_thr,
            json_out,
            batch_jsonl,
            batch_warmup,
            sequential_vram);
      }
      if (pipeline == "wedetect") {
        return run_pipeline_wedetect(
            ctx,
            image_path,
            prompts_csv,
            text_manifest,
            text_vhlo,
            text_aot,
            text_aot_cache,
            vis_manifest,
            vis_vhlo,
            vis_aot,
            vis_aot_cache,
            tokenizer_dir,
            score_thr < 0.0f ? 0.3f : score_thr,
            iou_thr,
            json_out,
            batch_jsonl,
            batch_warmup,
            sequential_vram);
      }
      if (pipeline == "anything") {
        if (!batch_jsonl.empty()) {
          throw std::runtime_error("--pipeline anything does not support --batch-jsonl");
        }
        if (image_path.empty()) {
          throw std::runtime_error("--pipeline anything requires --image");
        }
        return run_pipeline_anything(
            ctx,
            image_path,
            uni_manifest,
            uni_vhlo,
            uni_aot,
            uni_aot_cache,
            vocab_npy,
            vocab_json,
            score_thr < 0.0f ? 0.1f : score_thr,
            match_thr,
            iou_thr,
            json_out);
      }
      throw std::runtime_error("Unsupported --pipeline mode: " + pipeline);
    }

    // Default Single-Manifest Benchmark & Golden Verification Mode
    if (plugin_path.empty() || manifest_path.empty() ||
        (vhlo_path.empty() && aot_path.empty() && aot_cache_path.empty())) {
      std::cerr << "Usage:\n"
                << "  1) Single-model benchmark:\n"
                << "     wedetect_pjrt_runner --plugin <xla_cuda_plugin.so> --manifest <manifest.txt> "
                   "(--vhlo <m.vhlo> | --aot <m.pjrt> | --aot-cache <c.pjrt>) [--save-aot <o.pjrt>] "
                   "[--weights <override.safetensors>] [--warmup 3] [--iters 20]\n"
                << "  2) End-to-end zero-Python pipelines:\n"
                << "     wedetect_pjrt_runner --pipeline <ref|wedetect|anything> --plugin <plugin.so> "
                   "--image <img.jpg|png> ...\n"
                << "  3) Plugin-free artifact & bounds validation:\n"
                << "     wedetect_pjrt_runner --check-artifacts (--weights <w.safetensors> | "
                   "--manifest <manifest.txt> [--vhlo <m.vhlo>] [--check-inputs])\n";
      return 1;
    }

    if (iters < 1) {
      throw std::runtime_error("--iters must be >= 1 in benchmark mode");
    }

    // Validate manifest, safetensors header/bounds, executable file, and input .bin files BEFORE dlopen.
    (void)validate_manifest_artifacts(
        manifest_path,
        vhlo_path,
        aot_path,
        aot_cache_path,
        weights_override,
        /*require_exec_artifact=*/true,
        /*check_inputs=*/true);

    auto t_start = std::chrono::steady_clock::now();
    PjrtContext ctx(plugin_path, client_opts);
    PjrtModelSession sess(
        ctx, manifest_path, vhlo_path, aot_path, aot_cache_path, save_aot_path, weights_override);

    PjrtBufferVecGuard rt_inputs_guard{ctx.api, {}};
    rt_inputs_guard.bufs.reserve(sess.manifest.inputs.size());
    for (const auto& inp : sess.manifest.inputs) {
      auto bytes = read_binary_file(inp.path);
      const size_t expected = checked_expected_bytes(inp.dtype, inp.dims);
      if (bytes.size() != expected) {
        throw std::runtime_error("Input file '" + inp.path + "' byte size mismatch: got " +
                                 std::to_string(bytes.size()) + ", expected " +
                                 std::to_string(expected));
      }
      rt_inputs_guard.bufs.push_back(
          upload_buffer(ctx.api, ctx.client, ctx.device, bytes.data(), inp.dtype, inp.dims));
    }

    PjrtBufferVecGuard final_outputs_guard{ctx.api, {}};
    for (int i = 0; i < warmup; ++i) {
      sess.execute_device_inputs(rt_inputs_guard.bufs, false, final_outputs_guard.bufs);
    }

    std::vector<double> lat_ms;
    lat_ms.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      sess.execute_device_inputs(rt_inputs_guard.bufs, i == iters - 1, final_outputs_guard.bufs);
      auto t1 = std::chrono::steady_clock::now();
      lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    for (size_t i = 0; i < final_outputs_guard.bufs.size(); ++i) {
      auto host_out = download_buffer_to_host(ctx.api, final_outputs_guard.bufs[i]);
      write_binary_file(sess.manifest.outputs[i].path, host_out.data(), host_out.size());
    }

    std::sort(lat_ms.begin(), lat_ms.end());
    double mean_ms = std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0) / lat_ms.size();
    double p50_ms = lat_ms[lat_ms.size() / 2];
    double min_ms = lat_ms.front();
    double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();

    std::cout << "[PJRT-C++] mode=" << sess.load_mode
              << " | load_ms=" << sess.load_ms
              << " | weight_upload_ms=" << sess.weight_ms
              << " | mean_ms=" << mean_ms
              << " | p50_ms=" << p50_ms
              << " | min_ms=" << min_ms
              << " | FPS=" << (1000.0 / p50_ms)
              << " | total_process_ms=" << total_ms << "\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[PJRT-C++ ERROR] " << ex.what() << "\n";
    return 2;
  }
}
