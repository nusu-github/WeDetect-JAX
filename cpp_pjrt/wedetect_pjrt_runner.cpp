// Zero-Python Direct PJRT C API GPU runner for WeDetect & WeDetect-Ref.
//
// Engineering contract (J-FFI-BOUNDARY):
//   All model math lives in the exported StableHLO VHLO graph or AOT .pjrt executable.
//   This binary strictly handles PJRT plugin lifecycle, Safetensors/host buffer marshaling,
//   GPU execution timing, and PJRT_Error status translation.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "xla/pjrt/c/pjrt_c_api.h"

namespace {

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
  if (s == "F32" || s == "float32") return PJRT_Buffer_Type_F32;
  if (s == "F16" || s == "float16") return PJRT_Buffer_Type_F16;
  if (s == "BF16" || s == "bfloat16") return PJRT_Buffer_Type_BF16;
  if (s == "I32" || s == "S32" || s == "int32") return PJRT_Buffer_Type_S32;
  if (s == "I64" || s == "S64" || s == "int64") return PJRT_Buffer_Type_S64;
  if (s == "U8" || s == "uint8") return PJRT_Buffer_Type_U8;
  if (s == "I8" || s == "S8" || s == "int8") return PJRT_Buffer_Type_S8;
  if (s == "BOOL" || s == "bool") return PJRT_Buffer_Type_PRED;
  if (s == "F8_E4M3" || s == "float8_e4m3fn") return PJRT_Buffer_Type_F8E4M3FN;
  throw std::runtime_error("Unsupported dtype string: " + s);
}

std::vector<char> read_binary_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Failed to open file: " + path);
  std::streamsize sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<char> buf(static_cast<size_t>(sz));
  if (sz > 0 && !ifs.read(buf.data(), sz)) {
    throw std::runtime_error("Failed to read file: " + path);
  }
  return buf;
}

void write_binary_file(const std::string& path, const void* data, size_t nbytes) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) throw std::runtime_error("Failed to open for write: " + path);
  ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
}

// Minimal, zero-dependency Safetensors header parser (reads uint64 header_len + JSON).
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
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open safetensors: " + file_path);

    uint64_t header_len = 0;
    ifs.read(reinterpret_cast<char*>(&header_len), sizeof(uint64_t));
    std::string hdr(header_len, '\0');
    ifs.read(hdr.data(), static_cast<std::streamsize>(header_len));
    st.data_offset = 8 + header_len;

    // Parse flat JSON object of {"tensor_name": {"dtype":"...", "shape":[...], "data_offsets":[a,b]}}
    size_t pos = 0;
    auto skip_ws = [&]() {
      while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t' || hdr[pos] == ','))
        ++pos;
    };
    auto parse_str = [&]() -> std::string {
      skip_ws();
      if (pos >= hdr.size() || hdr[pos] != '"') throw std::runtime_error("Safetensors JSON: expected '\"'");
      ++pos;
      std::string out;
      while (pos < hdr.size() && hdr[pos] != '"') {
        if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
        out.push_back(hdr[pos++]);
      }
      ++pos;
      return out;
    };
    auto parse_uint = [&]() -> uint64_t {
      skip_ws();
      size_t start = pos;
      while (pos < hdr.size() && (hdr[pos] >= '0' && hdr[pos] <= '9')) ++pos;
      return std::stoull(hdr.substr(start, pos - start));
    };
    auto skip_obj = [&]() {
      int depth = 0;
      bool in_str = false;
      while (pos < hdr.size()) {
        char c = hdr[pos++];
        if (c == '"' && (pos < 2 || hdr[pos - 2] != '\\')) in_str = !in_str;
        if (!in_str) {
          if (c == '{') ++depth;
          else if (c == '}') {
            if (--depth == 0) break;
          }
        }
      }
    };

    skip_ws();
    if (pos < hdr.size() && hdr[pos] == '{') ++pos;
    while (pos < hdr.size()) {
      skip_ws();
      if (pos >= hdr.size() || hdr[pos] == '}') break;
      std::string key = parse_str();
      skip_ws();
      if (hdr[pos] == ':') ++pos;
      skip_ws();
      if (key == "__metadata__") {
        skip_obj();
        continue;
      }
      if (hdr[pos] != '{') throw std::runtime_error("Safetensors JSON: expected '{'");
      ++pos;
      SafeTensorEntry entry;
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == '}') {
          ++pos;
          break;
        }
        std::string field = parse_str();
        skip_ws();
        if (hdr[pos] == ':') ++pos;
        skip_ws();
        if (field == "dtype") {
          entry.dtype = parse_str();
        } else if (field == "shape") {
          if (hdr[pos] == '[') ++pos;
          while (pos < hdr.size()) {
            skip_ws();
            if (hdr[pos] == ']') {
              ++pos;
              break;
            }
            entry.shape.push_back(static_cast<int64_t>(parse_uint()));
          }
        } else if (field == "data_offsets") {
          if (hdr[pos] == '[') ++pos;
          entry.begin = parse_uint();
          skip_ws();
          entry.end = parse_uint();
          skip_ws();
          if (hdr[pos] == ']') ++pos;
        }
      }
      st.entries[key] = std::move(entry);
    }
    return st;
  }
};

struct TensorSpec {
  std::string kind;  // "WEIGHT", "INPUT", "OUTPUT"
  std::string name;
  PJRT_Buffer_Type dtype;
  std::vector<int64_t> dims;
  std::string path;  // raw .bin path for INPUT / OUTPUT
};

struct Manifest {
  std::string weights_safetensors;
  std::vector<TensorSpec> weights;
  std::vector<TensorSpec> inputs;
  std::vector<TensorSpec> outputs;
};

Manifest load_manifest(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Failed to open manifest: " + path);
  Manifest m;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag == "SAFETENSORS") {
      iss >> m.weights_safetensors;
    } else if (tag == "WEIGHT" || tag == "INPUT" || tag == "OUTPUT") {
      TensorSpec ts;
      ts.kind = tag;
      std::string dtype_s, shape_s;
      iss >> ts.name >> dtype_s >> shape_s;
      if (tag != "WEIGHT") iss >> ts.path;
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
  return m;
}

// RAII POSIX mmap wrapper for zero-copy pipelined Safetensors -> GPU DMA upload.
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
      // Hint sequential prefetch to kernel page cache for large 2B/4B Safetensors weights.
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
  // Keep host mmap alive until all queued async DMA events finish.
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

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string plugin_path;
    std::string manifest_path;
    std::string vhlo_path;
    std::string aot_path;
    std::string save_aot_path;
    int warmup = 3;
    int iters = 20;

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto need = [&](const std::string& flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
      };
      if (arg == "--plugin") plugin_path = need(arg);
      else if (arg == "--manifest") manifest_path = need(arg);
      else if (arg == "--vhlo") vhlo_path = need(arg);
      else if (arg == "--aot") aot_path = need(arg);
      else if (arg == "--save-aot") save_aot_path = need(arg);
      else if (arg == "--warmup") warmup = std::stoi(need(arg));
      else if (arg == "--iters") iters = std::stoi(need(arg));
      else throw std::runtime_error("Unknown argument: " + arg);
    }

    if (plugin_path.empty() || manifest_path.empty() || (vhlo_path.empty() && aot_path.empty())) {
      std::cerr << "Usage: wedetect_pjrt_runner --plugin <xla_cuda_plugin.so> --manifest <manifest.txt> "
                   "(--vhlo <model.vhlo> | --aot <model.pjrt>) [--save-aot <out.pjrt>] "
                   "[--warmup 3] [--iters 20]\n";
      return 1;
    }

    auto t_start = std::chrono::steady_clock::now();

    // 1. Load PJRT CUDA plugin via dlopen
    void* handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
    using GetPjRtApiFn = const PJRT_Api* (*)();
    auto get_api = reinterpret_cast<GetPjRtApiFn>(dlsym(handle, "GetPjrtApi"));
    if (!get_api) get_api = reinterpret_cast<GetPjRtApiFn>(dlsym(handle, "GetPjRtApi"));
    if (!get_api) throw std::runtime_error("dlsym(GetPjrtApi/GetPjRtApi) failed");
    const PJRT_Api* api = get_api();

    PJRT_Plugin_Initialize_Args init_args{};
    init_args.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
    check_pjrt(api, api->PJRT_Plugin_Initialize(&init_args), "Plugin_Initialize");

    PJRT_Client_Create_Args client_args{};
    client_args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    check_pjrt(api, api->PJRT_Client_Create(&client_args), "Client_Create");
    PJRT_Client* client = client_args.client;

    PJRT_Client_AddressableDevices_Args dev_args{};
    dev_args.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    dev_args.client = client;
    check_pjrt(api, api->PJRT_Client_AddressableDevices(&dev_args), "AddressableDevices");
    if (dev_args.num_addressable_devices == 0) {
      throw std::runtime_error("No addressable PJRT GPU devices found");
    }
    PJRT_Device* device = dev_args.addressable_devices[0];

    // 2. Compile StableHLO VHLO or deserialize AOT .pjrt executable
    auto t_load0 = std::chrono::steady_clock::now();
    PJRT_LoadedExecutable* loaded_exec = nullptr;
    if (!aot_path.empty()) {
      auto aot_bytes = read_binary_file(aot_path);
      PJRT_Executable_DeserializeAndLoad_Args d_args{};
      d_args.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
      d_args.client = client;
      d_args.serialized_executable = aot_bytes.data();
      d_args.serialized_executable_size = aot_bytes.size();
      check_pjrt(api, api->PJRT_Executable_DeserializeAndLoad(&d_args), "DeserializeAndLoad");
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

      // Minimal protobuf wire encoding of xla.CompileOptionsProto:
      //   field 3 (executable_build_options, tag 0x1a, len 4):
      //     field 4 (num_replicas = 1,   tag 0x20, val 0x01)
      //     field 5 (num_partitions = 1, tag 0x28, val 0x01)
      // Required because PJRT_Client_Compile defaults num_replicas to 0, which fails
      // DeviceAssignment validation on single-GPU execution.
      static const unsigned char kSingleGpuCompileOpts[] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};

      PJRT_Client_Compile_Args c_args{};
      c_args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
      c_args.client = client;
      c_args.program = &prog;
      c_args.compile_options = reinterpret_cast<const char*>(kSingleGpuCompileOpts);
      c_args.compile_options_size = sizeof(kSingleGpuCompileOpts);
      check_pjrt(api, api->PJRT_Client_Compile(&c_args), "Client_Compile");
      loaded_exec = c_args.executable;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    // Optional: serialize AOT .pjrt cache for millisecond startup on future runs
    PJRT_LoadedExecutable_GetExecutable_Args get_exec_args{};
    get_exec_args.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
    get_exec_args.loaded_executable = loaded_exec;
    check_pjrt(api, api->PJRT_LoadedExecutable_GetExecutable(&get_exec_args), "GetExecutable");
    PJRT_Executable* raw_exec = get_exec_args.executable;

    if (!save_aot_path.empty()) {
      PJRT_Executable_Serialize_Args ser_args{};
      ser_args.struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE;
      ser_args.executable = raw_exec;
      check_pjrt(api, api->PJRT_Executable_Serialize(&ser_args), "Executable_Serialize");
      write_binary_file(save_aot_path, ser_args.serialized_bytes, ser_args.serialized_bytes_size);
      std::cout << "[PJRT] Saved AOT executable -> " << save_aot_path
                << " (" << (ser_args.serialized_bytes_size / 1e6) << " MB)\n";
      ser_args.serialized_executable_deleter(ser_args.serialized_executable);
    }

    PJRT_Executable_NumOutputs_Args nout_args{};
    nout_args.struct_size = PJRT_Executable_NumOutputs_Args_STRUCT_SIZE;
    nout_args.executable = raw_exec;
    check_pjrt(api, api->PJRT_Executable_NumOutputs(&nout_args), "Executable_NumOutputs");
    size_t num_outputs = nout_args.num_outputs;

    // 3. Load manifest and upload persistent weight buffers directly from Safetensors
    Manifest manifest = load_manifest(manifest_path);
    std::vector<PJRT_Buffer*> arg_buffers;
    arg_buffers.reserve(manifest.weights.size() + manifest.inputs.size());

    auto t_w0 = std::chrono::steady_clock::now();
    if (!manifest.weights.empty()) {
      SafeTensorsFile st = SafeTensorsFile::open(manifest.weights_safetensors);
      MappedFile mf(st.path);
      const char* base = static_cast<const char*>(mf.ptr);
      std::vector<PJRT_Event*> pending_events;
      pending_events.reserve(manifest.weights.size());
      for (const auto& w : manifest.weights) {
        auto it = st.entries.find(w.name);
        if (it == st.entries.end()) {
          throw std::runtime_error("Weight key not found in safetensors: " + w.name);
        }
        const auto& e = it->second;
        const void* tensor_ptr = base + st.data_offset + e.begin;
        PJRT_Event* ev = nullptr;
        arg_buffers.push_back(upload_buffer_async(api, client, device, tensor_ptr, w.dtype, w.dims, &ev));
        if (ev) pending_events.push_back(ev);
      }
      // Await all pipelined H2D DMA transfers before unmapping the Safetensors file.
      for (PJRT_Event* ev : pending_events) {
        await_and_destroy_event(api, ev, "WeightUpload.await");
      }
    }
    auto t_w1 = std::chrono::steady_clock::now();
    double weight_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();

    // 4. Upload per-request input buffers
    for (const auto& inp : manifest.inputs) {
      auto bytes = read_binary_file(inp.path);
      arg_buffers.push_back(upload_buffer(api, client, device, bytes.data(), inp.dtype, inp.dims));
    }

    // 5. Execute helper
    auto run_once = [&](bool keep_outputs, std::vector<PJRT_Buffer*>& out_bufs) {
      out_bufs.assign(num_outputs, nullptr);
      PJRT_Buffer* const* arg_lists[1] = {arg_buffers.data()};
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
      ex_args.num_args = arg_buffers.size();
      ex_args.output_lists = out_lists;
      ex_args.device_complete_events = complete_events;

      check_pjrt(api, api->PJRT_LoadedExecutable_Execute(&ex_args), "LoadedExecutable_Execute");
      await_and_destroy_event(api, complete_events[0], "Execute.await");

      if (!keep_outputs) {
        for (PJRT_Buffer* b : out_bufs) destroy_buffer(api, b);
        out_bufs.clear();
      }
    };

    std::vector<PJRT_Buffer*> final_outputs;
    for (int i = 0; i < warmup; ++i) {
      run_once(false, final_outputs);
    }

    std::vector<double> lat_ms;
    lat_ms.reserve(iters);
    for (int i = 0; i < iters; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      run_once(i == iters - 1, final_outputs);
      auto t1 = std::chrono::steady_clock::now();
      lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // 6. Copy outputs back to host and save to .bin
    if (final_outputs.size() != manifest.outputs.size()) {
      throw std::runtime_error("Output count mismatch: executable=" +
                               std::to_string(final_outputs.size()) + " manifest=" +
                               std::to_string(manifest.outputs.size()));
    }
    for (size_t i = 0; i < final_outputs.size(); ++i) {
      PJRT_Buffer_ToHostBuffer_Args q_args{};
      q_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
      q_args.src = final_outputs[i];
      q_args.dst = nullptr;
      check_pjrt(api, api->PJRT_Buffer_ToHostBuffer(&q_args), "ToHostBuffer.query");

      std::vector<char> host_out(q_args.dst_size);
      PJRT_Buffer_ToHostBuffer_Args c_args{};
      c_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
      c_args.src = final_outputs[i];
      c_args.dst = host_out.data();
      c_args.dst_size = host_out.size();
      check_pjrt(api, api->PJRT_Buffer_ToHostBuffer(&c_args), "ToHostBuffer.copy");
      await_and_destroy_event(api, c_args.event, "ToHostBuffer.await");

      write_binary_file(manifest.outputs[i].path, host_out.data(), host_out.size());
      destroy_buffer(api, final_outputs[i]);
    }

    // Stats
    std::sort(lat_ms.begin(), lat_ms.end());
    double mean_ms = std::accumulate(lat_ms.begin(), lat_ms.end(), 0.0) / lat_ms.size();
    double p50_ms = lat_ms[lat_ms.size() / 2];
    double min_ms = lat_ms.front();
    double total_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_start)
                          .count();

    std::cout << "[PJRT-C++] mode=" << (!aot_path.empty() ? "AOT" : "VHLO-compile")
              << " | load_ms=" << load_ms
              << " | weight_upload_ms=" << weight_ms
              << " | mean_ms=" << mean_ms
              << " | p50_ms=" << p50_ms
              << " | min_ms=" << min_ms
              << " | FPS=" << (1000.0 / p50_ms)
              << " | total_process_ms=" << total_ms << "\n";

    // Cleanup
    for (PJRT_Buffer* b : arg_buffers) destroy_buffer(api, b);

    PJRT_Executable_Destroy_Args ed_args{};
    ed_args.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE;
    ed_args.executable = raw_exec;
    check_pjrt(api, api->PJRT_Executable_Destroy(&ed_args), "Executable_Destroy");

    PJRT_LoadedExecutable_Destroy_Args led_args{};
    led_args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
    led_args.executable = loaded_exec;
    check_pjrt(api, api->PJRT_LoadedExecutable_Destroy(&led_args), "LoadedExecutable_Destroy");

    PJRT_Client_Destroy_Args cd_args{};
    cd_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    cd_args.client = client;
    check_pjrt(api, api->PJRT_Client_Destroy(&cd_args), "Client_Destroy");

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "[PJRT-C++ ERROR] " << ex.what() << "\n";
    return 2;
  }
}
