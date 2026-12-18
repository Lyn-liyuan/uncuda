// Official NVIDIA CUDA Stack Single-Frame RF-DETR Benchmark & Golden Verifier for Jetson
//
// Benchmarks end-to-end single-frame RF-DETR object detection using JetPack's official pre-installed
// NVIDIA CUDA runtime & acceleration libraries (`libcudart` + `libcublas` + `libcudnn`, plus optional
// `-DUSE_TENSORRT` `libnvinfer` + `libnvonnxparser`) on identical `.rfdw` weights, resolution (`384x384`),
// and test image (`input.ppm`, `640x425`) against Zero-CUDA `uncuda`.
//
// Build (CUDA + cuBLAS + cuDNN, e.g. sm_53 Jetson or sm_70 Tesla V100):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++14 -arch=sm_53 tools/cuda_official_bench.cu \
//     -o cuda_official_bench -lcudart -lcublas -lcudnn
//
// Build (with TensorRT 8.2 support):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++14 -arch=sm_53 -DUSE_TENSORRT \
//     -I/usr/include/aarch64-linux-gnu -L/usr/lib/aarch64-linux-gnu \
//     tools/cuda_official_bench.cu -o cuda_official_bench \
//     -lcudart -lcublas -lcudnn -lnvinfer -lnvonnxparser

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cudnn.h>

#ifdef USE_TENSORRT
#include <NvInfer.h>
#include <NvOnnxParser.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _err = (expr);                                                               \
        if (_err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,    \
                         cudaGetErrorString(_err));                                              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                       \
    do {                                                                                         \
        cublasStatus_t _st = (expr);                                                             \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "cuBLAS error at %s:%d (%s): status=%d\n", __FILE__, __LINE__,  \
                         #expr, static_cast<int>(_st));                                          \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CUDNN_CHECK(expr)                                                                        \
    do {                                                                                         \
        cudnnStatus_t _st = (expr);                                                              \
        if (_st != CUDNN_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "cuDNN error at %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,   \
                         cudnnGetErrorString(_st));                                              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static inline double monotonic_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) / 1.0e6;
}

static inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

struct ProcMemSnapshot {
    uint64_t mem_avail_kb = 0;
    uint64_t vm_hwm_kb = 0;
    uint64_t vm_rss_kb = 0;
    uint64_t rss_anon_kb = 0;
    uint64_t rss_file_kb = 0;
};

static uint64_t read_mem_available_kb() {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t val = 0;
    while (f >> key >> val) {
        std::getline(f, unit);
        if (key == "MemAvailable:") return val;
    }
    return 0;
}

static ProcMemSnapshot sample_proc_mem() {
    ProcMemSnapshot s;
    s.mem_avail_kb = read_mem_available_kb();
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream iss(line);
        std::string key;
        uint64_t val = 0;
        if (!(iss >> key >> val)) continue;
        if (key == "VmHWM:") s.vm_hwm_kb = val;
        else if (key == "VmRSS:") s.vm_rss_kb = val;
        else if (key == "RssAnon:") s.rss_anon_kb = val;
        else if (key == "RssFile:") s.rss_file_kb = val;
    }
    return s;
}

// ============================================================================
// COCO-91 Labels (matching `crates/uncuda/src/coco_labels.rs`)
// ============================================================================
static const char* coco_class_name(uint32_t id) {
    switch (id) {
        case 1: return "person";
        case 2: return "bicycle";
        case 3: return "car";
        case 4: return "motorcycle";
        case 5: return "airplane";
        case 6: return "bus";
        case 7: return "train";
        case 8: return "truck";
        case 9: return "boat";
        case 10: return "traffic light";
        case 11: return "fire hydrant";
        case 13: return "stop sign";
        case 14: return "parking meter";
        case 15: return "bench";
        case 16: return "bird";
        case 17: return "cat";
        case 18: return "dog";
        case 19: return "horse";
        case 20: return "sheep";
        case 21: return "cow";
        case 22: return "elephant";
        case 23: return "bear";
        case 24: return "zebra";
        case 25: return "giraffe";
        case 27: return "backpack";
        case 28: return "umbrella";
        case 31: return "handbag";
        case 32: return "tie";
        case 33: return "suitcase";
        case 34: return "frisbee";
        case 35: return "skis";
        case 36: return "snowboard";
        case 37: return "sports ball";
        case 38: return "kite";
        case 39: return "baseball bat";
        case 40: return "baseball glove";
        case 41: return "skateboard";
        case 42: return "surfboard";
        case 43: return "tennis racket";
        case 44: return "bottle";
        case 46: return "wine glass";
        case 47: return "cup";
        case 48: return "fork";
        case 49: return "knife";
        case 50: return "spoon";
        case 51: return "bowl";
        case 52: return "banana";
        case 53: return "apple";
        case 54: return "sandwich";
        case 55: return "orange";
        case 56: return "broccoli";
        case 57: return "carrot";
        case 58: return "hot dog";
        case 59: return "pizza";
        case 60: return "donut";
        case 61: return "cake";
        case 62: return "chair";
        case 63: return "couch";
        case 64: return "potted plant";
        case 65: return "bed";
        case 67: return "dining table";
        case 70: return "toilet";
        case 72: return "tv";
        case 73: return "laptop";
        case 74: return "mouse";
        case 75: return "remote";
        case 76: return "keyboard";
        case 77: return "cell phone";
        case 78: return "microwave";
        case 79: return "oven";
        case 80: return "toaster";
        case 81: return "sink";
        case 82: return "refrigerator";
        case 84: return "book";
        case 85: return "clock";
        case 86: return "vase";
        case 87: return "scissors";
        case 88: return "teddy bear";
        case 89: return "hair drier";
        case 90: return "toothbrush";
        default: return "object";
    }
}

// ============================================================================
// `.rfdw` v2 Header & Tensor Directory + Top-K Output Contract
// ============================================================================
#pragma pack(push, 1)
struct RfdwHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t d_model;
    uint32_t num_heads;
    uint32_t patch_size;
    uint32_t encoder_layers;
    uint32_t decoder_layers;
    uint32_t num_queries;
    uint32_t num_classes;
    uint32_t tensor_count;
    uint64_t payload_bytes;
    uint32_t resolution;
    uint32_t num_windows;
    uint32_t dec_d_model;
    uint32_t dec_ffn_dim;
};

struct RfdwEntry {
    char name[80];
    uint64_t offset;
    uint64_t byte_len;
    uint32_t ndim;
    uint32_t dtype;
    uint32_t dims[4];
    uint32_t pad[2];
};
#pragma pack(pop)

static constexpr uint32_t MAX_TOPK = 64;
static constexpr uint32_t TOPK_MAGIC = 0x52464454U;

struct TopKDet {
    float cx;
    float cy;
    float w;
    float h;
    float score;
    uint32_t class_id;
    uint32_t query_id;
    uint32_t reserved;
};

struct TopKPage {
    uint32_t magic;
    uint32_t frame_seq;
    uint32_t valid_count;
    uint32_t total_queries;
    TopKDet detections[MAX_TOPK];
};

struct TensorSlice {
    float* d_ptr = nullptr;
    uint64_t offset = 0;
    uint64_t byte_len = 0;
    uint32_t ndim = 0;
    uint32_t dims[4] = {0, 0, 0, 0};
};

struct LoadedRfdw {
    RfdwHeader hdr{};
    uint8_t* d_slab = nullptr;
    std::vector<uint8_t> host_payload;
    std::unordered_map<std::string, TensorSlice> map;

    const TensorSlice& slice(const std::string& key) const {
        auto it = map.find(key);
        if (it == map.end()) {
            std::fprintf(stderr, "Missing weight tensor in .rfdw: %s\n", key.c_str());
            std::exit(1);
        }
        return it->second;
    }

    float* ptr(const std::string& key) const {
        return slice(key).d_ptr;
    }
};

static LoadedRfdw load_rfdw(const std::string& path) {
    static_assert(sizeof(RfdwHeader) == 64, "RfdwHeader must be 64B");
    static_assert(sizeof(RfdwEntry) == 128, "RfdwEntry must be 128B");

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open .rfdw file: %s\n", path.c_str());
        std::exit(1);
    }
    LoadedRfdw out;
    f.read(reinterpret_cast<char*>(&out.hdr), sizeof(RfdwHeader));
    if (out.hdr.magic != 0x57444652U || out.hdr.version != 2U) {
        std::fprintf(stderr, "Invalid .rfdw magic/version: 0x%08x v%u\n", out.hdr.magic, out.hdr.version);
        std::exit(1);
    }

    std::vector<RfdwEntry> entries(out.hdr.tensor_count);
    f.read(reinterpret_cast<char*>(entries.data()), entries.size() * sizeof(RfdwEntry));

    size_t payload_off = align256(sizeof(RfdwHeader) + entries.size() * sizeof(RfdwEntry));
    f.seekg(static_cast<std::streamoff>(payload_off), std::ios::beg);
    out.host_payload.resize(out.hdr.payload_bytes);
    f.read(reinterpret_cast<char*>(out.host_payload.data()), static_cast<std::streamsize>(out.hdr.payload_bytes));
    if (!f) {
        std::fprintf(stderr, "Truncated .rfdw payload in %s\n", path.c_str());
        std::exit(1);
    }

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&out.d_slab), out.hdr.payload_bytes));
    CUDA_CHECK(cudaMemcpy(out.d_slab, out.host_payload.data(), out.hdr.payload_bytes, cudaMemcpyHostToDevice));
    // Immediately release temporary host staging buffer so steady-state RSS only reflects CUDA stack
    out.host_payload.clear();
    out.host_payload.shrink_to_fit();

    for (const auto& e : entries) {
        std::string name(e.name, strnlen(e.name, 80));
        TensorSlice ts;
        ts.d_ptr = reinterpret_cast<float*>(out.d_slab + e.offset);
        ts.offset = e.offset;
        ts.byte_len = e.byte_len;
        ts.ndim = e.ndim;
        for (int i = 0; i < 4; ++i) ts.dims[i] = e.dims[i];
        out.map[name] = ts;
    }
    return out;
}

// ============================================================================
// PPM (`P6`) Reader
// ============================================================================
struct RgbImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;
};

static RgbImage load_ppm_p6(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed opening PPM image: %s\n", path.c_str());
        std::exit(1);
    }
    auto next_tok = [&]() -> std::string {
        std::string tok;
        char c;
        while (f.get(c)) {
            if (c == '#') {
                while (f.get(c) && c != '\n') {}
            } else if (!std::isspace(static_cast<unsigned char>(c))) {
                tok.push_back(c);
                break;
            }
        }
        while (f.get(c)) {
            if (std::isspace(static_cast<unsigned char>(c))) {
                break;
            }
            tok.push_back(c);
        }
        return tok;
    };

    std::string magic = next_tok();
    if (magic != "P6") {
        std::fprintf(stderr, "Expected binary P6 PPM, got %s\n", magic.c_str());
        std::exit(1);
    }
    RgbImage img;
    img.width = static_cast<uint32_t>(std::stoul(next_tok()));
    img.height = static_cast<uint32_t>(std::stoul(next_tok()));
    uint32_t maxv = static_cast<uint32_t>(std::stoul(next_tok()));
    if (maxv != 255) {
        std::fprintf(stderr, "Expected PPM maxval 255, got %u\n", maxv);
        std::exit(1);
    }
    img.rgb.resize(static_cast<size_t>(img.width) * img.height * 3ULL);
    f.read(reinterpret_cast<char*>(img.rgb.data()), static_cast<std::streamsize>(img.rgb.size()));
    if (!f) {
        std::fprintf(stderr, "Truncated PPM pixel data in %s\n", path.c_str());
        std::exit(1);
    }
    return img;
}

// ============================================================================
// CUDA Kernels (Standard CUDA 10.2 Runtime C++ Kernels)
// ============================================================================
__device__ __forceinline__ float apply_act_dev(float x, int act_mode) {
    if (act_mode == 1) {
        // Exact GELU matching HuggingFace / PyTorch `nn.GELU()`
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    } else if (act_mode == 2) {
        return x > 0.0f ? x : 0.0f;
    } else if (act_mode == 3) {
        return x / (1.0f + expf(-x));
    }
    return x;
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffU, v, 16);
    v += __shfl_xor_sync(0xffffffffU, v, 8);
    v += __shfl_xor_sync(0xffffffffU, v, 4);
    v += __shfl_xor_sync(0xffffffffU, v, 2);
    v += __shfl_xor_sync(0xffffffffU, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 1));
    return v;
}

__global__ void rgb_resize_norm_im2col_kernel(
    const uint8_t* __restrict__ rgb,
    float* __restrict__ im2col_out,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t dst_size,
    uint32_t patch_size,
    uint32_t num_windows
) {
    uint32_t pix_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix_idx >= dst_size * dst_size) return;

    uint32_t dy = pix_idx / dst_size;
    uint32_t dx = pix_idx % dst_size;

    uint32_t gpy = dy / patch_size;
    uint32_t py = dy % patch_size;
    uint32_t gpx = dx / patch_size;
    uint32_t px = dx % patch_size;

    uint32_t grid = dst_size / patch_size;
    uint32_t win_grid = grid / num_windows;

    uint32_t wy = gpy / win_grid;
    uint32_t lpy = gpy % win_grid;
    uint32_t wx = gpx / win_grid;
    uint32_t lpx = gpx % win_grid;

    uint32_t w_idx = wy * num_windows + wx;
    uint32_t patches_per_win = win_grid * win_grid;
    uint32_t win_patch_row = w_idx * patches_per_win + (lpy * win_grid + lpx);

    float inv_dst = 1.0f / static_cast<float>(dst_size);
    float fy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(src_h) * inv_dst - 0.5f;
    float fx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(src_w) * inv_dst - 0.5f;

    float fy_c = fminf(fmaxf(fy, 0.0f), static_cast<float>(src_h - 1));
    float fx_c = fminf(fmaxf(fx, 0.0f), static_cast<float>(src_w - 1));

    uint32_t y0 = static_cast<uint32_t>(fy_c);
    uint32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
    uint32_t x0 = static_cast<uint32_t>(fx_c);
    uint32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;

    float ly = fy_c - static_cast<float>(y0);
    float hy = 1.0f - ly;
    float lx = fx_c - static_cast<float>(x0);
    float hx = 1.0f - lx;

    float w00 = hy * hx, w01 = hy * lx, w10 = ly * hx, w11 = ly * lx;
    size_t off00 = static_cast<size_t>(y0 * src_w + x0) * 3ULL;
    size_t off01 = static_cast<size_t>(y0 * src_w + x1) * 3ULL;
    size_t off10 = static_cast<size_t>(y1 * src_w + x0) * 3ULL;
    size_t off11 = static_cast<size_t>(y1 * src_w + x1) * 3ULL;

    constexpr float INV_255 = 1.0f / 255.0f;
    float r = (rgb[off00] * w00 + rgb[off01] * w01 + rgb[off10] * w10 + rgb[off11] * w11) * INV_255;
    float g = (rgb[off00 + 1] * w00 + rgb[off01 + 1] * w01 + rgb[off10 + 1] * w10 + rgb[off11 + 1] * w11) * INV_255;
    float b = (rgb[off00 + 2] * w00 + rgb[off01 + 2] * w01 + rgb[off10 + 2] * w10 + rgb[off11 + 2] * w11) * INV_255;

    float nr = (r - 0.485f) * (1.0f / 0.229f);
    float ng = (g - 0.456f) * (1.0f / 0.224f);
    float nb = (b - 0.406f) * (1.0f / 0.225f);

    uint32_t patch_area = patch_size * patch_size;
    uint32_t k_stride = 3 * patch_area;
    uint32_t p_off = py * patch_size + px;
    float* row_ptr = im2col_out + static_cast<size_t>(win_patch_row) * k_stride;
    row_ptr[p_off] = nr;
    row_ptr[patch_area + p_off] = ng;
    row_ptr[2 * patch_area + p_off] = nb;
}

__global__ void rgb_resize_norm_nchw_kernel(
    const uint8_t* __restrict__ rgb,
    float* __restrict__ nchw_out,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t dst_size
) {
    uint32_t pix_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t plane = dst_size * dst_size;
    if (pix_idx >= plane) return;

    uint32_t dy = pix_idx / dst_size;
    uint32_t dx = pix_idx % dst_size;

    float inv_dst = 1.0f / static_cast<float>(dst_size);
    float fy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(src_h) * inv_dst - 0.5f;
    float fx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(src_w) * inv_dst - 0.5f;

    float fy_c = fminf(fmaxf(fy, 0.0f), static_cast<float>(src_h - 1));
    float fx_c = fminf(fmaxf(fx, 0.0f), static_cast<float>(src_w - 1));

    uint32_t y0 = static_cast<uint32_t>(fy_c);
    uint32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
    uint32_t x0 = static_cast<uint32_t>(fx_c);
    uint32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;

    float ly = fy_c - static_cast<float>(y0);
    float hy = 1.0f - ly;
    float lx = fx_c - static_cast<float>(x0);
    float hx = 1.0f - lx;

    float w00 = hy * hx, w01 = hy * lx, w10 = ly * hx, w11 = ly * lx;
    size_t off00 = static_cast<size_t>(y0 * src_w + x0) * 3ULL;
    size_t off01 = static_cast<size_t>(y0 * src_w + x1) * 3ULL;
    size_t off10 = static_cast<size_t>(y1 * src_w + x0) * 3ULL;
    size_t off11 = static_cast<size_t>(y1 * src_w + x1) * 3ULL;

    constexpr float INV_255 = 1.0f / 255.0f;
    float r = (rgb[off00] * w00 + rgb[off01] * w01 + rgb[off10] * w10 + rgb[off11] * w11) * INV_255;
    float g = (rgb[off00 + 1] * w00 + rgb[off01 + 1] * w01 + rgb[off10 + 1] * w10 + rgb[off11 + 1] * w11) * INV_255;
    float b = (rgb[off00 + 2] * w00 + rgb[off01 + 2] * w01 + rgb[off10 + 2] * w10 + rgb[off11 + 2] * w11) * INV_255;

    nchw_out[pix_idx] = (r - 0.485f) * (1.0f / 0.229f);
    nchw_out[plane + pix_idx] = (g - 0.456f) * (1.0f / 0.224f);
    nchw_out[2 * plane + pix_idx] = (b - 0.406f) * (1.0f / 0.225f);
}

__global__ void epilogue_bias_act_res_kernel(
    float* __restrict__ c,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    uint32_t m,
    uint32_t n,
    uint32_t c_stride,
    int act_mode
) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (row >= m || col >= n) return;

    float v = c[row * c_stride + col];
    if (bias != nullptr) v += bias[col];
    v = apply_act_dev(v, act_mode);
    if (residual != nullptr) v += residual[row * n + col];
    c[row * c_stride + col] = v;
}

__global__ void embed_win_assemble_kernel(
    const float* __restrict__ patch_tokens,
    const float* __restrict__ cls_token,
    const float* __restrict__ pos_embed,
    float* __restrict__ out_tokens,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_windows,
    uint32_t d_model
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_win_sq = num_windows * num_windows;
    uint32_t win_h = grid_h / num_windows;
    uint32_t win_w = grid_w / num_windows;
    uint32_t patches_per_win = win_h * win_w;
    uint32_t toks_per_win = 1 + patches_per_win;
    uint32_t total = num_win_sq * toks_per_win * d_model;
    if (idx >= total) return;

    uint32_t tok_global = idx / d_model;
    uint32_t c = idx % d_model;
    uint32_t w_idx = tok_global / toks_per_win;
    uint32_t t_in_win = tok_global % toks_per_win;

    float val;
    if (t_in_win == 0) {
        val = cls_token[c] + pos_embed[c];
    } else {
        uint32_t lp = t_in_win - 1;
        uint32_t wy = w_idx / num_windows;
        uint32_t wx = w_idx % num_windows;
        uint32_t lpy = lp / win_w;
        uint32_t lpx = lp % win_w;
        uint32_t gpy = wy * win_h + lpy;
        uint32_t gpx = wx * win_w + lpx;
        uint32_t win_patch = w_idx * patches_per_win + lp;
        uint32_t orig_patch = gpy * grid_w + gpx;
        val = patch_tokens[win_patch * d_model + c] + pos_embed[(1 + orig_patch) * d_model + c];
    }
    out_tokens[idx] = val;
}

__global__ void layernorm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    uint32_t num_tokens,
    uint32_t d_model,
    uint32_t in_stride,
    uint32_t out_stride,
    float eps,
    int act_mode
) {
    uint32_t tok = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (tok >= num_tokens || lane >= 32) return;

    const float* in_row = input + static_cast<size_t>(tok) * in_stride;
    float* out_row = output + static_cast<size_t>(tok) * out_stride;

    float sum = 0.0f;
    for (uint32_t c = lane; c < d_model; c += 32) sum += in_row[c];
    float mean = warp_sum(sum) / static_cast<float>(d_model);

    float var_sum = 0.0f;
    for (uint32_t c = lane; c < d_model; c += 32) {
        float d = in_row[c] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(warp_sum(var_sum) / static_cast<float>(d_model) + eps);

    for (uint32_t c = lane; c < d_model; c += 32) {
        float y = (in_row[c] - mean) * inv_std * gamma[c] + beta[c];
        out_row[c] = apply_act_dev(y, act_mode);
    }
}

__global__ void stage_unwindow_ln_cat_kernel(
    const float* __restrict__ win_tokens,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ dst,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t num_windows,
    uint32_t d_model,
    uint32_t dst_stride,
    uint32_t dst_col_offset,
    float eps
) {
    uint32_t orig_patch = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (orig_patch >= grid_h * grid_w || lane >= 32) return;

    uint32_t gpy = orig_patch / grid_w;
    uint32_t gpx = orig_patch % grid_w;
    uint32_t win_h = grid_h / num_windows;
    uint32_t win_w = grid_w / num_windows;

    uint32_t wy = gpy / win_h;
    uint32_t lpy = gpy % win_h;
    uint32_t wx = gpx / win_w;
    uint32_t lpx = gpx % win_w;

    uint32_t w_idx = wy * num_windows + wx;
    uint32_t toks_per_win = 1 + win_h * win_w;
    uint32_t win_tok_idx = w_idx * toks_per_win + 1 + (lpy * win_w + lpx);

    const float* in_row = win_tokens + static_cast<size_t>(win_tok_idx) * d_model;
    float* out_row = dst + static_cast<size_t>(orig_patch) * dst_stride + dst_col_offset;

    float sum = 0.0f;
    for (uint32_t c = lane; c < d_model; c += 32) sum += in_row[c];
    float mean = warp_sum(sum) / static_cast<float>(d_model);

    float var_sum = 0.0f;
    for (uint32_t c = lane; c < d_model; c += 32) {
        float d = in_row[c] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(warp_sum(var_sum) / static_cast<float>(d_model) + eps);

    for (uint32_t c = lane; c < d_model; c += 32) {
        out_row[c] = (in_row[c] - mean) * inv_std * gamma[c] + beta[c];
    }
}

__global__ void pack_qkv_bhsd_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ q_bhsd,
    float* __restrict__ k_bhsd,
    float* __restrict__ v_bhsd,
    uint32_t batches,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t in_stride
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d_model = num_heads * head_dim;
    uint32_t total = batches * seq_len * d_model;
    if (idx >= total) return;

    uint32_t d = idx % head_dim;
    uint32_t tmp = idx / head_dim;
    uint32_t h = tmp % num_heads;
    tmp /= num_heads;
    uint32_t s = tmp % seq_len;
    uint32_t b = tmp / seq_len;

    size_t src_off = (static_cast<size_t>(b) * seq_len + s) * in_stride + h * head_dim + d;
    size_t dst_off = ((static_cast<size_t>(b) * num_heads + h) * seq_len + s) * head_dim + d;
    q_bhsd[dst_off] = q_in[src_off];
    k_bhsd[dst_off] = k_in[src_off];
    v_bhsd[dst_off] = v_in[src_off];
}

__global__ void softmax_rows_kernel(float* __restrict__ scores, uint32_t num_rows, uint32_t cols) {
    uint32_t row = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (row >= num_rows || lane >= 32) return;

    float* r = scores + static_cast<size_t>(row) * cols;
    float local_max = -1.0e30f;
    for (uint32_t c = lane; c < cols; c += 32) {
        local_max = fmaxf(local_max, r[c]);
    }
    float rmax = warp_max(local_max);

    float local_sum = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32) {
        float e = expf(r[c] - rmax);
        r[c] = e;
        local_sum += e;
    }
    float inv_sum = 1.0f / warp_sum(local_sum);
    for (uint32_t c = lane; c < cols; c += 32) {
        r[c] *= inv_sum;
    }
}

__global__ void unpack_bhsd_to_bshd_kernel(
    const float* __restrict__ in_bhsd,
    float* __restrict__ out_bshd,
    uint32_t batches,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t head_dim
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d_model = num_heads * head_dim;
    uint32_t total = batches * seq_len * d_model;
    if (idx >= total) return;

    uint32_t d = idx % head_dim;
    uint32_t tmp = idx / head_dim;
    uint32_t h = tmp % num_heads;
    tmp /= num_heads;
    uint32_t s = tmp % seq_len;
    uint32_t b = tmp / seq_len;

    size_t src_off = ((static_cast<size_t>(b) * num_heads + h) * seq_len + s) * head_dim + d;
    out_bshd[idx] = in_bhsd[src_off];
}

__global__ void nhwc_strided_to_nchw_kernel(
    const float* __restrict__ nhwc,
    float* __restrict__ nchw,
    uint32_t hw,
    uint32_t channels,
    uint32_t in_stride,
    uint32_t col_offset
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = hw * channels;
    if (idx >= total) return;
    uint32_t c = idx % channels;
    uint32_t s = idx / channels;
    nchw[c * hw + s] = nhwc[s * in_stride + col_offset + c];
}

__global__ void nchw_to_nhwc_kernel(
    const float* __restrict__ nchw,
    float* __restrict__ nhwc,
    uint32_t hw,
    uint32_t channels
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = hw * channels;
    if (idx >= total) return;
    uint32_t c = idx % channels;
    uint32_t s = idx / channels;
    nhwc[s * channels + c] = nchw[c * hw + s];
}

__global__ void elementwise_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void two_stage_topk_gather_kernel(
    const float* __restrict__ mem_norm,
    const float* __restrict__ class_logits,
    float* __restrict__ tgt_out,
    float* __restrict__ prop_out,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t d_model,
    uint32_t num_classes,
    uint32_t top_k,
    float base_wh
) {
    __shared__ float s_scores[2304];
    __shared__ uint32_t s_sel[2304];

    uint32_t tid = threadIdx.x;
    uint32_t nthreads = blockDim.x;
    uint32_t total_s = grid_h * grid_w;
    if (total_s == 0 || total_s > 2304) return;

    float inv_w = 1.0f / static_cast<float>(grid_w);
    float inv_h = 1.0f / static_cast<float>(grid_h);
    bool wh_valid = (base_wh > 0.01f && base_wh < 0.99f);

    for (uint32_t s = tid; s < total_s; s += nthreads) {
        uint32_t gy = s / grid_w;
        uint32_t gx = s % grid_w;
        float cx = (static_cast<float>(gx) + 0.5f) * inv_w;
        float cy = (static_cast<float>(gy) + 0.5f) * inv_h;
        bool valid = wh_valid && cx > 0.01f && cx < 0.99f && cy > 0.01f && cy < 0.99f;
        float score = -1.0e35f;
        if (valid) {
            const float* row = class_logits + static_cast<size_t>(s) * num_classes;
            float max_v = -1.0e30f;
            for (uint32_t c = 0; c < num_classes; ++c) {
                max_v = fmaxf(max_v, row[c]);
            }
            score = max_v;
        }
        s_scores[s] = score;
    }
    __syncthreads();

    uint32_t k_max = top_k <= total_s ? top_k : total_s;
    if (tid < 32) {
        for (uint32_t k = 0; k < k_max; ++k) {
            float best_sc = -1.0e38f;
            uint32_t best_idx = 0xffffffffU;
            for (uint32_t idx = tid; idx < total_s; idx += 32) {
                float sc = s_scores[idx];
                if (sc > best_sc || (sc == best_sc && idx < best_idx)) {
                    best_sc = sc;
                    best_idx = idx;
                }
            }
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float osc = __shfl_xor_sync(0xffffffffU, best_sc, mask);
                uint32_t oidx = __shfl_xor_sync(0xffffffffU, best_idx, mask);
                if (osc > best_sc || (osc == best_sc && oidx < best_idx)) {
                    best_sc = osc;
                    best_idx = oidx;
                }
            }
            if (tid == 0) {
                s_sel[k] = best_idx;
                s_scores[best_idx] = -1.0e38f;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (uint32_t q = 0; q < k_max; ++q) {
        uint32_t sel = s_sel[q];
        uint32_t gy = sel / grid_w;
        uint32_t gx = sel % grid_w;
        float cx = (static_cast<float>(gx) + 0.5f) * inv_w;
        float cy = (static_cast<float>(gy) + 0.5f) * inv_h;
        bool valid = wh_valid && cx > 0.01f && cx < 0.99f && cy > 0.01f && cy < 0.99f;

        for (uint32_t c = tid; c < d_model; c += nthreads) {
            tgt_out[q * d_model + c] = valid ? mem_norm[sel * d_model + c] : 0.0f;
        }
        if (tid == 0) {
            prop_out[q * 4 + 0] = valid ? cx : 0.0f;
            prop_out[q * 4 + 1] = valid ? cy : 0.0f;
            prop_out[q * 4 + 2] = valid ? base_wh : 0.0f;
            prop_out[q * 4 + 3] = valid ? base_wh : 0.0f;
        }
    }
}

__global__ void two_stage_refpoint_sine_kernel(
    const float* __restrict__ prop_in,
    const float* __restrict__ enc_delta,
    const float* __restrict__ refpoint_embed,
    float* __restrict__ refpoints_out,
    float* __restrict__ sine_out,
    uint32_t num_queries,
    uint32_t sine_dim
) {
    uint32_t q = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (q >= num_queries || d >= sine_dim) return;

    float pcx = prop_in[q * 4 + 0], pcy = prop_in[q * 4 + 1];
    float pw = prop_in[q * 4 + 2], ph = prop_in[q * 4 + 3];
    float dx = enc_delta[q * 4 + 0], dy = enc_delta[q * 4 + 1];
    float dw = enc_delta[q * 4 + 2], dh = enc_delta[q * 4 + 3];

    float ts_cx = dx * pw + pcx;
    float ts_cy = dy * ph + pcy;
    float ts_w = expf(dw) * pw;
    float ts_h = expf(dh) * ph;

    float rx = refpoint_embed[q * 4 + 0], ry = refpoint_embed[q * 4 + 1];
    float rw = refpoint_embed[q * 4 + 2], rh = refpoint_embed[q * 4 + 3];

    float ref_cx = rx * ts_w + ts_cx;
    float ref_cy = ry * ts_h + ts_cy;
    float ref_w = expf(rw) * ts_w;
    float ref_h = expf(rh) * ts_h;

    if (d == 0) {
        refpoints_out[q * 4 + 0] = ref_cx;
        refpoints_out[q * 4 + 1] = ref_cy;
        refpoints_out[q * 4 + 2] = ref_w;
        refpoints_out[q * 4 + 3] = ref_h;
    }

    constexpr float TWO_PI = 6.283185307179586f;
    float pair_twice = static_cast<float>(d & ~1U);
    float exponent = pair_twice / static_cast<float>(sine_dim);
    float factor = TWO_PI / powf(10000.0f, exponent);
    bool is_cos = (d & 1U) != 0;

    float ay = ref_cy * factor;
    float ax = ref_cx * factor;
    float aw = ref_w * factor;
    float ah = ref_h * factor;

    float* srow = sine_out + static_cast<size_t>(q) * 4ULL * sine_dim;
    srow[d] = is_cos ? cosf(ay) : sinf(ay);
    srow[sine_dim + d] = is_cos ? cosf(ax) : sinf(ax);
    srow[2 * sine_dim + d] = is_cos ? cosf(aw) : sinf(aw);
    srow[3 * sine_dim + d] = is_cos ? cosf(ah) : sinf(ah);
}

__global__ void ms_deform_ca_kernel(
    const float* __restrict__ value,
    const float* __restrict__ refpoints,
    const float* __restrict__ sampling_offsets,
    const float* __restrict__ attn_logits,
    float* __restrict__ out,
    uint32_t num_queries,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t num_points,
    uint32_t spatial_h,
    uint32_t spatial_w
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d_model = num_heads * head_dim;
    if (idx >= num_queries * d_model) return;

    uint32_t q_idx = idx / d_model;
    uint32_t rem = idx % d_model;
    uint32_t h_idx = rem / head_dim;

    float rcx = refpoints[q_idx * 4 + 0];
    float rcy = refpoints[q_idx * 4 + 1];
    float rw = refpoints[q_idx * 4 + 2];
    float rh = refpoints[q_idx * 4 + 3];

    uint32_t qh_base = (q_idx * num_heads + h_idx) * num_points;
    float max_l = -1.0e30f;
    for (uint32_t pt = 0; pt < num_points; ++pt) {
        max_l = fmaxf(max_l, attn_logits[qh_base + pt]);
    }
    float sum_e = 0.0f;
    for (uint32_t pt = 0; pt < num_points; ++pt) {
        sum_e += expf(attn_logits[qh_base + pt] - max_l);
    }
    float inv_sum = 1.0f / sum_e;
    float offset_scale = 0.5f / static_cast<float>(num_points);

    int lvl_h = static_cast<int>(spatial_h);
    int lvl_w = static_cast<int>(spatial_w);
    float acc = 0.0f;

    for (uint32_t pt = 0; pt < num_points; ++pt) {
        uint32_t s_idx = qh_base + pt;
        float weight = expf(attn_logits[s_idx] - max_l) * inv_sum;
        float off_x = sampling_offsets[s_idx * 2 + 0];
        float off_y = sampling_offsets[s_idx * 2 + 1];

        float loc_x = off_x * offset_scale * rw + rcx;
        float loc_y = off_y * offset_scale * rh + rcy;
        float im_x = loc_x * static_cast<float>(lvl_w) - 0.5f;
        float im_y = loc_y * static_cast<float>(lvl_h) - 0.5f;

        if (im_x > -1.0f && im_y > -1.0f && im_x < static_cast<float>(lvl_w) && im_y < static_cast<float>(lvl_h)) {
            int x_low = static_cast<int>(floorf(im_x));
            int y_low = static_cast<int>(floorf(im_y));
            int x_high = x_low + 1;
            int y_high = y_low + 1;

            float lx = im_x - static_cast<float>(x_low);
            float ly = im_y - static_cast<float>(y_low);
            float hx = 1.0f - lx;
            float hy = 1.0f - ly;

            float bil = 0.0f;
            if (y_low >= 0 && x_low >= 0) {
                bil += (hy * hx) * value[(y_low * lvl_w + x_low) * d_model + rem];
            }
            if (y_low >= 0 && x_high < lvl_w) {
                bil += (hy * lx) * value[(y_low * lvl_w + x_high) * d_model + rem];
            }
            if (y_high < lvl_h && x_low >= 0) {
                bil += (ly * hx) * value[(y_high * lvl_w + x_low) * d_model + rem];
            }
            if (y_high < lvl_h && x_high < lvl_w) {
                bil += (ly * lx) * value[(y_high * lvl_w + x_high) * d_model + rem];
            }
            acc += weight * bil;
        }
    }
    out[idx] = acc;
}

__global__ void topk_decode_kernel(
    const float* __restrict__ class_logits,
    const float* __restrict__ box_logits_or_boxes,
    const float* __restrict__ refpoints, // nullptr if box_logits_or_boxes are already decoded cxcywh!
    TopKPage* __restrict__ page,
    uint32_t num_queries,
    uint32_t num_classes,
    uint32_t top_k,
    float score_threshold
) {
    __shared__ float s_lane_sc[32 * 24];
    __shared__ uint32_t s_lane_id[32 * 24];
    __shared__ uint32_t s_lane_cnt[32];
    __shared__ float s_top_sc[MAX_TOPK];
    __shared__ uint32_t s_top_id[MAX_TOPK];
    __shared__ uint32_t s_valid_cnt;

    uint32_t lane = threadIdx.x;
    if (blockIdx.x != 0 || lane >= 32) return;

    uint32_t max_k = top_k < MAX_TOPK ? top_k : MAX_TOPK;
    uint32_t total_qc = num_queries * num_classes;
    float raw_cut = (score_threshold >= 0.25f) ? -1.15f : ((score_threshold >= 0.004f) ? -5.60f : -1.0e30f);

    uint32_t base = lane * 24;
    uint32_t lcnt = 0;
    for (uint32_t idx = lane; idx < total_qc; idx += 32) {
        float rl = class_logits[idx];
        if (rl > raw_cut) {
            float sc = 1.0f / (1.0f + expf(-rl));
            if (sc > score_threshold && max_k > 0) {
                if (lcnt < 24) {
                    uint32_t pos = lcnt;
                    while (pos > 0 && sc > s_lane_sc[base + pos - 1]) {
                        s_lane_sc[base + pos] = s_lane_sc[base + pos - 1];
                        s_lane_id[base + pos] = s_lane_id[base + pos - 1];
                        --pos;
                    }
                    s_lane_sc[base + pos] = sc;
                    s_lane_id[base + pos] = idx;
                    ++lcnt;
                } else if (sc > s_lane_sc[base + 23]) {
                    uint32_t pos = 23;
                    while (pos > 0 && sc > s_lane_sc[base + pos - 1]) {
                        s_lane_sc[base + pos] = s_lane_sc[base + pos - 1];
                        s_lane_id[base + pos] = s_lane_id[base + pos - 1];
                        --pos;
                    }
                    s_lane_sc[base + pos] = sc;
                    s_lane_id[base + pos] = idx;
                }
            }
        }
    }
    s_lane_cnt[lane] = lcnt;
    __syncthreads();

    if (lane == 0) {
        uint32_t count = 0;
        for (uint32_t l = 0; l < 32; ++l) {
            uint32_t n_l = s_lane_cnt[l];
            for (uint32_t p = 0; p < n_l; ++p) {
                float sc = s_lane_sc[l * 24 + p];
                uint32_t fid = s_lane_id[l * 24 + p];
                bool ins = (count < max_k) ||
                           (sc > s_top_sc[max_k - 1]) ||
                           (sc == s_top_sc[max_k - 1] && fid < s_top_id[max_k - 1]);
                if (ins) {
                    uint32_t pos = (count < max_k) ? count++ : (max_k - 1);
                    while (pos > 0 && (sc > s_top_sc[pos - 1] || (sc == s_top_sc[pos - 1] && fid < s_top_id[pos - 1]))) {
                        s_top_sc[pos] = s_top_sc[pos - 1];
                        s_top_id[pos] = s_top_id[pos - 1];
                        --pos;
                    }
                    s_top_sc[pos] = sc;
                    s_top_id[pos] = fid;
                }
            }
        }
        s_valid_cnt = count;
    }
    __syncthreads();

    uint32_t valid = s_valid_cnt;
    for (uint32_t k = lane; k < valid; k += 32) {
        uint32_t fid = s_top_id[k];
        uint32_t q_id = fid / num_classes;
        uint32_t c_id = fid % num_classes;
        float cx, cy, bw, bh;
        if (refpoints != nullptr) {
            float dx = box_logits_or_boxes[q_id * 4 + 0];
            float dy = box_logits_or_boxes[q_id * 4 + 1];
            float dw = box_logits_or_boxes[q_id * 4 + 2];
            float dh = box_logits_or_boxes[q_id * 4 + 3];
            float rcx = refpoints[q_id * 4 + 0];
            float rcy = refpoints[q_id * 4 + 1];
            float rw = refpoints[q_id * 4 + 2];
            float rh = refpoints[q_id * 4 + 3];
            cx = dx * rw + rcx;
            cy = dy * rh + rcy;
            bw = expf(dw) * rw;
            bh = expf(dh) * rh;
        } else {
            cx = box_logits_or_boxes[q_id * 4 + 0];
            cy = box_logits_or_boxes[q_id * 4 + 1];
            bw = box_logits_or_boxes[q_id * 4 + 2];
            bh = box_logits_or_boxes[q_id * 4 + 3];
        }
        TopKDet d;
        d.cx = cx;
        d.cy = cy;
        d.w = bw;
        d.h = bh;
        d.score = s_top_sc[k];
        d.class_id = c_id;
        d.query_id = q_id;
        d.reserved = 0;
        page->detections[k] = d;
    }
    __syncthreads();
    if (lane == 0) {
        page->frame_seq = 1;
        page->valid_count = valid;
        page->total_queries = num_queries;
        __threadfence_system();
        page->magic = TOPK_MAGIC;
    }
}

// ============================================================================
// Minimal Golden JSON Parser (matching `outputs/pytorch_golden.json`)
// ============================================================================
struct GoldenDet {
    float score = 0.0f;
    uint32_t class_id = 0;
    std::string class_name;
    uint32_t query_id = 0;
    float xyxy_px[4] = {0, 0, 0, 0};
};

struct GoldenBundle {
    std::unordered_map<std::string, std::vector<float>> probes;
    std::vector<GoldenDet> top25;
};

static std::vector<float> parse_float_array(const std::string& text, size_t start_bracket) {
    std::vector<float> vals;
    size_t open = text.find('[', start_bracket);
    size_t close = text.find(']', open);
    if (open == std::string::npos || close == std::string::npos) return vals;
    std::stringstream ss(text.substr(open + 1, close - open - 1));
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = item.find_first_not_of(" \t\r\n");
        if (a != std::string::npos) vals.push_back(std::stof(item.substr(a)));
    }
    return vals;
}

static GoldenBundle load_golden_json(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "Failed opening golden JSON: %s\n", path.c_str());
        std::exit(1);
    }
    std::stringstream buf;
    buf << f.rdbuf();
    std::string s = buf.str();

    GoldenBundle g;
    const char* keys[] = {
        "stem_embeddings", "backbone_concat_nhwc", "projector_memory_nhwc",
        "decoder_hs_final", "pred_logits_q0", "pred_boxes_q0_q3"
    };
    for (const char* k : keys) {
        std::string needle = std::string("\"") + k + "\"";
        size_t pos = s.find(needle);
        if (pos != std::string::npos) {
            g.probes[k] = parse_float_array(s, pos + needle.size());
        }
    }

    size_t top_pos = s.find("\"top25\"");
    if (top_pos != std::string::npos) {
        size_t cur = s.find('[', top_pos);
        while (cur != std::string::npos) {
            size_t obj_open = s.find('{', cur);
            if (obj_open == std::string::npos) break;
            // Find matching '}' (note xyxy_px/cxcywh have ']', not '}')
            size_t obj_close = s.find('}', obj_open);
            if (obj_close == std::string::npos) break;
            std::string blk = s.substr(obj_open, obj_close - obj_open + 1);

            auto num_field = [&](const char* name) -> double {
                size_t p = blk.find(std::string("\"") + name + "\"");
                size_t col = blk.find(':', p);
                return std::stod(blk.substr(col + 1));
            };
            GoldenDet gd;
            gd.score = static_cast<float>(num_field("score"));
            gd.class_id = static_cast<uint32_t>(num_field("class_id"));
            gd.query_id = static_cast<uint32_t>(num_field("query_id"));
            size_t cn_p = blk.find("\"class_name\"");
            if (cn_p != std::string::npos) {
                size_t q1 = blk.find('"', blk.find(':', cn_p) + 1);
                size_t q2 = blk.find('"', q1 + 1);
                gd.class_name = blk.substr(q1 + 1, q2 - q1 - 1);
            }
            size_t xy_p = blk.find("\"xyxy_px\"");
            if (xy_p != std::string::npos) {
                auto arr = parse_float_array(blk, xy_p);
                for (int i = 0; i < 4 && i < static_cast<int>(arr.size()); ++i) gd.xyxy_px[i] = arr[i];
            }
            g.top25.push_back(gd);
            cur = obj_close + 1;
        }
    }
    return g;
}

static float box_iou_xyxy(const float a[4], const float b[4]) {
    float ix1 = std::max(a[0], b[0]);
    float iy1 = std::max(a[1], b[1]);
    float ix2 = std::min(a[2], b[2]);
    float iy2 = std::min(a[3], b[3]);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    float uni = area_a + area_b - inter;
    return uni > 0.0f ? (inter / uni) : 0.0f;
}

// ============================================================================
// Official CUDA 10.2 (`cudart` + `cuBLAS` + `cuDNN`) RF-DETR Engine
// ============================================================================
struct OfficialCudaRfDetrEngine {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudnnHandle_t cudnn = nullptr;

    cudnnTensorDescriptor_t conv_x_desc = nullptr;
    cudnnTensorDescriptor_t conv_y_desc = nullptr;
    cudnnFilterDescriptor_t conv_w_desc = nullptr;
    cudnnConvolutionDescriptor_t conv_desc = nullptr;
    cudnnConvolutionFwdAlgo_t conv_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
    void* d_cudnn_ws = nullptr;
    size_t cudnn_ws_bytes = 0;

    const LoadedRfdw* w = nullptr;
    uint32_t src_w = 0, src_h = 0;
    bool fuse_qkv = false;

    // Pre-allocated fused QKV slab (optional toggle)
    float* d_fused_qkv_w = nullptr;
    float* d_fused_qkv_b = nullptr;

    // Mapped unified I/O buffers on Tegra
    uint8_t* h_rgb_mapped = nullptr;
    uint8_t* d_rgb_mapped = nullptr;
    TopKPage* h_topk_mapped = nullptr;
    TopKPage* d_topk_mapped = nullptr;

    // Feature map arena pointers
    float* d_arena = nullptr;
    size_t arena_bytes = 0;

    float* im2col = nullptr;
    float* patch_proj = nullptr;
    float* stem_out = nullptr;
    float* enc_hidden = nullptr;
    float* enc_norm = nullptr;
    float* enc_q = nullptr;
    float* enc_k = nullptr;
    float* enc_v = nullptr;
    float* enc_qkv = nullptr;
    float* attn_qh = nullptr;
    float* attn_kh = nullptr;
    float* attn_vh = nullptr;
    float* attn_scores = nullptr;
    float* attn_outh = nullptr;
    float* enc_attn_out = nullptr;
    float* enc_mid = nullptr;
    float* enc_ffn = nullptr;
    float* feat_concat = nullptr;
    float* proj_tmp256 = nullptr;
    float* proj_silu256 = nullptr;
    float* c2f_cat = nullptr;
    float* conv_nchw_in = nullptr;
    float* conv_nchw_out = nullptr;
    float* conv_nhwc_a = nullptr;
    float* conv_nhwc_b = nullptr;
    float* memory = nullptr;
    float* ts_prenorm = nullptr;
    float* ts_mem_norm = nullptr;
    float* ts_cls_logits = nullptr;
    float* ts_selected_mem = nullptr;
    float* ts_proposals = nullptr;
    float* ts_enc_delta = nullptr;
    float* dec_refpoints = nullptr;
    float* dec_sine_embed = nullptr;
    float* dec_query_pos = nullptr;
    float* dec_tgt = nullptr;
    float* dec_qpos_in = nullptr;
    float* dec_sa_q = nullptr;
    float* dec_sa_k = nullptr;
    float* dec_sa_v = nullptr;
    float* dec_after_sa = nullptr;
    float* dec_ca_val = nullptr;
    float* dec_ca_offsets = nullptr;
    float* dec_ca_logits = nullptr;
    float* dec_after_ca = nullptr;
    float* dec_ffn = nullptr;
    float* dec_tmp_a = nullptr;
    float* dec_tmp_b = nullptr;
    float* dec_hs_final = nullptr;
    float* pred_logits = nullptr;
    float* pred_box_delta = nullptr;

    uint32_t grid_h = 0, grid_w = 0, spatial_tokens = 0;
    uint32_t win_h = 0, win_w = 0, toks_per_win = 0, num_win_sq = 0, win_tokens_total = 0;
    uint32_t enc_d = 0, enc_heads = 0, enc_head_dim = 0, enc_ffn_d = 0, enc_layers = 0;
    uint32_t dec_d = 0, dec_ffn_d = 0, dec_layers = 0, num_queries = 0, num_classes = 0;
    uint32_t ca_w_dim = 0, ca_off_dim = 0, ca_heads = 0, ca_points = 0, ca_head_dim = 0;
    uint32_t sa_heads = 8, sa_head_dim = 0;

    void init(const LoadedRfdw& weights, uint32_t img_w, uint32_t img_h, bool qkv_fused_opt) {
        w = &weights;
        src_w = img_w;
        src_h = img_h;
        fuse_qkv = qkv_fused_opt;

        const auto& hdr = w->hdr;
        grid_h = hdr.resolution / hdr.patch_size;
        grid_w = hdr.resolution / hdr.patch_size;
        spatial_tokens = grid_h * grid_w;
        win_h = grid_h / hdr.num_windows;
        win_w = grid_w / hdr.num_windows;
        toks_per_win = 1 + win_h * win_w;
        num_win_sq = hdr.num_windows * hdr.num_windows;
        win_tokens_total = num_win_sq * toks_per_win;

        enc_d = hdr.d_model;
        enc_heads = hdr.num_heads;
        enc_head_dim = enc_d / enc_heads;
        enc_ffn_d = enc_d * 4;
        enc_layers = hdr.encoder_layers;

        dec_d = hdr.dec_d_model;
        dec_ffn_d = hdr.dec_ffn_dim;
        dec_layers = hdr.decoder_layers;
        num_queries = hdr.num_queries;
        num_classes = hdr.num_classes;

        ca_w_dim = w->slice("dec.0.ca.attn_weights.weight").dims[0];
        ca_off_dim = w->slice("dec.0.ca.sampling_offsets.weight").dims[0];
        ca_heads = (dec_d % 16 == 0 && ca_w_dim % 16 == 0) ? 16 : 8;
        ca_points = ca_w_dim / ca_heads;
        ca_head_dim = dec_d / ca_heads;
        sa_heads = 8;
        sa_head_dim = dec_d / sa_heads;

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        CUDNN_CHECK(cudnnCreate(&cudnn));
        CUDNN_CHECK(cudnnSetStream(cudnn, stream));

        // Configure cuDNN 3x3 Conv2d (`128 -> 128`, `24x24`, `pad=1, stride=1`)
        int c2f_half = static_cast<int>(dec_d / 2);
        CUDNN_CHECK(cudnnCreateTensorDescriptor(&conv_x_desc));
        CUDNN_CHECK(cudnnCreateTensorDescriptor(&conv_y_desc));
        CUDNN_CHECK(cudnnCreateFilterDescriptor(&conv_w_desc));
        CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(conv_x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                               1, c2f_half, static_cast<int>(grid_h), static_cast<int>(grid_w)));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(conv_y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                               1, c2f_half, static_cast<int>(grid_h), static_cast<int>(grid_w)));
        CUDNN_CHECK(cudnnSetFilter4dDescriptor(conv_w_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                               c2f_half, c2f_half, 3, 3));
        CUDNN_CHECK(cudnnSetConvolution2dDescriptor(conv_desc, 1, 1, 1, 1, 1, 1,
                                                    CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));

        int returned_algos = 0;
        cudnnConvolutionFwdAlgoPerf_t perf[8];
        CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(cudnn, conv_x_desc, conv_w_desc, conv_desc,
                                                           conv_y_desc, 8, &returned_algos, perf));
        for (int i = 0; i < returned_algos; ++i) {
            if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].memory <= (32ULL << 20)) {
                conv_algo = perf[i].algo;
                break;
            }
        }
        CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(cudnn, conv_x_desc, conv_w_desc, conv_desc,
                                                            conv_y_desc, conv_algo, &cudnn_ws_bytes));
        if (cudnn_ws_bytes > 0) {
            CUDA_CHECK(cudaMalloc(&d_cudnn_ws, cudnn_ws_bytes));
        }

        // Mapped unified memory I/O buffers
        size_t rgb_bytes = align256(static_cast<size_t>(src_w) * src_h * 3ULL);
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_rgb_mapped), rgb_bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_rgb_mapped), h_rgb_mapped, 0));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_mapped), align256(sizeof(TopKPage)), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_topk_mapped), h_topk_mapped, 0));
        std::memset(h_topk_mapped, 0, sizeof(TopKPage));

        if (fuse_qkv) {
            size_t w_single = static_cast<size_t>(enc_d) * enc_d;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fused_qkv_w), enc_layers * 3 * w_single * sizeof(float)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fused_qkv_b), enc_layers * 3 * enc_d * sizeof(float)));
            for (uint32_t i = 0; i < enc_layers; ++i) {
                const char* tags[3] = {"q", "k", "v"};
                for (int s = 0; s < 3; ++s) {
                    std::string wk = "enc." + std::to_string(i) + "." + tags[s] + ".weight";
                    std::string bk = "enc." + std::to_string(i) + "." + tags[s] + ".bias";
                    CUDA_CHECK(cudaMemcpy(d_fused_qkv_w + (i * 3 + s) * w_single, w->ptr(wk),
                                          w_single * sizeof(float), cudaMemcpyDeviceToDevice));
                    CUDA_CHECK(cudaMemcpy(d_fused_qkv_b + (i * 3 + s) * enc_d, w->ptr(bk),
                                          enc_d * sizeof(float), cudaMemcpyDeviceToDevice));
                }
            }
        }

        // Plan & allocate single static arena
        size_t cur = 0;
        auto reserve_f32 = [&](size_t count) -> size_t {
            size_t off = cur;
            cur += align256(count * sizeof(float));
            return off;
        };

        uint32_t patch_vec = 3 * hdr.patch_size * hdr.patch_size;
        uint32_t max_bhs = std::max(enc_heads * win_tokens_total, sa_heads * num_queries);
        uint32_t max_attn_scores = std::max(enc_heads * win_tokens_total * win_tokens_total,
                                            sa_heads * num_queries * num_queries);
        uint32_t max_qkv_elems = std::max(win_tokens_total * enc_d, num_queries * dec_d);

        size_t o_im2col = reserve_f32(spatial_tokens * patch_vec);
        size_t o_patch_proj = reserve_f32(spatial_tokens * enc_d);
        size_t o_stem_out = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_hidden = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_norm = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_q = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_k = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_v = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_qkv = reserve_f32(win_tokens_total * 3 * enc_d);
        size_t o_attn_qh = reserve_f32(max_qkv_elems);
        size_t o_attn_kh = reserve_f32(max_qkv_elems);
        size_t o_attn_vh = reserve_f32(max_qkv_elems);
        size_t o_attn_scores = reserve_f32(max_attn_scores);
        size_t o_attn_outh = reserve_f32(max_qkv_elems);
        size_t o_enc_attn_out = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_mid = reserve_f32(win_tokens_total * enc_d);
        size_t o_enc_ffn = reserve_f32(win_tokens_total * enc_ffn_d);
        size_t o_feat_concat = reserve_f32(spatial_tokens * 4 * enc_d);
        size_t o_proj_tmp256 = reserve_f32(spatial_tokens * dec_d);
        size_t o_proj_silu256 = reserve_f32(spatial_tokens * dec_d);
        size_t o_c2f_cat = reserve_f32(spatial_tokens * 5 * (dec_d / 2));
        size_t o_conv_nchw_in = reserve_f32(spatial_tokens * (dec_d / 2));
        size_t o_conv_nchw_out = reserve_f32(spatial_tokens * (dec_d / 2));
        size_t o_conv_nhwc_a = reserve_f32(spatial_tokens * (dec_d / 2));
        size_t o_conv_nhwc_b = reserve_f32(spatial_tokens * (dec_d / 2));
        size_t o_memory = reserve_f32(spatial_tokens * dec_d);
        size_t o_ts_prenorm = reserve_f32(spatial_tokens * dec_d);
        size_t o_ts_mem_norm = reserve_f32(spatial_tokens * dec_d);
        size_t o_ts_cls_logits = reserve_f32(spatial_tokens * num_classes);
        size_t o_ts_selected_mem = reserve_f32(num_queries * dec_d);
        size_t o_ts_proposals = reserve_f32(num_queries * 4);
        size_t o_ts_enc_delta = reserve_f32(num_queries * 4);
        size_t o_dec_refpoints = reserve_f32(num_queries * 4);
        size_t o_dec_sine_embed = reserve_f32(num_queries * 2 * dec_d);
        size_t o_dec_query_pos = reserve_f32(num_queries * dec_d);
        size_t o_dec_tgt = reserve_f32(num_queries * dec_d);
        size_t o_dec_qpos_in = reserve_f32(num_queries * dec_d);
        size_t o_dec_sa_q = reserve_f32(num_queries * dec_d);
        size_t o_dec_sa_k = reserve_f32(num_queries * dec_d);
        size_t o_dec_sa_v = reserve_f32(num_queries * dec_d);
        size_t o_dec_after_sa = reserve_f32(num_queries * dec_d);
        size_t o_dec_ca_val = reserve_f32(spatial_tokens * dec_d);
        size_t o_dec_ca_offsets = reserve_f32(num_queries * ca_off_dim);
        size_t o_dec_ca_logits = reserve_f32(num_queries * ca_w_dim);
        size_t o_dec_after_ca = reserve_f32(num_queries * dec_d);
        size_t o_dec_ffn = reserve_f32(num_queries * dec_ffn_d);
        size_t o_dec_tmp_a = reserve_f32(num_queries * dec_d);
        size_t o_dec_tmp_b = reserve_f32(num_queries * dec_d);
        size_t o_dec_hs_final = reserve_f32(num_queries * dec_d);
        size_t o_pred_logits = reserve_f32(num_queries * num_classes);
        size_t o_pred_box_delta = reserve_f32(num_queries * 4);
        (void)max_bhs;

        arena_bytes = cur;
        uint8_t* base = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&base), arena_bytes));
        d_arena = reinterpret_cast<float*>(base);
        auto at = [&](size_t off) { return reinterpret_cast<float*>(base + off); };

        im2col = at(o_im2col);
        patch_proj = at(o_patch_proj);
        stem_out = at(o_stem_out);
        enc_hidden = at(o_enc_hidden);
        enc_norm = at(o_enc_norm);
        enc_q = at(o_enc_q);
        enc_k = at(o_enc_k);
        enc_v = at(o_enc_v);
        enc_qkv = at(o_enc_qkv);
        attn_qh = at(o_attn_qh);
        attn_kh = at(o_attn_kh);
        attn_vh = at(o_attn_vh);
        attn_scores = at(o_attn_scores);
        attn_outh = at(o_attn_outh);
        enc_attn_out = at(o_enc_attn_out);
        enc_mid = at(o_enc_mid);
        enc_ffn = at(o_enc_ffn);
        feat_concat = at(o_feat_concat);
        proj_tmp256 = at(o_proj_tmp256);
        proj_silu256 = at(o_proj_silu256);
        c2f_cat = at(o_c2f_cat);
        conv_nchw_in = at(o_conv_nchw_in);
        conv_nchw_out = at(o_conv_nchw_out);
        conv_nhwc_a = at(o_conv_nhwc_a);
        conv_nhwc_b = at(o_conv_nhwc_b);
        memory = at(o_memory);
        ts_prenorm = at(o_ts_prenorm);
        ts_mem_norm = at(o_ts_mem_norm);
        ts_cls_logits = at(o_ts_cls_logits);
        ts_selected_mem = at(o_ts_selected_mem);
        ts_proposals = at(o_ts_proposals);
        ts_enc_delta = at(o_ts_enc_delta);
        dec_refpoints = at(o_dec_refpoints);
        dec_sine_embed = at(o_dec_sine_embed);
        dec_query_pos = at(o_dec_query_pos);
        dec_tgt = at(o_dec_tgt);
        dec_qpos_in = at(o_dec_qpos_in);
        dec_sa_q = at(o_dec_sa_q);
        dec_sa_k = at(o_dec_sa_k);
        dec_sa_v = at(o_dec_sa_v);
        dec_after_sa = at(o_dec_after_sa);
        dec_ca_val = at(o_dec_ca_val);
        dec_ca_offsets = at(o_dec_ca_offsets);
        dec_ca_logits = at(o_dec_ca_logits);
        dec_after_ca = at(o_dec_after_ca);
        dec_ffn = at(o_dec_ffn);
        dec_tmp_a = at(o_dec_tmp_a);
        dec_tmp_b = at(o_dec_tmp_b);
        dec_hs_final = at(o_dec_hs_final);
        pred_logits = at(o_pred_logits);
        pred_box_delta = at(o_pred_box_delta);
    }

    void stage_rgb(const RgbImage& img) {
        std::memcpy(h_rgb_mapped, img.rgb.data(), img.rgb.size());
    }

    void linear_gemm(
        const float* a,
        const float* b,
        const float* bias,
        const float* residual,
        float* c,
        uint32_t m,
        uint32_t n,
        uint32_t k,
        int act_mode = 0,
        uint32_t a_stride = 0,
        uint32_t c_stride = 0
    ) {
        if (a_stride == 0) a_stride = k;
        if (c_stride == 0) c_stride = n;
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
            &alpha,
            b, static_cast<int>(k),
            a, static_cast<int>(a_stride),
            &beta,
            c, static_cast<int>(c_stride)
        ));
        if (bias != nullptr || act_mode != 0 || residual != nullptr) {
            dim3 grid((n + 255) / 256, m);
            epilogue_bias_act_res_kernel<<<grid, 256, 0, stream>>>(
                c, bias, residual, m, n, c_stride, act_mode
            );
        }
    }

    void multihead_attn_cublas(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t batches,
        uint32_t seq_len,
        uint32_t heads,
        uint32_t head_dim,
        float scale,
        uint32_t qkv_stride
    ) {
        uint32_t d_model = heads * head_dim;
        uint32_t total = batches * seq_len * d_model;
        uint32_t bh = batches * heads;

        pack_qkv_bhsd_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            q, k, v, attn_qh, attn_kh, attn_vh, batches, seq_len, heads, head_dim, qkv_stride
        );

        const float zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(seq_len), static_cast<int>(seq_len), static_cast<int>(head_dim),
            &scale,
            attn_kh, static_cast<int>(head_dim), static_cast<long long>(seq_len) * head_dim,
            attn_qh, static_cast<int>(head_dim), static_cast<long long>(seq_len) * head_dim,
            &zero,
            attn_scores, static_cast<int>(seq_len), static_cast<long long>(seq_len) * seq_len,
            static_cast<int>(bh)
        ));

        softmax_rows_kernel<<<bh * seq_len, 32, 0, stream>>>(attn_scores, bh * seq_len, seq_len);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            static_cast<int>(head_dim), static_cast<int>(seq_len), static_cast<int>(seq_len),
            &one,
            attn_vh, static_cast<int>(head_dim), static_cast<long long>(seq_len) * head_dim,
            attn_scores, static_cast<int>(seq_len), static_cast<long long>(seq_len) * seq_len,
            &zero,
            attn_outh, static_cast<int>(head_dim), static_cast<long long>(seq_len) * head_dim,
            static_cast<int>(bh)
        ));

        unpack_bhsd_to_bshd_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            attn_outh, out, batches, seq_len, heads, head_dim
        );
    }

    void conv3x3_cudnn(
        const float* in_nhwc,
        uint32_t in_stride,
        uint32_t col_offset,
        const float* weight_kcrs,
        float* out_nhwc
    ) {
        uint32_t c_half = dec_d / 2;
        uint32_t total = spatial_tokens * c_half;
        nhwc_strided_to_nchw_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            in_nhwc, conv_nchw_in, spatial_tokens, c_half, in_stride, col_offset
        );
        const float one = 1.0f, zero = 0.0f;
        CUDNN_CHECK(cudnnConvolutionForward(
            cudnn, &one, conv_x_desc, conv_nchw_in, conv_w_desc, weight_kcrs,
            conv_desc, conv_algo, d_cudnn_ws, cudnn_ws_bytes,
            &zero, conv_y_desc, conv_nchw_out
        ));
        nchw_to_nhwc_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            conv_nchw_out, out_nhwc, spatial_tokens, c_half
        );
    }

    void enqueue_forward(float postproc_min_score, cudaEvent_t stage_ev[7] = nullptr) {
        const auto& hdr = w->hdr;
        uint32_t total_dst_px = hdr.resolution * hdr.resolution;
        uint32_t patch_vec = 3 * hdr.patch_size * hdr.patch_size;

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[0], stream));

        // 1. Stem: RGB Bilinear Resize + Norm + Patch Im2Col + PatchProj + Window Assemble
        rgb_resize_norm_im2col_kernel<<<(total_dst_px + 255) / 256, 256, 0, stream>>>(
            d_rgb_mapped, im2col, src_w, src_h, hdr.resolution, hdr.patch_size, hdr.num_windows
        );
        linear_gemm(im2col, w->ptr("stem.patch_proj.weight"), w->ptr("stem.patch_proj.bias"),
                    nullptr, patch_proj, spatial_tokens, enc_d, patch_vec);
        uint32_t stem_elems = win_tokens_total * enc_d;
        embed_win_assemble_kernel<<<(stem_elems + 255) / 256, 256, 0, stream>>>(
            patch_proj, w->ptr("stem.cls_token"), w->ptr("stem.pos_embed"), stem_out,
            grid_h, grid_w, hdr.num_windows, enc_d
        );

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[1], stream));

        // 2. DINOv2 12-Layer Windowed/Global Encoder
        uint32_t stage_stride = enc_layers / 4;
        uint32_t out_feats[4] = {stage_stride, stage_stride * 2, stage_stride * 3, stage_stride * 4};
        float enc_scale = 1.0f / std::sqrt(static_cast<float>(enc_head_dim));
        float* final_ln_w = w->ptr("enc.final_ln.weight");
        float* final_ln_b = w->ptr("enc.final_ln.bias");

        for (uint32_t i = 0; i < enc_layers; ++i) {
            const float* cur_in = (i == 0) ? stem_out : enc_hidden;
            std::string p = "enc." + std::to_string(i);

            layernorm_kernel<<<win_tokens_total, 32, 0, stream>>>(
                cur_in, w->ptr(p + ".norm1.weight"), w->ptr(p + ".norm1.bias"),
                enc_norm, win_tokens_total, enc_d, enc_d, enc_d, 1e-6f, 0
            );

            bool run_full = (i == out_feats[0] || i == out_feats[1] || i == out_feats[2] || i == out_feats[3]);
            uint32_t attn_seq = (run_full || hdr.num_windows <= 1) ? win_tokens_total : toks_per_win;
            uint32_t attn_batches = (run_full || hdr.num_windows <= 1) ? 1U : num_win_sq;

            if (fuse_qkv) {
                size_t w_off = static_cast<size_t>(i) * 3ULL * enc_d * enc_d;
                size_t b_off = static_cast<size_t>(i) * 3ULL * enc_d;
                linear_gemm(enc_norm, d_fused_qkv_w + w_off, d_fused_qkv_b + b_off,
                            nullptr, enc_qkv, win_tokens_total, 3 * enc_d, enc_d);
                multihead_attn_cublas(enc_qkv, enc_qkv + enc_d, enc_qkv + 2 * enc_d, enc_attn_out,
                                      attn_batches, attn_seq, enc_heads, enc_head_dim, enc_scale, 3 * enc_d);
            } else {
                linear_gemm(enc_norm, w->ptr(p + ".q.weight"), w->ptr(p + ".q.bias"),
                            nullptr, enc_q, win_tokens_total, enc_d, enc_d);
                linear_gemm(enc_norm, w->ptr(p + ".k.weight"), w->ptr(p + ".k.bias"),
                            nullptr, enc_k, win_tokens_total, enc_d, enc_d);
                linear_gemm(enc_norm, w->ptr(p + ".v.weight"), w->ptr(p + ".v.bias"),
                            nullptr, enc_v, win_tokens_total, enc_d, enc_d);
                multihead_attn_cublas(enc_q, enc_k, enc_v, enc_attn_out,
                                      attn_batches, attn_seq, enc_heads, enc_head_dim, enc_scale, enc_d);
            }

            linear_gemm(enc_attn_out, w->ptr(p + ".out.weight"), w->ptr(p + ".out.bias"),
                        cur_in, enc_mid, win_tokens_total, enc_d, enc_d);

            layernorm_kernel<<<win_tokens_total, 32, 0, stream>>>(
                enc_mid, w->ptr(p + ".norm2.weight"), w->ptr(p + ".norm2.bias"),
                enc_norm, win_tokens_total, enc_d, enc_d, enc_d, 1e-6f, 0
            );
            linear_gemm(enc_norm, w->ptr(p + ".fc1.weight"), w->ptr(p + ".fc1.bias"),
                        nullptr, enc_ffn, win_tokens_total, enc_ffn_d, enc_d, 1);
            linear_gemm(enc_ffn, w->ptr(p + ".fc2.weight"), w->ptr(p + ".fc2.bias"),
                        enc_mid, enc_hidden, win_tokens_total, enc_d, enc_ffn_d, 0);

            for (int slot = 0; slot < 4; ++slot) {
                if (i + 1 == out_feats[slot]) {
                    stage_unwindow_ln_cat_kernel<<<spatial_tokens, 32, 0, stream>>>(
                        enc_hidden, final_ln_w, final_ln_b, feat_concat,
                        grid_h, grid_w, hdr.num_windows, enc_d, 4 * enc_d, slot * enc_d, 1e-6f
                    );
                }
            }
        }

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[2], stream));

        // 3. P4 `C2f` MultiScaleProjector (cuBLAS 1x1 + cuDNN 3x3)
        uint32_t c2f_half = dec_d / 2;
        uint32_t c2f_cat_stride = c2f_half * 5;
        linear_gemm(feat_concat, w->ptr("proj.cv1.weight"), nullptr, nullptr,
                    proj_tmp256, spatial_tokens, dec_d, 4 * enc_d);
        layernorm_kernel<<<spatial_tokens, 32, 0, stream>>>(
            proj_tmp256, w->ptr("proj.cv1.ln.weight"), w->ptr("proj.cv1.ln.bias"),
            c2f_cat, spatial_tokens, dec_d, dec_d, c2f_cat_stride, 1e-6f, 3
        );

        for (int b = 0; b < 3; ++b) {
            std::string pb = "proj.m." + std::to_string(b);
            conv3x3_cudnn(c2f_cat, c2f_cat_stride, (1 + b) * c2f_half,
                          w->ptr(pb + ".cv1.weight"), conv_nhwc_a);
            layernorm_kernel<<<spatial_tokens, 32, 0, stream>>>(
                conv_nhwc_a, w->ptr(pb + ".cv1.ln.weight"), w->ptr(pb + ".cv1.ln.bias"),
                conv_nhwc_b, spatial_tokens, c2f_half, c2f_half, c2f_half, 1e-6f, 3
            );
            conv3x3_cudnn(conv_nhwc_b, c2f_half, 0,
                          w->ptr(pb + ".cv2.weight"), conv_nhwc_a);
            layernorm_kernel<<<spatial_tokens, 32, 0, stream>>>(
                conv_nhwc_a, w->ptr(pb + ".cv2.ln.weight"), w->ptr(pb + ".cv2.ln.bias"),
                c2f_cat + (2 + b) * c2f_half, spatial_tokens, c2f_half, c2f_half, c2f_cat_stride, 1e-6f, 3
            );
        }

        linear_gemm(c2f_cat, w->ptr("proj.cv2.weight"), nullptr, nullptr,
                    proj_tmp256, spatial_tokens, dec_d, c2f_cat_stride, 0, c2f_cat_stride, dec_d);
        layernorm_kernel<<<spatial_tokens, 32, 0, stream>>>(
            proj_tmp256, w->ptr("proj.cv2.ln.weight"), w->ptr("proj.cv2.ln.bias"),
            proj_silu256, spatial_tokens, dec_d, dec_d, dec_d, 1e-6f, 3
        );
        layernorm_kernel<<<spatial_tokens, 32, 0, stream>>>(
            proj_silu256, w->ptr("proj.out_ln.weight"), w->ptr("proj.out_ln.bias"),
            memory, spatial_tokens, dec_d, dec_d, dec_d, 1e-6f, 0
        );

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[3], stream));

        // 4. Two-Stage Proposal Selection & 4D Reference Sine Encoding
        linear_gemm(memory, w->ptr("ts.enc_output.weight"), w->ptr("ts.enc_output.bias"),
                    nullptr, ts_prenorm, spatial_tokens, dec_d, dec_d);
        layernorm_kernel<<<spatial_tokens, 32, 0, stream>>>(
            ts_prenorm, w->ptr("ts.enc_output_norm.weight"), w->ptr("ts.enc_output_norm.bias"),
            ts_mem_norm, spatial_tokens, dec_d, dec_d, dec_d, 1e-5f, 0
        );
        linear_gemm(ts_mem_norm, w->ptr("ts.class_embed.weight"), w->ptr("ts.class_embed.bias"),
                    nullptr, ts_cls_logits, spatial_tokens, num_classes, dec_d);

        two_stage_topk_gather_kernel<<<1, 256, 0, stream>>>(
            ts_mem_norm, ts_cls_logits, ts_selected_mem, ts_proposals,
            grid_h, grid_w, dec_d, num_classes, num_queries, 0.05f
        );

        linear_gemm(ts_selected_mem, w->ptr("ts.bbox.0.weight"), w->ptr("ts.bbox.0.bias"),
                    nullptr, dec_tmp_a, num_queries, dec_d, dec_d, 2);
        linear_gemm(dec_tmp_a, w->ptr("ts.bbox.1.weight"), w->ptr("ts.bbox.1.bias"),
                    nullptr, dec_tmp_b, num_queries, dec_d, dec_d, 2);
        linear_gemm(dec_tmp_b, w->ptr("ts.bbox.2.weight"), w->ptr("ts.bbox.2.bias"),
                    nullptr, ts_enc_delta, num_queries, 4, dec_d, 0);

        uint32_t sine_dim = dec_d / 2;
        two_stage_refpoint_sine_kernel<<<num_queries, sine_dim, 0, stream>>>(
            ts_proposals, ts_enc_delta, w->ptr("dec.refpoint_embed"),
            dec_refpoints, dec_sine_embed, num_queries, sine_dim
        );

        linear_gemm(dec_sine_embed, w->ptr("dec.ref_point_head.0.weight"), w->ptr("dec.ref_point_head.0.bias"),
                    nullptr, dec_tmp_a, num_queries, dec_d, 4 * sine_dim, 2);
        linear_gemm(dec_tmp_a, w->ptr("dec.ref_point_head.1.weight"), w->ptr("dec.ref_point_head.1.bias"),
                    nullptr, dec_query_pos, num_queries, dec_d, dec_d, 0);

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[4], stream));

        // 5. Shallow Deformable Decoder Layers
        uint32_t query_elems = num_queries * dec_d;
        float sa_scale = 1.0f / std::sqrt(static_cast<float>(sa_head_dim));
        const float* learned_qfeat = w->ptr("dec.query_feat");

        for (uint32_t l = 0; l < dec_layers; ++l) {
            const float* cur_tgt = (l == 0) ? learned_qfeat : dec_tgt;
            std::string dl = "dec." + std::to_string(l);

            elementwise_add_kernel<<<(query_elems + 255) / 256, 256, 0, stream>>>(
                cur_tgt, dec_query_pos, dec_qpos_in, query_elems
            );
            linear_gemm(dec_qpos_in, w->ptr(dl + ".sa.q.weight"), w->ptr(dl + ".sa.q.bias"),
                        nullptr, dec_sa_q, num_queries, dec_d, dec_d);
            linear_gemm(dec_qpos_in, w->ptr(dl + ".sa.k.weight"), w->ptr(dl + ".sa.k.bias"),
                        nullptr, dec_sa_k, num_queries, dec_d, dec_d);
            linear_gemm(cur_tgt, w->ptr(dl + ".sa.v.weight"), w->ptr(dl + ".sa.v.bias"),
                        nullptr, dec_sa_v, num_queries, dec_d, dec_d);

            multihead_attn_cublas(dec_sa_q, dec_sa_k, dec_sa_v, dec_tmp_a,
                                  1, num_queries, sa_heads, sa_head_dim, sa_scale, dec_d);

            linear_gemm(dec_tmp_a, w->ptr(dl + ".sa.out.weight"), w->ptr(dl + ".sa.out.bias"),
                        cur_tgt, dec_tmp_b, num_queries, dec_d, dec_d);
            layernorm_kernel<<<num_queries, 32, 0, stream>>>(
                dec_tmp_b, w->ptr(dl + ".norm1.weight"), w->ptr(dl + ".norm1.bias"),
                dec_after_sa, num_queries, dec_d, dec_d, dec_d, 1e-5f, 0
            );

            // Cross-Attention
            elementwise_add_kernel<<<(query_elems + 255) / 256, 256, 0, stream>>>(
                dec_after_sa, dec_query_pos, dec_qpos_in, query_elems
            );
            linear_gemm(memory, w->ptr(dl + ".ca.value_proj.weight"), w->ptr(dl + ".ca.value_proj.bias"),
                        nullptr, dec_ca_val, spatial_tokens, dec_d, dec_d);
            linear_gemm(dec_qpos_in, w->ptr(dl + ".ca.sampling_offsets.weight"), w->ptr(dl + ".ca.sampling_offsets.bias"),
                        nullptr, dec_ca_offsets, num_queries, ca_off_dim, dec_d);
            linear_gemm(dec_qpos_in, w->ptr(dl + ".ca.attn_weights.weight"), w->ptr(dl + ".ca.attn_weights.bias"),
                        nullptr, dec_ca_logits, num_queries, ca_w_dim, dec_d);

            ms_deform_ca_kernel<<<(query_elems + 255) / 256, 256, 0, stream>>>(
                dec_ca_val, dec_refpoints, dec_ca_offsets, dec_ca_logits, dec_tmp_a,
                num_queries, ca_heads, ca_head_dim, ca_points, grid_h, grid_w
            );

            linear_gemm(dec_tmp_a, w->ptr(dl + ".ca.output_proj.weight"), w->ptr(dl + ".ca.output_proj.bias"),
                        dec_after_sa, dec_tmp_b, num_queries, dec_d, dec_d);
            layernorm_kernel<<<num_queries, 32, 0, stream>>>(
                dec_tmp_b, w->ptr(dl + ".norm2.weight"), w->ptr(dl + ".norm2.bias"),
                dec_after_ca, num_queries, dec_d, dec_d, dec_d, 1e-5f, 0
            );

            // FFN
            linear_gemm(dec_after_ca, w->ptr(dl + ".ffn1.weight"), w->ptr(dl + ".ffn1.bias"),
                        nullptr, dec_ffn, num_queries, dec_ffn_d, dec_d, 2);
            linear_gemm(dec_ffn, w->ptr(dl + ".ffn2.weight"), w->ptr(dl + ".ffn2.bias"),
                        dec_after_ca, dec_tmp_b, num_queries, dec_d, dec_ffn_d, 0);
            layernorm_kernel<<<num_queries, 32, 0, stream>>>(
                dec_tmp_b, w->ptr(dl + ".norm3.weight"), w->ptr(dl + ".norm3.bias"),
                dec_tgt, num_queries, dec_d, dec_d, dec_d, 1e-5f, 0
            );
        }

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[5], stream));

        // 6. Final Norm, Class/BBox Heads & Top-K Unified Output
        const float* final_in = (dec_layers == 0) ? learned_qfeat : dec_tgt;
        layernorm_kernel<<<num_queries, 32, 0, stream>>>(
            final_in, w->ptr("dec.norm.weight"), w->ptr("dec.norm.bias"),
            dec_hs_final, num_queries, dec_d, dec_d, dec_d, 1e-5f, 0
        );
        linear_gemm(dec_hs_final, w->ptr("head.class.weight"), w->ptr("head.class.bias"),
                    nullptr, pred_logits, num_queries, num_classes, dec_d);
        linear_gemm(dec_hs_final, w->ptr("head.bbox.0.weight"), w->ptr("head.bbox.0.bias"),
                    nullptr, dec_tmp_a, num_queries, dec_d, dec_d, 2);
        linear_gemm(dec_tmp_a, w->ptr("head.bbox.1.weight"), w->ptr("head.bbox.1.bias"),
                    nullptr, dec_tmp_b, num_queries, dec_d, dec_d, 2);
        linear_gemm(dec_tmp_b, w->ptr("head.bbox.2.weight"), w->ptr("head.bbox.2.bias"),
                    nullptr, pred_box_delta, num_queries, 4, dec_d, 0);

        topk_decode_kernel<<<1, 32, 0, stream>>>(
            pred_logits, pred_box_delta, dec_refpoints, d_topk_mapped,
            num_queries, num_classes, MAX_TOPK, postproc_min_score
        );

        if (stage_ev) CUDA_CHECK(cudaEventRecord(stage_ev[6], stream));
    }

    std::unordered_map<std::string, std::vector<float>> read_probes() {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto fetch16 = [](const float* d_ptr) {
            std::vector<float> v(16);
            CUDA_CHECK(cudaMemcpy(v.data(), d_ptr, 16 * sizeof(float), cudaMemcpyDeviceToHost));
            return v;
        };
        std::unordered_map<std::string, std::vector<float>> m;
        m["stem_embeddings"] = fetch16(stem_out);
        m["backbone_concat_nhwc"] = fetch16(feat_concat);
        m["projector_memory_nhwc"] = fetch16(memory);
        m["decoder_hs_final"] = fetch16(dec_hs_final);
        m["pred_logits_q0"] = fetch16(pred_logits);

        auto deltas = fetch16(pred_box_delta);
        auto refs = fetch16(dec_refpoints);
        std::vector<float> boxes(16);
        for (int q = 0; q < 4; ++q) {
            int b = q * 4;
            boxes[b + 0] = deltas[b + 0] * refs[b + 2] + refs[b + 0];
            boxes[b + 1] = deltas[b + 1] * refs[b + 3] + refs[b + 1];
            boxes[b + 2] = std::exp(deltas[b + 2]) * refs[b + 2];
            boxes[b + 3] = std::exp(deltas[b + 3]) * refs[b + 3];
        }
        m["pred_boxes_q0_q3"] = boxes;
        return m;
    }
};

#ifdef USE_TENSORRT
// ============================================================================
// Optional Official NVIDIA TensorRT 8.2.1.9 (`libnvinfer8` + `cudart`) Runner
// ============================================================================
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "[TRT] %s\n", msg);
        }
    }
};

static int run_tensorrt_bench(
    uint64_t mem_avail_0_kb,
    const std::string& onnx_path,
    const std::string& engine_cache_path,
    const RgbImage& img,
    const GoldenBundle* golden,
    bool use_fp16,
    int warmup,
    int iters,
    float threshold
) {
    TrtLogger logger;
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    bool loaded_from_cache = false;
    size_t engine_blob_bytes = 0;

    double t_build0 = monotonic_ms();
    std::ifstream ef(engine_cache_path, std::ios::binary | std::ios::ate);
    if (ef.good()) {
        std::streamsize sz = ef.tellg();
        ef.seekg(0, std::ios::beg);
        std::vector<char> blob(static_cast<size_t>(sz));
        if (!ef.read(blob.data(), sz)) {
            std::fprintf(stderr, "Failed reading cached TRT engine: %s\n", engine_cache_path.c_str());
            return 1;
        }
        engine_blob_bytes = blob.size();
        loaded_from_cache = true;
        runtime = nvinfer1::createInferRuntime(logger);
        engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    } else {
        auto* builder = nvinfer1::createInferBuilder(logger);
        uint32_t flag = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
        auto* network = builder->createNetworkV2(flag);
        auto* parser = nvonnxparser::createParser(*network, logger);
        if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kERROR))) {
            std::fprintf(stderr, "TensorRT 8.2 failed parsing ONNX: %s\n", onnx_path.c_str());
            return 1;
        }
        auto* config = builder->createBuilderConfig();
        config->setMaxWorkspaceSize(256ULL << 20);
        if (use_fp16 && builder->platformHasFastFp16()) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
        engine = builder->buildEngineWithConfig(*network, *config);
        if (!engine) {
            std::fprintf(stderr, "TensorRT 8.2 failed building engine\n");
            return 1;
        }
        if (!engine_cache_path.empty()) {
            auto* ser = engine->serialize();
            engine_blob_bytes = ser->size();
            std::ofstream out(engine_cache_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(ser->data()), static_cast<std::streamsize>(ser->size()));
            ser->destroy();
        }
        config->destroy();
        parser->destroy();
        network->destroy();
        builder->destroy();
    }
    double build_ms = monotonic_ms() - t_build0;
    auto* context = engine->createExecutionContext();

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    constexpr uint32_t RES = 384;
    constexpr uint32_t NUM_Q = 300;
    constexpr uint32_t NUM_C = 91;

    uint8_t *h_rgb = nullptr, *d_rgb = nullptr;
    TopKPage *h_topk = nullptr, *d_topk = nullptr;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_rgb), align256(img.rgb.size()), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_rgb), h_rgb, 0));
    std::memcpy(h_rgb, img.rgb.data(), img.rgb.size());

    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_topk), align256(sizeof(TopKPage)), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_topk), h_topk, 0));

    float *d_in_nchw = nullptr, *d_dets = nullptr, *d_labels = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_in_nchw), 3 * RES * RES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_dets), NUM_Q * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_labels), NUM_Q * NUM_C * sizeof(float)));

    int nb = engine->getNbBindings();
    std::vector<void*> bindings(nb, nullptr);
    for (int i = 0; i < nb; ++i) {
        std::string bname = engine->getBindingName(i);
        if (engine->bindingIsInput(i)) {
            bindings[i] = d_in_nchw;
        } else if (bname.find("det") != std::string::npos || engine->getBindingDimensions(i).d[2] == 4) {
            bindings[i] = d_dets;
        } else {
            bindings[i] = d_labels;
        }
    }

    float postproc_min_score = (golden != nullptr) ? 0.0f : threshold;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto step_trt = [&](float& gpu_ev_ms) -> double {
        double t0 = monotonic_ms();
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        rgb_resize_norm_nchw_kernel<<<(RES * RES + 255) / 256, 256, 0, stream>>>(
            d_rgb, d_in_nchw, img.width, img.height, RES
        );
        if (!context->enqueueV2(bindings.data(), stream, nullptr)) {
            std::fprintf(stderr, "TensorRT enqueueV2 failed!\n");
            std::exit(1);
        }
        topk_decode_kernel<<<1, 32, 0, stream>>>(
            d_labels, d_dets, nullptr, d_topk, NUM_Q, NUM_C, MAX_TOPK, postproc_min_score
        );
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double wall = monotonic_ms() - t0;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ev_ms, ev0, ev1));
        return wall;
    };

    double warmup_first_ms = 0.0;
    for (int i = 0; i < warmup; ++i) {
        float ev_ms = 0.0f;
        double wms = step_trt(ev_ms);
        if (i == 0) warmup_first_ms = wms;
    }

    std::vector<double> wall_samples, ev_samples;
    for (int i = 0; i < iters; ++i) {
        float ev_ms = 0.0f;
        double wms = step_trt(ev_ms);
        wall_samples.push_back(wms);
        ev_samples.push_back(static_cast<double>(ev_ms));
    }
    std::sort(wall_samples.begin(), wall_samples.end());
    std::sort(ev_samples.begin(), ev_samples.end());
    double w_mean = std::accumulate(wall_samples.begin(), wall_samples.end(), 0.0) / wall_samples.size();
    double e_mean = std::accumulate(ev_samples.begin(), ev_samples.end(), 0.0) / ev_samples.size();

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    ProcMemSnapshot pm = sample_proc_mem();
    double sys_delta_mib = (mem_avail_0_kb > pm.mem_avail_kb)
        ? static_cast<double>(mem_avail_0_kb - pm.mem_avail_kb) / 1024.0
        : 0.0;
    double dev_act_mib = static_cast<double>(engine->getDeviceMemorySize()) / (1024.0 * 1024.0);
    double eng_blob_mib = static_cast<double>(engine_blob_bytes) / (1024.0 * 1024.0);
    std::printf("=== [Official TensorRT %d.%d.%d (%s)] End-to-End RF-DETR Benchmark ===\n",
                NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, use_fp16 ? "FP16" : "FP32");
    std::printf("  Device         : %s (sm_%d%d) | %s=%.2f ms (engine=%.2f MiB, ctx_act=%.2f MiB)\n",
                prop.name, prop.major, prop.minor,
                loaded_from_cache ? "engine_deserialize" : "engine_build",
                build_ms, eng_blob_mib, dev_act_mib);
    std::printf("  Wall Latency   : warmup=%.2f ms | steady (%d runs): min=%.2f ms, p50=%.2f ms, mean=%.2f ms, max=%.2f ms (%.2f FPS)\n",
                warmup_first_ms, iters, wall_samples.front(), wall_samples[iters / 2], w_mean, wall_samples.back(), 1000.0 / w_mean);
    std::printf("  CUDA Event GPU : min=%.2f ms, p50=%.2f ms, mean=%.2f ms, max=%.2f ms\n",
                ev_samples.front(), ev_samples[iters / 2], e_mean, ev_samples.back());
    std::printf("  Physical Mem   : sys_mem_delta=%.2f MiB | proc VmHWM=%.2f MiB, VmRSS=%.2f MiB (RssAnon=%.2f, RssFile=%.2f MiB)\n",
                sys_delta_mib,
                static_cast<double>(pm.vm_hwm_kb) / 1024.0,
                static_cast<double>(pm.vm_rss_kb) / 1024.0,
                static_cast<double>(pm.rss_anon_kb) / 1024.0,
                static_cast<double>(pm.rss_file_kb) / 1024.0);

    uint32_t valid = std::min(h_topk->valid_count, MAX_TOPK);
    float fw = static_cast<float>(img.width), fh = static_cast<float>(img.height);
    std::printf("\n=== [TensorRT %s] Detections >= %.2f ===\n", use_fp16 ? "FP16" : "FP32", threshold);
    int rank = 0;
    for (uint32_t i = 0; i < valid; ++i) {
        const auto& d = h_topk->detections[i];
        if (d.score < threshold) continue;
        float x1 = std::max(0.0f, std::min(fw, (d.cx - 0.5f * d.w) * fw));
        float y1 = std::max(0.0f, std::min(fh, (d.cy - 0.5f * d.h) * fh));
        float x2 = std::max(0.0f, std::min(fw, (d.cx + 0.5f * d.w) * fw));
        float y2 = std::max(0.0f, std::min(fh, (d.cy + 0.5f * d.h) * fh));
        std::printf("  #%-2d %-14s (class=%-2u, query=%-3u) score=%.6f | xyxy_px=[%6.1f, %6.1f, %6.1f, %6.1f]\n",
                    rank++, coco_class_name(d.class_id), d.class_id, d.query_id, d.score, x1, y1, x2, y2);
    }

    if (golden != nullptr) {
        std::printf("\n=== [TensorRT %s] Top-10 Detection Alignment vs PyTorch FP32 Golden ===\n",
                    use_fp16 ? "FP16" : "FP32");
        size_t n_cmp = std::min<size_t>({10ULL, valid, golden->top25.size()});
        for (size_t i = 0; i < n_cmp; ++i) {
            const auto& d = h_topk->detections[i];
            const auto& r = golden->top25[i];
            float xy[4] = {
                std::max(0.0f, std::min(fw, (d.cx - 0.5f * d.w) * fw)),
                std::max(0.0f, std::min(fh, (d.cy - 0.5f * d.h) * fh)),
                std::max(0.0f, std::min(fw, (d.cx + 0.5f * d.w) * fw)),
                std::max(0.0f, std::min(fh, (d.cy + 0.5f * d.h) * fh))
            };
            float max_px = 0.0f;
            for (int k = 0; k < 4; ++k) max_px = std::max(max_px, std::fabs(xy[k] - r.xyxy_px[k]));
            std::printf("  Top-%-2zu %-10s (cls=%-2u) | query TRT=%-3u Ref=%-3u | score TRT=%.6f Ref=%.6f (|d|=%.2e) | max_px_err=%.3fpx | IoU=%.6f\n",
                        i, coco_class_name(d.class_id), d.class_id, d.query_id, r.query_id,
                        d.score, r.score, std::fabs(d.score - r.score), max_px, box_iou_xyxy(xy, r.xyxy_px));
        }
    }

    context->destroy();
    engine->destroy();
    if (runtime) runtime->destroy();
    return 0;
}
#endif

// ============================================================================
// CLI Entrypoint
// ============================================================================
int main(int argc, char** argv) {
    uint64_t mem_avail_0_kb = read_mem_available_kb();
    std::string mode = "cublas";
    std::string weights_path;
    std::string onnx_path;
    std::string trt_engine_path;
    std::string image_path;
    std::string golden_path;
    int warmup = 2;
    int iters = 10;
    float threshold = 0.30f;
    bool profile = false;
    bool qkv_fused = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--onnx" && i + 1 < argc) onnx_path = argv[++i];
        else if (a == "--trt-engine" && i + 1 < argc) trt_engine_path = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden_path = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--threshold" && i + 1 < argc) threshold = std::stof(argv[++i]);
        else if (a == "--profile") profile = true;
        else if (a == "--qkv-fused") qkv_fused = true;
    }

    if (image_path.empty()) {
        std::fprintf(stderr, "Usage: %s --mode <cublas|trt-fp32|trt-fp16> --image <input.ppm> [--weights <rf-detr-nano.rfdw>] [--onnx <model.onnx>] [--golden <pytorch_golden.json>] [--warmup 2] [--iters 10] [--qkv-fused] [--profile]\n", argv[0]);
        return 1;
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
    RgbImage img = load_ppm_p6(image_path);
    GoldenBundle golden_bundle;
    const GoldenBundle* golden_ptr = nullptr;
    if (!golden_path.empty()) {
        golden_bundle = load_golden_json(golden_path);
        golden_ptr = &golden_bundle;
    }

    if (mode == "trt-fp32" || mode == "trt-fp16") {
#ifdef USE_TENSORRT
        return run_tensorrt_bench(mem_avail_0_kb, onnx_path, trt_engine_path, img, golden_ptr,
                                  mode == "trt-fp16", warmup, iters, threshold);
#else
        std::fprintf(stderr, "Binary compiled without -DUSE_TENSORRT\n");
        return 1;
#endif
    }

    if (weights_path.empty()) {
        std::fprintf(stderr, "--weights <file.rfdw> is required for --mode cublas\n");
        return 1;
    }

    double t_ctx0 = monotonic_ms();
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int rt_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rt_ver));
    double ctx_ms = monotonic_ms() - t_ctx0;

    double t_w0 = monotonic_ms();
    LoadedRfdw weights = load_rfdw(weights_path);
    double weights_ms = monotonic_ms() - t_w0;

    double t_init0 = monotonic_ms();
    OfficialCudaRfDetrEngine eng;
    eng.init(weights, img.width, img.height, qkv_fused);
    eng.stage_rgb(img);
    double init_ms = monotonic_ms() - t_init0;

    float postproc_min_score = (golden_ptr != nullptr) ? 0.0f : threshold;

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    double warmup_first_wall = 0.0;
    for (int i = 0; i < warmup; ++i) {
        double t0 = monotonic_ms();
        eng.enqueue_forward(postproc_min_score);
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        double wms = monotonic_ms() - t0;
        if (i == 0) warmup_first_wall = wms;
    }

    std::vector<double> wall_ms, gpu_ev_ms;
    wall_ms.reserve(iters);
    gpu_ev_ms.reserve(iters);

    for (int i = 0; i < iters; ++i) {
        double t0 = monotonic_ms();
        CUDA_CHECK(cudaEventRecord(ev_start, eng.stream));
        eng.enqueue_forward(postproc_min_score);
        CUDA_CHECK(cudaEventRecord(ev_stop, eng.stream));
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        volatile uint32_t magic_chk = eng.h_topk_mapped->magic;
        if (magic_chk != TOPK_MAGIC) {
            std::fprintf(stderr, "TopK magic mismatch: 0x%08x\n", magic_chk);
            return 1;
        }
        double wms = monotonic_ms() - t0;
        float ems = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ems, ev_start, ev_stop));
        wall_ms.push_back(wms);
        gpu_ev_ms.push_back(static_cast<double>(ems));
    }

    std::sort(wall_ms.begin(), wall_ms.end());
    std::sort(gpu_ev_ms.begin(), gpu_ev_ms.end());
    double w_mean = std::accumulate(wall_ms.begin(), wall_ms.end(), 0.0) / wall_ms.size();
    double e_mean = std::accumulate(gpu_ev_ms.begin(), gpu_ev_ms.end(), 0.0) / gpu_ev_ms.size();

    const auto& hdr = weights.hdr;
    std::printf("=== [Official CUDA %d.%d + cuBLAS + cuDNN %d.%d.%d] End-to-End RF-DETR Benchmark ===\n",
                rt_ver / 1000, (rt_ver % 100) / 10, CUDNN_MAJOR, CUDNN_MINOR, CUDNN_PATCHLEVEL);
    std::printf("  Device / SM    : %s (sm_%d%d) | qkv_mode=%s | cudnn_3x3_algo=%d (ws=%.1f KiB)\n",
                prop.name, prop.major, prop.minor, qkv_fused ? "fused-3d" : "standard-3x",
                static_cast<int>(eng.conv_algo), static_cast<double>(eng.cudnn_ws_bytes) / 1024.0);
    std::printf("  Model Config   : res=%ux%u patch=%u win=%u | enc=%uLx%ud (%uh) | dec=%uLx%ud (ffn=%u) | queries=%u classes=%u\n",
                hdr.resolution, hdr.resolution, hdr.patch_size, hdr.num_windows,
                hdr.encoder_layers, hdr.d_model, hdr.num_heads,
                hdr.decoder_layers, hdr.dec_d_model, hdr.dec_ffn_dim,
                hdr.num_queries, hdr.num_classes);
    std::printf("  Setup Timing   : cuda_ctx=%.2f ms | weights_upload=%.2f ms (%.2f MiB) | handles+arena=%.2f ms (arena=%.2f MiB)\n",
                ctx_ms, weights_ms, static_cast<double>(hdr.payload_bytes) / (1024.0 * 1024.0),
                init_ms, static_cast<double>(eng.arena_bytes) / (1024.0 * 1024.0));
    std::printf("  Wall Latency   : warmup=%.2f ms | steady (%d runs): min=%.2f ms, p50=%.2f ms, mean=%.2f ms, max=%.2f ms (%.2f FPS)\n",
                warmup_first_wall, iters, wall_ms.front(), wall_ms[iters / 2], w_mean, wall_ms.back(), 1000.0 / w_mean);
    std::printf("  CUDA Event GPU : min=%.2f ms, p50=%.2f ms, mean=%.2f ms, max=%.2f ms\n",
                gpu_ev_ms.front(), gpu_ev_ms[iters / 2], e_mean, gpu_ev_ms.back());
    {
        ProcMemSnapshot pm = sample_proc_mem();
        double sys_delta_mib = (mem_avail_0_kb > pm.mem_avail_kb)
            ? static_cast<double>(mem_avail_0_kb - pm.mem_avail_kb) / 1024.0
            : 0.0;
        size_t fused_extra = qkv_fused
            ? (static_cast<size_t>(hdr.encoder_layers) * 3ULL * (static_cast<size_t>(hdr.d_model) * hdr.d_model + hdr.d_model) * sizeof(float))
            : 0ULL;
        size_t explicit_gpu_b = hdr.payload_bytes + fused_extra + eng.arena_bytes + eng.cudnn_ws_bytes
            + align256(static_cast<size_t>(img.width) * img.height * 3ULL) + align256(sizeof(TopKPage));
        std::printf("  Physical Mem   : sys_mem_delta=%.2f MiB | explicit_cuda_alloc=%.2f MiB (weights=%.2f + arena=%.2f + ws/io=%.2f MiB) | proc VmHWM=%.2f MiB, VmRSS=%.2f MiB (RssAnon=%.2f, RssFile=%.2f MiB)\n",
                    sys_delta_mib,
                    static_cast<double>(explicit_gpu_b) / (1024.0 * 1024.0),
                    static_cast<double>(hdr.payload_bytes + fused_extra) / (1024.0 * 1024.0),
                    static_cast<double>(eng.arena_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(eng.cudnn_ws_bytes + align256(static_cast<size_t>(img.width) * img.height * 3ULL) + align256(sizeof(TopKPage))) / (1024.0 * 1024.0),
                    static_cast<double>(pm.vm_hwm_kb) / 1024.0,
                    static_cast<double>(pm.vm_rss_kb) / 1024.0,
                    static_cast<double>(pm.rss_anon_kb) / 1024.0,
                    static_cast<double>(pm.rss_file_kb) / 1024.0);
    }

    if (profile) {
        cudaEvent_t sev[7];
        for (int i = 0; i < 7; ++i) CUDA_CHECK(cudaEventCreate(&sev[i]));
        eng.enqueue_forward(postproc_min_score, sev);
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        const char* snames[6] = {
            "1.Stem", "2.DINOv2-12L", "3.Projector-C2f",
            "4.TwoStage", "5.Decoder-Deform", "6.Heads+TopK"
        };
        float stage_ms[6] = {0};
        float sum_ms = 0.0f;
        for (int i = 0; i < 6; ++i) {
            CUDA_CHECK(cudaEventElapsedTime(&stage_ms[i], sev[i], sev[i + 1]));
            sum_ms += stage_ms[i];
        }
        std::printf("\n=== [Official CUDA + cuBLAS + cuDNN] Stage Breakdown (Total GPU = %.2f ms) ===\n", sum_ms);
        for (int i = 0; i < 6; ++i) {
            std::printf("  %-18s : %7.2f ms (%5.1f%%)\n", snames[i], stage_ms[i], (stage_ms[i] / sum_ms) * 100.0f);
        }
        for (int i = 0; i < 7; ++i) CUDA_CHECK(cudaEventDestroy(sev[i]));
    }

    uint32_t valid = std::min(eng.h_topk_mapped->valid_count, MAX_TOPK);
    float fw = static_cast<float>(img.width), fh = static_cast<float>(img.height);
    std::printf("\n=== [Official CUDA] Detections >= %.2f on %s (%ux%u) ===\n",
                threshold, image_path.c_str(), img.width, img.height);
    int rank = 0;
    for (uint32_t i = 0; i < valid; ++i) {
        const auto& d = eng.h_topk_mapped->detections[i];
        if (d.score < threshold) continue;
        float x1 = std::max(0.0f, std::min(fw, (d.cx - 0.5f * d.w) * fw));
        float y1 = std::max(0.0f, std::min(fh, (d.cy - 0.5f * d.h) * fh));
        float x2 = std::max(0.0f, std::min(fw, (d.cx + 0.5f * d.w) * fw));
        float y2 = std::max(0.0f, std::min(fh, (d.cy + 0.5f * d.h) * fh));
        std::printf("  #%-2d %-14s (class=%-2u, query=%-3u) score=%.6f | cxcywh=[%.5f, %.5f, %.5f, %.5f] | xyxy_px=[%6.1f, %6.1f, %6.1f, %6.1f]\n",
                    rank++, coco_class_name(d.class_id), d.class_id, d.query_id, d.score,
                    d.cx, d.cy, d.w, d.h, x1, y1, x2, y2);
    }

    if (golden_ptr != nullptr) {
        auto probes = eng.read_probes();
        const char* pkeys[6] = {
            "stem_embeddings", "backbone_concat_nhwc", "projector_memory_nhwc",
            "decoder_hs_final", "pred_logits_q0", "pred_boxes_q0_q3"
        };
        std::printf("\n=== [Official CUDA] Layer-by-Layer Numerical Parity vs Official PyTorch FP32 ===\n");
        for (const char* k : pkeys) {
            auto it_g = probes.find(k);
            auto it_r = golden_ptr->probes.find(k);
            if (it_g != probes.end() && it_r != golden_ptr->probes.end()) {
                size_t n = std::min(it_g->second.size(), it_r->second.size());
                float max_e = 0.0f, sum_e = 0.0f;
                for (size_t j = 0; j < n; ++j) {
                    float e = std::fabs(it_g->second[j] - it_r->second[j]);
                    max_e = std::max(max_e, e);
                    sum_e += e;
                }
                std::printf("  %-24s (%2zu floats) | max_abs_err = %.6e | mean_abs_err = %.6e\n",
                            k, n, max_e, n > 0 ? (sum_e / n) : 0.0f);
            }
        }

        std::printf("\n=== [Official CUDA] Top-10 End-to-End Detection Alignment vs Official PyTorch ===\n");
        size_t n_cmp = std::min<size_t>({10ULL, valid, golden_ptr->top25.size()});
        for (size_t i = 0; i < n_cmp; ++i) {
            const auto& d = eng.h_topk_mapped->detections[i];
            const auto& r = golden_ptr->top25[i];
            float xy[4] = {
                std::max(0.0f, std::min(fw, (d.cx - 0.5f * d.w) * fw)),
                std::max(0.0f, std::min(fh, (d.cy - 0.5f * d.h) * fh)),
                std::max(0.0f, std::min(fw, (d.cx + 0.5f * d.w) * fw)),
                std::max(0.0f, std::min(fh, (d.cy + 0.5f * d.h) * fh))
            };
            float max_px = 0.0f;
            for (int k = 0; k < 4; ++k) max_px = std::max(max_px, std::fabs(xy[k] - r.xyxy_px[k]));
            float iou = box_iou_xyxy(xy, r.xyxy_px);
            float sdiff = std::fabs(d.score - r.score);
            std::printf("  Top-%-2zu %-10s (cls=%-2u) | query CUDA=%-3u Ref=%-3u | score CUDA=%.6f Ref=%.6f (|d|=%.2e) | max_px_err=%.3fpx | IoU=%.6f\n",
                        i, coco_class_name(d.class_id), d.class_id, d.query_id, r.query_id,
                        d.score, r.score, sdiff, max_px, iou);
            if (r.score >= 0.30f && (d.query_id != r.query_id || iou < 0.99f || sdiff > 1e-2f)) {
                std::fprintf(stderr, "ERROR: Golden parity check failed at Top-%zu!\n", i);
                return 1;
            }
        }
        std::printf("  Golden Verdict : PASS (Official CUDA + cuBLAS + cuDNN matches official PyTorch FP32!)\n");
    }

    return 0;
}
