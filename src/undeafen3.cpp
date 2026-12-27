// undeafen3 — streaming C++17 runtime for the stock FP32 DeepFilterNet3 model.
//
// Computes the same causal function as upstream DeepFilterNet3 (libdf/tract,
// one 10 ms hop at a time) but over blocks of T hops: every layer with
// time-kernel 1 is a batched op over the block (channels-last GEMMs / depthwise
// loops), and only the five GRU recurrences run step by step. Cross-block
// state is explicit: STFT/ISTFT overlap, ERB/unit-norm EMAs, conv time history
// (2 input frames for erb_conv0/df_conv0, 4 c0 frames for df_convp), GRU hidden
// states and the 4-frame noisy-spectrum delay line used by the mask/deep-filter
// stage.
//
// Alignment follows libdf's streaming processing: step k consumes feature k,
// its mask/DF coefs enhance spectrum frame k-2, DF taps cover noisy k-4..k.
// I/O format (raw stdin/stdout): s16le 48 kHz mono in, scaled by 1/32767;
// s16le out, quantized via trunc(x*32767) with saturation. The first 1440
// samples (one STFT hop + two-hop model lookahead) are dropped, and a trailing
// partial hop is emitted as zeros. This matches `deep-filter -D` output length
// (max(N-1440, 0) samples). Memory is O(block) plus the weight set and is
// independent of input length.
//
// Usage:
//   ffmpeg -i in.wav -ac 1 -ar 48000 -f s16le - |
//     undeafen3 WEIGHTS.bin [--block 64] [--threads 1|2|3] [--atten-db 100] |
//     ffmpeg -f s16le -ar 48000 -ac 1 -i - -ar 24000 -c:a flac out.flac
//   undeafen3 WEIGHTS.bin --factory JOBS.tsv [--streams N] [--threads 1|2]
//     [--out-rate 24000]
//     (one process, shared weights, IN<TAB>OUT job list, spawns ffmpeg)
//   One-file wrapper: scripts/undeafen3.sh IN OUT
// Weights: scripts/export_weights.py (eval BatchNorm folded, FP32).
// Build:   make  (see Makefile for Linux x86-64 and macOS arm64 flags);
//          make wasm for WebAssembly (wasm/build.sh, Emscripten)
// Env:     UNDEAFEN3_PIN=1 pins the main/helper threads to the first two CPUs
//          of the process affinity mask (Linux; legacy DFN3RT_PIN accepted).
//          UNDEAFEN3_PROF=1 prints per-section timings (legacy DFN3RT_PROF
//          accepted).
// Edge cases: input shorter than 3 hops (one hop is 480 samples) produces
// zeros of max(N-1440, 0) samples; RMS-silence skipping in the upstream
// implementation does not trigger with default thresholds and is not modelled.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#ifdef USE_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
/**
 * acc + a * b for the hand-written WebAssembly kernels. Default: a rounded
 * multiply then a rounded add (deterministic everywhere). With
 * -mrelaxed-simd (the opt-in "relaxed" build) it is f32x4.relaxed_madd, which
 * engines run as a fused multiply-add on CPUs that have one and as
 * multiply + add otherwise, so that build's output can differ by CPU.
 */
#if defined(__wasm_relaxed_simd__)
#define WMADD(acc, a, b) wasm_f32x4_relaxed_madd((a), (b), (acc))
#else
#define WMADD(acc, a, b) wasm_f32x4_add((acc), wasm_f32x4_mul((a), (b)))
#endif
#endif

#include "pocketfft_hdronly.hpp"

namespace {

constexpr int FFT = 960, HOP = 480, NF = 481, NE = 32, ND = 96, ORD = 5, C = 64, HID = 256;
constexpr int DELAY = FFT - HOP + 2 * HOP;  // 1440
constexpr float ALPHA = 0.99f;

// Optional section profiler (UNDEAFEN3_PROF=1): accumulated seconds per section.
static double g_prof[24];
static const char* g_prof_name[24] = {"feat", "enc_conv", "enc_gru", "erb_gru", "erb_conv",
                                      "df_dec", "df_rest", "apply", "stft", "dfr_skip",
                                      "dfr_out", "dfr_tanh", "dfr_convp", "dfr_pw", "gru_inproj",
                                      "gru_rec", "dfc0_dw", "dfc0_pw", "dfc1", "fc_emb",
                                      "erb_enc"};
static bool g_prof_on = std::getenv("UNDEAFEN3_PROF") || std::getenv("DFN3RT_PROF");
struct Prof {
  int id;
  std::chrono::steady_clock::time_point t;
  explicit Prof(int i) : id(i), t(std::chrono::steady_clock::now()) {}
  void next(int i) {
    auto n = std::chrono::steady_clock::now();
    if (g_prof_on) g_prof[id] += std::chrono::duration<double>(n - t).count();
    id = i;
    t = n;
  }
  ~Prof() { next(id); }
};

// ---------------------------------------------------------------- weights
struct Weights {
  std::map<std::string, std::vector<float>> t;
  /** Load a weight file (magic "DFN3RT01") written by scripts/export_weights.py; exits on error. */
  void load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror(path); std::exit(2); }
    char magic[8];
    uint32_t n;
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "DFN3RT01", 8) ||
        std::fread(&n, 4, 1, f) != 1) { std::fprintf(stderr, "bad weights\n"); std::exit(2); }
    for (uint32_t i = 0; i < n; i++) {
      uint16_t l; uint32_t cnt;
      if (std::fread(&l, 2, 1, f) != 1) std::exit(2);
      std::string name(l, '\0');
      if (std::fread(name.data(), 1, l, f) != l || std::fread(&cnt, 4, 1, f) != 1) std::exit(2);
      std::vector<float> v(cnt);
      if (std::fread(v.data(), 4, cnt, f) != cnt) std::exit(2);
      t[name] = std::move(v);
    }
    std::fclose(f);
  }
  /**
   * Parse the same DFN3RT01 format from memory (used by the WebAssembly build,
   * where the weights arrive as an ArrayBuffer). Little-endian host assumed.
   * Returns false, leaving `t` partially filled, on a bad magic or truncated
   * data instead of exiting. Example: load_mem(buf, 8534000) -> true.
   */
  bool load_mem(const uint8_t* p, size_t size) {
    size_t off = 0;
    // Copy `n` bytes from the buffer if they are all present.
    auto rd = [&](void* dst, size_t n) {
      if (size - off < n) return false;
      std::memcpy(dst, p + off, n);
      off += n;
      return true;
    };
    char magic[8];
    uint32_t n;
    if (!rd(magic, 8) || std::memcmp(magic, "DFN3RT01", 8) || !rd(&n, 4)) return false;
    for (uint32_t i = 0; i < n; i++) {
      uint16_t l; uint32_t cnt;
      if (!rd(&l, 2)) return false;
      std::string name(l, '\0');
      if (!rd(name.data(), l) || !rd(&cnt, 4)) return false;
      if ((size - off) / 4 < cnt) return false;
      std::vector<float> v(cnt);
      rd(v.data(), (size_t)cnt * 4);
      t[name] = std::move(v);
    }
    return true;
  }
  /** Tensor by name, checking the expected element count. */
  const std::vector<float>& get(const std::string& k, size_t numel) const {
    auto it = t.find(k);
    if (it == t.end() || it->second.size() != numel) {
      std::fprintf(stderr, "weight %s missing or wrong size (%zu)\n", k.c_str(), numel);
      std::exit(2);
    }
    return it->second;
  }
};

// ---------------------------------------------------------------- math kernels
/** exp(x) for float, branch-free so loops over arrays auto-vectorize (~1 ulp). */
static inline float fexp(float x) {
  x = std::min(88.3f, std::max(-87.3f, x));
  float n = std::nearbyint(x * 1.4426950408889634f);
  float r = x - n * 0.693145751953125f - n * 1.428606765330187e-06f;
  float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * (0.041666668f +
            r * (0.008333334f + r * 0.0013888889f)))));
  int32_t e = (int32_t)n + 127;
  uint32_t bits = (uint32_t)e << 23;
  float s;
  std::memcpy(&s, &bits, 4);
  return p * s;
}
static inline float fsigmoid(float x) { return 1.f / (1.f + fexp(-x)); }
static inline float ftanh(float x) { return 2.f / (1.f + fexp(-2.f * x)) - 1.f; }

/**
 * Fixed-width column tile of gemm(): Y[:, 0:NT] (+)= X * W[:, 0:NT].
 * NT is a compile-time constant so the inner loop fully vectorizes (AVX-512 /
 * NEON) with R rows of X sharing each W load (R*NT accumulators in registers).
 */
// Register tile for the portable GEMM: R rows of X x NT columns. 8x32 keeps
// all accumulators in registers on x86-64 and AArch64; larger tiles spill.
// Unused with Accelerate.
#ifndef GEMM_R
#define GEMM_R 8
#endif
#ifndef GEMM_NT
#define GEMM_NT 32
#endif
template <int NT, int R = GEMM_R>
static void gemm_tile(int M, int K, const float* X, int ldx, const float* W, int ldw, float* Y,
                      int ldy, bool accumulate) {
  int m = 0;
  for (; m + R <= M; m += R) {
    float acc[R][NT];
    for (int r = 0; r < R; r++)
      for (int j = 0; j < NT; j++) acc[r][j] = accumulate ? Y[(size_t)(m + r) * ldy + j] : 0.f;
    for (int k = 0; k < K; k++) {
      const float* w = W + (size_t)k * ldw;
      float x[R];
      for (int r = 0; r < R; r++) x[r] = X[(size_t)(m + r) * ldx + k];
      for (int j = 0; j < NT; j++)
        for (int r = 0; r < R; r++) acc[r][j] += x[r] * w[j];
    }
    for (int r = 0; r < R; r++)
      for (int j = 0; j < NT; j++) Y[(size_t)(m + r) * ldy + j] = acc[r][j];
  }
  for (; m < M; m++) {
    float acc[NT];
    for (int j = 0; j < NT; j++) acc[j] = accumulate ? Y[(size_t)m * ldy + j] : 0.f;
    for (int k = 0; k < K; k++) {
      const float x = X[(size_t)m * ldx + k];
      const float* w = W + (size_t)k * ldw;
      for (int j = 0; j < NT; j++) acc[j] += x * w[j];
    }
    for (int j = 0; j < NT; j++) Y[(size_t)m * ldy + j] = acc[j];
  }
}

static void gemm_generic(int M, int N, int K, const float* X, int ldx, const float* W, int ldw,
                         float* Y, int ldy, bool accumulate);

#if defined(__wasm_simd128__)
/**
 * WebAssembly SIMD128 register tile: Y[0:R, 0:4V] (+)= X[0:R, :] * W[:, 0:4V].
 * Engines map wasm v128 values onto 16 xmm (x86-64) or 32 NEON registers;
 * in V8 on x86-64, tiles with 12 accumulators spilled and were ~20% slower
 * than 8-9 (2x16 was fastest in Node on a Ryzen 9950X). Each output is still
 * init + sum over k in order, one rounded multiply then one rounded add per
 * term (wasm has no FMA), i.e. the same arithmetic as the scalar tiles.
 * Unrolling k (2x or 4x) or fixing ldw at compile time did not help in V8:
 * unrolled tiles spilled and were 25-75% slower.
 */
template <int R, int V>
static inline void wasm_tile(int K, const float* X, int ldx, const float* W, int ldw, float* Y, int ldy,
                             bool accumulate) {
  v128_t a[R][V];
  for (int r = 0; r < R; r++)
    for (int v = 0; v < V; v++)
      a[r][v] = accumulate ? wasm_v128_load(Y + (size_t)r * ldy + 4 * v) : wasm_f32x4_splat(0.f);
  for (int k = 0; k < K; k++) {
    v128_t w[V];
    for (int v = 0; v < V; v++) w[v] = wasm_v128_load(W + (size_t)k * ldw + 4 * v);
    for (int r = 0; r < R; r++) {
      const v128_t x = wasm_v128_load32_splat(X + (size_t)r * ldx + k);
      for (int v = 0; v < V; v++) a[r][v] = WMADD(a[r][v], x, w[v]);
    }
  }
  for (int r = 0; r < R; r++)
    for (int v = 0; v < V; v++) wasm_v128_store(Y + (size_t)r * ldy + 4 * v, a[r][v]);
}

// Main tile: WASM_GEMM_R rows x (4 * WASM_GEMM_V) columns.
#ifndef WASM_GEMM_R
#define WASM_GEMM_R 2
#endif
#ifndef WASM_GEMM_V
#define WASM_GEMM_V 4
#endif
/** All rows of one 4V-wide column strip: R-row tiles, then single rows. */
template <int R, int V>
static void wasm_strip(int M, int K, const float* X, int ldx, const float* W, int ldw, float* Y, int ldy,
                       bool accumulate) {
  int m = 0;
  for (; m + R <= M; m += R)
    wasm_tile<R, V>(K, X + (size_t)m * ldx, ldx, W, ldw, Y + (size_t)m * ldy, ldy, accumulate);
  for (; m < M; m++)
    wasm_tile<1, V>(K, X + (size_t)m * ldx, ldx, W, ldw, Y + (size_t)m * ldy, ldy, accumulate);
}
#endif

/**
 * Y[M x N] (+)= X[M x K] * W[K x N]  (row-major with leading dims).
 * W is K-major (row k holds N outputs). accumulate=false overwrites Y.
 * Dispatch: Accelerate cblas_sgemm on macOS (AMX); WebAssembly SIMD128 tiles
 * (wasm_strip) under -msimd128; otherwise GEMM_NT-wide tiles plus specialised
 * tails for the widths this model uses (60/48/32/16/10/5).
 * Example: pointwise conv over P positions = gemm(P, 64, 64, in, 64, Wt, 64, out, 64, false).
 */
static void gemm(int M, int N, int K, const float* X, int ldx, const float* W, int ldw,
                 float* Y, int ldy, bool accumulate) {
#ifdef USE_ACCELERATE
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.f, X, ldx, W, ldw,
              accumulate ? 1.f : 0.f, Y, ldy);
  return;
#endif
#if defined(__wasm_simd128__)
  {
    // Main-width strips, then 8- and 4-wide strips, then scalar columns
    // (e.g. N = 60 with the default 16-wide main strips = 3 x 16 + 8 + 4).
    constexpr int SW = 4 * WASM_GEMM_V;
    int c = 0;
    for (; c + SW <= N; c += SW)
      wasm_strip<WASM_GEMM_R, WASM_GEMM_V>(M, K, X, ldx, W + c, ldw, Y + c, ldy, accumulate);
    for (; c + 8 <= N; c += 8) wasm_strip<4, 2>(M, K, X, ldx, W + c, ldw, Y + c, ldy, accumulate);
    for (; c + 4 <= N; c += 4) wasm_strip<8, 1>(M, K, X, ldx, W + c, ldw, Y + c, ldy, accumulate);
    if (c < N) gemm_generic(M, N - c, K, X, ldx, W + c, ldw, Y + c, ldy, accumulate);
    return;
  }
#endif
  int n0 = 0;
  for (; n0 + GEMM_NT <= N; n0 += GEMM_NT)
    gemm_tile<GEMM_NT>(M, K, X, ldx, W + n0, ldw, Y + n0, ldy, accumulate);
  const int r = N - n0;
  W += n0;
  Y += n0;
  switch (r) {
    case 0: return;
    case 60: gemm_tile<60>(M, K, X, ldx, W, ldw, Y, ldy, accumulate); return;
    case 48: gemm_tile<48>(M, K, X, ldx, W, ldw, Y, ldy, accumulate); return;
    case 32: gemm_tile<32>(M, K, X, ldx, W, ldw, Y, ldy, accumulate); return;
    case 16: gemm_tile<16>(M, K, X, ldx, W, ldw, Y, ldy, accumulate); return;
    case 10: gemm_tile<10>(M, K, X, ldx, W, ldw, Y, ldy, accumulate); return;
    case 5: gemm_tile<5>(M, K, X, ldx, W, ldw, Y, ldy, accumulate); return;
    default: gemm_generic(M, r, K, X, ldx, W, ldw, Y, ldy, accumulate);
  }
}

/** Fallback for arbitrary widths (original v1 kernel). */
static void gemm_generic(int M, int N, int K, const float* X, int ldx, const float* W, int ldw,
                         float* Y, int ldy, bool accumulate) {
  constexpr int NT = 64;
  int m = 0;
  for (; m + 4 <= M; m += 4) {
    for (int n0 = 0; n0 < N; n0 += NT) {
      const int nn = std::min(NT, N - n0);
      float acc[4][NT];
      for (int r = 0; r < 4; r++)
        for (int j = 0; j < NT; j++)
          acc[r][j] = (accumulate && j < nn) ? Y[(m + r) * ldy + n0 + j] : 0.f;
      if (nn == NT) {
        for (int k = 0; k < K; k++) {
          const float* w = W + (size_t)k * ldw + n0;
          const float x0 = X[(m + 0) * ldx + k], x1 = X[(m + 1) * ldx + k];
          const float x2 = X[(m + 2) * ldx + k], x3 = X[(m + 3) * ldx + k];
          for (int j = 0; j < NT; j++) {
            acc[0][j] += x0 * w[j];
            acc[1][j] += x1 * w[j];
            acc[2][j] += x2 * w[j];
            acc[3][j] += x3 * w[j];
          }
        }
      } else {
        for (int k = 0; k < K; k++) {
          const float* w = W + (size_t)k * ldw + n0;
          for (int r = 0; r < 4; r++) {
            const float x = X[(m + r) * ldx + k];
            for (int j = 0; j < nn; j++) acc[r][j] += x * w[j];
          }
        }
      }
      for (int r = 0; r < 4; r++)
        for (int j = 0; j < nn; j++) Y[(m + r) * ldy + n0 + j] = acc[r][j];
    }
  }
  for (; m < M; m++) {
    for (int n0 = 0; n0 < N; n0 += NT) {
      const int nn = std::min(NT, N - n0);
      float acc[NT];
      for (int j = 0; j < nn; j++) acc[j] = accumulate ? Y[m * ldy + n0 + j] : 0.f;
      for (int k = 0; k < K; k++) {
        const float x = X[m * ldx + k];
        const float* w = W + (size_t)k * ldw + n0;
        for (int j = 0; j < nn; j++) acc[j] += x * w[j];
      }
      for (int j = 0; j < nn; j++) Y[m * ldy + n0 + j] = acc[j];
    }
  }
}

/** Transpose torch [out][in] -> K-major [in][out] for gemm(). */
static std::vector<float> transpose(const std::vector<float>& w, int out, int in) {
  std::vector<float> t((size_t)out * in);
  for (int o = 0; o < out; o++)
    for (int i = 0; i < in; i++) t[(size_t)i * out + o] = w[(size_t)o * in + i];
  return t;
}

static inline void relu(float* x, size_t n) {
  for (size_t i = 0; i < n; i++) x[i] = x[i] > 0.f ? x[i] : 0.f;
}

// ---------------------------------------------------------------- layers
/** Grouped linear (GroupedLinearEinsum): W[G][I/G][H/G]; X [T][I] -> Y [T][H]. */
struct GLinear {
  int G = 0, I = 0, H = 0;
  std::vector<float> own;      // owned weights (empty when sharing another engine's)
  const float* w = nullptr;    // weights in use: own.data() or a shared copy
  void init(const Weights& ws, const std::string& k, int g, int i, int h) {
    G = g; I = i; H = h;
    own = ws.get(k, (size_t)i * (h / g));
    w = own.data();
  }
  /** Use `o`'s weights (factory mode: one copy shared by all streams). */
  void share(const GLinear& o) { w = o.w; own.clear(); own.shrink_to_fit(); }
  /** Uninitialised layer -> same shape as `o`, using `o`'s weights (no copy is made). */
  void view(const GLinear& o) { G = o.G; I = o.I; H = o.H; share(o); }
  void fwd(int T, const float* X, int ldx, float* Y, int ldy, bool acc = false) const {
    const int wi = I / G, wh = H / G;
    for (int g = 0; g < G; g++)
      gemm(T, wh, wi, X + g * wi, ldx, w + (size_t)g * wi * wh, wh, Y + g * wh, ldy, acc);
  }
};

/** One torch GRU layer (gate order r, z, n; linear_before_reset semantics). */
struct GRULayer {
  std::vector<float> own_wih_t, own_whh, own_bih, own_bhh;  // owned (empty when shared)
  const float* wih_t = nullptr;  // [256 in][768] K-major for the batched input projection
  const float* whh = nullptr;    // [768][256] row-major for the per-step dot products
  const float* bih = nullptr;
  const float* bhh = nullptr;
  // W_hh packed for "vertical" GEMV: [48 row-blocks][256 k][16 rows]. Each step
  // accumulates 16 output rows per zmm (broadcast h[k] x 16 weights) so there are
  // no per-row horizontal reductions. Same values, different memory order.
  std::vector<float> own_whh_p;
  const float* whh_p = nullptr;
#if defined(__wasm_simd128__)
  std::vector<float> own_wih_p;  // W_ih^T in 16-column strips (WebAssembly in_proj)
  const float* wih_p = nullptr;
#endif
  void init(const Weights& ws, const std::string& p) {
    own_wih_t = transpose(ws.get(p + ".weight_ih", 768 * 256), 768, 256);
    own_whh = ws.get(p + ".weight_hh", 768 * 256);
    own_bih = ws.get(p + ".bias_ih", 768);
    own_bhh = ws.get(p + ".bias_hh", 768);
    own_whh_p.resize(768 * 256);
    for (int jb = 0; jb < 48; jb++)
      for (int k = 0; k < 256; k++)
        for (int r = 0; r < 16; r++)
          own_whh_p[((size_t)jb * 256 + k) * 16 + r] = own_whh[(size_t)(jb * 16 + r) * 256 + k];
    wih_t = own_wih_t.data(); whh = own_whh.data(); bih = own_bih.data(); bhh = own_bhh.data();
    whh_p = own_whh_p.data();
#if defined(__wasm_simd128__)
    // W_ih^T as 48 contiguous 16-column strips [48][256 k][16]: the K-major
    // [256][768] matrix has a 3 KB row stride, so a strip's 256 rows fall into
    // only 4 L1 sets and every tile pass reloaded them from L2. Same values.
    own_wih_p.resize(768 * 256);
    for (int s = 0; s < 48; s++)
      for (int k = 0; k < 256; k++)
        for (int j = 0; j < 16; j++)
          own_wih_p[((size_t)s * 256 + k) * 16 + j] = own_wih_t[(size_t)k * 768 + s * 16 + j];
    wih_p = own_wih_p.data();
    // The WebAssembly kernels read only the packed copies (wih_p, whh_p).
    own_wih_t = {}; own_whh = {};
    wih_t = nullptr; whh = nullptr;
#endif
  }
  /** Use `o`'s weights (factory mode). */
  void share(const GRULayer& o) {
    wih_t = o.wih_t; whh = o.whh; bih = o.bih; bhh = o.bhh; whh_p = o.whh_p;
    own_wih_t = {}; own_whh = {}; own_bih = {}; own_bhh = {}; own_whh_p = {};
#if defined(__wasm_simd128__)
    wih_p = o.wih_p;
    own_wih_p = {};
#endif
  }
  /** X [T][256] -> Y [T][256], h [256] carried; gi is [T][768] scratch. */
  void fwd(int T, const float* X, float* Y, float* h, float* gi) const {
    Prof P(14);  // sub-profile (single-thread runs only)
    in_proj(T, X, gi);
    P.next(15);
    rec(T, gi, Y, h);
  }
  /** Batched input projection gi = X * W_ih^T for all T frames (no bias). */
  void in_proj(int T, const float* X, float* gi) const {
#if defined(__wasm_simd128__)
    // Same tiles and k order as gemm() (768 = 48 x 16, no tails), reading the
    // strip-packed copy of W_ih^T.
    static_assert(4 * WASM_GEMM_V == 16, "in_proj strips assume 16-wide main tiles");
    for (int s = 0; s < 48; s++)
      wasm_strip<WASM_GEMM_R, WASM_GEMM_V>(T, 256, X, 256, wih_p + (size_t)s * 256 * 16, 16, gi + s * 16, 768, false);
#else
    gemm(T, 768, 256, X, 256, wih_t, 768, gi, 768, false);
#endif
  }
  /** Sequential recurrence over T steps for one stream (gi from in_proj). */
  void rec(int T, const float* gi, float* Y, float* h) const {
    alignas(64) float gh[768];
    for (int t = 0; t < T; t++) {
#if defined(USE_ACC_GEMV)
      cblas_sgemv(CblasRowMajor, CblasNoTrans, 768, 256, 1.f, whh, 256, h, 1, 0.f, gh, 1);
      for (int j = 0; j < 768; j++) gh[j] += bhh[j];
#elif defined(__AVX512F__) && !defined(DFN3RT_DOT_GEMV)
      {
        // Packed vertical GEMV: 8 row-blocks (128 outputs) per pass over k so 8
        // independent FMA chains hide FMA latency; broadcast h[k]; bias as init;
        // no horizontal reductions.
        for (int jb = 0; jb < 48; jb += 8) {
          const float* w = whh_p + (size_t)jb * 256 * 16;
          __m512 a[8];
          for (int r = 0; r < 8; r++) a[r] = _mm512_loadu_ps(bhh + (jb + r) * 16);
          for (int k = 0; k < 256; k++) {
            const __m512 hb = _mm512_set1_ps(h[k]);
            for (int r = 0; r < 8; r++)
              a[r] = _mm512_fmadd_ps(_mm512_loadu_ps(w + (size_t)r * 4096 + k * 16), hb, a[r]);
          }
          for (int r = 0; r < 8; r++) _mm512_storeu_ps(gh + (jb + r) * 16, a[r]);
        }
      }
#elif defined(__wasm_simd128__)
      {
        // WebAssembly SIMD128 version of the packed vertical GEMV: 2 row-blocks
        // (32 outputs, 8 v128 accumulators) per pass over k, bias as init,
        // broadcast h[k]; per output the same order as the AVX-512 path
        // (b + w0*h0 + w1*h1 + ...), with separate multiply and add.
#ifndef WASM_GEMV_RB
#define WASM_GEMV_RB 2
#endif
        constexpr int RB = WASM_GEMV_RB;
        static_assert(48 % RB == 0, "row blocks");
        for (int jb = 0; jb < 48; jb += RB) {
          const float* w = whh_p + (size_t)jb * 256 * 16;
          v128_t a[RB * 4];
          for (int r = 0; r < RB * 4; r++) a[r] = wasm_v128_load(bhh + jb * 16 + 4 * r);
#ifndef WASM_GEMV_UNROLL
#define WASM_GEMV_UNROLL 4
#endif
          // Unrolled over k so the engine addresses the unrolled steps with
          // constant offsets from one pointer (fewer integer uops per step);
          // each accumulator still sees k = 0, 1, 2, ... in order.
          constexpr int UK = WASM_GEMV_UNROLL;
          const float* hk = h;
          const float* w0 = w;
          for (int k = 0; k < 256; k += UK, hk += UK, w0 += 16 * UK)
            for (int u = 0; u < UK; u++) {
              const v128_t hb = wasm_v128_load32_splat(hk + u);
              for (int b = 0; b < RB; b++)
                for (int r = 0; r < 4; r++)
                  a[b * 4 + r] = WMADD(a[b * 4 + r], wasm_v128_load(w0 + u * 16 + b * 4096 + 4 * r), hb);
            }
          for (int r = 0; r < RB * 4; r++) wasm_v128_store(gh + jb * 16 + 4 * r, a[r]);
        }
      }
#elif defined(__AVX512F__)
      {
        // h (256 floats) lives in 16 zmm registers; 4 weight rows per iteration.
        __m512 hv[16];
        for (int q = 0; q < 16; q++) hv[q] = _mm512_loadu_ps(h + 16 * q);
        for (int j = 0; j < 768; j += 4) {
          const float* w0 = whh + (size_t)j * 256;
          __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
          for (int q = 0; q < 16; q++) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + 16 * q), hv[q], a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + 256 + 16 * q), hv[q], a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + 512 + 16 * q), hv[q], a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + 768 + 16 * q), hv[q], a3);
          }
          gh[j] = _mm512_reduce_add_ps(a0) + bhh[j];
          gh[j + 1] = _mm512_reduce_add_ps(a1) + bhh[j + 1];
          gh[j + 2] = _mm512_reduce_add_ps(a2) + bhh[j + 2];
          gh[j + 3] = _mm512_reduce_add_ps(a3) + bhh[j + 3];
        }
      }
#else
      // gh = W_hh h + b_hh: 4 rows at a time, 16-lane partial sums.
      for (int j = 0; j < 768; j += 4) {
        float a0[16] = {0}, a1[16] = {0}, a2[16] = {0}, a3[16] = {0};
        const float* w0 = whh + (size_t)j * 256;
        for (int k = 0; k < 256; k += 16)
          for (int l = 0; l < 16; l++) {
            const float hv = h[k + l];
            a0[l] += w0[k + l] * hv;
            a1[l] += w0[256 + k + l] * hv;
            a2[l] += w0[512 + k + l] * hv;
            a3[l] += w0[768 + k + l] * hv;
          }
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int l = 0; l < 16; l++) { s0 += a0[l]; s1 += a1[l]; s2 += a2[l]; s3 += a3[l]; }
        gh[j] = s0 + bhh[j]; gh[j + 1] = s1 + bhh[j + 1];
        gh[j + 2] = s2 + bhh[j + 2]; gh[j + 3] = s3 + bhh[j + 3];
      }
#endif
      const float* g = gi + (size_t)t * 768;
      float* y = Y + (size_t)t * 256;
      for (int i = 0; i < 256; i++) {
        const float r = fsigmoid(g[i] + bih[i] + gh[i]);
        const float z = fsigmoid(g[256 + i] + bih[256 + i] + gh[256 + i]);
        const float n = ftanh(g[512 + i] + bih[512 + i] + r * gh[512 + i]);
        const float hn = (1.f - z) * n + z * h[i];
        y[i] = hn;
        h[i] = hn;
      }
    }
  }
};

/** SqueezedGRU_S: grouped lin_in + ReLU, GRU stack, optional grouped lin_out + ReLU. */
struct SqGRU {
  GLinear lin_in, lin_out;
  std::vector<GRULayer> layers;
  bool has_out = false;
  std::vector<float> h;  // [layers][256]
  void init(const Weights& ws, const std::string& p, int in, int gin, int nl, int out, int gout) {
    lin_in.init(ws, p + ".lin_in", gin, in, HID);
    layers.resize(nl);
    for (int l = 0; l < nl; l++) layers[l].init(ws, p + ".l" + std::to_string(l));
    has_out = out > 0;
    if (has_out) lin_out.init(ws, p + ".lin_out", gout, HID, out);
    h.assign((size_t)nl * HID, 0.f);
  }
  /** Uninitialised stack -> same shape as `o`, using `o`'s weights; fresh hidden state. */
  void view(const SqGRU& o) {
    lin_in.view(o.lin_in);
    has_out = o.has_out;
    if (has_out) lin_out.view(o.lin_out);
    layers.resize(o.layers.size());
    for (size_t l = 0; l < layers.size(); l++) layers[l].share(o.layers[l]);
    h.assign(o.h.size(), 0.f);
  }
  /** Point all weights at `o`'s copy (factory mode); hidden state stays private. */
  void share(const SqGRU& o) {
    lin_in.share(o.lin_in);
    if (has_out) lin_out.share(o.lin_out);
    for (size_t l = 0; l < layers.size(); l++) layers[l].share(o.layers[l]);
  }
  /** X [T][in] -> Y [T][out or 256]; a, b are [T][256], gi [T][768] scratch. */
  void fwd(int T, const float* X, float* Y, float* a, float* b, float* gi) {
    lin_in.fwd(T, X, lin_in.I, a, HID);
    relu(a, (size_t)T * HID);
    for (size_t l = 0; l < layers.size(); l++) {
      layers[l].fwd(T, a, b, h.data() + l * HID, gi);
      std::swap(a, b);
    }
    if (has_out) {
      lin_out.fwd(T, a, HID, Y, lin_out.H);
      relu(Y, (size_t)T * lin_out.H);
    } else {
      std::memcpy(Y, a, sizeof(float) * T * HID);
    }
  }
};

/**
 * Depthwise conv along frequency (kernel 3, pad 1, stride s), channels-last.
 * in [T][Fin][C] -> out [T][Fout][C]; w [C][3].
 */
static void dw_freq(int T, int Fin, int Fout, int stride, const float* in, const float* w,
                    float* out) {
  // Weights re-laid as [3][C] once per call so the inner loop is unit-stride.
  alignas(64) float wk[3][C];
  for (int c = 0; c < C; c++)
    for (int k = 0; k < 3; k++) wk[k][c] = w[c * 3 + k];
  for (int t = 0; t < T; t++)
    for (int fo = 0; fo < Fout; fo++) {
      alignas(64) float acc[C];
      for (int c = 0; c < C; c++) acc[c] = 0.f;
      for (int k = 0; k < 3; k++) {
        const int fi = fo * stride + k - 1;
        if (fi < 0 || fi >= Fin) continue;
        const float* x = in + ((size_t)t * Fin + fi) * C;
        for (int c = 0; c < C; c++) acc[c] += wk[k][c] * x[c];
      }
      std::memcpy(out + ((size_t)t * Fout + fo) * C, acc, sizeof acc);
    }
}

/** Depthwise transposed conv along frequency: kernel 3, stride 2, pad 1, out_pad 1. */
static void dwT_freq(int T, int Fin, const float* in, const float* w, float* out) {
  // Gather form: output o = 2m (even) gets tap k=1 from input m; o = 2m+1 (odd)
  // gets k=2 from input m and k=0 from input m+1 (if < Fin). Same terms as the
  // scatter definition o = 2i + k - 1, accumulated in registers per output.
  const int Fout = Fin * 2;
  alignas(64) float wk[3][C];
  for (int c = 0; c < C; c++)
    for (int k = 0; k < 3; k++) wk[k][c] = w[c * 3 + k];
  for (int t = 0; t < T; t++)
    for (int m = 0; m < Fin; m++) {
      const float* x0 = in + ((size_t)t * Fin + m) * C;
      float* ye = out + ((size_t)t * Fout + 2 * m) * C;
      for (int c = 0; c < C; c++) ye[c] = wk[1][c] * x0[c];
      float* yo = ye + C;
      if (m + 1 < Fin) {
        const float* x1 = x0 + C;
        for (int c = 0; c < C; c++) yo[c] = wk[2][c] * x0[c] + wk[0][c] * x1[c];
      } else {
        for (int c = 0; c < C; c++) yo[c] = wk[2][c] * x0[c];
      }
    }
}

/** Pointwise conv (folded BN) + ReLU: in [P][C] -> out [P][C]; pwt is K-major [C][C]. */
static void pw_relu(int P, const float* in, const float* pwt, const float* b, float* out) {
  gemm(P, C, C, in, C, pwt, C, out, C, false);
  for (int p = 0; p < P; p++) {
    float* o = out + (size_t)p * C;
    for (int c = 0; c < C; c++) { const float v = o[c] + b[c]; o[c] = v > 0.f ? v : 0.f; }
  }
}

// ---------------------------------------------------------------- threads
/**
 * One persistent helper thread: run(fn) hands it a task, wait() blocks until
 * done. Avoids per-block thread creation, and (Linux) the helper is pinned to a
 * fixed CPU so the weights it streams (e.g. the DF decoder GRUs, ~1.5 MB) stay
 * warm in that core's L2/L3 instead of migrating between cores/CCDs.
 *
 * With U3_SPIN > 0 (the default under Emscripten), both sides poll an atomic
 * copy of `busy` for up to U3_SPIN iterations before sleeping on the condition
 * variable: in WebAssembly a futex wake (Atomics.wait/notify) costs tens of
 * microseconds, several times per 64-hop block. Native builds keep U3_SPIN 0.
 */
#ifndef U3_SPIN
#if defined(__EMSCRIPTEN__)
#define U3_SPIN 200000
#else
#define U3_SPIN 0
#endif
#endif
struct Worker {
  std::thread th;
  std::mutex mu;
  std::condition_variable cv;
  std::function<void()> task;
  bool busy = false, quit = false;
  std::atomic<bool> abusy{false};  // == busy, readable without the mutex (spin phase)
  void start(int cpu) {
    th = std::thread([this, cpu]() {
      pin(cpu);
      for (;;) {
        std::function<void()> f;
        for (int i = 0; i < U3_SPIN && !abusy.load(std::memory_order_acquire); i++) {
        }
        {
          std::unique_lock<std::mutex> l(mu);
          cv.wait(l, [&] { return quit || (busy && task); });
          if (quit) return;
          f = std::move(task);
        }
        f();
        {
          std::lock_guard<std::mutex> l(mu);
          busy = false;
          abusy.store(false, std::memory_order_release);
        }
        cv.notify_all();
      }
    });
  }
  void run(std::function<void()> f) {
    {
      std::lock_guard<std::mutex> l(mu);
      task = std::move(f);
      busy = true;
      abusy.store(true, std::memory_order_release);
    }
    cv.notify_all();
  }
  void wait() {
    for (int i = 0; i < U3_SPIN && abusy.load(std::memory_order_acquire); i++) {
    }
    std::unique_lock<std::mutex> l(mu);
    cv.wait(l, [&] { return !busy; });
  }
  ~Worker() {
    if (th.joinable()) {
      { std::lock_guard<std::mutex> l(mu); quit = true; }
      cv.notify_all();
      th.join();
    }
  }
  /** Pin the calling thread to CPU `cpu` (no-op if cpu < 0 or not Linux). */
  static void pin(int cpu) {
#ifdef __linux__
    if (cpu < 0) return;
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
#else
    (void)cpu;
#endif
  }
  /** i-th CPU of this process's allowed set (taskset), or -1 if unknown. */
  static int allowed_cpu(int i) {
#ifdef __linux__
    cpu_set_t s;
    if (sched_getaffinity(0, sizeof(s), &s) != 0) return -1;
    for (int c = 0, k = 0; c < CPU_SETSIZE; c++)
      if (CPU_ISSET(c, &s) && k++ == i) return c;
#endif
    (void)i;
    return -1;
  }
};

// ---------------------------------------------------------------- engine
struct Engine {
  int TM;  // max hops per block
  // weights (re-laid out)
  std::vector<float> erb0_w9, erb0_b;            // [9][C], [C]
  std::vector<float> dfc0_w9, dfc0_pwt, dfc0_b;  // [9][C], [C][C], [C]
  struct Sep { std::vector<float> dw, pwt, b; } ec1, ec2, ec3, dc1, ct3, ct2, ct1;
  struct Pc { std::vector<float> a, b; } p3, p2, p1, p0;   // per-channel scale/bias
  std::vector<float> out0_w, out0_b;             // [3][C], [1]
  std::vector<float> convp_w, convp_pwt, convp_b; // [10][32][5], [10][10] K-major, [10]
  GLinear fc_emb, df_skip, df_out;
  SqGRU enc_gru, erb_gru, df_gru;
  std::vector<int> widths;
  std::vector<float> lim_none;
  float lim = -1.f;  // <0: no attenuation mixing
  // state
  std::vector<float> mean_s, unit_s, erb_hist, spec_hist, c0buf, xbuf;
  // scratch (sized for TM)
  std::vector<float> ferb, fspec, e0, e1, e2, e3, tmpA, tmpB, tmpC, c0T, c1, emb, cemb,
      ga, gb, gi, ga2, gb2, gi2, de, d3, d2, d1, mask, cg, cp, cpt, coefs;
  std::vector<float> convp_wk;  // [g][dt][32 in][5 out] K-major per (group, tap)
  int nthreads = 1;
  Worker helper;  // runs the encoder DF branch and the DF decoder when nthreads > 1
  // The helper in use: &helper, or another engine's (use_helper_of) so two
  // pipelined engines can share one DF-decoder thread.
  Worker* hp = &helper;

  /**
   * Run this engine's helper tasks on `o`'s helper thread instead of its own
   * (this engine must have been initialised with threads = 1, i.e. without
   * its own helper). Only one of the two may use the helper at a time.
   * Example: E1.init(W, 64, 100, 1); E1.use_helper_of(E0);
   */
  void use_helper_of(Engine& o) {
    hp = &o.helper;
    nthreads = 2;
  }

  /**
   * Build the engine from parsed weights for blocks of up to `tm` hops.
   * threads > 1 starts the helper thread. proto (optional): an initialised
   * engine whose large GRU / grouped-linear weights this one uses directly
   * instead of building its own copy (WebAssembly sessions sharing a model);
   * proto must outlive this engine.
   * Example: E.init(W, 64, 100.f, 1); E2.init(W, 64, 100.f, 1, &E);
   */
  void init(const Weights& W, int tm, float atten_db, int threads, const Engine* proto = nullptr) {
    TM = tm;
    nthreads = threads;
    if (nthreads > 1) {
      // Pinning is opt-in (UNDEAFEN3_PIN=1, e.g. under `taskset -c a,b` for a
      // single process): with several processes sharing one taskset, "first two
      // allowed CPUs" would stack every process on the same cores.
      const bool pin = std::getenv("UNDEAFEN3_PIN") || std::getenv("DFN3RT_PIN");
      // Read both CPUs before pinning: after pin() the thread's affinity mask
      // (what allowed_cpu() reads) is just one CPU, so the helper would
      // otherwise inherit/stay on the main thread's CPU.
      const int cpu0 = pin ? Worker::allowed_cpu(0) : -1;
      const int cpu1 = pin ? Worker::allowed_cpu(1) : -1;
      if (pin) Worker::pin(cpu0);  // main thread: ERB path
      helper.start(cpu1);          // helper: DF path
    }
    auto w9 = [](const std::vector<float>& w, int cout) {  // [C][1][3][3] -> [9][C]
      std::vector<float> r(9 * cout);
      for (int c = 0; c < cout; c++)
        for (int k = 0; k < 9; k++) r[k * cout + c] = w[c * 9 + k];
      return r;
    };
    erb0_w9 = w9(W.get("enc.erb_conv0.w", C * 9), C);
    erb0_b = W.get("enc.erb_conv0.b", C);
    dfc0_w9 = w9(W.get("enc.df_conv0.dw", C * 9), C);
    dfc0_pwt = transpose(W.get("enc.df_conv0.pw", C * C), C, C);
    dfc0_b = W.get("enc.df_conv0.b", C);
    auto sep = [&](Sep& s, const std::string& p) {
      s.dw = W.get(p + ".dw", C * 3);
      s.pwt = transpose(W.get(p + ".pw", C * C), C, C);
      s.b = W.get(p + ".b", C);
    };
    sep(ec1, "enc.erb_conv1"); sep(ec2, "enc.erb_conv2"); sep(ec3, "enc.erb_conv3");
    sep(dc1, "enc.df_conv1");
    sep(ct3, "erb.convt3"); sep(ct2, "erb.convt2"); sep(ct1, "erb.convt1");
    auto pc = [&](Pc& p, const std::string& k) { p.a = W.get(k + ".w", C); p.b = W.get(k + ".b", C); };
    pc(p3, "erb.conv3p"); pc(p2, "erb.conv2p"); pc(p1, "erb.conv1p"); pc(p0, "erb.conv0p");
    {
      const auto& w = W.get("erb.conv0_out.w", C * 3);  // [1][C][1][3]
      out0_w.resize(3 * C);
      for (int c = 0; c < C; c++)
        for (int k = 0; k < 3; k++) out0_w[k * C + c] = w[c * 3 + k];
      out0_b = W.get("erb.conv0_out.b", 1);
    }
    convp_w = W.get("df.df_convp.dw", 10 * 32 * 5);
    convp_pwt = transpose(W.get("df.df_convp.pw", 100), 10, 10);
    convp_b = W.get("df.df_convp.b", 10);
    convp_wk.assign(2 * 5 * 32 * 5, 0.f);
    for (int oc = 0; oc < 10; oc++)
      for (int ci = 0; ci < 32; ci++)
        for (int dt = 0; dt < 5; dt++) {
          const int g = oc / 5, o = oc % 5;
          convp_wk[((size_t)(g * 5 + dt) * 32 + ci) * 5 + o] = convp_w[((size_t)oc * 32 + ci) * 5 + dt];
        }
    if (proto) {
      // Big layers point at proto's weights; nothing is copied or repacked
      // (same result as init + share_weights, without the transient copy).
      fc_emb.view(proto->fc_emb); df_skip.view(proto->df_skip); df_out.view(proto->df_out);
      enc_gru.view(proto->enc_gru); erb_gru.view(proto->erb_gru); df_gru.view(proto->df_gru);
    } else {
      fc_emb.init(W, "enc.df_fc_emb", 32, 3072, 512);
      df_skip.init(W, "df.df_skip", 16, 512, 256);
      df_out.init(W, "df.df_out", 16, 256, 960);
      enc_gru.init(W, "enc.emb_gru", 512, 16, 1, 512, 16);
      erb_gru.init(W, "erb.emb_gru", 512, 16, 2, 512, 16);
      df_gru.init(W, "df.df_gru", 512, 8, 2, 0, 0);
    }
    for (float v : W.get("erb_widths", NE)) widths.push_back((int)v);
    const float l = std::fabs(atten_db);
    lim = l >= 100.f ? -1.f : (l < 0.01f ? 1.f : std::pow(10.f, -l / 20.f));
    reset_state();
    auto z = [&](std::vector<float>& v, size_t n) { v.assign(n, 0.f); };
    z(ferb, (size_t)(TM + 2) * NE); z(fspec, (size_t)(TM + 2) * 2 * ND);
    z(e0, (size_t)TM * 32 * C); z(e1, (size_t)TM * 16 * C); z(e2, (size_t)TM * 8 * C);
    z(e3, (size_t)TM * 8 * C); z(tmpA, (size_t)TM * ND * C); z(tmpB, (size_t)TM * ND * C);
    z(tmpC, (size_t)TM * ND * C);
    z(c0T, (size_t)(TM + 4) * C * ND);  // df_convp scratch: c0 as [t][c][f]
    z(ga2, (size_t)TM * HID); z(gb2, (size_t)TM * HID); z(gi2, (size_t)TM * 768);
    z(c1, (size_t)TM * 48 * C); z(emb, (size_t)TM * 512); z(cemb, (size_t)TM * 512);
    z(ga, (size_t)TM * HID); z(gb, (size_t)TM * HID); z(gi, (size_t)TM * 768);
    z(de, (size_t)TM * 512); z(d3, (size_t)TM * 8 * C); z(d2, (size_t)TM * 16 * C);
    z(d1, (size_t)TM * 32 * C); z(mask, (size_t)TM * NE); z(cg, (size_t)TM * HID);
    z(cp, (size_t)TM * ND * 10); z(cpt, (size_t)TM * ND * 10); z(coefs, (size_t)TM * 960);
  }

  /**
   * Reset all cross-block streaming state to tract/libdf initial values
   * (norm EMAs, conv histories, GRU hidden states, spectrum delay line) so the
   * engine can start a new file. Weights and scratch are kept.
   */
  void reset_state() {
    mean_s.resize(NE); unit_s.resize(ND);
    for (int i = 0; i < NE; i++) mean_s[i] = -60.f + i * (-30.f / (NE - 1));
    for (int i = 0; i < ND; i++) unit_s[i] = 0.001f + i * ((0.0001f - 0.001f) / (ND - 1));
    erb_hist.assign(2 * NE, 0.f);
    spec_hist.assign(2 * 2 * ND, 0.f);             // [2 frames][2 ch][96]
    c0buf.assign((size_t)(TM + 4) * ND * C, 0.f);  // 4 history frames + block
    xbuf.assign((size_t)(TM + 4) * NF * 2, 0.f);   // noisy spectra, 4 history frames
    for (SqGRU* g : {&enc_gru, &erb_gru, &df_gru}) std::fill(g->h.begin(), g->h.end(), 0.f);
  }

  /** Share the big GRU / grouped-linear weights with `o` (one copy per process). */
  void share_weights(const Engine& o) {
    fc_emb.share(o.fc_emb); df_skip.share(o.df_skip); df_out.share(o.df_out);
    enc_gru.share(o.enc_gru); erb_gru.share(o.erb_gru); df_gru.share(o.df_gru);
  }

  /**
   * DF decoder for one block -> coefs [T][96][10] (tanh(df_out) + df_convp pathway).
   * Reads emb and c0buf (4 history + T frames); uses only its own scratch
   * (ga2/gb2/gi2/cpt/cp/coefs) so it can run concurrently with the ERB decoder.
   * Also rotates the last 4 c0 frames to the history slot for the next block.
   */
  void df_decoder(int T) {
    df_gru.fwd(T, emb.data(), cg.data(), ga2.data(), gb2.data(), gi2.data());
    phase_df_rest(T);
  }

  /** DF decoder after its GRU: needs cg (df_gru output) -> coefs; rotates c0 history. */
  void phase_df_rest(int T) {
    Prof P(9);  // sub-section profile (only meaningful with --threads 1)
    df_skip.fwd(T, emb.data(), 512, cg.data(), HID, true);
    P.next(10);
    df_out.fwd(T, cg.data(), HID, coefs.data(), 960);
    P.next(11);
    for (size_t i = 0; i < (size_t)T * 960; i++) coefs[i] = ftanh(coefs[i]);
    P.next(12);
    // df_convp: (5,1) conv over c0 frames t-4..t, groups 2 (32 in -> 5 out each),
    // then 10x10 pointwise + bias + ReLU, added to coefs.
    // Frequency-vectorized: transpose c0 (4 history + T frames) to [t][c][f] so
    // each FMA covers 16 frequency bins; per frame and output channel the 96
    // bins live in 6 accumulators. (The N=5 GEMMs used 5 of 16 AVX-512 lanes.)
    // With Accelerate the original GEMM form is used: AMX handles the narrow
    // GEMMs efficiently, whereas this loop targets the generic SIMD path.
#ifdef USE_ACCELERATE
    for (int g = 0; g < 2; g++)
      for (int dt = 0; dt < 5; dt++)
        gemm(T * ND, 5, 32, c0buf.data() + (size_t)dt * ND * C + g * 32, C,
             convp_wk.data() + (size_t)(g * 5 + dt) * 32 * 5, 5, cpt.data() + g * 5, 10, dt > 0);
    gemm(T * ND, 10, 10, cpt.data(), 10, convp_pwt.data(), 10, cp.data(), 10, false);
    for (size_t q = 0; q < (size_t)T * ND; q++)
      for (int oc = 0; oc < 10; oc++) {
        const float v = cp[q * 10 + oc] + convp_b[oc];
        coefs[q * 10 + oc] += v > 0.f ? v : 0.f;
      }
#elif defined(__wasm_simd128__)
    {
      // WebAssembly: the same frequency-vectorized math as the generic loop
      // below, register-tiled. c0 is transposed to [t][c][f] with 4x4 SIMD
      // shuffles; then per frame t, group g and 8 bins, the 5 output channels
      // of the group live in 10 v128 accumulators across all 160 (dt, ci)
      // taps, sharing each pair of input loads. Every output is still
      // 0 + w*x over dt = 0..4 (outer), ci = 0..31 (inner): bit-identical.
      const int TT = T + 4;
      for (int tt = 0; tt < TT; tt++)
        for (int f = 0; f < ND; f += 4)
          for (int c = 0; c < C; c += 4) {
            const float* s = c0buf.data() + ((size_t)tt * ND + f) * C + c;
            const v128_t r0 = wasm_v128_load(s), r1 = wasm_v128_load(s + C);
            const v128_t r2 = wasm_v128_load(s + 2 * C), r3 = wasm_v128_load(s + 3 * C);
            const v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5), t1 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
            const v128_t t2 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5), t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
            float* d = c0T.data() + ((size_t)tt * C + c) * ND + f;
            wasm_v128_store(d, wasm_i64x2_shuffle(t0, t2, 0, 2));
            wasm_v128_store(d + ND, wasm_i64x2_shuffle(t0, t2, 1, 3));
            wasm_v128_store(d + 2 * ND, wasm_i64x2_shuffle(t1, t3, 0, 2));
            wasm_v128_store(d + 3 * ND, wasm_i64x2_shuffle(t1, t3, 1, 3));
          }
      alignas(16) float acc[10][ND];
      for (int t = 0; t < T; t++) {
        for (int g = 0; g < 2; g++)
          for (int f = 0; f < ND; f += 8) {
            v128_t a[5][2];
            for (int o = 0; o < 5; o++) a[o][0] = a[o][1] = wasm_f32x4_splat(0.f);
            for (int dt = 0; dt < 5; dt++) {
              const float* wk = convp_wk.data() + (size_t)(g * 5 + dt) * 32 * 5;  // [ci][o]
              const float* xb = c0T.data() + ((size_t)(t + dt) * C + g * 32) * ND + f;
              for (int ci = 0; ci < 32; ci++) {
                const v128_t x0 = wasm_v128_load(xb + (size_t)ci * ND), x1 = wasm_v128_load(xb + (size_t)ci * ND + 4);
                for (int o = 0; o < 5; o++) {
                  const v128_t w = wasm_v128_load32_splat(wk + ci * 5 + o);
                  a[o][0] = WMADD(a[o][0], w, x0);
                  a[o][1] = WMADD(a[o][1], w, x1);
                }
              }
            }
            for (int o = 0; o < 5; o++) {
              wasm_v128_store(&acc[g * 5 + o][f], a[o][0]);
              wasm_v128_store(&acc[g * 5 + o][f + 4], a[o][1]);
            }
          }
        // pointwise 10x10 + bias + ReLU, added into coefs [t][f][10]
        float* cf = coefs.data() + (size_t)t * ND * 10;
        for (int o2 = 0; o2 < 10; o2++)
          for (int f = 0; f < ND; f += 4) {
            v128_t y = wasm_f32x4_splat(convp_b[o2]);
            for (int oc = 0; oc < 10; oc++)
              y = WMADD(y, wasm_f32x4_splat(convp_pwt[(size_t)oc * 10 + o2]), wasm_v128_load(&acc[oc][f]));
            y = wasm_f32x4_pmax(wasm_f32x4_splat(0.f), y);  // y > 0 ? y : 0
            float* c = cf + (size_t)f * 10 + o2;
            c[0] += wasm_f32x4_extract_lane(y, 0);
            c[10] += wasm_f32x4_extract_lane(y, 1);
            c[20] += wasm_f32x4_extract_lane(y, 2);
            c[30] += wasm_f32x4_extract_lane(y, 3);
          }
      }
    }
#else
    {
      const int TT = T + 4;
      for (int tt = 0; tt < TT; tt++)
        for (int f = 0; f < ND; f++) {
          const float* src = c0buf.data() + ((size_t)tt * ND + f) * C;
          float* dst = c0T.data() + (size_t)tt * C * ND + f;
          for (int c = 0; c < C; c++) dst[(size_t)c * ND] = src[c];
        }
      alignas(64) float acc[10][ND];
      for (int t = 0; t < T; t++) {
        for (int oc = 0; oc < 10; oc++) {
          const int g = oc / 5;
          float* a = acc[oc];
          for (int f = 0; f < ND; f++) a[f] = 0.f;
          for (int dt = 0; dt < 5; dt++)
            for (int ci = 0; ci < 32; ci++) {
              const float w = convp_w[((size_t)oc * 32 + ci) * 5 + dt];
              const float* x = c0T.data() + ((size_t)(t + dt) * C + g * 32 + ci) * ND;
              for (int f = 0; f < ND; f++) a[f] += w * x[f];
            }
        }
        // pointwise 10x10 + bias + ReLU, added into coefs [t][f][10]
        float* cf = coefs.data() + (size_t)t * ND * 10;
        for (int o2 = 0; o2 < 10; o2++) {
          alignas(64) float y[ND];
          const float b = convp_b[o2];
          for (int f = 0; f < ND; f++) y[f] = b;
          for (int oc = 0; oc < 10; oc++) {
            const float w = convp_pwt[(size_t)oc * 10 + o2];  // K-major [in][out]
            for (int f = 0; f < ND; f++) y[f] += w * acc[oc][f];
          }
          for (int f = 0; f < ND; f++) cf[f * 10 + o2] += y[f] > 0.f ? y[f] : 0.f;
        }
      }
    }
#endif
    P.next(13);
    // keep last 4 c0 frames as history for the next block
    std::memmove(c0buf.data(), c0buf.data() + (size_t)T * ND * C, sizeof(float) * 4 * ND * C);
  }

  /**
   * Enhance T frames. spec: [T][481][2] noisy frames k0..k0+T-1 (interleaved re/im).
   * out:  [T][481][2] enhanced frames k0-2..k0+T-3.
   * nthreads > 1 runs the encoder DF branch and the DF decoder on helper threads.
   */
  void process(int T, const float* spec, float* out) {
    encode_block(T, spec, nthreads > 1);
    decode_block(T, spec, out);
  }

  /**
   * First half of process(): features, encoder convs, encoder GRU -> emb.
   * Touches only encoder-side state (norm EMAs, input histories, c0 block
   * region, enc GRU h). use_helper runs the encoder DF branch on the helper.
   */
  void encode_block(int T, const float* spec, bool use_helper) {
    Prof P(0);
    phase_features(T, spec);
    // Encoder: ERB and DF branches are independent until the GRU input, so with
    // a helper the DF branch runs on the helper thread (own scratch tmpC).
    P.next(1);
    if (use_helper) hp->run([this, T]() { phase_enc_df(T); });
    phase_enc_erb(T);
    if (use_helper) hp->wait(); else phase_enc_df(T);
    phase_enc_join(T);
    P.next(2);
    enc_gru.fwd(T, cemb.data(), emb.data(), ga.data(), gb.data(), gi.data());
  }

  /**
   * Second half of process(): ERB decoder (mask) || DF decoder (coefs), then
   * mask + deep filter -> out. Touches decoder-side state (erb/df GRU h, c0
   * history rotation, noisy-spectrum delay line).
   */
  void decode_block(int T, const float* spec, float* out) {
    Prof P(3);
    // Decoders: ERB (mask) and DF (coefs) only share read-only inputs.
    if (nthreads > 1) hp->run([this, T]() { df_decoder(T); });
    erb_gru.fwd(T, emb.data(), de.data(), ga.data(), gb.data(), gi.data());
    P.next(4);
    phase_erb_convs(T);
    P.next(5);
    if (nthreads > 1) hp->wait(); else df_decoder(T);
    P.next(7);
    phase_apply(T, spec, out);
  }

  /**
   * Pipelined mode handoffs between two engines that alternate blocks.
   * enc_handoff(dst, T): after this engine encoded a block of T frames, give
   * `dst` the encoder state for the next block (norm EMAs, 2-frame input
   * histories, enc GRU h) and the last 4 c0 frames as its c0 history.
   * dec_handoff(dst): after this engine decoded its block, give `dst` the
   * decoder state (erb/df GRU h, 4-frame noisy-spectrum history).
   */
  void enc_handoff(Engine& dst, int T) const {
    dst.mean_s = mean_s; dst.unit_s = unit_s;
    dst.erb_hist = erb_hist; dst.spec_hist = spec_hist;
    dst.enc_gru.h = enc_gru.h;
    std::memcpy(dst.c0buf.data(), c0buf.data() + (size_t)T * ND * C, sizeof(float) * 4 * ND * C);
  }
  void dec_handoff(Engine& dst) const {
    dst.erb_gru.h = erb_gru.h; dst.df_gru.h = df_gru.h;
    std::memcpy(dst.xbuf.data(), xbuf.data(), sizeof(float) * 4 * NF * 2);
  }

  /** Features of T noisy frames into ferb/fspec (rows 0..1 = 2-frame history). */
  void phase_features(int T, const float* spec) {
    std::memcpy(ferb.data(), erb_hist.data(), sizeof(float) * 2 * NE);
    std::memcpy(fspec.data(), spec_hist.data(), sizeof(float) * 2 * 2 * ND);
    for (int t = 0; t < T; t++) {
      const float* s = spec + (size_t)t * NF * 2;
      float* fe = ferb.data() + (size_t)(t + 2) * NE;
      int bin = 0;
      for (int b = 0; b < NE; b++) {
        float acc = 0.f;
        const float k = 1.f / widths[b];
        for (int j = 0; j < widths[b]; j++, bin++) {
          const float re = s[2 * bin], im = s[2 * bin + 1];
          acc += (re * re + im * im) * k;
        }
        float v = std::log10(acc + 1e-10f) * 10.f;
        mean_s[b] = v * (1.f - ALPHA) + mean_s[b] * ALPHA;
        fe[b] = (v - mean_s[b]) / 40.f;
      }
      float* fs = fspec.data() + (size_t)(t + 2) * 2 * ND;  // [re 96][im 96]
      for (int f = 0; f < ND; f++) {
        const float re = s[2 * f], im = s[2 * f + 1];
        unit_s[f] = std::hypot(re, im) * (1.f - ALPHA) + unit_s[f] * ALPHA;
        const float d = std::sqrt(unit_s[f]);
        fs[f] = re / d;
        fs[ND + f] = im / d;
      }
    }
    std::memcpy(erb_hist.data(), ferb.data() + (size_t)T * NE, sizeof(float) * 2 * NE);
    std::memcpy(spec_hist.data(), fspec.data() + (size_t)T * 2 * ND, sizeof(float) * 2 * 2 * ND);
  }

  /** Encoder DF branch: df_conv0 -> c0 (into c0buf), df_conv1, df_fc_emb -> cemb. */
  void phase_enc_df(int T) {
    Prof P(16);  // sub-profile (single-thread runs only)
    {
      // df_conv0: grouped 3x3 (ch 0..31 <- re, 32..63 <- im), then pointwise.
      // Accumulate in a local (register-resident) array and store once; taps
      // outside [0, 96) are skipped exactly as zero padding.
#if defined(__wasm_simd128__)
      // WebAssembly: one 32-channel half (re -> 0..31, im -> 32..63) at a
      // time, 8 v128 accumulators in registers; per channel the same taps in
      // the same (dt, df) order from 0.
      for (int t = 0; t < T; t++)
        for (int f = 0; f < ND; f++)
          for (int half = 0; half < 2; half++) {
            v128_t a[8];
            for (int v = 0; v < 8; v++) a[v] = wasm_f32x4_splat(0.f);
            for (int dt = 0; dt < 3; dt++) {
              const float* row = fspec.data() + (size_t)(t + dt) * 2 * ND + half * ND;
              for (int df = 0; df < 3; df++) {
                const int fi = f + df - 1;
                if (fi < 0 || fi >= ND) continue;
                const v128_t x = wasm_v128_load32_splat(row + fi);
                const float* w = dfc0_w9.data() + (dt * 3 + df) * C + half * 32;
                for (int v = 0; v < 8; v++) a[v] = WMADD(a[v], x, wasm_v128_load(w + 4 * v));
              }
            }
            float* o = tmpC.data() + ((size_t)t * ND + f) * C + half * 32;
            for (int v = 0; v < 8; v++) wasm_v128_store(o + 4 * v, a[v]);
          }
#else
      for (int t = 0; t < T; t++)
        for (int f = 0; f < ND; f++) {
          alignas(64) float acc[C];
          for (int c = 0; c < C; c++) acc[c] = 0.f;
          for (int dt = 0; dt < 3; dt++) {
            const float* row = fspec.data() + (size_t)(t + dt) * 2 * ND;
            for (int df = 0; df < 3; df++) {
              const int fi = f + df - 1;
              if (fi < 0 || fi >= ND) continue;
              const float xr = row[fi], xi = row[ND + fi];
              const float* w = dfc0_w9.data() + (dt * 3 + df) * C;
              for (int c = 0; c < 32; c++) acc[c] += xr * w[c];
              for (int c = 32; c < C; c++) acc[c] += xi * w[c];
            }
          }
          std::memcpy(tmpC.data() + ((size_t)t * ND + f) * C, acc, sizeof acc);
        }
#endif
      float* c0 = c0buf.data() + (size_t)4 * ND * C;  // block frames follow 4 history frames
      P.next(17);
      pw_relu(T * ND, tmpC.data(), dfc0_pwt.data(), dfc0_b.data(), c0);
      P.next(18);
      dw_freq(T, ND, 48, 2, c0, dc1.dw.data(), tmpC.data());
      pw_relu(T * 48, tmpC.data(), dc1.pwt.data(), dc1.b.data(), c1.data());
      P.next(19);
      fc_emb.fwd(T, c1.data(), 3072, cemb.data(), 512);
      relu(cemb.data(), (size_t)T * 512);
    }
  }

  /** Encoder ERB branch: erb_conv0..3 -> e0..e3. */
  void phase_enc_erb(int T) {
    Prof P(20);
#if defined(__wasm_simd128__)
    // WebAssembly: 32 channels (8 v128 accumulators) at a time; same bias
    // init, taps and order per channel as the loop below.
    for (int t = 0; t < T; t++)
      for (int f = 0; f < 32; f++)
        for (int half = 0; half < 2; half++) {
          v128_t a[8];
          for (int v = 0; v < 8; v++) a[v] = wasm_v128_load(erb0_b.data() + half * 32 + 4 * v);
          for (int dt = 0; dt < 3; dt++)
            for (int df = 0; df < 3; df++) {
              const int fi = f + df - 1;
              if (fi < 0 || fi >= 32) continue;
              const v128_t x = wasm_v128_load32_splat(&ferb[(size_t)(t + dt) * NE + fi]);
              const float* w = erb0_w9.data() + (dt * 3 + df) * C + half * 32;
              for (int v = 0; v < 8; v++) a[v] = WMADD(a[v], x, wasm_v128_load(w + 4 * v));
            }
          float* o = e0.data() + ((size_t)t * 32 + f) * C + half * 32;
          for (int v = 0; v < 8; v++) wasm_v128_store(o + 4 * v, wasm_f32x4_pmax(wasm_f32x4_splat(0.f), a[v]));
        }
#else
    for (int t = 0; t < T; t++)
      for (int f = 0; f < 32; f++) {
        alignas(64) float acc[C];
        for (int c = 0; c < C; c++) acc[c] = erb0_b[c];
        for (int dt = 0; dt < 3; dt++)
          for (int df = 0; df < 3; df++) {
            const int fi = f + df - 1;
            if (fi < 0 || fi >= 32) continue;
            const float x = ferb[(size_t)(t + dt) * NE + fi];
            const float* w = erb0_w9.data() + (dt * 3 + df) * C;
            for (int c = 0; c < C; c++) acc[c] += x * w[c];
          }
        float* o = e0.data() + ((size_t)t * 32 + f) * C;
        for (int c = 0; c < C; c++) o[c] = acc[c] > 0.f ? acc[c] : 0.f;
      }
#endif
    dw_freq(T, 32, 16, 2, e0.data(), ec1.dw.data(), tmpA.data());
    pw_relu(T * 16, tmpA.data(), ec1.pwt.data(), ec1.b.data(), e1.data());
    dw_freq(T, 16, 8, 2, e1.data(), ec2.dw.data(), tmpA.data());
    pw_relu(T * 8, tmpA.data(), ec2.pwt.data(), ec2.b.data(), e2.data());
    dw_freq(T, 8, 8, 1, e2.data(), ec3.dw.data(), tmpA.data());
    pw_relu(T * 8, tmpA.data(), ec3.pwt.data(), ec3.b.data(), e3.data());
  }

  /** GRU input: cemb += e3 (e3 flat = [8][64] per frame). */
  void phase_enc_join(int T) {
    for (size_t i = 0; i < (size_t)T * 512; i++) cemb[i] += e3[i];
  }

  /** ERB decoder after its GRU: de (erb_gru output) + skips -> mask [T][32]. */
  void phase_erb_convs(int T) {
    auto pc_add = [](size_t P, const float* x, const Pc& p, const float* add, float* out) {
      for (size_t q = 0; q < P; q++)
        for (int c = 0; c < C; c++) {
          const float v = x[q * C + c] * p.a[c] + p.b[c];
          out[q * C + c] = (v > 0.f ? v : 0.f) + add[q * C + c];
        }
    };
    pc_add((size_t)T * 8, e3.data(), p3, de.data(), tmpB.data());
    dw_freq(T, 8, 8, 1, tmpB.data(), ct3.dw.data(), tmpA.data());
    pw_relu(T * 8, tmpA.data(), ct3.pwt.data(), ct3.b.data(), d3.data());
    pc_add((size_t)T * 8, e2.data(), p2, d3.data(), tmpB.data());
    dwT_freq(T, 8, tmpB.data(), ct2.dw.data(), tmpA.data());
    pw_relu(T * 16, tmpA.data(), ct2.pwt.data(), ct2.b.data(), d2.data());
    pc_add((size_t)T * 16, e1.data(), p1, d2.data(), tmpB.data());
    dwT_freq(T, 16, tmpB.data(), ct1.dw.data(), tmpA.data());
    pw_relu(T * 32, tmpA.data(), ct1.pwt.data(), ct1.b.data(), d1.data());
    pc_add((size_t)T * 32, e0.data(), p0, d1.data(), tmpB.data());
#if defined(__wasm_simd128__)
    {
      // WebAssembly: conv0_out vectorized over 4 bins. Per frame, tmpB
      // [32 f][64 c] is transposed to xT[c][1 + f] (zero columns at f = -1
      // and 32); every lane still sums s = 0 + x[0]w[0] + x[1]w[1] + ... in
      // channel order, then acc = b + s_0 + s_1 + s_2 over the valid taps
      // (an out-of-range tap leaves acc unchanged via select), as below.
      constexpr int XS = 36;
      alignas(16) float xT[C][XS];
      for (int c = 0; c < C; c++) xT[c][0] = xT[c][33] = 0.f;
      alignas(16) float accs[32];
      for (int t = 0; t < T; t++) {
        const float* blk = tmpB.data() + (size_t)t * 32 * C;
        for (int f = 0; f < 32; f += 4)
          for (int c = 0; c < C; c += 4) {
            const float* s = blk + (size_t)f * C + c;
            const v128_t r0 = wasm_v128_load(s), r1 = wasm_v128_load(s + C);
            const v128_t r2 = wasm_v128_load(s + 2 * C), r3 = wasm_v128_load(s + 3 * C);
            const v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5), t1 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
            const v128_t t2 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5), t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
            wasm_v128_store(&xT[c][1 + f], wasm_i64x2_shuffle(t0, t2, 0, 2));
            wasm_v128_store(&xT[c + 1][1 + f], wasm_i64x2_shuffle(t0, t2, 1, 3));
            wasm_v128_store(&xT[c + 2][1 + f], wasm_i64x2_shuffle(t1, t3, 0, 2));
            wasm_v128_store(&xT[c + 3][1 + f], wasm_i64x2_shuffle(t1, t3, 1, 3));
          }
        for (int f = 0; f < 32; f += 4) {
          v128_t s0 = wasm_f32x4_splat(0.f), s1 = s0, s2 = s0;
          for (int c = 0; c < C; c++) {
            // tap k reads input bin f + k - 1 = xT column f + k
            s0 = WMADD(s0, wasm_v128_load(&xT[c][f]), wasm_v128_load32_splat(&out0_w[c]));
            s1 = WMADD(s1, wasm_v128_load(&xT[c][f + 1]), wasm_v128_load32_splat(&out0_w[C + c]));
            s2 = WMADD(s2, wasm_v128_load(&xT[c][f + 2]), wasm_v128_load32_splat(&out0_w[2 * C + c]));
          }
          v128_t acc = wasm_f32x4_splat(out0_b[0]);
          // tap 0 is out of range only for bin 0, tap 2 only for bin 31
          const v128_t v0 = f == 0 ? wasm_i32x4_make(0, -1, -1, -1) : wasm_i32x4_splat(-1);
          const v128_t v2 = f == 28 ? wasm_i32x4_make(-1, -1, -1, 0) : wasm_i32x4_splat(-1);
          acc = wasm_v128_bitselect(wasm_f32x4_add(acc, s0), acc, v0);
          acc = wasm_f32x4_add(acc, s1);
          acc = wasm_v128_bitselect(wasm_f32x4_add(acc, s2), acc, v2);
          wasm_v128_store(&accs[f], acc);
        }
        for (int f = 0; f < 32; f++) mask[(size_t)t * NE + f] = fsigmoid(accs[f]);
      }
    }
#else
    for (int t = 0; t < T; t++)
      for (int f = 0; f < 32; f++) {
        float acc = out0_b[0];
        for (int k = 0; k < 3; k++) {
          const int fi = f + k - 1;
          if (fi < 0 || fi >= 32) continue;
          const float* x = tmpB.data() + ((size_t)t * 32 + fi) * C;
          const float* w = out0_w.data() + k * C;
          float s = 0.f;
          for (int c = 0; c < C; c++) s += x[c] * w[c];
          acc += s;
        }
        mask[(size_t)t * NE + f] = fsigmoid(acc);
      }
#endif
  }

  /** Mask + deep filter on noisy frames (xbuf rows 0..3 = history) -> out. */
  void phase_apply(int T, const float* spec, float* out) {
    std::memcpy(xbuf.data() + (size_t)4 * NF * 2, spec, sizeof(float) * T * NF * 2);
    for (int t = 0; t < T; t++) {
      const float* xc = xbuf.data() + (size_t)(t + 2) * NF * 2;
      float* o = out + (size_t)t * NF * 2;
      const float* m = mask.data() + (size_t)t * NE;
      int bin = 0;
      for (int b = 0; b < NE; b++)
        for (int j = 0; j < widths[b]; j++, bin++) {
          o[2 * bin] = xc[2 * bin] * m[b];
          o[2 * bin + 1] = xc[2 * bin + 1] * m[b];
        }
      const float* cf = coefs.data() + (size_t)t * 960;
      for (int f = 0; f < ND; f++) {
        float re = 0.f, im = 0.f;
        for (int n = 0; n < ORD; n++) {
          const float* x = xbuf.data() + (size_t)(t + n) * NF * 2 + 2 * f;
          const float cr = cf[f * 10 + 2 * n], ci = cf[f * 10 + 2 * n + 1];
          re += x[0] * cr - x[1] * ci;
          im += x[0] * ci + x[1] * cr;
        }
        o[2 * f] = re;
        o[2 * f + 1] = im;
      }
      if (lim >= 0.f)
        for (int i = 0; i < NF * 2; i++) o[i] = o[i] * (1.f - lim) + xc[i] * lim;
    }
    std::memmove(xbuf.data(), xbuf.data() + (size_t)T * NF * 2, sizeof(float) * 4 * NF * 2);
  }
};

// ---------------------------------------------------------------- STFT (libdf)
struct Stft {
  pocketfft::detail::pocketfft_r<float> plan{FFT};
  std::vector<float> win, amem, smem, buf;
  float wnorm;
  Stft() : win(FFT), amem(HOP, 0.f), smem(HOP, 0.f), buf(FFT) {
    for (int i = 0; i < FFT; i++) {
      const double s = std::sin(0.5 * M_PI * (i + 0.5) / (FFT / 2));
      win[i] = (float)std::sin(0.5 * M_PI * s * s);
    }
    wnorm = 1.f / ((float)(FFT * FFT) / (2 * HOP));
  }
  /** One hop of input -> 481 complex bins (interleaved), as libdf frame_analysis. */
  void analysis(const float* in, float* spec) {
    for (int i = 0; i < HOP; i++) { buf[i] = amem[i] * win[i]; buf[HOP + i] = in[i] * win[HOP + i]; }
    std::memcpy(amem.data(), in, sizeof(float) * HOP);
    plan.exec(buf.data(), 1.f, true);  // FFTPACK halfcomplex: r0 r1 i1 ... r479 i479 r480
    spec[0] = buf[0] * wnorm; spec[1] = 0.f;
    for (int k = 1; k < NF - 1; k++) { spec[2 * k] = buf[2 * k - 1] * wnorm; spec[2 * k + 1] = buf[2 * k] * wnorm; }
    spec[2 * (NF - 1)] = buf[FFT - 1] * wnorm; spec[2 * (NF - 1) + 1] = 0.f;
  }
  /** 481 complex bins -> one hop of output, as libdf frame_synthesis. */
  void synthesis(const float* spec, float* out) {
    buf[0] = spec[0];
    for (int k = 1; k < NF - 1; k++) { buf[2 * k - 1] = spec[2 * k]; buf[2 * k] = spec[2 * k + 1]; }
    buf[FFT - 1] = spec[2 * (NF - 1)];
    plan.exec(buf.data(), 1.f, false);
    for (int i = 0; i < FFT; i++) buf[i] *= win[i];
    for (int i = 0; i < HOP; i++) { out[i] = buf[i] + smem[i]; smem[i] = buf[HOP + i]; }
  }
#if defined(__wasm_simd128__)
  // Four frames per FFT call: pocketfft's real FFT is templated on the element
  // type, so a 4-float vector runs the identical FFTPACK operation sequence on
  // four frames at once (one lane per frame). WebAssembly has no FMA, so each
  // lane is bit-identical to analysis()/synthesis() on that frame.
  typedef float v4f __attribute__((vector_size(16)));
  std::vector<v4f> buf4 = std::vector<v4f>(FFT);
  /** analysis() of 4 consecutive hops in[0..4*HOP) -> 4 frames in spec. */
  void analysis4(const float* in, float* spec) {
    for (int j = 0; j < 4; j++) {
      const float* prev = j == 0 ? amem.data() : in + (size_t)(j - 1) * HOP;
      const float* cur = in + (size_t)j * HOP;
      for (int i = 0; i < HOP; i++) { buf4[i][j] = prev[i] * win[i]; buf4[HOP + i][j] = cur[i] * win[HOP + i]; }
    }
    std::memcpy(amem.data(), in + 3 * HOP, sizeof(float) * HOP);
    plan.exec(buf4.data(), 1.f, true);
    for (int j = 0; j < 4; j++) {
      float* s = spec + (size_t)j * NF * 2;
      s[0] = buf4[0][j] * wnorm; s[1] = 0.f;
      for (int k = 1; k < NF - 1; k++) { s[2 * k] = buf4[2 * k - 1][j] * wnorm; s[2 * k + 1] = buf4[2 * k][j] * wnorm; }
      s[2 * (NF - 1)] = buf4[FFT - 1][j] * wnorm; s[2 * (NF - 1) + 1] = 0.f;
    }
  }
  /** synthesis() of 4 consecutive frames -> 4 hops in out[0..4*HOP). */
  void synthesis4(const float* spec, float* out) {
    for (int j = 0; j < 4; j++) {
      const float* s = spec + (size_t)j * NF * 2;
      buf4[0][j] = s[0];
      for (int k = 1; k < NF - 1; k++) { buf4[2 * k - 1][j] = s[2 * k]; buf4[2 * k][j] = s[2 * k + 1]; }
      buf4[FFT - 1][j] = s[2 * (NF - 1)];
    }
    plan.exec(buf4.data(), 1.f, false);
    for (int j = 0; j < 4; j++) {
      float* o = out + (size_t)j * HOP;
      for (int i = 0; i < HOP; i++) {
        const float a = buf4[i][j] * win[i];
        o[i] = a + smem[i];
        smem[i] = buf4[HOP + i][j] * win[HOP + i];
      }
    }
  }
#endif
};

struct StreamStats {
  size_t samples = 0;
  double model_s = 0;
};

/**
 * Stream one file through an engine: s16le 48 kHz mono from `in` -> enhanced
 * s16le on `out` (upstream `deep-filter -D` semantics: 1440-sample delay trim,
 * trailing partial hop as zeros). The engine's state must be fresh (init or
 * reset_state()). Used by the single-file stdin/stdout mode and per factory job.
 */
static StreamStats run_stream(Engine& E, int block, FILE* in, FILE* out) {
  Stft S;
  StreamStats st;
  std::vector<int16_t> inbuf((size_t)block * HOP);
  std::vector<float> pcm((size_t)block * HOP), spec((size_t)block * NF * 2),
      enh((size_t)block * NF * 2), outf((size_t)block * HOP);
  std::vector<int16_t> outq((size_t)block * HOP);
  size_t have = 0, n_in = 0;
  long to_drop = DELAY;
  double t_model = 0;
  for (;;) {
    const size_t want = (size_t)block * HOP - have;
    const size_t got = std::fread(inbuf.data() + have, 2, want, in);
    have += got;
    n_in += got;
    const bool eof = got < want;
    const int T = (int)(have / HOP);
    if (T > 0 && (have == (size_t)block * HOP || eof)) {
      auto s = std::chrono::steady_clock::now();
      for (int i = 0; i < T * HOP; i++) pcm[i] = inbuf[i] / 32767.f;
      {
        Prof P(8);
        for (int t = 0; t < T; t++) S.analysis(pcm.data() + (size_t)t * HOP, spec.data() + (size_t)t * NF * 2);
      }
      E.process(T, spec.data(), enh.data());
      {
        Prof P(8);
        for (int t = 0; t < T; t++) S.synthesis(enh.data() + (size_t)t * NF * 2, outf.data() + (size_t)t * HOP);
      }
      t_model += std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
      size_t n = (size_t)T * HOP, off = 0;
      if (to_drop > 0) { off = std::min<size_t>(n, to_drop); to_drop -= off; }
      for (size_t i = off; i < n; i++) {
        float v = std::trunc(outf[i] * 32767.f);
        v = std::min(32767.f, std::max(-32768.f, v));
        outq[i - off] = (int16_t)v;
      }
      std::fwrite(outq.data(), 2, n - off, out);
      const size_t rest = have - n;
      std::memmove(inbuf.data(), inbuf.data() + n, rest * 2);
      have = rest;
    }
    if (eof) break;
  }
  // trailing partial hop -> zeros (deep-filter leaves it unprocessed)
  long tail = (long)have - std::max(0L, to_drop);
  if (tail > 0) { std::vector<int16_t> z(tail, 0); std::fwrite(z.data(), 2, tail, out); }
  std::fflush(out);
  st.samples = n_in;
  st.model_s = t_model;
  return st;
}

/**
 * Pipelined single-file streaming (--threads 3): two engines (shared weights)
 * alternate blocks. While engine E[b%2] decodes block b on the main thread
 * (+ its helper for the DF decoder), a stage thread reads/analyses block b+1
 * and runs its encoder on E[(b+1)%2]. Small state handoffs keep the math
 * identical to the sequential path: enc_handoff after each encode, dec_handoff
 * after each decode. Output equals run_stream (same ops per block, same order).
 */
static StreamStats run_stream_pipe(Engine* E[2], int block, FILE* in, FILE* out) {
  Stft SA, SS;  // analysis state lives with the encoder stage, synthesis with the decoder
  StreamStats st;
  std::vector<int16_t> inbuf((size_t)block * HOP), outq((size_t)block * HOP);
  std::vector<float> pcm((size_t)block * HOP), outf((size_t)block * HOP);
  std::vector<float> spec[2] = {std::vector<float>((size_t)block * NF * 2),
                                std::vector<float>((size_t)block * NF * 2)};
  std::vector<float> enh((size_t)block * NF * 2);
  size_t have = 0, n_in = 0;
  bool eof = false;
  long to_drop = DELAY;
  int Tq[2] = {0, 0};
  // Stage 1 for slot s: read one block, STFT analysis, encoder. Returns T.
  auto stage1 = [&](int s) {
    Tq[s] = 0;
    if (eof) return;
    const size_t want = (size_t)block * HOP - have;
    const size_t got = std::fread(inbuf.data() + have, 2, want, in);
    have += got;
    n_in += got;
    eof = got < want;
    const int T = (int)(have / HOP);
    if (T == 0) return;
    for (int i = 0; i < T * HOP; i++) pcm[i] = inbuf[i] / 32767.f;
    for (int t = 0; t < T; t++) SA.analysis(pcm.data() + (size_t)t * HOP, spec[s].data() + (size_t)t * NF * 2);
    const size_t n = (size_t)T * HOP, rest = have - n;
    std::memmove(inbuf.data(), inbuf.data() + n, rest * 2);
    have = rest;
    E[s]->encode_block(T, spec[s].data(), false);
    Tq[s] = T;
  };
  // Stage 2 for slot s: decoders, apply, synthesis, quantize, write.
  auto stage2 = [&](int s) {
    const int T = Tq[s];
    if (T == 0) return;
    E[s]->decode_block(T, spec[s].data(), enh.data());
    for (int t = 0; t < T; t++) SS.synthesis(enh.data() + (size_t)t * NF * 2, outf.data() + (size_t)t * HOP);
    size_t n = (size_t)T * HOP, off = 0;
    if (to_drop > 0) { off = std::min<size_t>(n, to_drop); to_drop -= off; }
    for (size_t i = off; i < n; i++) {
      float v = std::trunc(outf[i] * 32767.f);
      v = std::min(32767.f, std::max(-32768.f, v));
      outq[i - off] = (int16_t)v;
    }
    std::fwrite(outq.data(), 2, n - off, out);
  };
  Worker stage;
  stage.start(-1);
  int s = 0;
  stage1(s);  // prime: encode block 0
  while (Tq[s] > 0) {
    const int nx = s ^ 1;
    E[s]->enc_handoff(*E[nx], Tq[s]);
    stage.run([&, nx]() { stage1(nx); });  // encode block b+1 ...
    stage2(s);                              // ... while decoding block b
    stage.wait();
    E[s]->dec_handoff(*E[nx]);
    s = nx;
  }
  long tail = (long)have - std::max(0L, to_drop);
  if (tail > 0) { std::vector<int16_t> z(tail, 0); std::fwrite(z.data(), 2, tail, out); }
  std::fflush(out);
  st.samples = n_in;
  return st;
}

/** Quote a path for /bin/sh (single quotes, ' -> '\''). */
static std::string shq(const std::string& s) {
  std::string r = "'";
  for (char c : s) r += (c == '\'') ? std::string("'\\''") : std::string(1, c);
  return r + "'";
}

/**
 * Factory mode: one process, one shared copy of the weights, `streams` worker
 * threads each owning an engine state. Jobs ("IN<TAB>OUT" lines) are pulled
 * from a shared queue in order; each job spawns its own ffmpeg decode/encode
 * pipes (mono 48 kHz s16le decode, then FLAC encode at `out_rate`), writes OUT
 * via a temp file + rename and logs one "[ok]"/"[fail]" line. Output per file
 * is identical to the single-file mode (same engine code, fresh state per job).
 * OUT should end in ".flac" so ffmpeg can infer the container from the temp
 * file name.
 * Example: undeafen3 W.bin --factory jobs.tsv --streams 8 --threads 1
 * Edge cases: a failed ffmpeg leaves no OUT file and is logged as [fail];
 * the remaining jobs continue. Returns the number of failed jobs.
 */
static int run_factory(const char* weights, const char* jobs_path, int streams, int block,
                       float atten, int threads, int out_rate) {
  std::vector<std::pair<std::string, std::string>> jobs;
  {
    FILE* jf = std::fopen(jobs_path, "r");
    if (!jf) { std::perror(jobs_path); return 1; }
    char line[8192];
    while (std::fgets(line, sizeof line, jf)) {
      std::string l(line);
      while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
      const size_t tab = l.find('\t');
      if (l.empty() || tab == std::string::npos) continue;
      jobs.emplace_back(l.substr(0, tab), l.substr(tab + 1));
    }
    std::fclose(jf);
  }
  Weights W;
  W.load(weights);
  std::vector<std::unique_ptr<Engine>> eng(streams);
  for (int s = 0; s < streams; s++) {
    eng[s] = std::make_unique<Engine>();
    eng[s]->init(W, block, atten, threads);
    if (s > 0) eng[s]->share_weights(*eng[0]);  // one copy of the big weights
  }
  W.t.clear();
  std::mutex mu;
  size_t next = 0;
  int failed = 0;
  auto worker = [&](int s) {
    for (;;) {
      size_t j;
      {
        std::lock_guard<std::mutex> l(mu);
        if (next >= jobs.size()) return;
        j = next++;
      }
      const auto& [inp, outp] = jobs[j];
      std::string tmp = outp.size() > 5 && outp.substr(outp.size() - 5) == ".flac"
                            ? outp.substr(0, outp.size() - 5) + ".tmp.flac" : outp + ".tmp";
      auto t0 = std::chrono::steady_clock::now();
      std::string dcmd = "ffmpeg -v error -nostdin -i " + shq(inp) + " -ac 1 -ar 48000 -f s16le -";
      std::string ecmd = "ffmpeg -v error -nostdin -y -f s16le -ar 48000 -ac 1 -i - -ar " +
                         std::to_string(out_rate) + " -c:a flac " + shq(tmp);
      FILE* din = popen(dcmd.c_str(), "r");
      FILE* eout = popen(ecmd.c_str(), "w");
      bool ok = din && eout;
      StreamStats st;
      if (ok) {
        eng[s]->reset_state();
        st = run_stream(*eng[s], block, din, eout);
      }
      const int drc = din ? pclose(din) : -1;
      const int erc = eout ? pclose(eout) : -1;
      ok = ok && drc == 0 && erc == 0 && st.samples > 0;
      if (ok) ok = std::rename(tmp.c_str(), outp.c_str()) == 0;
      else std::remove(tmp.c_str());
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::lock_guard<std::mutex> l(mu);
      if (!ok) failed++;
      std::fprintf(stderr, "[%s] %s (%.0fs audio in %.1fs, %.0fx)\n", ok ? "ok" : "fail", inp.c_str(),
                   st.samples / 48000.0, wall, st.samples / 48000.0 / std::max(wall, 1e-9));
    }
  };
  std::vector<std::thread> th;
  for (int s = 0; s < streams; s++) th.emplace_back(worker, s);
  for (auto& t : th) t.join();
  return failed;
}

// ---------------------------------------------------------------- lockstep factory
/** Sense-reversing spin barrier for P threads (per-step GRU sync, ~sub-µs). */
struct SpinBarrier {
  std::atomic<int> count{0};
  std::atomic<int> phase{0};
  int n = 1;
  void wait() {
    const int ph = phase.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
      count.store(0, std::memory_order_relaxed);
      phase.store(ph + 1, std::memory_order_release);
    } else {
      while (phase.load(std::memory_order_acquire) == ph) cpu_relax();
    }
  }
  static inline void cpu_relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
  }
};

/**
 * Persistent pool of P threads (the caller is thread 0). run(f) executes
 * f(tid) on all P threads and returns when all are done; for() spreads n
 * independent tasks over the pool. Idle workers spin briefly then yield.
 */
struct Pool {
  int P;
  std::vector<std::thread> th;
  std::atomic<uint64_t> gen{0};
  std::atomic<int> remaining{0};
  std::atomic<bool> quit{false};
  std::function<void(int)> fn;
  SpinBarrier bar;
  explicit Pool(int p) : P(std::max(1, p)) {
    bar.n = P;
    for (int t = 1; t < P; t++)
      th.emplace_back([this, t]() {
        uint64_t seen = 0;
        for (;;) {
          int spins = 0;
          while (gen.load(std::memory_order_acquire) == seen) {
            if (quit.load()) return;
            if (++spins < 20000) SpinBarrier::cpu_relax(); else std::this_thread::yield();
          }
          seen = gen.load(std::memory_order_acquire);
          if (quit.load()) return;
          fn(t);
          remaining.fetch_sub(1, std::memory_order_acq_rel);
        }
      });
  }
  ~Pool() {
    quit = true;
    gen.fetch_add(1);
    for (auto& t : th) t.join();
  }
  void run(const std::function<void(int)>& f) {
    fn = f;
    remaining.store(P - 1, std::memory_order_release);
    gen.fetch_add(1, std::memory_order_acq_rel);
    f(0);
    while (remaining.load(std::memory_order_acquire) > 0) SpinBarrier::cpu_relax();
  }
  void for_n(int n, const std::function<void(int)>& task) {
    std::atomic<int> next{0};
    run([&](int) {
      for (int i; (i = next.fetch_add(1)) < n;) task(i);
    });
  }
};

/** One stream's view of a GRU layer recurrence over its block. */
struct RecJob {
  int T;
  const float* gi;  // [T][768] input projection (no bias)
  float* Y;         // [T][256] outputs
  float* h;         // [256] carried hidden state (updated)
};

/**
 * Joint recurrence of one GRU layer for several independent streams.
 * Hidden units are split across the pool's threads; thread k owns units
 * [u0,u1) and their 3 gate rows of W_hh (~96 KB for 8 threads, stays in its
 * L1/L2), computes those rows for every active stream from the shared h of the
 * previous step, writes its slice of the new h into a double buffer, then all
 * threads meet at a barrier before the next step. Per stream this is the same
 * GRU math as GRULayer::rec (only the dot-product summation order differs).
 */
#if defined(__AVX512F__)
/**
 * Packed joint GEMV for one 16-unit block `ub` and S streams: out[s][g*16+r] =
 * b_hh + W_hh[g*256+ub*16+r] . h_s for gates g = r,z,n. 3*S accumulators,
 * each weight vector loaded once and reused for all S streams.
 */
template <int S>
static inline void jr_kernel(const float* Wp, const float* bhh, int ub, const float* const* hc,
                             float* out) {
  __m512 a[3][S];
  for (int g = 0; g < 3; g++)
    for (int s = 0; s < S; s++) a[g][s] = _mm512_loadu_ps(bhh + g * HID + ub * 16);
  const float* w0 = Wp + (size_t)(0 * 16 + ub) * 256 * 16;
  const float* w1 = Wp + (size_t)(1 * 16 + ub) * 256 * 16;
  const float* w2 = Wp + (size_t)(2 * 16 + ub) * 256 * 16;
  for (int k = 0; k < HID; k++) {
    const __m512 v0 = _mm512_loadu_ps(w0 + k * 16), v1 = _mm512_loadu_ps(w1 + k * 16),
                 v2 = _mm512_loadu_ps(w2 + k * 16);
    for (int s = 0; s < S; s++) {
      const __m512 hb = _mm512_set1_ps(hc[s][k]);
      a[0][s] = _mm512_fmadd_ps(v0, hb, a[0][s]);
      a[1][s] = _mm512_fmadd_ps(v1, hb, a[1][s]);
      a[2][s] = _mm512_fmadd_ps(v2, hb, a[2][s]);
    }
  }
  for (int s = 0; s < S; s++)
    for (int g = 0; g < 3; g++) _mm512_storeu_ps(out + s * 48 + g * 16, a[g][s]);
}

static void jr_dispatch(int n, const float* Wp, const float* bhh, int ub, const float* const* hc,
                        float* out) {
  switch (n) {
    case 1: jr_kernel<1>(Wp, bhh, ub, hc, out); break;
    case 2: jr_kernel<2>(Wp, bhh, ub, hc, out); break;
    case 3: jr_kernel<3>(Wp, bhh, ub, hc, out); break;
    case 4: jr_kernel<4>(Wp, bhh, ub, hc, out); break;
    case 5: jr_kernel<5>(Wp, bhh, ub, hc, out); break;
    case 6: jr_kernel<6>(Wp, bhh, ub, hc, out); break;
    case 7: jr_kernel<7>(Wp, bhh, ub, hc, out); break;
    default: jr_kernel<8>(Wp, bhh, ub, hc, out); break;
  }
}
#endif

static void joint_rec(Pool& pool, const GRULayer& L, std::vector<RecJob>& jobs,
                      std::vector<float>& hbuf) {
#if defined(USE_ACC_GEMV)
  {
    // Accelerate path: per step thread 0 computes GH[S x 768] = H[S x 256] *
    // W_hh^T with one cblas_sgemm (AMX amortizes W_hh over the S streams), then
    // all threads apply the gates for their slice of hidden units.
    const int S = (int)jobs.size();
    if (S == 0) return;
    int tmax = 0;
    for (auto& j : jobs) tmax = std::max(tmax, j.T);
    hbuf.resize((size_t)S * 2 * HID + (size_t)S * 768);
    float* GH = &hbuf[(size_t)S * 2 * HID];
    for (int s = 0; s < S; s++) std::memcpy(&hbuf[(size_t)s * 2 * HID], jobs[s].h, sizeof(float) * HID);
    std::vector<float> H((size_t)S * HID);
    const float* bih = L.bih;
    const float* bhh = L.bhh;
    pool.run([&](int tid) {
      const int u0 = HID * tid / pool.P, u1 = HID * (tid + 1) / pool.P;
      for (int t = 0; t < tmax; t++) {
        const int cur = t & 1, nxt = cur ^ 1;
        if (tid == 0) {
          for (int s = 0; s < S; s++)
            std::memcpy(&H[(size_t)s * HID], &hbuf[((size_t)s * 2 + cur) * HID], sizeof(float) * HID);
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, S, 768, HID, 1.f, H.data(), HID, L.whh,
                      HID, 0.f, GH, 768);
        }
        if (pool.P > 1) pool.bar.wait();
        for (int s = 0; s < S; s++) {
          if (t >= jobs[s].T) continue;
          const float* hc = &hbuf[((size_t)s * 2 + cur) * HID];
          float* hn = &hbuf[((size_t)s * 2 + nxt) * HID];
          const float* g = jobs[s].gi + (size_t)t * 768;
          const float* d = GH + (size_t)s * 768;
          float* y = jobs[s].Y + (size_t)t * HID;
          for (int i = u0; i < u1; i++) {
            const float r = fsigmoid(g[i] + bih[i] + d[i] + bhh[i]);
            const float z = fsigmoid(g[HID + i] + bih[HID + i] + d[HID + i] + bhh[HID + i]);
            const float n = ftanh(g[2 * HID + i] + bih[2 * HID + i] + r * (d[2 * HID + i] + bhh[2 * HID + i]));
            const float v = (1.f - z) * n + z * hc[i];
            hn[i] = v;
            y[i] = v;
          }
        }
        if (pool.P > 1) pool.bar.wait();
      }
    });
    for (int s = 0; s < S; s++)
      std::memcpy(jobs[s].h, &hbuf[((size_t)s * 2 + (jobs[s].T & 1)) * HID], sizeof(float) * HID);
    return;
  }
#elif defined(__AVX512F__)
  {
    // Packed path: threads own whole 16-unit blocks (16 blocks of 256 units).
    const int S = (int)jobs.size();
    if (S == 0) return;
    int tmax = 0;
    for (auto& j : jobs) tmax = std::max(tmax, j.T);
    hbuf.resize((size_t)S * 2 * HID);
    for (int s = 0; s < S; s++) std::memcpy(&hbuf[(size_t)s * 2 * HID], jobs[s].h, sizeof(float) * HID);
    const float* Wp = L.whh_p;
    const float* bih = L.bih;
    const float* bhh = L.bhh;
    pool.run([&](int tid) {
      const int nb = 16, P = pool.P;
      const int b0 = nb * tid / P, b1 = nb * (tid + 1) / P;
      alignas(64) float gsl[8 * 48];
      const float* hcs[8];
      int ids[8];
      for (int t = 0; t < tmax; t++) {
        const int cur = t & 1, nxt = cur ^ 1;
        for (int s0 = 0; s0 < S; s0 += 8) {
          int n = 0;
          for (int s = s0; s < std::min(S, s0 + 8); s++)
            if (t < jobs[s].T) { ids[n] = s; hcs[n] = &hbuf[((size_t)s * 2 + cur) * HID]; n++; }
          if (!n) continue;
          for (int ub = b0; ub < b1; ub++) {
            jr_dispatch(n, Wp, bhh, ub, hcs, gsl);
            for (int q = 0; q < n; q++) {
              const int s = ids[q];
              const float* g = jobs[s].gi + (size_t)t * 768;
              const float* hc = hcs[q];
              float* hn = &hbuf[((size_t)s * 2 + nxt) * HID];
              float* y = jobs[s].Y + (size_t)t * HID;
              const float* d = gsl + q * 48;
              for (int r = 0; r < 16; r++) {
                const int i = ub * 16 + r;
                const float rr = fsigmoid(g[i] + bih[i] + d[r]);
                const float z = fsigmoid(g[HID + i] + bih[HID + i] + d[16 + r]);
                const float nn = ftanh(g[2 * HID + i] + bih[2 * HID + i] + rr * d[32 + r]);
                const float v = (1.f - z) * nn + z * hc[i];
                hn[i] = v;
                y[i] = v;
              }
            }
          }
        }
        pool.bar.wait();
      }
    });
    for (int s = 0; s < S; s++)
      std::memcpy(jobs[s].h, &hbuf[((size_t)s * 2 + (jobs[s].T & 1)) * HID], sizeof(float) * HID);
    return;
  }
#endif
  const int S = (int)jobs.size();
  if (S == 0) return;
  int tmax = 0;
  for (auto& j : jobs) tmax = std::max(tmax, j.T);
  hbuf.resize((size_t)S * 2 * HID);
  for (int s = 0; s < S; s++) std::memcpy(&hbuf[(size_t)s * 2 * HID], jobs[s].h, sizeof(float) * HID);
  const float* W = L.whh;
  const float* bih = L.bih;
  const float* bhh = L.bhh;
  pool.run([&](int tid) {
    const int u0 = HID * tid / pool.P, u1 = HID * (tid + 1) / pool.P;
    for (int t = 0; t < tmax; t++) {
      const int cur = t & 1, nxt = cur ^ 1;
      for (int s = 0; s < S; s++) {
        if (t >= jobs[s].T) continue;
        const float* hc = &hbuf[((size_t)s * 2 + cur) * HID];
        float* hn = &hbuf[((size_t)s * 2 + nxt) * HID];
        const float* g = jobs[s].gi + (size_t)t * 768;
        float* y = jobs[s].Y + (size_t)t * HID;
        for (int i = u0; i < u1; i++) {
          float d[3];
          for (int q = 0; q < 3; q++) {
            const float* w = W + (size_t)(q * HID + i) * HID;
#if defined(__AVX512F__)
            __m512 a = _mm512_setzero_ps();
            for (int k = 0; k < HID; k += 16)
              a = _mm512_fmadd_ps(_mm512_loadu_ps(w + k), _mm512_loadu_ps(hc + k), a);
            d[q] = _mm512_reduce_add_ps(a);
#else
            float acc[16] = {0};
            for (int k = 0; k < HID; k += 16)
              for (int l = 0; l < 16; l++) acc[l] += w[k + l] * hc[k + l];
            float sum = 0.f;
            for (int l = 0; l < 16; l++) sum += acc[l];
            d[q] = sum;
#endif
          }
          const float r = fsigmoid(g[i] + bih[i] + d[0] + bhh[i]);
          const float z = fsigmoid(g[HID + i] + bih[HID + i] + d[1] + bhh[HID + i]);
          const float n = ftanh(g[2 * HID + i] + bih[2 * HID + i] + r * (d[2] + bhh[2 * HID + i]));
          const float v = (1.f - z) * n + z * hc[i];
          hn[i] = v;
          y[i] = v;
        }
      }
      pool.bar.wait();
    }
  });
  for (int s = 0; s < S; s++)
    std::memcpy(jobs[s].h, &hbuf[((size_t)s * 2 + (jobs[s].T & 1)) * HID], sizeof(float) * HID);
}

/** Per-file slot of the lockstep factory (engine state + I/O + buffers). */
struct Slot {
  std::unique_ptr<Engine> E;
  std::unique_ptr<Stft> S;
  FILE* din = nullptr;
  FILE* eout = nullptr;
  std::string inp, outp, tmp;
  std::vector<int16_t> inbuf, outq;
  std::vector<float> pcm, spec, enh, outf;
  size_t have = 0, n_in = 0;
  long to_drop = DELAY;
  bool active = false, eof = false;
  int T = 0;
  std::chrono::steady_clock::time_point t0;
};

/**
 * Lockstep factory: like run_factory, but all active streams advance one block
 * at a time together so each GRU layer's recurrence runs jointly (joint_rec)
 * across streams and threads, and the non-recurrent work of every stream is
 * spread over the same pool. Finished slots are refilled from the job queue at
 * block boundaries. Per-file output semantics are identical to single-file mode.
 * Example: undeafen3 W.bin --factory jobs.tsv --streams 8 --lockstep --pool 16
 */
static int run_lockstep(const char* weights, const char* jobs_path, int streams, int block,
                        float atten, int pool_threads, int out_rate) {
  std::vector<std::pair<std::string, std::string>> jobs;
  {
    FILE* jf = std::fopen(jobs_path, "r");
    if (!jf) { std::perror(jobs_path); return 1; }
    char line[8192];
    while (std::fgets(line, sizeof line, jf)) {
      std::string l(line);
      while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
      const size_t tab = l.find('\t');
      if (l.empty() || tab == std::string::npos) continue;
      jobs.emplace_back(l.substr(0, tab), l.substr(tab + 1));
    }
    std::fclose(jf);
  }
  Weights W;
  W.load(weights);
  std::vector<Slot> slots(streams);
  for (int s = 0; s < streams; s++) {
    Slot& sl = slots[s];
    sl.E = std::make_unique<Engine>();
    sl.E->init(W, block, atten, 1);
    if (s > 0) sl.E->share_weights(*slots[0].E);
    sl.inbuf.resize((size_t)block * HOP); sl.outq.resize((size_t)block * HOP);
    sl.pcm.resize((size_t)block * HOP); sl.outf.resize((size_t)block * HOP);
    sl.spec.resize((size_t)block * NF * 2); sl.enh.resize((size_t)block * NF * 2);
  }
  W.t.clear();
  Pool pool(pool_threads);
  size_t next = 0;
  int failed = 0;
  std::vector<float> hbuf;
  std::mutex logmu;

  auto finalize = [&](Slot& sl) {
    long tail = (long)sl.have - std::max(0L, sl.to_drop);
    if (tail > 0) { std::vector<int16_t> z(tail, 0); std::fwrite(z.data(), 2, tail, sl.eout); }
    const int drc = pclose(sl.din), erc = pclose(sl.eout);
    sl.din = sl.eout = nullptr;
    bool ok = drc == 0 && erc == 0 && sl.n_in > 0;
    if (ok) ok = std::rename(sl.tmp.c_str(), sl.outp.c_str()) == 0;
    else std::remove(sl.tmp.c_str());
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - sl.t0).count();
    std::lock_guard<std::mutex> l(logmu);
    if (!ok) failed++;
    std::fprintf(stderr, "[%s] %s (%.0fs audio in %.1fs, %.0fx)\n", ok ? "ok" : "fail", sl.inp.c_str(),
                 sl.n_in / 48000.0, wall, sl.n_in / 48000.0 / std::max(wall, 1e-9));
    sl.active = false;
  };

  for (;;) {
    // Refill idle slots from the queue.
    for (auto& sl : slots) {
      if (sl.active || next >= jobs.size()) continue;
      sl.inp = jobs[next].first;
      sl.outp = jobs[next].second;
      next++;
      sl.tmp = sl.outp.size() > 5 && sl.outp.substr(sl.outp.size() - 5) == ".flac"
                   ? sl.outp.substr(0, sl.outp.size() - 5) + ".tmp.flac" : sl.outp + ".tmp";
      std::string dcmd = "ffmpeg -v error -nostdin -i " + shq(sl.inp) + " -ac 1 -ar 48000 -f s16le -";
      std::string ecmd = "ffmpeg -v error -nostdin -y -f s16le -ar 48000 -ac 1 -i - -ar " +
                         std::to_string(out_rate) + " -c:a flac " + shq(sl.tmp);
      sl.din = popen(dcmd.c_str(), "r");
      sl.eout = popen(ecmd.c_str(), "w");
      sl.E->reset_state();
      sl.S = std::make_unique<Stft>();
      sl.have = sl.n_in = 0;
      sl.to_drop = DELAY;
      sl.eof = false;
      sl.active = sl.din && sl.eout;
      sl.t0 = std::chrono::steady_clock::now();
      if (!sl.active) { std::fprintf(stderr, "[fail] %s (spawn)\n", sl.inp.c_str()); failed++; }
    }
    std::vector<Slot*> act;
    for (auto& sl : slots) if (sl.active) act.push_back(&sl);
    if (act.empty()) break;

    // Read + analysis (per slot).
    pool.for_n((int)act.size(), [&](int i) {
      Slot& sl = *act[i];
      const size_t want = (size_t)block * HOP - sl.have;
      const size_t got = std::fread(sl.inbuf.data() + sl.have, 2, want, sl.din);
      sl.have += got;
      sl.n_in += got;
      sl.eof = got < want;
      sl.T = (int)(sl.have / HOP);
      for (int k = 0; k < sl.T * HOP; k++) sl.pcm[k] = sl.inbuf[k] / 32767.f;
      for (int t = 0; t < sl.T; t++)
        sl.S->analysis(sl.pcm.data() + (size_t)t * HOP, sl.spec.data() + (size_t)t * NF * 2);
    });
    std::vector<Slot*> L;  // slots with frames this block
    for (Slot* s : act) if (s->T > 0) L.push_back(s);
    const int nL = (int)L.size();
    auto jobs_for = [&](auto pick) {
      std::vector<RecJob> v;
      for (Slot* s : L) v.push_back(pick(*s));
      return v;
    };
    if (nL > 0) {
      pool.for_n(nL, [&](int i) { L[i]->E->phase_features(L[i]->T, L[i]->spec.data()); });
      pool.for_n(2 * nL, [&](int i) {
        Engine& e = *L[i / 2]->E; const int T = L[i / 2]->T;
        if (i % 2) e.phase_enc_df(T); else e.phase_enc_erb(T);
      });
      pool.for_n(nL, [&](int i) {
        Engine& e = *L[i]->E; const int T = L[i]->T;
        e.phase_enc_join(T);
        e.enc_gru.lin_in.fwd(T, e.cemb.data(), 512, e.ga.data(), HID);
        relu(e.ga.data(), (size_t)T * HID);
        e.enc_gru.layers[0].in_proj(T, e.ga.data(), e.gi.data());
      });
      {
        auto v = jobs_for([](Slot& s) { Engine& e = *s.E;
          return RecJob{s.T, e.gi.data(), e.gb.data(), e.enc_gru.h.data()}; });
        joint_rec(pool, L[0]->E->enc_gru.layers[0], v, hbuf);
      }
      pool.for_n(nL, [&](int i) {
        Engine& e = *L[i]->E; const int T = L[i]->T;
        e.enc_gru.lin_out.fwd(T, e.gb.data(), HID, e.emb.data(), 512);
        relu(e.emb.data(), (size_t)T * 512);
      });
      pool.for_n(2 * nL, [&](int i) {
        Engine& e = *L[i / 2]->E; const int T = L[i / 2]->T;
        if (i % 2) {
          e.df_gru.lin_in.fwd(T, e.emb.data(), 512, e.ga2.data(), HID);
          relu(e.ga2.data(), (size_t)T * HID);
          e.df_gru.layers[0].in_proj(T, e.ga2.data(), e.gi2.data());
        } else {
          e.erb_gru.lin_in.fwd(T, e.emb.data(), 512, e.ga.data(), HID);
          relu(e.ga.data(), (size_t)T * HID);
          e.erb_gru.layers[0].in_proj(T, e.ga.data(), e.gi.data());
        }
      });
      {
        auto v = jobs_for([](Slot& s) { Engine& e = *s.E;
          return RecJob{s.T, e.gi.data(), e.gb.data(), e.erb_gru.h.data()}; });
        joint_rec(pool, L[0]->E->erb_gru.layers[0], v, hbuf);
        auto w = jobs_for([](Slot& s) { Engine& e = *s.E;
          return RecJob{s.T, e.gi2.data(), e.gb2.data(), e.df_gru.h.data()}; });
        joint_rec(pool, L[0]->E->df_gru.layers[0], w, hbuf);
      }
      pool.for_n(2 * nL, [&](int i) {
        Engine& e = *L[i / 2]->E; const int T = L[i / 2]->T;
        if (i % 2) e.df_gru.layers[1].in_proj(T, e.gb2.data(), e.gi2.data());
        else e.erb_gru.layers[1].in_proj(T, e.gb.data(), e.gi.data());
      });
      {
        auto v = jobs_for([](Slot& s) { Engine& e = *s.E;
          return RecJob{s.T, e.gi.data(), e.ga.data(), e.erb_gru.h.data() + HID}; });
        joint_rec(pool, L[0]->E->erb_gru.layers[1], v, hbuf);
        auto w = jobs_for([](Slot& s) { Engine& e = *s.E;
          return RecJob{s.T, e.gi2.data(), e.ga2.data(), e.df_gru.h.data() + HID}; });
        joint_rec(pool, L[0]->E->df_gru.layers[1], w, hbuf);
      }
      pool.for_n(2 * nL, [&](int i) {
        Engine& e = *L[i / 2]->E; const int T = L[i / 2]->T;
        if (i % 2) {
          std::memcpy(e.cg.data(), e.ga2.data(), sizeof(float) * T * HID);
          e.phase_df_rest(T);
        } else {
          e.erb_gru.lin_out.fwd(T, e.ga.data(), HID, e.de.data(), 512);
          relu(e.de.data(), (size_t)T * 512);
          e.phase_erb_convs(T);
        }
      });
    }
    // Apply + synthesis + write (+ finalize finished files), per slot.
    pool.for_n((int)act.size(), [&](int i) {
      Slot& sl = *act[i];
      if (sl.T > 0) {
        sl.E->phase_apply(sl.T, sl.spec.data(), sl.enh.data());
        for (int t = 0; t < sl.T; t++)
          sl.S->synthesis(sl.enh.data() + (size_t)t * NF * 2, sl.outf.data() + (size_t)t * HOP);
        size_t n = (size_t)sl.T * HOP, off = 0;
        if (sl.to_drop > 0) { off = std::min<size_t>(n, sl.to_drop); sl.to_drop -= off; }
        for (size_t k = off; k < n; k++) {
          float v = std::trunc(sl.outf[k] * 32767.f);
          v = std::min(32767.f, std::max(-32768.f, v));
          sl.outq[k - off] = (int16_t)v;
        }
        std::fwrite(sl.outq.data(), 2, n - off, sl.eout);
        const size_t rest = sl.have - n;
        std::memmove(sl.inbuf.data(), sl.inbuf.data() + n, rest * 2);
        sl.have = rest;
      }
      if (sl.eof) finalize(sl);
    });
  }
  return failed;
}

}  // namespace

// UNDEAFEN3_NO_MAIN: build the engine as a library (wasm/ includes this file
// and adds its own C API instead of the stdin/stdout CLI).
#ifndef UNDEAFEN3_NO_MAIN
int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: undeafen3 WEIGHTS.bin [--block 64] [--threads 1|2|3] [--atten-db 100] < s16le > s16le\n"
                 "       undeafen3 WEIGHTS.bin --factory JOBS.tsv [--streams 8] [--threads 1|2] [--out-rate 24000]\n"
                 "Defaults: single-file --threads 3 (best pipelined mode);\n"
                 "          factory --streams 8 --threads 2 (best batch mode).\n");
    return 2;
  }
  // Default block: 64 hops (0.64 s), small enough for cache-friendly scratch.
  // Defaults are the fastest measured configurations: single-file uses the
  // 3-thread pipeline; factory mode uses 8 streams x 2 threads sharing one
  // weight copy. Any of them can be overridden on the command line.
  int block = 64, threads = 0, streams = 0, out_rate = 24000, pool = 0;
  bool lockstep = false;
  float atten = 100.f;
  const char* factory = nullptr;
  for (int i = 2; i < argc; i++) {
    if (!std::strcmp(argv[i], "--block") && i + 1 < argc) block = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--atten-db") && i + 1 < argc) atten = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--factory") && i + 1 < argc) factory = argv[++i];
    else if (!std::strcmp(argv[i], "--streams") && i + 1 < argc) streams = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--out-rate") && i + 1 < argc) out_rate = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--lockstep")) lockstep = true;
    else if (!std::strcmp(argv[i], "--pool") && i + 1 < argc) pool = std::atoi(argv[++i]);
  }
  if (threads == 0) threads = factory ? 2 : 3;
  if (streams == 0) streams = 8;
  if (factory && lockstep)
    return run_lockstep(argv[1], factory, std::max(1, streams), block, atten,
                        pool > 0 ? pool : std::max(1, streams), out_rate) ? 1 : 0;
  if (factory) return run_factory(argv[1], factory, std::max(1, streams), block, atten, threads, out_rate) ? 1 : 0;
  auto t0 = std::chrono::steady_clock::now();
  Weights W;
  W.load(argv[1]);
  StreamStats st;
  if (threads >= 3) {
    // Pipelined: 2 engines (decoder helper each) + 1 encoder stage thread.
    Engine E0, E1;
    E0.init(W, block, atten, 2);
    E1.init(W, block, atten, 2);
    E1.share_weights(E0);
    W.t.clear();
    Engine* E[2] = {&E0, &E1};
    st = run_stream_pipe(E, block, stdin, stdout);
  } else {
    Engine E;
    E.init(W, block, atten, threads);
    W.t.clear();
    st = run_stream(E, block, stdin, stdout);
  }
  const double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "STAGES samples=%zu model_dsp=%.2f total=%.2f x=%.1f\n", st.samples, st.model_s, tot,
               st.samples / 48000.0 / std::max(tot, 1e-9));
  if (g_prof_on)
    for (int i = 0; i < 21; i++) std::fprintf(stderr, "PROF %-9s %.3f s\n", g_prof_name[i], g_prof[i]);
  return 0;
}
#endif  // UNDEAFEN3_NO_MAIN
