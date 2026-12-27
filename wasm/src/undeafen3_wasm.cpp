// undeafen3 WebAssembly C API: a push/pull streaming wrapper around the engine
// in src/undeafen3.cpp (included below as one translation unit, without main).
//
// The JS side (wasm/lib/undeafen3.mjs) owns the lifecycle:
//   m = u3_model_create(weights_ptr, weights_len)      parse weights once
//   h = u3_create_from(m, block, atten_db, threads)    any number of sessions
//   u3_model_destroy(m)                                when no more sessions are needed
//   u3_push_s16(h, ptr, n) / u3_push_f32(h, ptr, n)   any number of times
//   u3_flush(h)                                        end of stream
//   u3_out_ptr(h), u3_out_len(h), u3_out_clear(h)      pull Int16 output
//   u3_reset(h)                                        start a new stream
//   u3_destroy(h)
//   (u3_create(weights_ptr, len, block, atten_db, threads) = private model)
// Sessions from one model share its large weights. The *_async variants plus
// u3_wait(h) run push/flush on a per-session thread (pthreads build), so a
// single JS thread can process several streams in parallel.
// Semantics are those of the CLI's single-file mode: s16 input is scaled by
// 1/32767, output is trunc(x*32767) saturated, the first 1440 samples are
// dropped and a trailing partial hop becomes zeros, so a whole stream of N
// samples yields max(N-1440, 0) output samples regardless of how the input is
// split across push calls.

#define UNDEAFEN3_NO_MAIN
#include "../../src/undeafen3.cpp"

#include <emscripten/emscripten.h>

#include <new>

// Cache-line aligned C++ allocations. Emscripten's malloc aligns to 8 bytes
// only, so the engine's std::vector<float> buffers (weights and scratch) sat
// at 8 mod 16 depending on allocation history, and a quarter of their v128
// loads split a cache line: the GRU recurrence ran 796 ms instead of 617 ms
// on the same build depending on where its weights landed. 64-byte alignment
// makes the speed independent of the allocator and of allocation order.
void* operator new(std::size_t n) {
  void* p = aligned_alloc(64, (n + 63) & ~std::size_t(63));
  if (!p) abort();
  return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { free(p); }
void operator delete[](void* p) noexcept { free(p); }
void operator delete(void* p, std::size_t) noexcept { free(p); }
void operator delete[](void* p, std::size_t) noexcept { free(p); }

namespace {

/**
 * Parsed weights shared by sessions: `proto` owns the large GRU and grouped
 * linear tensors (about 8 MB, prepacked), and every session's engines point at
 * them (Engine::share_weights), so N sessions in one module hold one copy.
 * `W` (the raw tensors, needed to build a session's small conv weights) is
 * released when the JS handle is destroyed (u3_model_destroy); sessions keep
 * the Model itself alive through a shared_ptr.
 */
struct Model {
  Weights W;
  Engine proto;  // init(W, 1 hop, ...): owns the shared tensors, never run
};

/**
 * One streaming session: engine state(s), STFT state, input staging and the
 * pending output queue.
 *
 * threads = 1: everything on the calling thread.
 * threads = 2: the engine's helper thread runs the encoder DF branch and the
 *   DF decoder (pthreads build only).
 * threads = 3: additionally pipelines blocks across two engine states like
 *   the CLI's run_stream_pipe: block b+1 is analysed and encoded on a stage
 *   thread while block b decodes, so output lags input by one block until
 *   flush. Both engines use E[0]'s helper for the DF decoder, so each role
 *   stays on one thread (caller: ERB decoder, helper: DF decoder, stage:
 *   encoder). All modes give identical output.
 * The *_async entry points run push/flush on a per-session runner thread
 * (started on first use), so one JS thread can keep several sessions busy.
 */
struct Session {
  int block = 64, threads = 1;
  std::shared_ptr<Model> model;  // shared weights (outlives the engines)
  std::unique_ptr<Engine> E[2];
  Stft SA, SS;  // analysis (encoder side) and synthesis (decoder side) state
  Worker stage;   // threads == 3 only
  Worker runner;  // async push/flush (pthreads build, started on demand)
  std::vector<float> pcm;                // [block*HOP] staged input samples
  std::vector<float> spec[2], enh, outf;  // per-slot spectra, decoder scratch
  std::vector<int16_t> out;               // pending output (pulled by JS)
  size_t have = 0;     // staged samples in pcm
  long to_drop = DELAY;
  int Tq[2] = {0, 0};  // threads == 3: frames encoded and not yet decoded per slot
  int slot = 0;        // threads == 3: slot of the next block to encode
  bool done = false;   // flush() called; push is rejected until reset()
  double model_s = 0;  // seconds spent in process (analysis..synthesis)
  int async_rc = 0;    // status of the last *_async call (read by u3_wait)

  /** An async task may still be running: finish it before members are freed. */
  ~Session() { wait(); }

  /** Run `f` now (single-threaded build) or on the runner thread; wait() joins it. */
  void async(std::function<void()> f) {
#ifdef __EMSCRIPTEN_PTHREADS__
    if (!runner.th.joinable()) runner.start(-1);
    runner.run(std::move(f));
#else
    f();
#endif
  }
  void wait() {
#ifdef __EMSCRIPTEN_PTHREADS__
    if (runner.th.joinable()) runner.wait();
#endif
  }

  /** Quantize one decoded block of T hops into `out`, dropping the delay. */
  void emit(int T) {
    {
      Prof P(8);
      int t = 0;
      for (; t + 4 <= T; t += 4) SS.synthesis4(enh.data() + (size_t)t * NF * 2, outf.data() + (size_t)t * HOP);
      for (; t < T; t++) SS.synthesis(enh.data() + (size_t)t * NF * 2, outf.data() + (size_t)t * HOP);
    }
    size_t n = (size_t)T * HOP, off = 0;
    if (to_drop > 0) { off = std::min<size_t>(n, to_drop); to_drop -= off; }
    const size_t base = out.size();
    out.resize(base + n - off);
    for (size_t i = off; i < n; i++) {
      float v = std::trunc(outf[i] * 32767.f);
      v = std::min(32767.f, std::max(-32768.f, v));
      out[base + i - off] = (int16_t)v;
    }
  }

  /** STFT-analyse the first T staged hops into spec[s] and drop them from pcm. */
  void analyse(int T, int s) {
    {
      Prof P(8);
      int t = 0;
      for (; t + 4 <= T; t += 4) SA.analysis4(pcm.data() + (size_t)t * HOP, spec[s].data() + (size_t)t * NF * 2);
      for (; t < T; t++) SA.analysis(pcm.data() + (size_t)t * HOP, spec[s].data() + (size_t)t * NF * 2);
    }
    const size_t n = (size_t)T * HOP;
    std::memmove(pcm.data(), pcm.data() + n, sizeof(float) * (have - n));
    have -= n;
  }

  /**
   * Run T staged hops through the model. threads < 3: analyse + process +
   * emit now. threads == 3: decode the previously encoded block (if any)
   * while the stage thread encodes this one; it is decoded on the next call
   * or by drain().
   */
  void run_block(int T) {
    const auto t0 = std::chrono::steady_clock::now();
    if (threads < 3) {
      analyse(T, 0);
      E[0]->process(T, spec[0].data(), enh.data());
      emit(T);
    } else {
      const int s = slot, prev = s ^ 1;
      if (Tq[prev] > 0) {
        // E[prev] holds an encoded block; hand its encoder state to E[s],
        // encode the new block on the stage thread while decoding prev here.
        E[prev]->enc_handoff(*E[s], Tq[prev]);
        analyse(T, s);
        // The encoder's DF branch stays on the stage thread: lending it the
        // idle helper of E[s] (4 busy threads) measured slower.
        stage.run([this, s, T]() { E[s]->encode_block(T, spec[s].data(), false); });
        E[prev]->decode_block(Tq[prev], spec[prev].data(), enh.data());
        emit(Tq[prev]);
        stage.wait();
        E[prev]->dec_handoff(*E[s]);
        Tq[prev] = 0;
      } else {
        analyse(T, s);
        E[s]->encode_block(T, spec[s].data(), false);
      }
      Tq[s] = T;
      slot = prev;
    }
    model_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  /** threads == 3: decode the last encoded block, if any. */
  void drain() {
    const int prev = slot ^ 1;
    if (threads < 3 || Tq[prev] == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    E[prev]->decode_block(Tq[prev], spec[prev].data(), enh.data());
    emit(Tq[prev]);
    Tq[prev] = 0;
    model_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  /** Append n samples (already scaled to [-1, 1)) produced by `get(i)`. */
  template <class Get>
  void push(size_t n, Get get) {
    const size_t cap = (size_t)block * HOP;
    for (size_t i = 0; i < n;) {
      const size_t k = std::min(n - i, cap - have);
      for (size_t j = 0; j < k; j++) pcm[have + j] = get(i + j);
      have += k;
      i += k;
      if (have == cap) run_block(block);
    }
  }

  /** End of stream: process the remaining whole hops, zero-fill the partial one. */
  void flush() {
    if (done) return;
    if (have >= (size_t)HOP) run_block((int)(have / HOP));
    drain();
    const long tail = (long)have - std::max(0L, to_drop);
    if (tail > 0) out.resize(out.size() + tail, 0);
    have = 0;
    done = true;
  }

  /** Fresh stream state (weights and scratch are kept); pending output is discarded. */
  void reset() {
    for (auto& e : E) if (e) e->reset_state();
    std::fill(SA.amem.begin(), SA.amem.end(), 0.f);  // STFT overlap state only;
    std::fill(SS.smem.begin(), SS.smem.end(), 0.f);  // buf is scratch
    have = 0;
    to_drop = DELAY;
    Tq[0] = Tq[1] = 0;
    slot = 0;
    done = false;
    model_s = 0;
    out.clear();
  }
};

}  // namespace

extern "C" {

/**
 * Parse an in-memory DFN3RT01 weight file into a shareable model handle.
 * Returns nullptr if the file cannot be parsed (bad magic, truncated). A file
 * that parses but lacks a required tensor aborts the module (the engine's
 * validation exits), which the JS wrapper reports as an error.
 * Example: m = u3_model_create(ptr, 8537148); s = u3_create_from(m, 64, 100, 1);
 */
EMSCRIPTEN_KEEPALIVE void* u3_model_create(const uint8_t* w, size_t wlen) {
  auto m = std::make_shared<Model>();
  if (!m->W.load_mem(w, wlen)) return nullptr;
  m->proto.init(m->W, 1, 100.f, 1);
  return new std::shared_ptr<Model>(std::move(m));
}

/**
 * Release a model handle. Sessions created from it keep working (they hold
 * the shared tensors); the raw parsed tensors are freed, so no new sessions
 * can be created from this handle.
 */
EMSCRIPTEN_KEEPALIVE void u3_model_destroy(void* mh) {
  auto* m = static_cast<std::shared_ptr<Model>*>(mh);
  (*m)->W.t.clear();
  delete m;
}

/**
 * Create a session that shares `mh`'s large weights (one copy per module for
 * any number of sessions). block: hops per block (>= 1; 64 recommended).
 * atten_db: as --atten-db. threads: 1, 2 or 3 (2 and 3 need the pthreads
 * build; the single-threaded build clamps to 1). Pthreads used: threads - 1,
 * plus one runner thread on the first *_async call.
 * Example: u3_create_from(m, 64, 100.f, 3)
 */
EMSCRIPTEN_KEEPALIVE void* u3_create_from(void* mh, int block, float atten_db, int threads) {
  const std::shared_ptr<Model>& m = *static_cast<std::shared_ptr<Model>*>(mh);
#ifndef __EMSCRIPTEN_PTHREADS__
  threads = 1;
#endif
  threads = std::max(1, std::min(3, threads));
  block = std::max(1, block);
  auto* s = new Session();
  s->model = m;
  s->block = block;
  s->threads = threads;
  s->E[0] = std::make_unique<Engine>();
  s->E[0]->init(m->W, block, atten_db, threads >= 2 ? 2 : 1, &m->proto);
  if (threads == 3) {
    s->E[1] = std::make_unique<Engine>();
    s->E[1]->init(m->W, block, atten_db, 1, &m->proto);
    s->E[1]->use_helper_of(*s->E[0]);
    s->stage.start(-1);
  }
  s->pcm.assign((size_t)block * HOP, 0.f);
  s->spec[0].assign((size_t)block * NF * 2, 0.f);
  s->spec[1].assign(threads == 3 ? (size_t)block * NF * 2 : 0, 0.f);
  s->enh.assign((size_t)block * NF * 2, 0.f);
  s->outf.assign((size_t)block * HOP, 0.f);
  return s;
}

/**
 * Create a session from an in-memory DFN3RT01 weight file (a private model).
 * Same as u3_model_create + u3_create_from + u3_model_destroy; returns
 * nullptr if the weight file cannot be parsed.
 * Example: u3_create(ptr, 8537148, 64, 100.f, 1)
 */
EMSCRIPTEN_KEEPALIVE void* u3_create(const uint8_t* w, size_t wlen, int block, float atten_db, int threads) {
  void* m = u3_model_create(w, wlen);
  if (!m) return nullptr;
  void* s = u3_create_from(m, block, atten_db, threads);
  u3_model_destroy(m);
  return s;
}

/** Push n int16 samples (48 kHz mono). Returns 0, or -1 after flush without reset. */
EMSCRIPTEN_KEEPALIVE int u3_push_s16(void* h, const int16_t* x, size_t n) {
  auto* s = static_cast<Session*>(h);
  if (s->done) return -1;
  s->push(n, [x](size_t i) { return x[i] / 32767.f; });  // same scaling as the CLI
  return 0;
}

/**
 * Push n float samples (48 kHz mono, full scale 1.0 = 32767/32767). Values are
 * used as-is (no clamping or 16-bit quantization), so results can differ
 * slightly from feeding the same audio as int16.
 */
EMSCRIPTEN_KEEPALIVE int u3_push_f32(void* h, const float* x, size_t n) {
  auto* s = static_cast<Session*>(h);
  if (s->done) return -1;
  s->push(n, [x](size_t i) { return x[i]; });
  return 0;
}

/**
 * Asynchronous u3_push_s16 / u3_push_f32 / u3_flush: start the work on the
 * session's runner thread and return at once (pthreads build; the
 * single-threaded build runs it before returning). `x` must stay untouched,
 * and no other call may be made on this session, until u3_wait(h) returns.
 * Push status (-1 after flush) is returned by u3_wait.
 * Example: for each session: u3_push_s16_async(h[i], buf[i], n[i]);
 *          for each session: u3_wait(h[i]), then read u3_out_ptr/u3_out_len.
 */
EMSCRIPTEN_KEEPALIVE void u3_push_s16_async(void* h, const int16_t* x, size_t n) {
  auto* s = static_cast<Session*>(h);
  s->async([s, x, n]() { s->async_rc = u3_push_s16(s, x, n); });
}
EMSCRIPTEN_KEEPALIVE void u3_push_f32_async(void* h, const float* x, size_t n) {
  auto* s = static_cast<Session*>(h);
  s->async([s, x, n]() { s->async_rc = u3_push_f32(s, x, n); });
}
EMSCRIPTEN_KEEPALIVE void u3_flush_async(void* h) {
  auto* s = static_cast<Session*>(h);
  s->async([s]() { s->flush(); s->async_rc = 0; });
}
/** 1 while the session's async call is still running, else 0 (never blocks). */
EMSCRIPTEN_KEEPALIVE int u3_busy(void* h) {
#ifdef __EMSCRIPTEN_PTHREADS__
  return static_cast<Session*>(h)->runner.abusy.load(std::memory_order_acquire) ? 1 : 0;
#else
  (void)h;
  return 0;
#endif
}

/** Wait for the session's async call; returns its status (0, or -1 for a push after flush). */
EMSCRIPTEN_KEEPALIVE int u3_wait(void* h) {
  auto* s = static_cast<Session*>(h);
  s->wait();
  return s->async_rc;
}

EMSCRIPTEN_KEEPALIVE void u3_flush(void* h) { static_cast<Session*>(h)->flush(); }
EMSCRIPTEN_KEEPALIVE void u3_reset(void* h) { static_cast<Session*>(h)->reset(); }
EMSCRIPTEN_KEEPALIVE const int16_t* u3_out_ptr(void* h) { return static_cast<Session*>(h)->out.data(); }
EMSCRIPTEN_KEEPALIVE size_t u3_out_len(void* h) { return static_cast<Session*>(h)->out.size(); }
EMSCRIPTEN_KEEPALIVE void u3_out_clear(void* h) { static_cast<Session*>(h)->out.clear(); }
EMSCRIPTEN_KEEPALIVE double u3_model_seconds(void* h) { return static_cast<Session*>(h)->model_s; }
EMSCRIPTEN_KEEPALIVE int u3_threads(void* h) { return static_cast<Session*>(h)->threads; }
EMSCRIPTEN_KEEPALIVE void u3_destroy(void* h) { delete static_cast<Session*>(h); }

/**
 * Section profiler (the native UNDEAFEN3_PROF sections; meaningful with one
 * thread). u3_prof(-1) switches it on and clears it; u3_prof(i) returns the
 * accumulated seconds of section i (0..20, names as g_prof_name), or -1 if out
 * of range. Example: u3_prof(-1); ...process...; u3_prof(15) -> 0.41 (gru_rec).
 */
EMSCRIPTEN_KEEPALIVE double u3_prof(int i) {
  if (i < 0) {
    g_prof_on = true;
    std::fill(std::begin(g_prof), std::end(g_prof), 0.0);
    return 0;
  }
  return i < 21 ? g_prof[i] : -1;
}

}  // extern "C"
