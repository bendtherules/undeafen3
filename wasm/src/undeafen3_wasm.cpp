// undeafen3 WebAssembly C API: a push/pull streaming wrapper around the engine
// in src/undeafen3.cpp (included below as one translation unit, without main).
//
// The JS side (wasm/lib/undeafen3.mjs) owns the lifecycle:
//   h = u3_create(weights_ptr, weights_len, block, atten_db, threads)
//   u3_push_s16(h, ptr, n) / u3_push_f32(h, ptr, n)   any number of times
//   u3_flush(h)                                        end of stream
//   u3_out_ptr(h), u3_out_len(h), u3_out_clear(h)      pull Int16 output
//   u3_reset(h)                                        start a new stream
//   u3_destroy(h)
// Semantics are those of the CLI's single-file mode: s16 input is scaled by
// 1/32767, output is trunc(x*32767) saturated, the first 1440 samples are
// dropped and a trailing partial hop becomes zeros, so a whole stream of N
// samples yields max(N-1440, 0) output samples regardless of how the input is
// split across push calls.

#define UNDEAFEN3_NO_MAIN
#include "../../src/undeafen3.cpp"

#include <emscripten/emscripten.h>

namespace {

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
 *   flush. All modes give identical output.
 */
struct Session {
  int block = 64, threads = 1;
  std::unique_ptr<Engine> E[2];
  Stft SA, SS;  // analysis (encoder side) and synthesis (decoder side) state
  Worker stage;  // threads == 3 only
  std::vector<float> pcm;                // [block*HOP] staged input samples
  std::vector<float> spec[2], enh, outf;  // per-slot spectra, decoder scratch
  std::vector<int16_t> out;               // pending output (pulled by JS)
  size_t have = 0;     // staged samples in pcm
  long to_drop = DELAY;
  int Tq[2] = {0, 0};  // threads == 3: frames encoded and not yet decoded per slot
  int slot = 0;        // threads == 3: slot of the next block to encode
  bool done = false;   // flush() called; push is rejected until reset()
  double model_s = 0;  // seconds spent in process (analysis..synthesis)

  /** Quantize one decoded block of T hops into `out`, dropping the delay. */
  void emit(int T) {
    for (int t = 0; t < T; t++) SS.synthesis(enh.data() + (size_t)t * NF * 2, outf.data() + (size_t)t * HOP);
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
    for (int t = 0; t < T; t++) SA.analysis(pcm.data() + (size_t)t * HOP, spec[s].data() + (size_t)t * NF * 2);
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
 * Create a session from an in-memory DFN3RT01 weight file.
 * block: hops per block (>= 1; 64 recommended). atten_db: as --atten-db.
 * threads: 1, 2 or 3 (2 and 3 need the pthreads build; the single-threaded
 * build clamps to 1). Returns nullptr if the weight file cannot be parsed.
 * A file that parses but lacks a required tensor aborts the module (the
 * engine's validation exits), which the JS wrapper reports as an error.
 * Example: u3_create(ptr, 8535532, 64, 100.f, 1)
 */
EMSCRIPTEN_KEEPALIVE void* u3_create(const uint8_t* w, size_t wlen, int block, float atten_db, int threads) {
  Weights W;
  if (!W.load_mem(w, wlen)) return nullptr;
#ifndef __EMSCRIPTEN_PTHREADS__
  threads = 1;
#endif
  threads = std::max(1, std::min(3, threads));
  block = std::max(1, block);
  auto* s = new Session();
  s->block = block;
  s->threads = threads;
  const int ethreads = threads >= 2 ? 2 : 1;
  s->E[0] = std::make_unique<Engine>();
  s->E[0]->init(W, block, atten_db, ethreads);
  if (threads == 3) {
    s->E[1] = std::make_unique<Engine>();
    s->E[1]->init(W, block, atten_db, ethreads);
    s->E[1]->share_weights(*s->E[0]);
    s->stage.start(-1);
  }
  s->pcm.assign((size_t)block * HOP, 0.f);
  s->spec[0].assign((size_t)block * NF * 2, 0.f);
  s->spec[1].assign(threads == 3 ? (size_t)block * NF * 2 : 0, 0.f);
  s->enh.assign((size_t)block * NF * 2, 0.f);
  s->outf.assign((size_t)block * HOP, 0.f);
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

EMSCRIPTEN_KEEPALIVE void u3_flush(void* h) { static_cast<Session*>(h)->flush(); }
EMSCRIPTEN_KEEPALIVE void u3_reset(void* h) { static_cast<Session*>(h)->reset(); }
EMSCRIPTEN_KEEPALIVE const int16_t* u3_out_ptr(void* h) { return static_cast<Session*>(h)->out.data(); }
EMSCRIPTEN_KEEPALIVE size_t u3_out_len(void* h) { return static_cast<Session*>(h)->out.size(); }
EMSCRIPTEN_KEEPALIVE void u3_out_clear(void* h) { static_cast<Session*>(h)->out.clear(); }
EMSCRIPTEN_KEEPALIVE double u3_model_seconds(void* h) { return static_cast<Session*>(h)->model_s; }
EMSCRIPTEN_KEEPALIVE int u3_threads(void* h) { return static_cast<Session*>(h)->threads; }
EMSCRIPTEN_KEEPALIVE void u3_destroy(void* h) { delete static_cast<Session*>(h); }

}  // extern "C"
