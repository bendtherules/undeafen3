#!/usr/bin/env bash
# Process one audio file through the undeafen3 engine:
#   ffmpeg decode (mono 48 kHz s16le) | undeafen3 | ffmpeg encode (FLAC or WAV)
#
# Output resolution is chosen by the wrapping ffmpeg step from the extension:
#   .flac -> FLAC, .wav -> 16-bit PCM WAV. Other extensions are rejected.
# Temp output is written next to the destination and renamed on success.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"

BIN="${UNDEAFEN3_BIN:-$repo_dir/build/undeafen3}"
WEIGHTS="${UNDEAFEN3_WEIGHTS:-$repo_dir/weights/undeafen3_fp32.bin}"
ATTEN_DB="${ATTEN_DB:-100}"
OUT_RATE="${OUT_RATE:-24000}"
THREADS="${THREADS:-3}"
BLOCK=""
ENGINE_EXTRA=()
HAS_EXTRA=0
IN=""
OUT=""

usage() {
  cat <<'EOF'
Usage: undeafen3.sh [options] INPUT OUTPUT

Enhance one audio file. INPUT can be any format ffmpeg can decode; OUTPUT
must end in .flac or .wav.

Options:
  --bin PATH         engine binary (default: $UNDEAFEN3_BIN or build/undeafen3)
  --weights PATH     exported weight file (default: $UNDEAFEN3_WEIGHTS or
                     weights/undeafen3_fp32.bin)
  --atten-db DB      attenuation limit in dB, 0..100 (default: 100 = no limit)
  --out-rate HZ      output sample rate in Hz (default: 24000)
  --threads N        engine threads: 1, 2 or 3 (default: 3, pipelined)
  --block N          hops per block (default: 64)
  -h, --help         show this help
  --                 pass all remaining arguments verbatim to the engine

Environment: UNDEAFEN3_BIN, UNDEAFEN3_WEIGHTS, ATTEN_DB, OUT_RATE, THREADS, ENGINE_CPUS
  ENGINE_CPUS (Linux, optional): comma-separated CPU list for `taskset -c`
  around the engine process only.

Examples:
  scripts/undeafen3.sh noisy.m4a clean.flac
  scripts/undeafen3.sh --out-rate 48000 --atten-db 12 noisy.wav clean.wav
  ENGINE_CPUS=2,3,4,5 scripts/undeafen3.sh noisy.m4a clean.flac   # Linux: pin to one CCD
EOF
}

die() {
  echo "undeafen3.sh: $*" >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --bin) [ $# -ge 2 ] || die "--bin needs a value"; BIN="$2"; shift 2 ;;
    --weights) [ $# -ge 2 ] || die "--weights needs a value"; WEIGHTS="$2"; shift 2 ;;
    --atten-db) [ $# -ge 2 ] || die "--atten-db needs a value"; ATTEN_DB="$2"; shift 2 ;;
    --out-rate) [ $# -ge 2 ] || die "--out-rate needs a value"; OUT_RATE="$2"; shift 2 ;;
    --threads) [ $# -ge 2 ] || die "--threads needs a value"; THREADS="$2"; shift 2 ;;
    --block) [ $# -ge 2 ] || die "--block needs a value"; BLOCK="$2"; shift 2 ;;
    --) shift; if [ $# -gt 0 ]; then ENGINE_EXTRA+=("$@"); HAS_EXTRA=1; fi; break ;;
    -*) die "unknown option: $1 (try --help)" ;;
    *)
      if [ -z "$IN" ]; then IN="$1"
      elif [ -z "$OUT" ]; then OUT="$1"
      else die "unexpected extra argument: $1"
      fi
      shift ;;
  esac
done

[ -n "$IN" ] && [ -n "$OUT" ] || { usage >&2; exit 2; }
[ -x "$BIN" ] || die "engine binary not found or not executable: $BIN (run 'make' or pass --bin)"
[ -f "$WEIGHTS" ] || die "weights not found: $WEIGHTS (run scripts/export_weights.py or pass --weights)"
[ -f "$IN" ] || die "input file not found: $IN"
command -v ffmpeg >/dev/null 2>&1 || die "ffmpeg not found on PATH"

case "$ATTEN_DB" in ''|*[!0-9.]*) die "--atten-db must be a number" ;; esac
case "$OUT_RATE" in ''|*[!0-9]*) die "--out-rate must be an integer" ;; esac

ext="$(printf '%s' "${OUT##*.}" | tr '[:upper:]' '[:lower:]')"
case "$ext" in
  flac|wav) ;;
  *) die "output must end in .flac or .wav: $OUT" ;;
esac

out_dir="$(dirname -- "$OUT")"
out_base="$(basename -- "$OUT")"
out_stem="${out_base%.*}"
tmp="$out_dir/${out_stem}.tmp.$$.$ext"
cleanup() { rm -f -- "$tmp"; }
trap cleanup EXIT

engine=("$BIN" "$WEIGHTS" --atten-db "$ATTEN_DB")
engine+=(--threads "$THREADS")
[ -n "$BLOCK" ] && engine+=(--block "$BLOCK")
if [ "$HAS_EXTRA" -eq 1 ]; then engine+=("${ENGINE_EXTRA[@]}"); fi

if [ -n "${ENGINE_CPUS:-}" ]; then
  command -v taskset >/dev/null 2>&1 || die "ENGINE_CPUS set but taskset not found"
  engine=(taskset -c "$ENGINE_CPUS" "${engine[@]}")
fi

if [ "$ext" = "flac" ]; then
  enc_args=(-c:a flac)
else
  enc_args=(-c:a pcm_s16le)
fi

ffmpeg -nostdin -v error -i "$IN" -vn -ac 1 -ar 48000 -f s16le - |
  "${engine[@]}" |
  ffmpeg -nostdin -v error -y -f s16le -ar 48000 -ac 1 -i - -ar "$OUT_RATE" "${enc_args[@]}" "$tmp"

mv -- "$tmp" "$OUT"
trap - EXIT
