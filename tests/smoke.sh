#!/usr/bin/env bash
# Smoke test for undeafen3: tiny generated signal, wrapper, raw engine modes.
#
# Needs: built engine (UNDEAFEN3_BIN or build/undeafen3), an exported weight
# file (UNDEAFEN3_WEIGHTS or weights/undeafen3_fp32.bin), ffmpeg, ffprobe.
# Everything runs on a generated 3-second tone+noise clip in a temp directory.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
BIN="${UNDEAFEN3_BIN:-$repo_dir/build/undeafen3}"
WEIGHTS="${UNDEAFEN3_WEIGHTS:-$repo_dir/weights/undeafen3_fp32.bin}"

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok: $*"; }

command -v ffmpeg >/dev/null 2>&1 || fail "ffmpeg not found"
command -v ffprobe >/dev/null 2>&1 || fail "ffprobe not found"
[ -x "$BIN" ] || fail "engine not found: $BIN (run 'make' first)"
[ -f "$WEIGHTS" ] || fail "weights not found: $WEIGHTS (run scripts/export_weights.py first)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/undeafen3-smoke.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

# 3.0 s = 144000 samples at 48 kHz. Engine output is N-1440 = 142560 samples at
# 48 kHz, i.e. 2.97 s; resampled 2:1 to 24 kHz = 71280 samples (142560 bytes).
ffmpeg -nostdin -v error -y \
  -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=3" \
  -f lavfi -i "anoisesrc=color=white:sample_rate=48000:duration=3:amplitude=0.05:seed=7" \
  -filter_complex "[0:a][1:a]amix=inputs=2:duration=shortest:normalize=0,volume=0.4" \
  -ac 1 -ar 48000 -c:a pcm_s16le "$TMP/in.wav"
ffmpeg -nostdin -v error -y -i "$TMP/in.wav" -f s16le -ac 1 -ar 48000 "$TMP/in.s16"
[ "$(wc -c < "$TMP/in.s16" | tr -d ' ')" = "288000" ] || fail "test input is not 3.0 s"

field() {
  ffprobe -v error -select_streams a:0 -show_entries "stream=$2" -of default=nw=1:nk=1 "$1"
}
check_stream() { # file key expected
  got="$(field "$1" "$2")"
  [ "$got" = "$3" ] || fail "$(basename "$1"): $2 is '$got', expected '$3'"
}
decode_raw() { # file rate out
  ffmpeg -nostdin -v error -y -i "$1" -f s16le -ac 1 -ar "$2" "$3"
}

# 1) Wrapper: FLAC at default 24 kHz.
"$repo_dir/scripts/undeafen3.sh" --bin "$BIN" --weights "$WEIGHTS" \
  --threads 1 "$TMP/in.wav" "$TMP/out.flac" 2> "$TMP/wrap-flac.log"
check_stream "$TMP/out.flac" codec_name flac
check_stream "$TMP/out.flac" sample_rate 24000
check_stream "$TMP/out.flac" channels 1
check_stream "$TMP/out.flac" sample_fmt s16
decode_raw "$TMP/out.flac" 24000 "$TMP/out24.s16"
[ "$(wc -c < "$TMP/out24.s16" | tr -d ' ')" = "142560" ] || fail "24 kHz FLAC length mismatch"
# Output must not be digital silence.
if [ "$(LC_ALL=C tr -d '\000' < "$TMP/out24.s16" | wc -c | tr -d ' ')" = "0" ]; then
  fail "24 kHz FLAC output is all zeros"
fi
pass "wrapper -> 16-bit 24 kHz mono FLAC, 2.97 s"

# 2) Wrapper: WAV at 48 kHz, attenuation limit set.
"$repo_dir/scripts/undeafen3.sh" --bin "$BIN" --weights "$WEIGHTS" \
  --out-rate 48000 --atten-db 6 "$TMP/in.wav" "$TMP/out.wav" 2> "$TMP/wrap-wav.log"
check_stream "$TMP/out.wav" codec_name pcm_s16le
check_stream "$TMP/out.wav" sample_rate 48000
check_stream "$TMP/out.wav" channels 1
check_stream "$TMP/out.wav" sample_fmt s16
decode_raw "$TMP/out.wav" 48000 "$TMP/out48.s16"
[ "$(wc -c < "$TMP/out48.s16" | tr -d ' ')" = "285120" ] || fail "48 kHz WAV length mismatch"
pass "wrapper -> 16-bit 48 kHz mono WAV, 2.97 s"

# 3) Raw engine stdin/stdout: threads 1, 2 and 3 must be byte-identical.
for t in 1 2 3; do
  "$BIN" "$WEIGHTS" --threads "$t" < "$TMP/in.s16" > "$TMP/raw-t$t.s16" 2> "$TMP/raw-t$t.log"
done
for t in 1 2 3; do
  [ "$(wc -c < "$TMP/raw-t$t.s16" | tr -d ' ')" = "285120" ] || fail "raw --threads $t length mismatch"
  cmp -s "$TMP/raw-t1.s16" "$TMP/raw-t$t.s16" || fail "raw --threads $t differs from --threads 1"
done
pass "raw s16le 48 kHz: --threads 1/2/3 identical, N-1440 samples"

# 4) Factory mode: two jobs in one process, output matches single-file path.
printf '%s\t%s\n%s\t%s\n' \
  "$TMP/in.wav" "$TMP/factory-a.flac" \
  "$TMP/in.wav" "$TMP/factory-b.flac" > "$TMP/jobs.tsv"
"$BIN" "$WEIGHTS" --factory "$TMP/jobs.tsv" --streams 2 --threads 1 \
  --out-rate 24000 2> "$TMP/factory.log"
for f in factory-a.flac factory-b.flac; do
  [ -f "$TMP/$f" ] || fail "factory output missing: $f"
  decode_raw "$TMP/$f" 24000 "$TMP/$f.s16"
  cmp -s "$TMP/out24.s16" "$TMP/$f.s16" || fail "factory output differs from wrapper output: $f"
done
pass "factory mode: 2 jobs, matches single-file output"

echo "all smoke tests passed"
