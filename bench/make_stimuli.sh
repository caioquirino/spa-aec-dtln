#!/usr/bin/env bash
# Generates synthetic near-end ("you") and far-end ("caller") speech with Piper TTS.
# Requires piper-tts, ffmpeg, python3+numpy+scipy and a voice (Arch: piper-tts, piper-voices-en-us).
# Levels: far is set to FAR_DB (default -31 dBFS RMS, i.e. 10 dB below the design-phase "loud"
# baseline of -21 dBFS), near to NEAR_DB (default -30 dBFS RMS).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/stimuli}"; mkdir -p "$out"
far_voice="${FAR_VOICE:-/usr/share/piper-voices/en/en_US/ryan/high/en_US-ryan-high.onnx}"
near_voice="${NEAR_VOICE:-/usr/share/piper-voices/en/en_US/lessac/high/en_US-lessac-high.onnx}"
say() { echo "$3" | piper-tts -m "$1" --sentence-silence 0.3 -f "$out/$2.raw.wav" >/dev/null 2>&1
        ffmpeg -loglevel error -y -i "$out/$2.raw.wav" -ar 48000 -ac 1 "$out/$2.wav"; rm "$out/$2.raw.wav"; }
say "$far_voice"  far  "Okay, let me walk you through the numbers for the next quarter. Revenue is expected to grow by about ten percent, mostly from the new enterprise contracts. Costs will rise as we hire more engineers, and we also need to budget for cloud infrastructure and support tooling. The main risk is the delay in the partner integration, which could push some of the revenue into the following quarter. I would like to hear your thoughts before we finalise anything, so please stop me if something looks wrong."
say "$near_voice" near "Thanks for that. I have a question about the hiring plan before we commit to the budget. Can we confirm how many engineers start in the first month, and who is going to handle onboarding for them?"
python3 -I - "$out" "${FAR_DB:--31}" "${NEAR_DB:--30}" <<'PY'
import sys, wave, numpy as np
out, fdb, ndb = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
for name, db in (("far", fdb), ("near", ndb)):
    p = f"{out}/{name}.wav"; w = wave.open(p); sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768; w.close()
    x *= 10 ** (db / 20) / np.sqrt((x ** 2).mean()); x = np.clip(x, -1, 1)
    w = wave.open(p, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close()
    print(f"{name}: {len(x)/sr:.1f} s, RMS {db} dBFS")
PY
echo "stimuli in $out"
