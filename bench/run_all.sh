#!/usr/bin/env bash
# Runs the control and the three trials, re-runs a trial once if its lead-in is contaminated,
# samples the CPU of the module host during the run and prints the scores.
# THE ROOM MUST BE SILENT for ~3 minutes. usage: MIC=... SPK=... run_all.sh [OUT_DIR]
set -u
here="$(cd "$(dirname "$0")" && pwd)"; out="${1:-$here/out}"; stim="$here/stimuli"; mkdir -p "$out"
WA='{ webrtc.high_pass_filter = true webrtc.noise_suppression = false webrtc.gain_control = false webrtc.transient_suppression = false webrtc.voice_detection = false }'
ENGINE=none bash "$here/trial.sh" control "$stim" "$out"
run() {  # name engine args
  local try
  for try in 1 2; do
    rm -f "$out/$1.pid"
    ( # CPU sampler: ticks used by the host between 10 s and 25 s after the pid appears (steady state)
      while [ ! -s "$out/$1.pid" ]; do sleep 0.2; done; pid=$(cat "$out/$1.pid"); sleep 10
      t0=$(awk '{print $14+$15}' /proc/$pid/stat); sleep 15; t1=$(awk '{print $14+$15}' /proc/$pid/stat)
      echo "$1 host CPU: $(( (t1-t0) )) ticks in 15 s = $(awk -v a=$((t1-t0)) -v h=$(getconf CLK_TCK) 'BEGIN{printf "%.1f", a/h/15*100}') % of one core" > "$out/$1.cpu"
    ) 2>/dev/null &
    ENGINE="$2" AEC_ARGS="$3" HOST_LOG="$out/$1.host.log" HOST_PID_FILE="$out/$1.pid" bash "$here/trial.sh" "$1" "$stim" "$out"
    wait
    python3 -I "$here/score.py" --control "$stim" "$out/control.raw.wav" "$out/$1.raw.wav" | tee "$out/$1.contam"
    grep -q CONTAMINATED "$out/$1.contam" || break
    echo "contaminated lead-in, re-running $1"
  done
}
run webrtc  webrtc "$WA"
run dtln512 dtln   '{ dtln.model = 512 }'
run dtln256 dtln   '{ dtln.model = 256 }'
python3 -I "$here/score.py" "$stim" "$out"/webrtc.aec.wav "$out"/dtln512.aec.wav "$out"/dtln256.aec.wav
cat "$out"/*.cpu 2>/dev/null
grep -h "closing\|spa-aec-dtln" "$out"/*.host.log | grep -iv "^\[D\]" | head -20
