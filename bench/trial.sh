#!/usr/bin/env bash
# Double-talk trial. Plays far.wav through the real loudspeakers and records the real microphone;
# near.wav is injected electrically into the mic path 9 s after the caller starts. THE ROOM MUST BE SILENT.
#
# usage: ENGINE=dtln|webrtc|none [AEC_ARGS='{ dtln.model = 512 }'] trial.sh NAME STIM_DIR OUT_DIR
#   MIC / SPK         PipeWire node names of the real microphone / loudspeaker sink (required)
#   ENGINE=none       control run: nothing is played, 10 s of the mic is recorded (NAME.raw.wav)
#   HOST_LOG          optional path; the module host runs with PIPEWIRE_DEBUG=3 and logs there
#   HOST_PID_FILE     optional path; the pid of the module host is written there (for CPU sampling)
# Outputs OUT_DIR/NAME.raw.wav (mic + injected near) and OUT_DIR/NAME.aec.wav (echo-cancelled).
set -u
name="${1:?name}"; stim="${2:?stimuli dir}"; out="${3:?out dir}"; mkdir -p "$out"
: "${MIC:?set MIC}" "${SPK:?set SPK}"
engine="${ENGINE:-dtln}"; args="${AEC_ARGS:-}"
pids=(); mods=(); host=
cleanup() {
  for p in "${pids[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  [ -n "$host" ] && kill "$host" 2>/dev/null
  for m in "${mods[@]:-}"; do [ -n "$m" ] && pactl unload-module "$m" 2>/dev/null; done
  wait 2>/dev/null
}
trap cleanup EXIT INT TERM

mods+=("$(pactl load-module module-null-sink sink_name=bench-mixbus channels=1 channel_map=mono rate=48000)")
mods+=("$(pactl load-module module-loopback source="$MIC" sink=bench-mixbus latency_msec=20)")
rec() { pw-record -P '{ stream.capture.sink=true }' --target "$1" "$2" & pids+=($!); }
if [ "$engine" = none ]; then   # quiet-room control, recorded through the same mic -> mixbus path
  sleep 2; rec bench-mixbus "$out/$name.raw.wav"; sleep 11; echo "recorded control $name"; exit 0
fi
case "$engine" in
  dtln)   lib=aec/libspa-aec-dtln ;;
  webrtc) lib=aec/libspa-aec-webrtc ;;
  *) echo "unknown ENGINE=$engine"; exit 1 ;;
esac

# The echo-cancel module is hosted by a long-lived pw-cli (modules die with their pw-cli).
cfg="{ library.name = $lib
  node.latency = 1024/48000
  source.props = { node.name = bench-source node.description = \"bench source\" }
  sink.props   = { node.name = bench-sink   node.description = \"bench sink\" }
  capture.props  = { node.name = bench-capture  node.target = bench-mixbus stream.capture.sink = true stream.dont-remix = true }
  playback.props = { node.name = bench-playback node.target = \"$SPK\" }"
[ -n "$args" ] && cfg="$cfg
  aec.args = $args"
cfg="$cfg }"
logto="${HOST_LOG:-/dev/null}"
( echo "load-module libpipewire-module-echo-cancel $(echo "$cfg" | tr '\n' ' ')"; sleep 60; echo quit ) \
  | PIPEWIRE_DEBUG=3 pw-cli >"$logto" 2>&1 &
host=$!
sleep 3
hostpid="$(pgrep -P "$host" -x pw-cli | head -1)"
[ -z "$hostpid" ] && hostpid="$(pgrep -n -x pw-cli)"
[ -n "${HOST_PID_FILE:-}" ] && echo "$hostpid" > "$HOST_PID_FILE"
pactl list short sources | grep -q '^[0-9]*.bench-source' || { echo "bench-source did not appear"; exit 1; }

rec bench-mixbus "$out/$name.raw.wav"
pw-record --target bench-source "$out/$name.aec.wav" & pids+=($!)
sleep 3                      # recorded lead-in (no playback yet) = contamination probe
paplay --device=bench-sink "$stim/far.wav" & pf=$!
sleep 9; paplay --device=bench-mixbus "$stim/near.wav"
wait $pf; sleep 1
echo "recorded $name (engine $engine, args: $args)"
