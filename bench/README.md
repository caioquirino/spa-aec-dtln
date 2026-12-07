# Double-talk benchmark

Reproduces the measurement that motivated the plugin, with synthetic (Piper TTS) voices so no
recordings of people are stored. Audio is generated locally and never committed
(`bench/stimuli/` and `bench/out/` are git-ignored).

**This plays audio through your real loudspeakers and records your real microphone. Keep the room
silent for the ~3 minutes the run takes.** The default level is 10 dB below the loud baseline of
the design-phase harness (caller at -31 dBFS RMS).

1. `bash bench/make_stimuli.sh` writes `bench/stimuli/far.wav` (caller) and `near.wav` (you).
2. `MIC=<mic node> SPK=<speaker sink> bash bench/run_all.sh` runs a quiet-room control, then the
   WebRTC, DTLN 512 and DTLN 256 trials, and prints the scores. Node names: `pactl list short sources|sinks`.
   `trial.sh` can also be run alone: `ENGINE=dtln AEC_ARGS='{ dtln.model = 512 }' bash bench/trial.sh NAME bench/stimuli bench/out`.
3. `python3 bench/score.py bench/stimuli bench/out/*.aec.wav` re-scores existing recordings.

What a trial does: a null sink `bench-mixbus` receives the real mic through a loopback; the
echo-cancel module under test (`library.name` `aec/libspa-aec-dtln` or `aec/libspa-aec-webrtc`) is
loaded with nodes `bench-source`/`bench-sink`, hosted by a long-lived `pw-cli` (modules die with
their `pw-cli`), reading `bench-mixbus` and playing to the real speakers. `far.wav` plays through
`bench-sink`; `near.wav` is injected into `bench-mixbus` 9 s later. Everything is unloaded on exit.
It does not touch the default sink/source or your PipeWire configuration.

Scores (`score.py`): per band (0.1-0.5, 0.5-1, 1-2, 2-4, 4-8 kHz) the median dB change of your voice
in the output vs the clean `near.wav` over frames where it is active (0 = untouched; a constant
offset shared by all bands is a path gain, see the `gain` column); `distort` = mean deviation of the
32 log bands from that gain; `leak` = level in your pauses minus level in your speech; `echo cut` =
raw minus output level in caller-only segments before / after your speech.

Contamination check: `score.py --control` compares the RMS of each recording's pre-playback lead-in
with the quiet-room control; more than 6 dB above it is flagged and `run_all.sh` re-runs the trial once.
