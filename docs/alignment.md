# Alignment

An earlier design had a probe (`dtln.probe_dir`) to measure the delay between the playback
reference and the microphone offline. It was dropped: the plugin tracks that delay itself
(`dtln.delay_ms = auto`, search range up to 200 ms) and re-estimates it while running, and
`dtln.delay_ms = <ms>` pins it if you prefer a fixed value.

The converged delay on the test machine (PipeWire 1.6.12, USB microphone and speakers) was not
measured: the plugin does not log it, and the benchmark does not read it out.
