# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `spa-aec-dtln-check-ort` and an Arch pacman hook that warn when an ONNX Runtime upgrade leaves
  the plugin unloadable.

### Changed
- Example config sets `flags = [ nofail ]` so a plugin load failure no longer stops PipeWire.
- Arch packages pin `onnxruntime` to the minor version they are built against.

## [0.1.0] - 2026-12-08

### Added
- PipeWire `audio.aec` plugin (`libspa-aec-dtln`) running DTLN-aec (128/256/512) through ONNX Runtime,
  with automatic reference-to-mic delay tracking.
- `spa-aec-dtln-install-models` helper to download (pinned commit, sha256 verified), convert and
  install the models in the user directory.
- Model lookup: `$XDG_DATA_HOME/spa-aec-dtln/models`, then the build-prefix default directory;
  `dtln.model_dir` overrides it exclusively; errors list every directory tried.
- Packages and release pipeline: `.deb` (Ubuntu 26.04, Debian 13, Ubuntu 24.04 with bundled
  ONNX Runtime), `.rpm` (Fedora), Arch `.pkg.tar.zst`, AUR recipes, source tarball, `SHA256SUMS`.
- Converted DTLN-aec ONNX models are included in the packages, with a `NOTICE` file carrying the
  upstream attribution, licence text and citation.
- Meson options `install_models` (default on) and `bundled_ort_dir`.
- Example PipeWire configuration (`docs/examples/echo-cancel.conf`).

### Notes
- The licence of the upstream pretrained weights is unconfirmed (question sent 2026-12-08, no
  reply yet); see `docs/licence-question.md`.

[0.1.0]: https://github.com/caioquirino/spa-aec-dtln/releases/tag/v0.1.0
