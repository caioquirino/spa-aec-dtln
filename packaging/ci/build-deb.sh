#!/usr/bin/env bash
# usage: build-deb.sh <source-tarball> <outdir> <label> [bundled]
# env MODELS_TARBALL: tarball with models/*.onnx, unpacked into the source tree before building.
# Builds the .deb with dpkg-buildpackage inside a Debian/Ubuntu environment with build deps
# installed. "bundled" links a pinned official ONNX Runtime tarball instead of the system one.
set -euo pipefail
tarball=$(readlink -f "$1"); out=$(readlink -f "$2"); label=$3; variant=${4:-system}
here=$(cd "$(dirname "$0")" && pwd)
ver=$("$here/version.sh")
work=$(mktemp -d)
tar -xzf "$tarball" -C "$work"
src="$work/spa-aec-dtln-$ver"
[ -z "${MODELS_TARBALL:-}" ] || tar -xzf "$MODELS_TARBALL" -C "$src"
cp -r "$src/packaging/debian" "$src/debian"
args=(-us -uc -b)
if [ "$variant" = bundled ]; then
  "$here/fetch-ort.sh" "$work/ort"
  export SPA_AEC_DTLN_BUNDLED_ORT="$work/ort/onnxruntime"
  args+=(-d)   # libonnxruntime-dev is intentionally absent
fi
(cd "$src" && dpkg-buildpackage "${args[@]}")
mkdir -p "$out"
suffix=$label; [ "$variant" = bundled ] && suffix=$label-bundled-ort
for f in "$work"/spa-aec-dtln_*.deb; do
  b=$(basename "$f" .deb)   # spa-aec-dtln_0.1.0_amd64
  cp "$f" "$out/${b%_*}_${suffix}_${b##*_}.deb"
done
