#!/usr/bin/env bash
# Download the pinned official ONNX Runtime release tarball, verify its sha256 and extract it.
# usage: fetch-ort.sh <dest-dir>   (prints nothing; the extracted tree is <dest-dir>/onnxruntime)
set -euo pipefail
ORT_VERSION=1.32.0
case "$(uname -m)" in
  x86_64)  name=onnxruntime-linux-x64-$ORT_VERSION.tgz
           sha=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;;
  aarch64) name=onnxruntime-linux-aarch64-$ORT_VERSION.tgz
           sha=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;;
  *) echo "unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac
dest=$1
mkdir -p "$dest"
curl -fsSL -o "$dest/$name" "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$name"
echo "$sha  $dest/$name" | sha256sum -c - >&2
mkdir -p "$dest/onnxruntime"
tar -xzf "$dest/$name" -C "$dest/onnxruntime" --strip-components=1
