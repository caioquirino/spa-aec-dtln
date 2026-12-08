#!/usr/bin/env bash
# usage: build-arch.sh <source-tarball> <models-tarball> <outdir>
# Runs makepkg on packaging/aur/spa-aec-dtln/PKGBUILD with the sources replaced by local files
# (the real PKGBUILD downloads them from the GitHub Release). Run as a non-root user in Arch.
set -euo pipefail
tarball=$(readlink -f "$1"); models=$(readlink -f "$2"); out=$(readlink -f "$3")
here=$(cd "$(dirname "$0")" && pwd)
ver=$("$here/version.sh")
work=$(mktemp -d)
cp "$tarball" "$work/spa-aec-dtln-$ver.tar.gz"
cp "$models" "$work/spa-aec-dtln-models-$ver.tar.gz"
tar -xzOf "$tarball" "spa-aec-dtln-$ver/packaging/aur/spa-aec-dtln/PKGBUILD" > "$work/PKGBUILD"
# Swap the download URLs for the local files and skip the checksums.
sed -i -E 's#^source=.*#source=("spa-aec-dtln-$pkgver.tar.gz" "spa-aec-dtln-models-$pkgver.tar.gz")#; s#^sha256sums=.*#sha256sums=("SKIP" "SKIP")#' "$work/PKGBUILD"
(cd "$work" && makepkg -f --nodeps --noconfirm)
mkdir -p "$out"
cp "$work"/spa-aec-dtln-[0-9]*.pkg.tar.zst "$out/"
