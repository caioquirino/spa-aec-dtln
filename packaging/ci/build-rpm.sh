#!/usr/bin/env bash
# usage: build-rpm.sh <source-tarball> <models-tarball> <outdir> <label>
# Builds the binary .rpm with rpmbuild in a Fedora-like environment with build deps installed.
set -euo pipefail
tarball=$(readlink -f "$1"); models=$(readlink -f "$2"); out=$(readlink -f "$3"); label=$4
here=$(cd "$(dirname "$0")" && pwd)
ver=$("$here/version.sh")
top=$(mktemp -d)
mkdir -p "$top"/{SOURCES,SPECS,BUILD,RPMS,SRPMS}
cp "$tarball" "$top/SOURCES/spa-aec-dtln-$ver.tar.gz"
cp "$models" "$top/SOURCES/spa-aec-dtln-models-$ver.tar.gz"
tar -xzOf "$tarball" "spa-aec-dtln-$ver/packaging/rpm/spa-aec-dtln.spec" > "$top/SPECS/spa-aec-dtln.spec"
rpmbuild -bb --define "_topdir $top" "$top/SPECS/spa-aec-dtln.spec"
mkdir -p "$out"
for f in "$top"/RPMS/*/spa-aec-dtln-[0-9]*.rpm; do
  b=$(basename "$f" .rpm)
  cp "$f" "$out/${b}.${label}.rpm"
done
