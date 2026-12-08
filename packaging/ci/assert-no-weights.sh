#!/usr/bin/env bash
# Check the model files inside packages/tarballs.
# usage: assert-no-weights.sh [--expect-models|--expect-none] <file>...
#   --expect-models (default for packages): exactly the six converted ONNX files, nothing else
#   --expect-none (source tarball): no model files at all
# Packages/tarballs that contain .onnx files must also carry NOTICE and LICENSE, a package that
# bundles libonnxruntime must carry ONNX Runtime's LICENSE and ThirdPartyNotices.txt, and the
# metadata licence must say MIT (deb/rpm/arch).
# In every mode any *.tflite / *.f32 or an unexpected *.onnx fails.
set -euo pipefail
mode=models
case "${1:-}" in --expect-models) shift ;; --expect-none) mode=none; shift ;; esac
expected=$(for s in 128 256 512; do for p in 1 2; do echo "dtln_aec_${s}_${p}.onnx"; done; done | sort)
status=0
for f in "$@"; do
  case "$f" in
    *.deb) list=$(dpkg-deb -c "$f" | awk '{print $NF}') ;;
    *.rpm) list=$(rpm -qlp "$f") ;;
    *.pkg.tar.*|*.tar.gz|*.tar.zst|*.tar.xz) list=$(bsdtar -tf "$f") ;;
    *) echo "assert-no-weights: unknown file type: $f" >&2; exit 2 ;;
  esac
  if [ -z "$list" ]; then echo "assert-no-weights: empty listing for $f" >&2; exit 2; fi
  if printf '%s\n' "$list" | grep -E '\.(tflite|f32)$' >&2; then
    echo "FAIL: $f contains .tflite/.f32 files" >&2; status=1; continue
  fi
  found=$(printf '%s\n' "$list" | grep -E '\.onnx$' || true)
  names=$(printf '%s\n' "$found" | sed '/^$/d' | xargs -r -n1 basename | sort)
  count=$(printf '%s\n' "$found" | sed '/^$/d' | wc -l)
  if [ "$mode" = none ]; then
    if [ -n "$names" ]; then echo "FAIL: $f contains onnx files: $names" >&2; status=1; else echo "ok: $f has no model files"; fi
  else
    if [ "$names" = "$expected" ] && [ "$count" = 6 ]; then
      echo "ok: $f contains exactly the six expected ONNX models and no .tflite/.f32"
      for need in NOTICE LICENSE; do
        printf '%s\n' "$list" | grep -qE "(^|/)$need\$" || { echo "FAIL: $f has .onnx files but no $need" >&2; status=1; }
      done
    else
      echo "FAIL: $f onnx files differ from the expected six: found: $(echo $names)" >&2; status=1
    fi
  fi
  if printf '%s\n' "$list" | grep -qE 'libonnxruntime\.so'; then
    for need in LICENSE ThirdPartyNotices.txt; do
      printf '%s\n' "$list" | grep -qE "/onnxruntime/$need(\.gz)?\$" || { echo "FAIL: $f bundles ONNX Runtime without its $need" >&2; status=1; }
    done
    echo "note: $f bundles ONNX Runtime"
  fi
  case "$f" in
    *.rpm) lic=$(rpm -qp --qf '%{LICENSE}' "$f") ;;
    *.deb) lic=$(dpkg-deb --fsys-tarfile "$f" | tar -xOf - ./usr/share/doc/spa-aec-dtln/copyright 2>/dev/null | grep -m1 '^License:' | sed 's/^License: *//') ;;
    *.pkg.tar.*) lic=$(bsdtar -xOf "$f" .PKGINFO | sed -n 's/^license = //p' | head -1) ;;
    *) lic=MIT ;;
  esac
  [ "$lic" = MIT ] && echo "ok: $f licence metadata: MIT" || { echo "FAIL: $f licence metadata is '$lic', expected MIT" >&2; status=1; }
done
exit $status
