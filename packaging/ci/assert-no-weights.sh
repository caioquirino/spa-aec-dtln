#!/usr/bin/env bash
# Check the model files inside packages/tarballs.
# usage: assert-no-weights.sh [--expect-models|--expect-none] <file>...
#   --expect-models (default): exactly the six converted ONNX files, each non-empty and under
#                    usr/share/spa-aec-dtln/models/ (or models/ in the models tarball), plus
#                    NOTICE and LICENSE in the same package
#   --expect-none (source tarball): no model files at all
# Always: any *.tflite / *.f32 fails. A package bundling libonnxruntime must carry ONNX Runtime's
# LICENSE and ThirdPartyNotices.txt. The licence metadata of deb/rpm/arch must say MIT.
set -euo pipefail
mode=models
case "${1:-}" in --expect-models) shift ;; --expect-none) mode=none; shift ;; esac
[ $# -gt 0 ] || { echo "assert-no-weights: no files given" >&2; exit 2; }
expected=$(for s in 128 256 512; do for p in 1 2; do echo "dtln_aec_${s}_${p}.onnx"; done; done | sort)
status=0
fail() { echo "FAIL: $*" >&2; status=1; }
for f in "$@"; do
  [ -s "$f" ] || { echo "assert-no-weights: missing or empty file: $f" >&2; exit 2; }
  # normalised listing: "<size> <path>" per entry
  case "$f" in
    *.deb) list=$(dpkg-deb -c "$f" | awk '{print $3, $NF}') ;;
    *.rpm) list=$(rpm -qp --qf '[%{FILESIZES} %{FILENAMES}\n]' "$f") ;;
    *.pkg.tar.*|*.tar.gz|*.tar.zst|*.tar.xz) list=$(bsdtar -tvf "$f" | awk '{print $5, $NF}') ;;
    *) echo "assert-no-weights: unknown file type: $f" >&2; exit 2 ;;
  esac
  [ -n "$list" ] || { echo "assert-no-weights: empty listing for $f" >&2; exit 2; }
  if grep -E '\.(tflite|f32)$' <<<"$list" >&2; then fail "$f contains .tflite/.f32 files"; continue; fi
  onnx=$(grep -E '\.onnx$' <<<"$list" || true)
  names=$(awk 'NF{n=split($2,a,"/"); print a[n]}' <<<"$onnx" | sort)
  if [ "$mode" = none ]; then
    [ -z "$names" ] && echo "ok: $f has no model files" || fail "$f contains onnx files: $(echo $names)"
  else
    [ "$names" = "$expected" ] || fail "$f onnx files differ from the expected six: found: $(echo $names)"
    while read -r size path; do
      [ -n "$path" ] || continue
      [ "$size" -gt 0 ] || fail "$f: empty model file $path"
      case "$path" in
        ./usr/share/spa-aec-dtln/models/*|/usr/share/spa-aec-dtln/models/*|usr/share/spa-aec-dtln/models/*|models/*) ;;
        *) fail "$f: model file in unexpected location $path" ;;
      esac
    done <<<"$onnx"
    for need in NOTICE LICENSE; do
      grep -qE "[ /]$need\$" <<<"$list" || fail "$f has .onnx files but no $need"
    done
    [ "$status" = 0 ] && echo "ok: $f contains exactly the six expected ONNX models, NOTICE and LICENSE, no .tflite/.f32"
  fi
  if grep -qE 'libonnxruntime\.so' <<<"$list"; then
    for need in LICENSE ThirdPartyNotices.txt; do
      grep -qE "/onnxruntime/$need(\.gz)?\$" <<<"$list" || fail "$f bundles ONNX Runtime without its $need"
    done
    echo "note: $f bundles ONNX Runtime"
  fi
  case "$f" in
    *.rpm) lic=$(rpm -qp --qf '%{LICENSE}' "$f") ;;
    *.deb) lic=$(dpkg-deb --fsys-tarfile "$f" | tar -xOf - ./usr/share/doc/spa-aec-dtln/copyright 2>/dev/null | grep -m1 '^License:' | sed 's/^License: *//') ;;
    *.pkg.tar.*) lic=$(bsdtar -xOf "$f" .PKGINFO | sed -n 's/^license = //p' | head -1) ;;
    *) lic=MIT ;;
  esac
  if [ "$lic" = MIT ]; then echo "ok: $f licence metadata: MIT"; else fail "$f licence metadata is '$lic', expected MIT"; fi
done
exit $status
