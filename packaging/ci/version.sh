#!/usr/bin/env bash
# Print the project version from meson.build.
set -euo pipefail
cd "$(dirname "$0")/../.."
sed -n "s/^  version: '\(.*\)',/\1/p" meson.build | head -n1
