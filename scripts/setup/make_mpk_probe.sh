#!/bin/bash
# Build a patched copy of MPK's headers for one probe, without touching the shared mirage clone.
# Requires: Perlmutter, scripts/setup/env.sh (sourced here if MIRAGE_HOME is not set), patch. No GPU.
# Usage: bash scripts/setup/make_mpk_probe.sh <probe> [<probe> ...]   or   bash scripts/setup/make_mpk_probe.sh --all
#   <probe> is a patch in scripts/experiments/mpk_probes without the .patch suffix, e.g. output_layer_cg;
#   --all builds every patch there.
# Creates $SCRATCH/limo/mpk_probes/<probe>/ with include/ (a copy of $MIRAGE_HOME/include with the patch applied)
# and deps (a link to $MIRAGE_HOME/deps). Setting MIRAGE_ROOT to that folder makes MPK compile its kernel with
# the patched headers (mirage/kernel.py, get_key_paths); the Python package and everything else still come from
# the clone. Re-running rebuilds the folder from scratch.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCHES="$HERE/../experiments/mpk_probes"
[[ -n "${MIRAGE_HOME:-}" ]] || source "$HERE/env.sh"
PROBES=("$@")
if [[ "${1:-}" == --all ]]; then
  PROBES=()
  for f in "$PATCHES"/*.patch; do PROBES+=("$(basename "$f" .patch)"); done
fi
for probe in "${PROBES[@]}"; do
  patch_file="$PATCHES/$probe.patch"
  [ -f "$patch_file" ] || { echo "no such probe: $patch_file" >&2; exit 1; }
  dest="$SCRATCH/limo/mpk_probes/$probe"
  rm -rf "$dest"
  mkdir -p "$dest"
  cp -r "$MIRAGE_HOME/include" "$dest/include"
  ln -s "$MIRAGE_HOME/deps" "$dest/deps"
  patch -d "$dest" -p1 --quiet < "$patch_file"
  echo "$probe: MIRAGE_ROOT=$dest"
done
