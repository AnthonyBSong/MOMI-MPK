#!/bin/bash
# Check out the mirage/ submodule (team MPK fork, branch `final-submission`) at the commit pinned by this
# repo's gitlink, plus its nested submodules (cutlass, z3, json). Idempotent.
# Requires: git, internet access. Change MPK only via commits on the fork, then
# `git add mirage` in Limo to move the pin.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LIMO_ROOT"
git submodule update --init --recursive mirage
cd "$MIRAGE_HOME"
if [[ -n "$(git status --porcelain --ignore-submodules)" ]]; then
  echo "WARNING: uncommitted changes in mirage/ (commit them on the fork's final-submission branch):"; git status --short
fi
echo "mirage at $(git rev-parse --short HEAD)"
