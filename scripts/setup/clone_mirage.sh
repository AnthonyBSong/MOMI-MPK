#!/bin/bash
# Clone the team MPK fork into $LIMO_ROOT/mirage at the commit pinned in pins.env (idempotent).
# Requires: git, internet access. mirage/ is gitignored; change MPK only via commits on the fork.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
source "$LIMO_ROOT/scripts/setup/pins.env"
if [[ ! -d "$MIRAGE_HOME/.git" ]]; then
  git clone --branch "$MIRAGE_BRANCH" "$MIRAGE_FORK_URL" "$MIRAGE_HOME"
fi
cd "$MIRAGE_HOME"
if [[ "$(git rev-parse HEAD)" != "$MIRAGE_COMMIT" ]]; then
  git fetch origin "$MIRAGE_BRANCH"
  git checkout --detach "$MIRAGE_COMMIT"
fi
git submodule update --init --recursive
if [[ -n "$(git status --porcelain --ignore-submodules)" ]]; then
  echo "WARNING: uncommitted changes in mirage/ (they are lost on re-clone):"; git status --short
fi
echo "mirage at $(git rev-parse --short HEAD)"
