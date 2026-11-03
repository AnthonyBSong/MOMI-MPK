#!/bin/bash
# Create the shared conda env from requirements-lock.txt (idempotent).
# Requires: Perlmutter login node, module conda, internet access. ~5 min.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if [[ -x "$LIMO_ENV/bin/python" ]] && "$LIMO_ENV/bin/python" -c "import torch, transformers, z3" 2>/dev/null; then
  echo "env exists: $LIMO_ENV"; exit 0
fi
set +u
[[ -x "$LIMO_ENV/bin/python" ]] || conda create -y -p "$LIMO_ENV" python=3.11
conda activate "$LIMO_ENV"
set -u
pip install -r "$LIMO_ROOT/scripts/setup/requirements-lock.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print('torch', torch.__version__, torch.version.cuda)"
