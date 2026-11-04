#!/bin/bash
# Download the models listed in a config into $HF_HOME (idempotent).
# Usage: download_models.sh [configs/models/qwen3_dense.json]. Requires internet access.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
CONFIG="${1:-$LIMO_ROOT/configs/models/qwen3_dense.json}"
for m in $(python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['models']))" "$CONFIG"); do
  hf download "$m" --exclude "*.pth" > /dev/null
  echo "cached $m"
done
