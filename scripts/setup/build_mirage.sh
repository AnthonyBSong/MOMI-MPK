#!/bin/bash
# Build and install MPK (mirage/) into the env (idempotent; FORCE=1 rebuilds).
# Requires: cudatoolkit/12.9 (nvcc), gcc 14, cmake>=3.24 (pip build deps), Rust (setup.py
# installs rustup into ~/.cargo if missing). ~15 min on a login node, no GPU needed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
LIBS=(build/abstract_subexpr/release/libabstract_subexpr.so
      build/formal_verifier/release/libformal_verifier.so
      build/libmirage_runtime.a)
libs_built() {
  for f in "${LIBS[@]}"; do [[ -f "$MIRAGE_HOME/$f" ]] || { echo "missing $f"; return 1; }; done
}
check() {  # libs present and `import mirage` resolves to this checkout (not another clone)
  libs_built && python -c "
import mirage, os, sys
print('mirage OK', mirage.__file__)
sys.exit(not os.path.realpath(mirage.__file__).startswith(os.path.realpath(os.environ['MIRAGE_HOME'])))"
}
if [[ "${FORCE:-0}" != 1 ]] && check 2>/dev/null; then exit 0; fi
cd "$MIRAGE_HOME"
pip uninstall -y mirage-project > /dev/null 2>&1 || true
# --no-deps: keep the locked versions (mirage's deps would upgrade huggingface_hub).
if [[ "${FORCE:-0}" != 1 ]] && libs_built; then
  # Native libs already built (e.g. by another env): only build the Cython extension.
  MIRAGE_SKIP_NATIVE_BUILD=1 pip install -e . -v --no-deps
else
  rm -rf build
  # setup.py prints "Failed to build ..." for the Rust libs but keeps going; check() catches it.
  pip install -e . -v --no-deps
fi
check
