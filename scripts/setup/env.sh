# Limo environment for Perlmutter. SOURCE this file, do not execute it:
#     source scripts/setup/env.sh
# Requires: Perlmutter modules conda + cudatoolkit/12.9; env created by create_env.sh.
# Sourced into the caller's shell, so it does not set -euo pipefail itself.
#
# Overridable: LIMO_SHARED (team dir), LIMO_ENV (conda env path), HF_HOME (model cache).
# The conda env is per user on Lustre $SCRATCH (`./project.sh setup` creates it, ~7 min, reusing
# the shared mirage build): importing torch from a CFS env takes ~40 s per process on compute
# nodes (measured 2026-11-02), and /global/common/software/m4999 is at quota.
# Repo, mirage build, models and results are shared on CFS.

LIMO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LIMO_ROOT
export LIMO_SHARED="${LIMO_SHARED:-/global/cfs/cdirs/m4999/team16}"
export LIMO_ENV="${LIMO_ENV:-$SCRATCH/limo/envs/mpk}"
export HF_HOME="${HF_HOME:-$LIMO_SHARED/hf_cache}"
# Baseline systems (vLLM, SGLang) pin their own torch, so each has its own env (create_baseline_envs.sh).
export LIMO_ENV_VLLM="${LIMO_ENV_VLLM:-$SCRATCH/limo/envs/vllm}"
export LIMO_ENV_SGLANG="${LIMO_ENV_SGLANG:-$SCRATCH/limo/envs/sglang}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SCRATCH/limo/inductor_cache}"
# Compile and kernel caches on $SCRATCH: on compute nodes, home and CFS do not support file locks
# (flock fails with error 524), which FlashInfer's JIT cache and others take (measured 2026-11-04).
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/limo/cache}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$SCRATCH/limo}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$SCRATCH/limo/cache/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/limo/cache/triton}"
export SGLANG_JIT_CACHE_DIR="${SGLANG_JIT_CACHE_DIR:-$XDG_CACHE_HOME/sglang/jit}"  # SGLang ignores XDG here
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-$XDG_CACHE_HOME/sglang}"
export TVM_FFI_CACHE_DIR="${TVM_FFI_CACHE_DIR:-$XDG_CACHE_HOME/tvm-ffi}"
export MIRAGE_HOME="$LIMO_ROOT/mirage"

_limo_opts=$-
set +u  # conda's activate scripts reference unset variables
module load conda cudatoolkit/12.9 >/dev/null 2>&1
# Perlmutter's `cc` wrapper (craype-accel-nvidia80) injects CUDA 13 libs into every
# link, which breaks MPK's Rust build (libcudart.so.13 not found). Use plain GNU.
module unload craype-accel-nvidia80 >/dev/null 2>&1
export CC=gcc CXX=g++ CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=gcc
export CUDA_HOME="${CUDA_HOME:-$CRAY_CUDATOOLKIT_DIR}"
export PATH="$HOME/.cargo/bin:$PATH"
if [[ -x "$LIMO_ENV/bin/python" ]]; then
  conda activate "$LIMO_ENV"
fi
[[ $_limo_opts == *u* ]] && set -u
unset _limo_opts
umask 002  # team members share the env, the mirage build and experiments/
