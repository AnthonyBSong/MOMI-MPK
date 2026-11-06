#!/bin/bash
# Download the BurstGPT trace (release v2.0, successful requests only) into data/burstgpt/raw/ (gitignored).
# Usage: download_burstgpt.sh [--all]   default: file 1 (first two months, 51 MB); --all adds files 2 and 3
# (the next two months and another 110 days, 359 MB more). Idempotent. Requires: curl, internet access.
# Source: github.com/HPMLL/BurstGPT (CC-BY-4.0); paper: BurstGPT, KDD 2025.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW="$ROOT/data/burstgpt/raw"
FILES=("BurstGPT_without_fails_1.csv 51429517")
[[ "${1:-}" == "--all" ]] && FILES+=("BurstGPT_without_fails_2.csv 142376815" "BurstGPT_without_fails_3.csv 217312026")
mkdir -p "$RAW"
for entry in "${FILES[@]}"; do
  read -r FILE SIZE <<< "$entry"
  if [[ -f "$RAW/$FILE" && $(stat -c %s "$RAW/$FILE") -eq $SIZE ]]; then
    echo "present: $RAW/$FILE"; continue
  fi
  curl -sSfL -o "$RAW/$FILE.part" "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/$FILE"
  [[ $(stat -c %s "$RAW/$FILE.part") -eq $SIZE ]] || { echo "unexpected size: $FILE"; exit 1; }
  mv "$RAW/$FILE.part" "$RAW/$FILE"
  echo "downloaded: $RAW/$FILE"
done
