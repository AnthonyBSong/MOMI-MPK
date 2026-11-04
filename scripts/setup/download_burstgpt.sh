#!/bin/bash
# Download the BurstGPT trace (release v2.0, first two months, successful requests only) into
# data/burstgpt/raw/ (gitignored). Idempotent. Requires: curl, internet access. ~51 MB.
# Source: github.com/HPMLL/BurstGPT (CC-BY-4.0); paper: BurstGPT, KDD 2025.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RAW="$ROOT/data/burstgpt/raw"
FILE=BurstGPT_without_fails_1.csv
SIZE=51429517
mkdir -p "$RAW"
if [[ -f "$RAW/$FILE" && $(stat -c %s "$RAW/$FILE") -eq $SIZE ]]; then
  echo "present: $RAW/$FILE"; exit 0
fi
curl -sSfL -o "$RAW/$FILE.part" "https://github.com/HPMLL/BurstGPT/releases/download/v2.0/$FILE"
[[ $(stat -c %s "$RAW/$FILE.part") -eq $SIZE ]] || { echo "unexpected size"; exit 1; }
mv "$RAW/$FILE.part" "$RAW/$FILE"
echo "downloaded: $RAW/$FILE"
