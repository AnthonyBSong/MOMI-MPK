#!/bin/bash
#SBATCH -A m4999
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH -t 02:00:00
#SBATCH -J kv-repeat
#SBATCH -o kv-repeat-%j.out

set -euo pipefail

cd /pscratch/sd/s/scs338/Limo-sophie

bash scripts/experiments/repeat_kv_experiments.sh