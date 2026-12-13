#!/bin/bash
#SBATCH --job-name=sfm-bal
#SBATCH --partition=standard
#SBATCH --account=eecs504s001w26_class
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/cv/bin/activate
python scripts/bench_bal.py
