#!/bin/bash
#SBATCH --job-name=sfm-eth3d
#SBATCH --partition=standard
#SBATCH --account=eecs504s001w26_class
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=results/logs/%x-%j.log
# ETH3D evaluation on CPU. Arguments go to scripts/eval_eth3d.py, e.g.
#   sbatch slurm/eval_eth3d.sbatch                      (ours + COLMAP, all scenes)
#   sbatch slurm/eval_eth3d.sbatch --uncalibrated       (ours without intrinsics)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0
source ~/venvs/cv/bin/activate
cmake --build build -j8
python scripts/eval_eth3d.py --threads 8 "$@"
