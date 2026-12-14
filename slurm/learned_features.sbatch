#!/bin/bash
#SBATCH --job-name=sfm-aliked
#SBATCH --partition=gpu
#SBATCH --account=cse583w26_class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/%x-%j.log
# ALIKED + LightGlue features for every ETH3D scene (exhaustive pairs).
#   sbatch slurm/learned_features.sbatch [scene ...]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.1 cuda
source ~/venvs/cv/bin/activate
export TORCH_HOME=/scratch/cse584f26_class_root/cse584f26_class/fsyang/torch_hub
DATA=/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d
WORK=${SFM_WORK:-/scratch/cse584f26_class_root/cse584f26_class/fsyang/sfm_improve}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=($(ls "$DATA" | grep -v '\.'))
# LEARNED_OUT names the output dir, LEARNED_ARGS adds flags (e.g. --rotations).
OUT=${LEARNED_OUT:-aliked_lg_feats}
cd python
for s in "${scenes[@]}"; do
  mkdir -p "$WORK/$s/$OUT"
  python -m sfm_py.learned "$DATA/$s/images" -o "$WORK/$s/$OUT/features.bin" \
    --calibration "$DATA/$s/dslr_calibration_undistorted" ${LEARNED_ARGS:-}
done
