#!/bin/bash
#SBATCH --job-name=sfm-pi3
#SBATCH --partition=gpu
#SBATCH --account=cse583w26_class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=results/logs/%x-%j.log
# π³ poses for every ETH3D scene (hybrid pipeline input), one forward pass per scene.
#   sbatch slurm/feedforward_poses.sbatch [scene ...]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.1 cuda
source ~/venvs/cv/bin/activate
export HF_HOME=/scratch/cse584f26_class_root/cse584f26_class/fsyang/hf_cache
DATA=/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d
WORK=${SFM_WORK:-/scratch/cse584f26_class_root/cse584f26_class/fsyang/sfm_improve}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
scenes=("$@")
[ ${#scenes[@]} -eq 0 ] && scenes=($(ls "$DATA" | grep -v '\.'))
for s in "${scenes[@]}"; do
  python scripts/feedforward_poses.py --images "$DATA/$s/images" \
    --calibration "$DATA/$s/dslr_calibration_undistorted" -o "$WORK/$s/pi3_poses"
done
