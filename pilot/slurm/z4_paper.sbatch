#!/bin/bash
#SBATCH --job-name=z4-paper
#SBATCH --account=cse584f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/fsyang/pilots/z4sync/pilot/slurm/logs/%x-%j.out
set -euo pipefail
module load python/3.12.1 cuda >/dev/null 2>&1
source "$HOME/venvs/cv/bin/activate"
FF3D="$HOME/feedforward-3d-zoom"
export HF_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/hf_cache
export HF_HUB_OFFLINE=1
export TORCH_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/torch_hub
export PYTHONPATH="$FF3D/third_party/vggt:$FF3D/third_party/Pi3:$FF3D/third_party/vggt-omega:$FF3D/third_party/da3/src${PYTHONPATH:+:$PYTHONPATH}"
RUN_R2=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run_r2
OUT24=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run_n24
cd /home/fsyang/pilots/z4sync/pilot
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/run_paper_expand.py --run-r2 "$RUN_R2" --out24 "$OUT24" --out-md results/paper_expand.md --out-json results/paper_expand.json
echo "Z4_PAPER_SB_DONE"
