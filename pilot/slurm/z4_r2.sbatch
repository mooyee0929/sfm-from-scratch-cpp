#!/bin/bash
#SBATCH --job-name=z4sync-r2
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
export PYTHONPATH="$FF3D/third_party/vggt:$FF3D/third_party/Pi3:$FF3D/third_party/vggt-omega${PYTHONPATH:+:$PYTHONPATH}"
IN_RUN=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run
OUT_R2=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run_r2
cd /home/fsyang/pilots/z4sync/pilot
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q tests/test_sync_joint.py -p no:cacheprovider
python scripts/run_r2.py --in-run "$IN_RUN" --out "$OUT_R2"
python scripts/evaluate_r2.py --out "$OUT_R2" --json results/summary_r2.json --md results/tables_r2.md
echo Z4SYNC_R2_DONE
