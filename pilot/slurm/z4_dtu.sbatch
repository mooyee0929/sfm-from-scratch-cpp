#!/bin/bash
#SBATCH --job-name=z4sync-dtu
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/fsyang/pilots/z4sync/pilot/slurm/logs/%x-%j.out
# DTU roll check (PILOT.md section 9): DTU sets + classifier/graph methods, VGGT-Omega forwards with ffroll, score.
set -euo pipefail
module load python/3.12.1 cuda >/dev/null 2>&1
source "$HOME/venvs/cv/bin/activate"
FF3D="$HOME/feedforward-3d-zoom"
export HF_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/hf_cache
export HF_HUB_OFFLINE=1
export TORCH_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/torch_hub
RUN_R2=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run_r2
RUN3=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run_r3
cd /home/fsyang/pilots/z4sync/pilot
RUND=/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run_dtu
python -m pytest -q tests/test_baselines.py tests/test_sync_joint.py -p no:cacheprovider
python scripts/run_r3.py prep_dtu --in-r2 "$RUN_R2" --out "$RUND"
export PYTHONPATH="$FF3D/third_party/vggt:$FF3D/third_party/Pi3:$FF3D/third_party/vggt-omega:$FF3D/third_party/da3/src"
python scripts/run_r3.py ff --in-r2 "$RUN_R2" --out "$RUND" --model vggtomega
python scripts/eval_dtu_roll.py --out "$RUND"
echo Z4SYNC_DTU_DONE
