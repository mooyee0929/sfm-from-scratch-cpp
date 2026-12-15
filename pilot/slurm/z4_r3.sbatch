#!/bin/bash
#SBATCH --job-name=z4sync-r3
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/home/fsyang/pilots/z4sync/pilot/slurm/logs/%x-%j.out
# Round 3 (PILOT.md section 7): prior-work baselines + held-out Tanks and Temples, 4 models.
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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q tests/test_baselines.py tests/test_sync_joint.py -p no:cacheprovider
python scripts/run_r3.py prep --in-r2 "$RUN_R2" --out "$RUN3"
PYTHONPATH="$FF3D/third_party/g3t" python scripts/run_g3t.py --out "$RUN3"
export PYTHONPATH="$FF3D/third_party/vggt:$FF3D/third_party/Pi3:$FF3D/third_party/vggt-omega:$FF3D/third_party/da3/src"
for m in vggt1b pi3 vggtomega da3large; do
  python scripts/run_r3.py ff --in-r2 "$RUN_R2" --out "$RUN3" --model "$m"
done
python scripts/evaluate_r3.py --out "$RUN3" --json results/summary_r3.json --md results/tables_r3.md
echo Z4SYNC_R3_DONE
