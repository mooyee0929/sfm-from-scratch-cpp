#!/bin/bash
#SBATCH --job-name=z4sync
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/fsyang/pilots/z4sync/pilot/slurm/logs/%x-%j.out
# Z4-Sync pilot. STAGES (env) is a space-separated list run in order:
#   prep             matcher + classifier + decisions for all sets
#   smoke            1 set per model (TTA on), writes ff/<model>/timing.json
#   scope            pre-registered TTA-scope rule from the smoke timing
#   ff:<model>       all sets for one model, TTA scope from $OUT/tta_scope (default all)
set -euo pipefail
module load python/3.12.1 cuda >/dev/null 2>&1
source "$HOME/venvs/cv/bin/activate"
FF3D="$HOME/feedforward-3d-zoom"   # read-only: model code
export HF_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/hf_cache
export HF_HUB_OFFLINE=1
export TORCH_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/torch_hub
export PYTHONPATH="$FF3D/third_party/vggt:$FF3D/third_party/Pi3:$FF3D/third_party/vggt-omega${PYTHONPATH:+:$PYTHONPATH}"
OUT=${OUT:-/scratch/cse584f26_class_root/cse584f26_class/$USER/z4sync/run}
cd /home/fsyang/pilots/z4sync/pilot
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "job start $(date +%s) stages: ${STAGES}"
for st in ${STAGES}; do
  echo "== stage $st $(date)"
  case "$st" in
    prep) t0=$(date +%s); python scripts/run_pilot.py prep --out "$OUT"; echo $(( $(date +%s) - t0 )) > "$OUT/prep_seconds" ;;
    scope) python scripts/choose_scope.py "$OUT" "$(cat "$OUT/prep_seconds")" ;;
    smoke) for m in vggt1b pi3 vggtomega; do python scripts/run_pilot.py ff --out "$OUT" --model $m --limit 1; done ;;
    ff:*) scope=$(cat "$OUT/tta_scope" 2>/dev/null || echo all)
          python scripts/run_pilot.py ff --out "$OUT" --model "${st#ff:}" --tta-scope "$scope" ;;
  esac
done
echo "job end $(date +%s) ALL_STAGES_DONE"
