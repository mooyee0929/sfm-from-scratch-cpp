#!/bin/bash
#SBATCH --job-name=igps-run
#SBATCH --partition=standard
#SBATCH --account=cse595f26_class
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/igps/logs/%x-%j.log
# IGPS pilot on CPU. With PREP_RETRIEVAL=1 it first computes the coarse retrieval scores.
#   sbatch slurm/igps/run.sbatch --selectors EXH RET
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0 python/3.12.1
source ~/venvs/cv/bin/activate
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
DATA=/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d
WORK=/scratch/cse584f26_class_root/cse584f26_class/fsyang/sfm_improve
OUT=/scratch/cse584f26_class_root/cse584f26_class/fsyang/igps_pilot
SCENES=${SCENES:-"pipes meadow office terrace kicker relief relief_2 courtyard playground terrains delivery_area electro facade"}
B=/tmp/sfm-build-$SLURM_JOB_ID
trap 'rm -rf "$B"' EXIT
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DSFM_BUILD_TESTS=OFF -DSFM_BUILD_PYTHON=OFF > /dev/null
cmake --build "$B" -j8 --target sfm_cli > /dev/null
export SFM_BIN="$B/sfm"
lscpu | grep -E "Model name" || true
if [ "${PREP_RETRIEVAL:-0}" = 1 ]; then
  python scripts/igps/prep.py retrieval --data $DATA --out $OUT --features-root $WORK --scenes $SCENES --threads 8
fi
python scripts/igps/igps.py --scenes $SCENES --threads 8 "$@"
echo IGPS_RUN_DONE
