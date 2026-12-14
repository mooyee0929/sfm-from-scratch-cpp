#!/bin/bash
#SBATCH --job-name=igps-r2
#SBATCH --partition=standard
#SBATCH --account=cse584f26_class
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=07:00:00
#SBATCH --output=results/igps/logs/%x-%j.log
# IGPS pilot, round 2 (PILOT.md, Amendment B): primary arms first, then ablations and seed
# repeats, then the analysis. Resumable: igps.py skips entries already in results/igps/runs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0 python/3.12.1
source ~/venvs/cv/bin/activate
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
SCENES=${SCENES:-"pipes meadow office terrace kicker relief relief_2 courtyard playground terrains delivery_area electro facade"}
B=/tmp/sfm-build-$SLURM_JOB_ID
trap 'rm -rf "$B"' EXIT
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DSFM_BUILD_TESTS=OFF -DSFM_BUILD_PYTHON=OFF > /dev/null
cmake --build "$B" -j8 --target sfm_cli > /dev/null
export SFM_BIN="$B/sfm"
lscpu | grep -E "Model name" || true
git rev-parse HEAD
SFM_BIN="$B/sfm" python -m pytest -q python/tests/test_igps_round2.py python/tests/test_igps_covariance.py -p no:cacheprovider
run() { python scripts/igps/igps.py --scenes $SCENES --threads 8 "$@"; }
run --selectors IGPS2 ORACLE2 EXH2
echo IGPS_R2_PRIMARY_DONE
run --selectors IGPS2B IGPS2W IGPS2R --max-frac 0.2
run --selectors IGPS2_s1 IGPS2_s2 ORACLE2_s1 ORACLE2_s2 --max-frac 0.2
run --selectors RET_s1 RET_s2 FFO_s1 FFO_s2 EXH_s1 EXH_s2
python scripts/igps/analyze.py --round 2
echo IGPS_R2_DONE
