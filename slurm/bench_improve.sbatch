#!/bin/bash
#SBATCH --job-name=sfm-improve
#SBATCH --partition=standard
#SBATCH --account=cse584f26_class
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/%x-%j.log
# Improvement study on CPU: arguments go to scripts/bench_improve.py, e.g.
#   sbatch slurm/bench_improve.sbatch --config blas colmap
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0 python/3.12.1
source ~/venvs/cv/bin/activate
# Private build per job, so rebuilding build/ meanwhile cannot change a running benchmark.
B=/tmp/sfm-build-$SLURM_JOB_ID
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DSFM_BUILD_TESTS=OFF -DSFM_BUILD_PYTHON=OFF > /dev/null
cmake --build "$B" -j8 --target sfm_cli > /dev/null
export SFM_BIN="$B/sfm"
trap 'rm -rf "$B"' EXIT
lscpu | grep -E "Model name|^CPU\(s\)" || true
python scripts/bench_improve.py --threads 8 "$@"
