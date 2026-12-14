#!/bin/bash
#SBATCH --job-name=sfm-phone
#SBATCH --partition=standard
#SBATCH --account=cse584f26_class
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/%x-%j.log
# Phone demo, CPU part: our incremental SfM (fast config) and COLMAP 4 on the same photos,
# both uncalibrated (EXIF focal prior, intrinsics refined in BA).
#   python scripts/phone_demo.py prepare data/phone/scene1 data/phone/scene1_1600
#   PHONE_WORK=/path/to/work sbatch slurm/phone_demo.sbatch [images]
# The GPU part (π³ + hybrid) is slurm/phone_demo_gpu.sbatch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0 python/3.12.1
source ~/venvs/cv/bin/activate
IMAGES=${1:-data/phone/scene1_1600}
W=${PHONE_WORK:-/scratch/cse584f26_class_root/cse584f26_class/$USER/phone_demo/work}
mkdir -p "$W"
B=/tmp/sfm-build-$SLURM_JOB_ID
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DSFM_BUILD_TESTS=OFF -DSFM_BUILD_PYTHON=OFF > /dev/null
cmake --build "$B" -j8 --target sfm_cli > /dev/null
trap 'rm -rf "$B"' EXIT
lscpu | grep -E "Model name|^CPU\(s\)" || true
export SFM_PYTHON=$(which python)

# Ours, fast as merged: retrieval top-20 pairs + Cauchy loss + 10 local-BA iterations (README "fast").
FAST="--opt ba_cauchy=1 --opt local_ba_iterations=10"
# Shared intrinsics: every image refines its own f/k1 in BA; the camera they share gets the mean f
# and, with mean_distortion, the mean k1 (default: the last image's), then one final global BA
# with that camera held fixed. Opt-in, so the ETH3D numbers are unchanged.
SHARED="--opt mean_distortion=1 --opt final_shared_ba=1"

rm -rf "$W/ours_fast_merged" "$W/ours_fast"
t0=$(date +%s.%N)
"$B/sfm" reconstruct "$IMAGES" -o "$W/ours_fast_merged" --refine-intrinsics --threads 8 \
  --frontend-arg --matcher --frontend-arg blas \
  --frontend-arg --pair-selection --frontend-arg coarse --frontend-arg --coarse-k --frontend-arg 20 \
  $FAST 2>&1 | tail -n 30
t1=$(date +%s.%N)
python scripts/phone_demo.py stamp "$W/ours_fast_merged/stats.json" "$t0" "$t1"
# Same features, mapper with the shared-intrinsics options; its end-to-end time adds the front-end.
t0=$(date +%s.%N)
"$B/sfm" map "$W/ours_fast_merged/features.bin" -o "$W/ours_fast" --refine-intrinsics --threads 8 \
  $FAST $SHARED 2>&1 | tail -n 3
t1=$(date +%s.%N)
python scripts/phone_demo.py stamp "$W/ours_fast/stats.json" "$t0" "$t1" --frontend "$W/ours_fast_merged/stats.json"
cp "$W/ours_fast_merged/features.bin" "$W/ours_fast/features.bin"

# COLMAP 4 through pycolmap, same image size and feature cap.
python scripts/phone_demo.py colmap "$IMAGES" "$W/colmap" --threads 8
python scripts/phone_demo.py compare --model ours_fast_merged="$W/ours_fast_merged" \
  --model ours_fast="$W/ours_fast" --model colmap="$W/colmap/model" --ref colmap --out "$W/compare_cpu.json"
echo "ALL DONE"
