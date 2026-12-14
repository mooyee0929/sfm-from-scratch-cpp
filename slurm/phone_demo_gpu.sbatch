#!/bin/bash
#SBATCH --job-name=sfm-phone-gpu
#SBATCH --partition=gpu
#SBATCH --account=cse584f26_class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/%x-%j.log
# Phone demo, GPU part (after slurm/phone_demo.sbatch): π³ poses, the hybrid (π³ init + our
# global BA on the fast pipeline's features), agreement of all pipelines, and the undistorted
# COLMAP scene of the chosen model for 3DGS.
#   PHONE_WORK=/path/to/work sbatch slurm/phone_demo_gpu.sbatch [images]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cmake/3.26.3 eigen/3.4.0 python/3.12.1 cuda
source ~/venvs/cv/bin/activate
export HF_HOME=/scratch/cse584f26_class_root/cse584f26_class/$USER/hf_cache
IMAGES=${1:-data/phone/scene1_1600}
W=${PHONE_WORK:-/scratch/cse584f26_class_root/cse584f26_class/$USER/phone_demo/work}
[ -f "$W/ours_fast_merged/features.bin" ] || { echo "run slurm/phone_demo.sbatch first"; exit 1; }
B=/tmp/sfm-build-$SLURM_JOB_ID
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DSFM_BUILD_TESTS=OFF -DSFM_BUILD_PYTHON=OFF > /dev/null
cmake --build "$B" -j8 --target sfm_cli > /dev/null
trap 'rm -rf "$B"' EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python scripts/feedforward_poses.py --images "$IMAGES" --out "$W/pi3_poses"
# Hybrid, as config hybrid_final: the fast pipeline's features, π³ init, 3 threshold rounds of
# 15 iterations, one final round, Cauchy loss; once as merged and once with the shared-intrinsics
# options of slurm/phone_demo.sbatch.
HYB="--opt hybrid_rounds=3 --opt hybrid_round_iterations=15 --opt final_refinements=1 --opt ba_cauchy=1"
SHARED="--opt mean_distortion=1 --opt final_shared_ba=1"
for name in hybrid_merged hybrid; do
  extra=""
  [ "$name" = hybrid ] && extra=$SHARED
  rm -rf "$W/$name"
  t0=$(date +%s.%N)
  "$B/sfm" map "$W/ours_fast_merged/features.bin" -o "$W/$name" --init-poses "$W/pi3_poses" \
    --refine-intrinsics --threads 8 $HYB $extra 2>&1 | tail -n 8
  t1=$(date +%s.%N)
  python scripts/phone_demo.py stamp "$W/$name/stats.json" "$t0" "$t1" \
    --frontend "$W/ours_fast_merged/stats.json" --pi3 "$W/pi3_poses/pi3_stats.json"
done
python scripts/phone_demo.py compare --model ours_fast_merged="$W/ours_fast_merged" \
  --model ours_fast="$W/ours_fast" --model hybrid_merged="$W/hybrid_merged" --model hybrid="$W/hybrid" \
  --model pi3_raw="$W/pi3_poses" --model colmap="$W/colmap/model" --ref colmap --out "$W/compare.json"

# 3DGS input: of ours_fast and hybrid, the one with more registered images, then the lower mean
# reprojection error (override: PHONE_MODEL=<name>).
choice=${PHONE_MODEL:-$(python scripts/phone_demo.py choose "$W/compare.json" ours_fast hybrid)}
echo "3DGS scene from: $choice"
python scripts/phone_demo.py undistort "$W/$choice" "$IMAGES" "$W/gs_scene"
echo "$choice" > "$W/gs_scene/SOURCE"
echo "ALL DONE"
