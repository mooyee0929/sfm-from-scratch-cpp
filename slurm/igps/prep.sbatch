#!/bin/bash
#SBATCH --job-name=igps-prep
#SBATCH --partition=gpu
#SBATCH --account=cse595f26_class
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=results/igps/logs/%x-%j.log
# IGPS pilot input: π³ depth maps for the 13 ETH3D scenes (one forward pass each).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.1 cuda
source ~/venvs/cv/bin/activate
export HF_HOME=/scratch/cse584f26_class_root/cse584f26_class/fsyang/hf_cache HF_HUB_OFFLINE=1
DATA=/scratch/cse584f26_class_root/cse584f26_class/fsyang/eth3d
WORK=/scratch/cse584f26_class_root/cse584f26_class/fsyang/sfm_improve
OUT=/scratch/cse584f26_class_root/cse584f26_class/fsyang/igps_pilot
SCENES="courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/igps/prep.py pi3 --data $DATA --out $OUT --scenes $SCENES --pi3-repo /home/fsyang/sfm-from-scratch-cpp/third_party/Pi3

echo IGPS_PREP_DONE
