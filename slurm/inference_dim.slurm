#!/bin/bash
#SBATCH --job-name=inference_dim
#SBATCH --account=aiv@a100
#SBATCH --constraint=a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Usage: sbatch inference_dim.slurm [/absolute/path/to/laz_folder] [extra overrides, e.g. keep=largest]
# Without arguments it runs on input_data/dim_classified.

set -eo pipefail

echo "--- Predict building outlines (per-building laz) --- Job ${SLURM_JOB_ID} on $(hostname), $(date)"

module purge
module load arch/a100
module load anaconda-py3/2024.06
conda activate p3

cd ~/work/p3-code/

INPUT_DIR=${1:-$PWD/input_data/dim_classified}
shift || true
[ -d "$INPUT_DIR" ] || { echo "ERROR: input folder not found: $INPUT_DIR"; exit 1; }

# out_path: the weights were downloaded straight into ./pretrained
srun python scripts/predict_dim.py \
    input_dir="'$INPUT_DIR'" \
    experiment.dataset.out_path=./pretrained \
    "$@"

echo "--- Finished OK: $(date) ---"
