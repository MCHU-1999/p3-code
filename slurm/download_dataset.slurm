#!/bin/bash
#SBATCH --job-name=download_dataset
#SBATCH --partition=prepost
#SBATCH --account=aiv@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00                 # prepost maximum
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Submit from the repo root:
#   mkdir -p logs && sbatch scripts/download_dataset.slurm
# If it times out, just resubmit: completed files are skipped.

echo "--- Download p3 dataset --- Job ${SLURM_JOB_ID} on $(hostname), $(date)"

TARGET=${DATASET_ROOT:-$SCRATCH/datasets}/p3_dataset
mkdir -p "$TARGET"

module purge
module load anaconda-py3/2024.06
conda activate p3

curl -sS -m 15 -o /dev/null https://huggingface.co || { echo "ERROR: no internet on this node"; exit 1; }

export HF_HUB_DISABLE_PROGRESS_BARS=1

cd ~/work/projects/p3-code/

srun python scripts/download_dataset.py --dataset-root "$TARGET" \
  && touch "$TARGET/.ready" \
  && echo "--- Finished OK: $(date) ---"