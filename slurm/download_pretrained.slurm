#!/bin/bash
#SBATCH --job-name=download_model
#SBATCH --partition=prepost
#SBATCH --account=aiv@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00                 # prepost maximum
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err


echo "--- Download p3 pretrained models --- Job ${SLURM_JOB_ID} on $(hostname), $(date)"

module purge
module load anaconda-py3/2024.06
conda activate p3

curl -sS -m 15 -o /dev/null https://huggingface.co || { echo "ERROR: no internet on this node"; exit 1; }

cd ~/work/projects/p3-code/

srun python scripts/download_pretrained.py --model-root "./pretrained" \
  && echo "--- Finished OK: $(date) ---"