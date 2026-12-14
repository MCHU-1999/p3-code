#!/bin/bash
#SBATCH --job-name=inference
#SBATCH --account=aiv@v100              # GPU hours, not aiv@cpu (check with idrproj)
#SBATCH --constraint=v100-32g
#SBATCH --qos=qos_gpu-dev               # short queue, 2h maximum; remove for longer jobs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Usage: sbatch slurm/predict_copc.slurm /absolute/path/to/tile.copc.laz [extra overrides, e.g. batch_size=32]
# Without arguments it runs on the demo tile.

set -eo pipefail

echo "--- Predict buildings --- Job ${SLURM_JOB_ID} on $(hostname), $(date)"

module purge
module load anaconda-py3/2024.06
conda activate p3

cd ~/work/projects/p3-code/

INPUT=${1:-$PWD/input_data/PC.copc.laz}
shift || true
[ -f "$INPUT" ] || { echo "ERROR: input file not found: $INPUT"; exit 1; }

# # Technically we don't need to build the HiSup extensions here.
# # The package cannot be imported without HiSup's compiled extensions: build them once if missing
# AFM=pixelspointspolygons/models/hisup/afm_module
# built() { compgen -G "$AFM/afm_op/CUDA*.so" > /dev/null && compgen -G "$AFM/squeeze/squeeze*.so" > /dev/null; }
# if ! built; then
#     echo "--- Building HiSup extensions ---"
#     export CUDA_HOME=$CONDA_PREFIX
#     export PATH=$CUDA_HOME/bin:$PATH
#     export TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0+PTX"
#     nvcc --version
#     make -C "$AFM" || true
#     built || { echo "ERROR: building the HiSup extensions failed, see the log above"; exit 1; }
# fi

# out_path: the weights were downloaded straight into ./pretrained
srun python scripts/predict_copc.py \
    input_file="'$INPUT'" \
    experiment.dataset.out_path=./pretrained \
    "$@"

echo "--- Finished OK: $(date) ---"
