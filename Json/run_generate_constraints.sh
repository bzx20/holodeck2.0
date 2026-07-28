#!/bin/bash
#SBATCH --job-name=gen_constraints
#SBATCH --output=./log/gen_constraints_%j.out
#SBATCH --error=./log/gen_constraints_%j.err
#SBATCH --cpus-per-task=4

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Json
mkdir -p constraints

python generate_constraints.py \
    --descriptions scene_description.json \
    --scene-data-dir references \
    --output constraints \
    --start 1 \
    --end 1