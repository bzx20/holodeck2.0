#!/bin/bash
#SBATCH --job-name=gen_background
#SBATCH --output=./log/gen_background_%j.out
#SBATCH --error=./log/gen_background_%j.err
#SBATCH --cpus-per-task=4

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Json

python generate_background.py --start 1 --end 1 --overwrite
