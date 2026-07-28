#!/bin/bash
#SBATCH --job-name=remove_redundant
#SBATCH --output=./log/remove_redundant_%j.out
#SBATCH --error=./log/remove_redundant_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Json

# The last two arguments are start (inclusive) and end (inclusive) indices
python remove_redundant.py 1 1
