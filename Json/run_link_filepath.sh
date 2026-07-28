#!/bin/bash
#SBATCH --job-name=add_filepaths
#SBATCH --output=./log/add_filepaths_%j.out
#SBATCH --error=./log/add_filepaths_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Json

# The last two arguments are start (inclusive) and end (inclusive) indices
python link_filepath.py /path/to/Json/references 1 1
