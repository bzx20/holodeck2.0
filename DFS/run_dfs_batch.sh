#!/bin/bash
#SBATCH --job-name=dfs_batch
#SBATCH --output=./log/dfs_batch_%j.out
#SBATCH --error=./log/dfs_batch_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

mkdir -p ./log
mkdir -p ./output

PYTHONUNBUFFERED=1 python /path/to/DFS/dfs_batch.py \
  --scenes_dir      /path/to/Json/references \
  --constraints_dir /path/to/Json/constraints \
  --output_dir      /path/to/DFS/output \
  --start_idx       1 \
  --end_idx         1
