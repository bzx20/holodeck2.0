#!/bin/bash
#SBATCH --job-name=blender
#SBATCH --output=./log/blender_%j.out
#SBATCH --error=./log/blender_%j.err
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Render
mkdir -p ./log
mkdir -p ./output

blender -b --python rendering_blender.py  -- \
    --input_dir /path/to/DFS/output \
    --output_dir /path/to/Render/output \
    --reference_dir /path/to/Json/references \
    --start_idx 1 \
    --end_idx 1 \
    --engine CYCLES
