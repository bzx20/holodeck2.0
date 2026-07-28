#!/bin/bash
#SBATCH --job-name=gen_json_batch
#SBATCH --output=./log/gen_json_batch_%j.out    
#SBATCH --error=./log/gen_json_batch_%j.err    
#SBATCH --cpus-per-task=4                

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Json
mkdir -p references
mkdir -p log

# input index start from 0, inclusive
# end is exclusive

python generate_json_reference.py \
    --input scene_description.json \
    --start 0 \
    --end 1 \
    --output references