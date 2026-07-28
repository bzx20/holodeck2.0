#!/bin/bash
#SBATCH --job-name=gen_constraints  
#SBATCH --output=./log/gen_constraints_%j.out 
#SBATCH --error=./log/gen_constraints_%j.err 
#SBATCH --cpus-per-task=4     

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

cd /path/to/Feedback
mkdir -p ./log
mkdir -p ./output

python generate_constraints_with_feedback.py \
    --scene-data-dir /path/to/DFS/output \
    --output-dir output \
    --scene-id 1 \
    --feedback-dir /path/to/Feedback