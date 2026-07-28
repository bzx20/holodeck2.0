#!/bin/bash
#SBATCH --job-name=hunyuan_0001                   
#SBATCH --output=./log/hunyuan_%j_0001.out            
#SBATCH --error=./log/hunyuan_%j_0001.err            
#SBATCH --time=12:00:00                               
#SBATCH --partition=p_nlp                              
#SBATCH --constraint=GA102GL                          
#SBATCH --gres=gpu:1                          
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G


source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate hunyuan3d

export HY3D_HALF_PRECISION=0                           
export DIFFUSERS_ENABLE_MEMORY_EFFICIENT_ATTENTION=0   
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64    
export HF_HUB_DISABLE_PROGRESS_BARS=1                  

export MODEL_PATH="/path/to/Hunyuan/Hunyuan3D-2.1/models/Hunyuan3D-2.1"
export REF_ROOT="/path/to/Json/references"
export OUT_ROOT="/path/to/Assets"


cd /path/to/Hunyuan/Hunyuan3D-2.1

echo "[INFO] $(date)  start 0001 on GPU ${CUDA_VISIBLE_DEVICES}"
python scenes_batch.py --scene_ids 0001 --obj_name mug2
echo "[INFO] $(date)  finished all"
