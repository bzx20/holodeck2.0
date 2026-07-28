#!/bin/bash
#SBATCH --job-name=iteration
#SBATCH --output=./log/iteration_%j.out
#SBATCH --error=./log/iteration_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate holodeck2

set -euo pipefail

########## CONFIG ##########
SCENE_ID=1
MAX_ITER=10

# Directories
SCENES_DIR="/path/to/Json/references"
CONSTRAINTS_DIR="/path/to/Json/constraints"
OUTPUT_DIR="/path/to/DFS/output"
DESCRIPTIONS="/path/to/Json/scene_description.json"
EDIT_DIR="/path/to/DFS/edit_instructions"
mkdir -p "$EDIT_DIR"

########## CMD ##########
DFS_CMD=(python ./dfs_iteration.py \
          --scenes_dir "$SCENES_DIR" \
          --constraints_dir "$CONSTRAINTS_DIR" \
          --output_dir "$OUTPUT_DIR" \
          --scene_idx "$SCENE_ID")

GEN_CMD=(python /path/to/Json/generate_constraints_with_edit.py \
          --descriptions "$DESCRIPTIONS" \
          --scene-data-dir "$SCENES_DIR" \
          --output "$CONSTRAINTS_DIR" \
          --edit-instructions-dir "$EDIT_DIR" \
          --scene-id "$SCENE_ID")


###############################################################################
# 3. Functions
###############################################################################
run_dfs() {
    "${DFS_CMD[@]}"                # Success ⇒ 0, Failure ⇒ 1 (handled in dfs_iteration.py)
}

###############################################################################
# 4. Main Process
###############################################################################
echo "🔍 [$(date '+%F %T')] Running initial DFS..."
if run_dfs; then
    echo "✅ DFS solved on first attempt."
    exit 0
fi

for ((iter=1; iter<=MAX_ITER; iter++)); do
    echo "♻️  [$(date '+%F %T')] Attempt $iter/$MAX_ITER - generating constraints..."
    "${GEN_CMD[@]}"

    echo "🔍 Rerunning DFS..."
    if run_dfs; then
        echo "✅ Solved after $iter iteration(s)."
        exit 0
    fi
done

echo "❌ Failed to solve scene after $MAX_ITER iterations."
exit 2
