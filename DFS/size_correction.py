import os
import glob
import json
import argparse

import trimesh
import numpy as np

# Configuration
ASSETS_DIR = "/path/to/Assets"
JSON_BASE  = "/path/to/Json/references"

def compute_mesh_size(glb_path):
    """
    Load a GLB file containing a single mesh and return its axis-aligned bounding box size.
    Returns a numpy array [size_x, size_y, size_z].
    """
    mesh = trimesh.load(glb_path, force='mesh')
    bounds = mesh.bounds  # shape (2,3): [min_x,min_y,min_z], [max_x,max_y,max_z]
    return bounds[1] - bounds[0]

def update_scene_json(json_path, target_fp, comp_size):
    """
    In scene.json, find the item whose 'filepath' equals target_fp.
    Rescale its size.x and size.y so that its size.z matches comp_size[2],
    preserving the original Z-dimension.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        scene = json.load(f)

    modified = False
    for item in scene.get("items", []):
        if item.get("filepath") == target_fp:
            old_z = item["size"]["z"]
            comp_x, comp_z, comp_y = comp_size
            scale_factor = old_z / comp_z if comp_z != 0 else 1.0
            new_x = round(comp_x * scale_factor, 2)
            new_y = round(comp_y * scale_factor, 2)
            item["size"]["x"] = new_x
            item["size"]["y"] = new_y
            print(f"    Updated {target_fp} size to ({new_x}, {new_y}, {old_z})")
            modified = True

    if modified:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(scene, f, indent=2, ensure_ascii=False)
    return modified

def main():
    parser = argparse.ArgumentParser(
        description="Synchronize AABB of *_textured.glb meshes to corresponding scene.json files."
    )
    parser.add_argument(
        "start",
        type=int,
        help="Start scene ID (without leading zeros), e.g. 1"
    )
    parser.add_argument(
        "end",
        type=int,
        help="End scene ID (inclusive, without leading zeros), e.g. 50"
    )
    args = parser.parse_args()

    for scene_id in range(args.start, args.end + 1):
        scene_str = f"{scene_id:04d}"
        scene_dir = f"scene_{scene_str}"
        glb_pattern = os.path.join(ASSETS_DIR, scene_dir, "*_textured.glb")

        # Find all matching GLB files; skip if none found
        glb_list = glob.glob(glb_pattern)
        if not glb_list:
            print(f"[WARN] No '*_textured.glb' files found in {scene_dir}, skipping")
            continue

        json_path = os.path.join(JSON_BASE, scene_dir, "scene.json")
        if not os.path.isfile(json_path):
            print(f"[WARN] scene.json not found for {scene_dir}, skipping: {json_path}")
            continue

        for glb_fp in glb_list:
            comp_size = compute_mesh_size(glb_fp)
            changed = update_scene_json(json_path, glb_fp, comp_size)
            if changed:
                print(f"  [OK] Updated {json_path}")
            else:
                print(f"  [WARN] No matching filepath in JSON for {glb_fp}, not updated")

if __name__ == "__main__":
    main()
