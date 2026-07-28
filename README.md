# Pipeline Overview

This repository implements the **HOLODECK 2.0** 3D world generation pipeline:

1. **Scene JSON & reference renders**  
2. **Seamless floor textures**  
3. **Sub-component pruning**  
4. **Spatial constraint generation**  
5. **Hunyuan3D asset painting & export**  
6. **DFS layout solver**  
7. **Blender final rendering**  
8. **(Optional) Human-in-the-loop scene editing**

---

## Prerequisites

1. **Conda environment**  
   ```bash
   conda create -n holodeck2 python=3.11
   conda activate holodeck2
   pip install -r requirements.txt
2. **Hardware**

   * NVIDIA GPU with ≥ 20 GB VRAM

3. **OpenAI API key**

   * Place your key in `Json/openai.txt`
   * Copy the same file to `Feedback/openai.txt`

4. **Blender** (for final renders)

   * Version 4.3 or newer installed and on your PATH

---

## 1. Prepare JSON & Reference Images

```bash
cd Json
chmod +x run_generate_json_reference.sh
./run_generate_json_reference.sh
````

This will produce, for each `scene_XXXX/`:

* `scene.json` with object properties
* `reference.png` (full‐scene render)
* `objects/` folder of individual object `.png`s

---

## 2. Generate Background Textures

```bash
chmod +x run_generate_background.sh
./run_generate_background.sh
```

Creates `scene_XXXX/background.png` for each scene.

---

## 3. Remove Redundant Sub-components

```bash
chmod +x run_remove_redundant.sh
./run_remove_redundant.sh
```

Deletes any object images that are contained within larger assemblies, and removes their entries from `scene.json`.

---

## 4. Generate Spatial Constraints

```bash
chmod +x run_generate_constraints.sh
./run_generate_constraints.sh
```

Writes `constraint_XXXX.json` files describing pairwise spatial relations among objects.

---

## 5. Install & Run Hunyuan3D-2.1

```bash
cd ../Hunyuan
git clone https://github.com/tencent-hunyuan/hunyuan3d-2.1
cd hunyuan3d-2.1
# Follow the official install instructions...

```

Copy your two helper scripts into the root of `hunyuan3d-2.1/`

```bash
cp ../run_scenes.sh .
cp ../scenes_batch.py .
chmod +x run_scenes.sh
```

---


## 6. Solve Layout with DFS

```bash
cd ../DFS
chmod +x run_dfs_batch.sh
./run_dfs_batch.sh
```

This will read `scene_XXXX/scene.json` and `constraint_XXXX.json`, then compute a top-down layout (`scene_dfs_result_XXXX.json` and `scene_layout_XXXX.png`) using a DFS solver.

> **If the solver fails** (unsatisfiable constraints), regenerate constraints and retry:
>
> ```bash
> chmod +x iteration.sh
> ./iteration.sh
> ./run_dfs_batch.sh
> ```
>
> Auto-repeat until a valid layout is produced.

---

## 7. Render Final Results in Blender

```bash
cd ../Render
chmod +x run_blender.sh
./run_blender.sh
```

This invokes Blender to load each `scene_dfs_result_XXXX.json` as the layout and each GLB file from the Assets. Then it saves high-quality renders into `Render/output/scene_XXXX/`.

---

## 8. Scene Editing Module

After inspecting the renders, you can incorporate human feedback to refine spatial constraints and re-run the layout:

```bash
cd Feedback
chmod +x run_gen_constraints_with_feedback.sh
./run_gen_constraints_with_feedback.sh
````

This will produce updated `constraint_XXXX.json` files incorporating your corrections.

Next, apply those updated constraints to re-run the DFS solver in editing mode:

```bash
cd ../DFS
python dfs_for_editing.py \
  --scene-json ../Json/references/scene_XXXX/scene.json \
  --constraint-json ../Feedback/constraint_XXXX.json \
  --output-dir edited_results/
```

Then re-run the batch DFS script on the edited constraints:

```bash
chmod +x run_dfs_batch.sh
./run_dfs_batch.sh
```

You will find new layout outputs in `edited_results/`:

* `scene_dfs_result_XXXX.json`
* `scene_layout_XXXX.png`


---
## Directory Layout

```
.
├── Assets/
├── DFS/
│   ├── dfs_batch.py
│   ├── dfs_for_editing.py
│   ├── dfs_iteration.py
│   ├── iteration.sh
│   ├── run_dfs_batch.sh
│   └── size_correction.py
├── Feedback/
│   ├── generate_constraints_with_feedback.py
│   ├── openai.txt
│   └── run_gen_constraints_with_feedback.sh
├── Hunyuan/
│   └── hunyuan3d-2.1/
│       ├── run_scenes.sh
│       └── scenes_batch.py
├── Json/
│   ├── generate_background.py
│   ├── generate_constraints.py
│   ├── generate_constraints_with_edit.py
│   ├── generate_json_reference.py
│   ├── link_filepath.py
│   ├── openai.txt
│   ├── remove_redundant.py
│   ├── run_generate_background.sh
│   ├── run_generate_constraints.sh
│   ├── run_generate_json_reference.sh
│   ├── run_link_filepath.sh
│   ├── run_remove_redundant.sh
│   └── scene_description.json
├── Render/
│   ├── rendering_blender.py
│   └── run_blender.sh
└── README.md

```




