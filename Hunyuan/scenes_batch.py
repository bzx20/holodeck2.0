#!/usr/bin/env python
import gc
import torch
import sys, argparse, os
from pathlib import Path

sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')

from PIL import Image
from hy3dshape.rembg import BackgroundRemover
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

try:
    from torchvision_fix import apply_fix
    apply_fix()
except ImportError:
    print("Warning: torchvision_fix module not found, proceeding without compatibility fix")                                      
except Exception as e:
    print(f"Warning: Failed to apply torchvision fix: {e}")
    

_shape_pipe = None
_paint_pipe = None

def get_shape_pipe(model_path):
    global _shape_pipe
    if _shape_pipe is None:
        print(f"[INIT] loading shape pipeline from {model_path}")
        _shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)
    return _shape_pipe

def get_paint_pipe(max_num_view, resolution, ckpt, cfg):
    global _paint_pipe
    if _paint_pipe is None:
        print(f"[INIT] loading paint pipeline (views={max_num_view}, res={resolution})")
        conf = Hunyuan3DPaintConfig(max_num_view, resolution)
        conf.realesrgan_ckpt_path = ckpt
        conf.multiview_cfg_path   = cfg
        conf.custom_pipeline      = "hy3dpaint/hunyuanpaintpbr"
        _paint_pipe = Hunyuan3DPaintPipeline(conf)
    return _paint_pipe


def process_scene(scene_id, args):
    scene_dir = Path(args.ref_root) / f"scene_{scene_id}" / "objects"
    if not scene_dir.exists():
        print(f"[WARN] {scene_dir} not found, skip")
        return
    out_dir = Path(args.out_root) / f"scene_{scene_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    shape_pipe = get_shape_pipe(args.model_path)
    paint_pipe = get_paint_pipe(args.max_num_view, args.resolution,
                                args.realesrgan_ckpt, args.paint_cfg)

    # If obj_name is provided, only process that one PNG; otherwise process all
    if args.obj_name:
        img_paths = [scene_dir / f"{args.obj_name}.png"]
    else:
        img_paths = sorted(scene_dir.glob("*.png"))

    for img_path in img_paths:
        if not img_path.exists():
            print(f"[WARN] {img_path.name} does not exist — skipping")
            continue
        obj_name = img_path.stem
        mesh_raw = out_dir / f"{obj_name}.glb"
        mesh_tex = out_dir / f"{obj_name}_textured.glb"
        
        if args.obj_name:
        # remove old files if they exist
            if mesh_raw.exists():
                mesh_raw.unlink()
            if mesh_tex.exists():
                mesh_tex.unlink()
        else:
            if mesh_tex.exists():
                continue

        img = Image.open(img_path).convert("RGBA")
        if img.mode == "RGB":
            img = BackgroundRemover()(img)

        mesh = shape_pipe(image=img)[0]
        mesh.export(str(mesh_raw))

        paint_pipe(
            mesh_path=str(mesh_raw),
            image_path=str(img_path),
            output_mesh_path=str(mesh_tex)
        )

        del mesh
        torch.cuda.empty_cache()
        gc.collect()

        print(f"[OK] {mesh_tex}")


def parse_args():
    """
    Parse command-line arguments for the asset generation pipeline.
    """
    parser = argparse.ArgumentParser(
        description="Generate assets for 3D scenes using Hunyuan3D and RealESRGAN."
    )

    parser.add_argument(
        "--model_path",
        default=os.getenv("MODEL_PATH"),
        help="Path to the Hunyuan3D model directory"
    )
    parser.add_argument(
        "--ref_root",
        default=os.getenv("REF_ROOT"),
        help="Root directory containing reference JSON scenes"
    )
    parser.add_argument(
        "--out_root",
        default=os.getenv("OUT_ROOT"),
        help="Output directory for generated assets"
    )
    parser.add_argument(
        "--realesrgan_ckpt",
        default=os.getenv("REALESRGAN_CKPT"),
        help="Path to the RealESRGAN checkpoint file"
    )
    parser.add_argument(
        "--paint_cfg",
        default=os.getenv("PAINT_CFG"),
        help="Path to the painting configuration YAML file"
    )
    parser.add_argument(
        "--max_num_view",
        type=int,
        default=6,
        help="Maximum number of views to render per scene"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Resolution (in pixels) for generated images"
    )
    parser.add_argument(
        "--obj_name",
        type=str,
        default=None,
        help="If set, process only this object name (omit .png extension)"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--scene_ids",
        nargs="+",
        help="List of scene IDs to process (e.g. 0001 0002 0003)"
    )
    group.add_argument(
        "--scene_range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Inclusive range of scene indices (e.g. 1 4 for scenes 0001-0004)"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.scene_ids:
        scene_list = [sid.zfill(4) for sid in args.scene_ids]
    else:  # --scene_range
        start, end = args.scene_range
        scene_list = [f"{i:04d}" for i in range(start, end + 1)]

    
    print(f"[INFO] will process scenes: {', '.join(scene_list)}")
    if args.obj_name:
        print(f"[INFO] Only process object: {args.obj_name}")
    
    for sid in scene_list:
        print(f"[INFO] ---- scene {sid} ----")
        process_scene(sid, args)
