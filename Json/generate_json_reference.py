from __future__ import annotations

import openai
import argparse
import base64
import json
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import requests
from PIL import Image
from pydantic import BaseModel

from openai import OpenAI

# Load OpenAI API key from file and set it in the environment
api_key_path = Path(__file__).parent / "openai.txt"
try:
    with open(api_key_path, "r") as f:
        openai.api_key = f.read().strip()
    os.environ['OPENAI_API_KEY'] = openai.api_key
except FileNotFoundError:
    print(f"Error: Could not find {api_key_path}")
    print("Please create a file named 'openai.txt' in the same directory with your OpenAI API key")
    exit(1)

# Initialize OpenAI client
CLIENT = OpenAI()

# Define Pydantic models for scene schema
class Vec3(BaseModel):
    x: float
    y: float
    z: float

class SceneItem(BaseModel):
    id: str
    name: str
    position: Vec3
    rotation: Vec3
    size: Vec3
    visual_description: str

class SceneData(BaseModel):
    items: List[SceneItem]

SCHEMA_JSON = SceneData.model_json_schema()

# Instruction template for generating scene layout in JSON
INSTRUCTION = (
    "You will receive a scene description and a style. Your task is to divide the scene into several objects and provide their positions, rotations, sizes, and visual descriptions in JSON format.\n\n"
    "Your output must be only valid JSON matching this schema:\n\n"
    f"{json.dumps(SCHEMA_JSON, indent=2)}\n\n"
    "Please follow these coordinate system specifications:\n"
    "- Use a right-handed coordinate system\n"
    "- The origin (0,0,0) is at the centre of the floor/ground\n"
    "- +X = right, +Y = backward, +Z = up (metres)\n\n"
    "The size values should be in range [0.1, 5] metres.\n\n"
    "Focus on the main objects in the scene, do not include too many small details.\n\n"
    "Do not include background elements (e.g., walls, windows, ceilings, floors, sky, rivers, grass, roads, terrain, curtains) in the items list.\n\n"
    "Each entry in the items list must correspond to a complete object (e.g. a building, a sculpture)—"
    "do not split out parts or components (e.g., handles, pillars, windows, knobs, etc.) as separate objects.\n\n"
    "_No extra commentary or Markdown—just the JSON text._\n\n"
)

# Helper to encode image file to base64 string
def encode_image(path: Path) -> str:
    """Return a base64-encoded string of the image at the given path."""
    return base64.b64encode(path.read_bytes()).decode("utf-8")

# Extract style name from input text, defaulting to 'Realistic'
def extract_style(text: str) -> str:
    """
    Extract a style name from the text.
    Matches 'Style: Name' or 'Name Style.' patterns.
    Defaults to 'Realistic' if no match is found.
    """
    m = re.search(r"(?i)style:\s*([A-Za-z\s]+?)(?=[\.,]|$)", text, re.MULTILINE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"^([A-Za-z\s]+?)\s+Style[\.!?]", text, re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return "Realistic"

# Sanitize object names into filesystem-safe filenames
def sanitize(name: str) -> str:
    """Convert object name to a safe filename (lowercase, underscores)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").lower()

# Image size constants
SCENE_IMG_SIZE = "1024x1024"
OBJ_IMG_SIZE = "1024x1024"

def generate_scene_image(description: str, style: str, out_path: Path) -> Path:
    """
    Generate and save a reference scene image using the OpenAI image model.
    """
    prompt = (
        f"{description}. Render in {style} style. 3-D view: x→right, y→backward, z→up. "
        "Well-lit, no extra objects."
    )
    resp = CLIENT.images.generate(model="gpt-image-1", prompt=prompt, size=SCENE_IMG_SIZE, n=1)
    img_b64 = getattr(resp.data[0], "b64_json", None)
    img_bytes = base64.b64decode(img_b64) if img_b64 else requests.get(resp.data[0].url).content
    img = Image.open(BytesIO(img_bytes))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path

def generate_object_image(
    obj_name: str,
    style: str,
    scene_img_path: Path,
    out_path: Path
) -> Path:
    """
    Generate an isolated object image with transparent background,
    styled to match the reference scene.
    """
    prompt = (
        f"Please generate ONE PNG image of an isolated front-view {obj_name} "
        f"with a transparent background, in {style} style, with shapes and style similar to the reference scene. "
    )
    result = CLIENT.images.edit(
        model="gpt-image-1",
        image=open(scene_img_path, "rb"),
        prompt=prompt,
        n=1,
        size=OBJ_IMG_SIZE,
    )
    image_base64 = result.data[0].b64_json
    image_bytes = base64.b64decode(image_base64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(image_bytes)
    return out_path

def process_description(desc: str, idx: int, out_root: Path) -> bool:
    """
    Handle a single scene description:
    - Extract style
    - Produce reference scene image
    - Query GPT for scene JSON
    - Save JSON and generate per-object images
    """
    try:
        style = extract_style(desc)
        scene_dir = out_root / f"scene_{idx + 1:04d}"
        scene_dir.mkdir(parents=True, exist_ok=True)

        # Create reference scene image
        scene_img_path = scene_dir / "reference.png"
        generate_scene_image(desc, style, scene_img_path)

        # Request scene layout JSON from the model
        messages = [
            {"role": "user",
             "content": [
                {"type": "text", "text": INSTRUCTION + desc},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encode_image(scene_img_path)}"}}
             ]}
        ]
        resp = CLIENT.chat.completions.create(
            model="o3-2025-04-16",
            messages=messages,
            max_completion_tokens=4096
        )
        raw_json = resp.choices[0].message.content.strip()
        scene_data = SceneData.model_validate_json(raw_json)
        (scene_dir / "scene.json").write_text(
            json.dumps(scene_data.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        # Generate individual object images
        obj_dir = scene_dir / "objects"
        generated_imgs = []
        for i, item in enumerate(scene_data.items, start=1):
            filename = f"{i:02d}_{sanitize(item.name)}.png"
            generate_object_image(item.name, style, scene_img_path, obj_dir / filename)
            generated_imgs.append(filename)

        print(f"✅ Scene {idx + 1}: JSON + {len(generated_imgs)} object images saved → {scene_dir.relative_to(out_root)}")
        return True
    except Exception as exc:
        print(f"❌ Scene {idx + 1} failed: {exc}")
        return False

def load_descriptions(path: Path) -> List[str]:
    """
    Load a list of scene descriptions from a JSON file.
    Accepts either a top-level list or a dict of lists.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        out: List[str] = []
        for v in data.values():
            if isinstance(v, list):
                out.extend(v)
        return out
    raise ValueError("Unsupported JSON structure for descriptions")

def main():
    """
    Parse command-line arguments and process each scene description
    in the specified index range.
    """
    ap = argparse.ArgumentParser(
        description="Generate 3D scene JSON + per-object images from textual descriptions"
    )
    ap.add_argument("--input", "-i", required=True, help="Path to scene_descriptions_all.json")
    ap.add_argument("--output", "-o", default="generated_scenes", help="Output root directory")
    ap.add_argument("--start", "-s", type=int, default=0, help="Start index (inclusive)")
    ap.add_argument("--end", "-e", type=int, help="End index (exclusive)")
    args = ap.parse_args()

    descs = load_descriptions(Path(args.input))
    if not descs:
        sys.exit("No descriptions found in input JSON.")

    start = max(args.start, 0)
    end = min(args.end, len(descs)) if args.end is not None else len(descs)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    for idx in range(start, end):
        success = process_description(descs[idx], idx, out_root)
        ok += success
        fail = (idx - start + 1) - ok
        if idx < end - 1:
            time.sleep(2)

    print(f"\n📊 Done! Success {ok} / Fail {fail} → {out_root.resolve()}")

if __name__ == "__main__":
    main()
