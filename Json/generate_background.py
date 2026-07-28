from __future__ import annotations

import argparse
import base64
import os
from io import BytesIO
from pathlib import Path

from PIL import Image
from tqdm import tqdm

import openai
from openai import OpenAI

# 0. API Key Initialization
# Load the OpenAI API key from 'openai.txt' and set it in the environment.
api_key_path = Path(__file__).parent / "openai.txt"
if api_key_path.exists():
    openai.api_key = api_key_path.read_text().strip()
    os.environ["OPENAI_API_KEY"] = openai.api_key
else:
    raise FileNotFoundError(
        f"❌ Could not find {api_key_path}; please create 'openai.txt' in this directory with your OpenAI API key."
    )

CLIENT = OpenAI()  # OpenAI client instance

# 1. Constants
SCENE_ROOT = Path("./references")
OUT_SIZE = "1024x1024"  # Output image resolution
MODEL = "gpt-image-1"   # Model identifier for image generation

# 2. Background Texture Generation
def generate_background(ref_path: Path, out_path: Path, size: str = OUT_SIZE) -> None:
    """
    Use the image edit API to transform the reference image into a seamless floor texture.
    """
    prompt = (
        "Replace the entire image with ONE seamless, tileable PNG of the main floor for indoor scenes, and the main ground for outdoor scenes. "
        "Use the material and pattern seen in the input photo. Ignore walls, ceiling, and decorations. "
        "The texture must be homogeneous, repeat smoothly, and contain no transparency."
    )

    result = CLIENT.images.edit(
        model=MODEL,
        image=open(ref_path, "rb"),
        prompt=prompt,
        n=1,
        size=size,
    )
    img_bytes = base64.b64decode(result.data[0].b64_json)
    out_path.write_bytes(img_bytes)

# 3. Batch Processing
def process_scene(sid: int, overwrite: bool = False, size: str = OUT_SIZE):
    """
    For a given scene ID:
    - Verify reference image exists.
    - Skip if background exists unless overwrite is True.
    - Generate and save the background texture.
    """
    scene_dir = SCENE_ROOT / f"scene_{sid:04d}"
    ref_png = scene_dir / "reference.png"
    out_png = scene_dir / "background.png"

    if not ref_png.exists():
        print(f"[{sid:04d}] reference.png not found, skipping")
        return
    if out_png.exists() and not overwrite:
        print(f"[{sid:04d}] background.png already exists, skipping (use --overwrite to replace)")
        return

    generate_background(ref_png, out_png, size)
    print(f"[{sid:04d}] ✅ Generated background → {out_png.relative_to(SCENE_ROOT)}")

def main():
    """
    Parse command-line arguments and iterate over the specified scene range.
    """
    parser = argparse.ArgumentParser(description="Generate ground textures matching reference style")
    parser.add_argument("--start", "-s", type=int, default=1, help="Starting scene number (inclusive)")
    parser.add_argument("--end", "-e", type=int, default=129, help="Ending scene number (inclusive)")
    parser.add_argument("--size", default=OUT_SIZE, help='Output resolution, e.g., "1024x1024"')
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing background.png files")
    args = parser.parse_args()

    for sid in tqdm(range(args.start, args.end + 1)):
        process_scene(sid, overwrite=args.overwrite, size=args.size)

if __name__ == "__main__":
    main()
