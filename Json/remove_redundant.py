import os
import sys
import json
import time
import argparse
from pathlib import Path

import openai
from openai import OpenAI
from pydantic import BaseModel
import base64

class ImageList(BaseModel):
    filenames: list[str]

SCHEMA_JSON = ImageList.model_json_schema()

# ==== Argument Parsing ==== #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Remove redundant sub-components from a range of scene folders by calling the OpenAI API."
    )
    parser.add_argument(
        "start",
        type=int,
        help="Start scene number (e.g. 1, 11, 22), without leading zeros"
    )
    parser.add_argument(
        "end",
        type=int,
        help="End scene number (inclusive, e.g. 50), without leading zeros"
    )
    return parser.parse_args()

# ==== Load OpenAI API Key ==== #
def load_api_key():
    api_key_path = Path(__file__).parent / "openai.txt"
    if not api_key_path.exists():
        print(f"Error: {api_key_path} not found. Please create it with your OpenAI API key.")
        sys.exit(1)
    key = api_key_path.read_text(encoding="utf-8").strip()
    openai.api_key = key
    os.environ["OPENAI_API_KEY"] = key

# ==== Identify redundant sub-components via GPT ==== #
def identify_redundant(png_files, obj_dir, client, model):
    system_msg = {
        "role": "system",
        "content": "You are a helpful assistant that identifies redundant sub-components in a set of images."
    }

    # Build a mixed-modal user message: text instruction followed by each image
    instruction = (
        f"""
        I have the following list of image filenames:
        {json.dumps(png_files, indent=2)}
        """
        "Here are all images in the current scene. Some represent smaller parts already "
        "contained within larger assemblies. Return a JSON list of filenames (with “.png”) "
        "that should be deleted as redundant sub-components, matching this schema: \n"
        f"{json.dumps(SCHEMA_JSON, indent=2)}\n\n"
    )
    content_list = [{"type": "text", "text": instruction}]

    # Encode each image as a base64 data URL and append to the message
    for fn in png_files:
        img_path = obj_dir / fn
        data = base64.b64encode(img_path.read_bytes()).decode("utf-8")
        content_list.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{data}"}
        })

    user_msg = {"role": "user", "content": content_list}

    # Call the OpenAI API
    response = client.chat.completions.create(
        model="o3-2025-04-16",
        messages=[system_msg, user_msg],
    )

    raw_content = response.choices[0].message.content.strip()
    print(f"GPT response: {raw_content}")

    delete_list = ImageList.model_validate_json(raw_content)
    print(f"Identified redundant files: {delete_list}")
    return delete_list

# ==== Process a single scene folder ==== #
def process_scene(scene_id, client, model):
    scene_str = f"{scene_id:04d}"
    base_dir = Path("./references")
    scene_dir = base_dir / f"scene_{scene_str}"
    obj_dir = scene_dir / "objects"
    scene_json = scene_dir / "scene.json"

    if not obj_dir.is_dir() or not scene_json.exists():
        print(f"Skipping scene {scene_str}: missing directory or scene.json")
        return

    png_files = sorted([fn for fn in os.listdir(obj_dir) if fn.lower().endswith(".png")])
    if not png_files:
        print(f"Scene {scene_str}: no PNG files found.")
        return

    delete_list = identify_redundant(png_files, obj_dir, client, model)
    if not delete_list:
        print(f"Scene {scene_str}: no redundant sub-components.")
        return

    print(f"Scene {scene_str}: deleting files {delete_list}")

    with open(scene_json, "r", encoding="utf-8") as f:
        scene = json.load(f)

    # 1. Flatten the delete_list entries into a single list of filenames
    filenames: list[str] = []
    for entry in delete_list:
        if isinstance(entry, tuple):
            # entry is a tuple like ('filenames', [...])
            _, names = entry
            filenames.extend(name for name in names if name)
        else:
            if entry:
                filenames.append(entry)

    # 2. Create a set of keys to delete based on filename stems
    delete_keys = {
        Path(fn).stem.split("_", 1)[-1].lower()
        for fn in filenames
        if fn
    }

    # 3. Remove items from scene['items'] whose name matches any delete key
    new_items = []
    for item in scene.get("items", []):
        name_key = item.get("name", "").lower().replace(" ", "_")
        if any(key in name_key for key in delete_keys):
            print(f"[scene {scene_str}] Removing JSON item: name={item.get('name')}")
            continue
        new_items.append(item)

    scene["items"] = new_items

    with open(scene_json, "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=2, ensure_ascii=False)
    print(f"Scene {scene_str}: scene.json updated.")

    # Delete the redundant image files
    for fn in filenames:
        fp = obj_dir / fn
        if fp.exists():
            fp.unlink()
            print(f"[scene {scene_str}] Deleted image: {fn}")
        else:
            print(f"[scene {scene_str}] Warning: file not found, skipping {fn}")

# ==== Main Entry Point ==== #
if __name__ == "__main__":
    args = parse_args()
    load_api_key()
    client = OpenAI()
    model = "o4-mini-2025-04-16"

    for scene_id in range(args.start, args.end + 1):
        process_scene(scene_id, client, model)
