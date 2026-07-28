#!/usr/bin/env python3
"""
Generate constraint files from scene descriptions and scene data JSON files using GPT.
"""

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import openai
from openai import OpenAI

# -----------------------------------------------------------------------------
# 1.  Configure OpenAI API key
# -----------------------------------------------------------------------------
# Read API key from 'openai.txt' and set it as environment variable.
api_key_path = Path(__file__).parent / "openai.txt"
try:
    with open(api_key_path, "r", encoding="utf-8") as f:
        openai.api_key = f.read().strip()
    os.environ["OPENAI_API_KEY"] = openai.api_key
except FileNotFoundError:
    print(f"Error: API key file not found at {api_key_path}")
    print("Please create 'openai.txt' in the script directory with your OpenAI API key.")
    sys.exit(1)

# Instantiate OpenAI client
client = OpenAI()

# -----------------------------------------------------------------------------
# 2.  Utility functions
# -----------------------------------------------------------------------------
def load_scene_descriptions(json_file_path: str) -> List[str]:
    """
    Read a JSON file of scene descriptions.
    Supports either a top-level list or a dict of lists.
    """
    try:
        with open(json_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading descriptions from '{json_file_path}': {e}")
        return []

    descriptions: List[str] = []
    if isinstance(data, list):
        # Direct list of descriptions
        descriptions = data
    elif isinstance(data, dict):
        # Dictionary mapping categories to lists of descriptions
        for value in data.values():
            if isinstance(value, list):
                descriptions.extend(value)
    else:
        print(f"Invalid format in descriptions file: {json_file_path}")
    return descriptions


def load_scene_data(json_file_path: str) -> Dict[str, Any]:
    """
    Load the detailed scene data (objects, positions, etc.) from a JSON file.
    """
    try:
        with open(json_file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading scene data from '{json_file_path}': {e}")
        return {}


def encode_image(path: Path) -> str:
    """
    Read an image file and return its Base64-encoded string.
    """
    return base64.b64encode(path.read_bytes()).decode("utf-8")


# -----------------------------------------------------------------------------
# 3.  GPT-based spatial relationship generation
# -----------------------------------------------------------------------------
def generate_spatial_relationships_with_gpt(
    description: str,
    scene_data: Dict[str, Any],
    scene_img_path: Path
) -> List[Dict[str, str]]:
    """
    Use GPT to infer spatial constraints between objects in the scene.
    Returns a list of relationship dicts.
    """
    try:
        # Build text list of objects with IDs and optional visual descriptions
        objects_info: List[str] = []
        for item in scene_data.get("items", []):
            if "id" in item and "name" in item:
                info = f"ID: {item['id']}, Name: {item['name']}"
                if "visual_description" in item:
                    info += f", Description: {item['visual_description']}"
                objects_info.append(info)
        objects_text = "\n".join(objects_info)

        # Construct the user prompt for GPT
        prompt = (
            "You are a spatial relationship analyzer. Given a scene description and a list of objects, "
            "generate spatial constraints between the objects in JSON format.\n\n"
            "Scene Description:\n"
            f"{description}\n\n"
            "Available Objects:\n"
            f"{objects_text}\n\n"
            "Output a JSON array of constraints, e.g.:\n"
            "[\n"
            '  {"type":"relative","relation":"right of","source":"obj1","target":"obj2"},\n'
            '  {"type":"distance","relation":"near","source":"obj3","target":"obj4"},\n'
            '  {"type":"rotation","relation":"face to","source":"obj5","target":"obj6"}\n'
            "]\n\n"
            "Guidelines:\n"
            "1. Use exact object IDs.\n"
            "2. Include only meaningful relationships.\n"
            "3. No redundant or ground-level 'on' relations for objects on the floor.\n"
            "4. Return valid JSON only."
        )

        # Call GPT with both text and reference image
        response = client.chat.completions.create(
            model="o3-2025-04-16",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a spatial relationship analyzer. Generate valid JSON constraints "
                        "based on the provided scene description and objects."
                    )
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encode_image(scene_img_path)}"}
                        }
                    ]
                }
            ],
            max_completion_tokens=8192
        )

        # Extract raw text response
        raw = response.choices[0].message.content.strip()
        print(f"GPT Response:\n{raw}")

        # Extract JSON array substring from the response
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end <= start:
            print("Warning: Unable to locate JSON array in GPT response.")
            return []

        json_str = raw[start:end]
        return json.loads(json_str)

    except Exception as e:
        print(f"Error during GPT spatial relationship generation: {e}")
        return []


# -----------------------------------------------------------------------------
# 4.  Constraint validation
# -----------------------------------------------------------------------------
def validate_constraints(
    relationships: List[Dict[str, str]],
    scene_data: Dict[str, Any]
) -> List[Dict[str, str]]:
    """
    Filter out any constraints that reference invalid or identical object IDs.
    """
    valid_ids = {item["id"] for item in scene_data.get("items", []) if "id" in item}
    filtered: List[Dict[str, str]] = []
    for rel in relationships:
        src = rel.get("source")
        tgt = rel.get("target")
        if src in valid_ids and tgt in valid_ids and src != tgt:
            filtered.append(rel)
    return filtered


# -----------------------------------------------------------------------------
# 5.  Per-scene processing
# -----------------------------------------------------------------------------
def generate_constraints_for_scene(
    scene_index: int,
    description: str,
    scene_data: Dict[str, Any],
    output_dir: Path,
    scene_img_path: Path
) -> bool:
    """
    Generate, validate, and save constraints for one scene.
    Returns True on success, False on failure.
    """
    print(f"Generating constraints for scene {scene_index:04d}...")
    try:
        # Infer spatial relationships
        raw_relationships = generate_spatial_relationships_with_gpt(
            description, scene_data, scene_img_path
        )

        # Validate and clean up relationships
        valid_rels = validate_constraints(raw_relationships, scene_data)

        # Write constraints to JSON file
        filename = f"constraint_{scene_index:04d}.json"
        out_path = output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(valid_rels, f, ensure_ascii=False, indent=2)

        print(f"✔ Constraints saved to {filename} ({len(valid_rels)} items)")
        return True

    except Exception as e:
        print(f"✖ Failed to generate constraints for scene {scene_index:04d}: {e}")
        return False


# -----------------------------------------------------------------------------
# 6.  Command-line interface
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate spatial constraint files from scene descriptions and data"
    )
    parser.add_argument(
        "--descriptions", "-d",
        required=True,
        help="Path to JSON file with scene descriptions"
    )
    parser.add_argument(
        "--scene-data-dir", "-s",
        required=True,
        help="Directory containing subfolders scene_XXXX/scene.json"
    )
    parser.add_argument(
        "--output", "-o",
        default="constraints",
        help="Directory to save constraint JSON files"
    )
    parser.add_argument(
        "--start", type=int, default=1,
        help="First scene index to process (inclusive)"
    )
    parser.add_argument(
        "--end", type=int, default=1,
        help="Last scene index to process (inclusive)"
    )

    args = parser.parse_args()

    # Load descriptions
    descriptions = load_scene_descriptions(args.descriptions)
    if not descriptions:
        print("No scene descriptions loaded. Exiting.")
        return

    print(f"Loaded {len(descriptions)} descriptions from '{args.descriptions}'")

    # Determine valid index range
    start_idx = args.start
    end_idx = min(args.end, len(descriptions))

    if start_idx < 1 or start_idx > len(descriptions):
        print(f"Start index {start_idx} is out of range.")
        return

    print(f"Processing scenes {start_idx} to {end_idx}")

    # Ensure output directory exists
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir.resolve()}")

    # Iterate over scenes
    success = 0
    failure = 0
    for i in range(start_idx, end_idx + 1):
        scene_folder = Path(args.scene_data_dir) / f"scene_{i:04d}"
        data_file = scene_folder / "scene.json"
        img_file = scene_folder / "reference.png"

        if not data_file.exists():
            print(f"Warning: scene data missing for scene {i:04d}, skipping.")
            failure += 1
            continue

        scene_data = load_scene_data(str(data_file))
        if not scene_data:
            failure += 1
            continue

        # Generate and save the constraints
        if generate_constraints_for_scene(i, descriptions[i - 1], scene_data, output_dir, img_file):
            success += 1
        else:
            failure += 1

        # Delay to avoid hitting rate limits
        if i < end_idx:
            time.sleep(3)

    # Summary
    print("\nProcessing complete.")
    print(f"  Successful: {success}")
    print(f"  Failed: {failure}")
    print(f"  Total: {success + failure}")
    print(f"  Constraints saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
