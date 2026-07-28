#!/usr/bin/env python3
"""
Generate new constraint based on human feedback
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple
import argparse
import openai
import os
from openai import OpenAI
import base64

# Get OpenAI API key from file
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
client = OpenAI()


def load_scene_data(json_file_path: str) -> Dict[str, Any]:
    """
    Load scene data from JSON file
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading scene data from {json_file_path}: {e}")
        return {}

def encode_image(path: Path) -> str:
    """Return a base64 string for the given image file."""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def generate_spatial_relationships_with_gpt(scene_data: Dict[str, Any], feedback: str) -> List[Dict[str, str]]:
    """
    Generate spatial relationships using GPT based on scene description and objects
    """
    try:
        # Extract object information from scene data
        objects_info = []
        for item in scene_data.get('items', []):
            if 'id' in item and 'name' in item:
                obj_info = f"ID: {item['id']}, Name: {item['name']}"
                if 'visual_description' in item:
                    obj_info += f", Description: {item['visual_description']}"
                objects_info.append(obj_info)
        
        objects_text = "\n".join(objects_info)
        
        # Create prompt for GPT
        prompt = f"""
You are a spatial relationship analyzer. Given a list of objects with their IDs and a human feedback text, extract spatial constraints.

Your first task is to identify exactly one focus object from the feedback (the only object to be modified). Map this focus object to its exact ID from the Available Objects list. 


Available Objects:
{objects_text}

Human Feedback:
{feedback}

Generate spatial constraints in the following JSON format:
[
  {{
    "type": "relative",
    "relation": "right of|left of|in front of|behind|side of|on|above",
    "source": "object_id",
    "target": "object_id"
  }},
  {{
    "type": "distance", 
    "relation": "near|far",
    "source": "object_id",
    "target": "object_id"
  }},
  {{
    "type": "rotation",
    "relation": "face to",
    "source": "object_id", 
    "target": "object_id"
  }}
]

Guidelines:
1. Identify exactly one focus object from the feedback; it must be the only "source" in all constraints. Never use the focus object as a "target".
2. Generate constraints only if they are explicitly supported by the feedback.
3. Use the exact object IDs from the Available Objects list. Ignore unknown objects.
4. Avoid redundant or contradictory relationships. If conflicts arise, choose the most specific interpretation.
5. Example: if the feedback says "Put the chair to the right of the table", use relation "right of", with the chair as the source and the table as the target.
6. Use "on" only when an object is physically resting on the surface of another object. Use "above" only when the object is suspended or floating above another object without contact. If an object is simply on the ground, do not produce "on" or "above" with it as the source.
7. Return only valid JSON, no additional text

Generate the constraints:
"""
        
        
        # Call GPT
        response = client.chat.completions.create(
            model="o3-2025-04-16",
            messages=[
                {
                    "role": "system",
                    "content": ("""
You are a spatial-relationship extractor for a scene that already exists. You will be given a list of objects with their IDs and a human feedback text 
that describes how one object should be positioned relative to others in the scene. Your task is to generate spatial constraints based on this feedback.

Exactly one object is to be modified (the focus object).
1) From the feedback, identify that single focus object and map it to its exact ID in the provided object list.
2) In every constraint, the focus object must be the "source" and must never be the "target".
3) All other objects are already fixed in place. Use only IDs that appear in the provided object list; ignore unknown objects.
4) Generate constraints only for relationships explicitly supported by the feedback and involving objects mentioned in the feedback. Remove duplicates and avoid contradictions.
5) Output only a JSON array of constraints; no extra text.
                    """
                    )
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt}
                    ]
                }
            ],
            max_completion_tokens=8192
        )
        
        # Parse the response
        content = response.choices[0].message.content.strip()
        print(f"GPT Response: {content}")

        # Extract JSON from response (handle cases where GPT adds extra text)
        json_start = content.find('[')
        json_end = content.rfind(']') + 1
        
        if json_start != -1 and json_end > json_start:
            json_str = content[json_start:json_end]
            relationships = json.loads(json_str)
            return relationships
        else:
            print(f"Warning: Could not extract JSON from GPT response: {content}")
            return []
            
    except Exception as e:
        print(f"Error generating spatial relationships with GPT: {e}")
        return []

def validate_constraints(relationships: List[Dict[str, str]], scene_data: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Validate and filter constraints based on available objects
    """
    if not scene_data or 'items' not in scene_data:
        return []
    
    # Get all valid object IDs
    valid_ids = {item['id'] for item in scene_data['items'] if 'id' in item}
    
    # Filter and validate constraints
    valid_constraints = []
    for rel in relationships:
        if (rel.get('source') in valid_ids and 
            rel.get('target') in valid_ids and 
            rel.get('source') != rel.get('target')):
            valid_constraints.append(rel)
    
    return valid_constraints

def generate_constraints_for_scene(scene_index: int, scene_data: Dict[str, Any], output_dir: Path, feedback: str) -> bool:
    """
    Generate constraints for a single scene using GPT
    """
    try:
        print(f"Generating constraints for scene {scene_index}...")
        
        # Generate spatial relationships using GPT
        relationships = generate_spatial_relationships_with_gpt(scene_data, feedback)

        # Validate constraints
        valid_relationships = validate_constraints(relationships, scene_data)
        
        # Save constraints to file
        constraint_filename = f"constraint_{scene_index :04d}.json"
        constraint_path = output_dir / constraint_filename
        
        with open(constraint_path, 'w', encoding='utf-8') as f:
            json.dump(valid_relationships, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Constraints saved: {constraint_filename} ({len(valid_relationships)} constraints)")
        return True
        
    except Exception as e:
        print(f"❌ Error generating constraints for scene {scene_index}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Generate constraint files from scene descriptions and data')
    parser.add_argument('--scene-data-dir', '-s', type=str, required=True,
                       help='Directory containing scene_dfs_results_xxxx.json files')
    parser.add_argument('--output-dir', '-o', type=str, default='constraints',
                       help='Output directory for constraint files')
    parser.add_argument('--scene-id', '-i', type=int, default=1,
                       help='Starting scene index (1-based)')
    parser.add_argument('--feedback-dir', type=str,
                       help='Directory containing feedback for GPT')
    args = parser.parse_args()


    idx = args.scene_id
    feedback = ""
    # Load feedback from file if it exists
    feedback_path = Path(args.feedback_dir) / f"feedback_{idx:04d}.txt"
    if feedback_path.exists():
        try:
            with open(feedback_path, 'r', encoding='utf-8') as f:
                feedback = f.read().strip()
        except Exception as e:
            print(f"Error reading feedback from {feedback_path}: {e}")
    else:
        print(f"Warning: Feedback file {feedback_path} not found. Using empty feedback.")
    if not feedback:
        print("No feedback provided")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    # print(f"Output directory: {output_dir.absolute()}")
    
    
    scene_data_file = (
        Path(args.scene_data_dir)
        / f"scene_dfs_result_{idx:04d}.json"
    )

    if not scene_data_file.exists():
        print(f"⚠️  Scene data file not found: {scene_data_file}")
    
    scene_data = load_scene_data(str(scene_data_file))
    if not scene_data:
        print(f"⚠️  No valid scene data found for scene {idx}. Exiting.")
        return



    generate_constraints_for_scene(
        idx,
        scene_data, 
        output_dir, 
        feedback
    )



if __name__ == "__main__":
    main() 