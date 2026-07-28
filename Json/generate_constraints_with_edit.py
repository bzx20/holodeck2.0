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

def load_scene_descriptions(json_file_path: str) -> List[str]:
    """
    Load scene descriptions from JSON file
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        descriptions = []
        if isinstance(data, dict):
            # Handle the format from scene_descriptions_all.json
            for category, category_descriptions in data.items():
                if isinstance(category_descriptions, list):
                    descriptions.extend(category_descriptions)
        elif isinstance(data, list):
            # Handle direct list format
            descriptions = data
        else:
            raise ValueError("Invalid JSON format")
        
        return descriptions
    except Exception as e:
        print(f"Error loading descriptions from {json_file_path}: {e}")
        return []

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


def generate_spatial_relationships_with_gpt(description: str, scene_data: Dict[str, Any], scene_img_path: Path, edit_instructions: str, last_constraint_content: List[Dict[str, str]]) -> List[Dict[str, str]]:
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
You are a spatial relationship analyzer. Given a scene description and a list of objects with their IDs, generate spatial constraints between the objects.

Scene Description:
{description}

Available Objects:
{objects_text}

Last time, the following constraints were generated:
{last_constraint_content}

Edit Instructions:
{edit_instructions}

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
1. Only include meaningful spatial relationships that match the description
2. Use the exact object IDs from the available objects list
3. Focus on the most important spatial relationships
4. Avoid redundant relationships
5. Return only valid JSON, no additional text
6. For example, if the scene description mentions "a chair to the right of a table", the relation should be right of, with the chair as the source and the table as the target.
7. An object should either choose to be on the ground(default, no need to specify as a constraint) or on/above another object.
8. Use "on" when one object is physically resting on the surface of another object. Use "above" only when the object is floating or suspended in the air above another object, not touching it. If an object is on the ground, do not specify any "on" or "above" relation when it is the source.

Generate the constraints:
"""
        
        
        # Call GPT
        response = client.chat.completions.create(
            model="o3-2025-04-16",
            messages=[
                {
                    "role": "system",
                    "content": ("You are a spatial relationship analyzer. Generate valid JSON constraints based on scene descriptions, object information and the reference image."
                    "Output the constraints in a strict sequence: once an object has appeared as a target, it must not later appear as a source."
                    "For each object, output all of its source-type constraints in true consecutive order in the list — they must be physically adjacent without any other constraints interleaved.")
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url":{"url": f"data:image/png;base64,{encode_image(scene_img_path)}"}}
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

def generate_constraints_for_scene(scene_index: int, description: str, scene_data: Dict[str, Any], output_dir: Path, scene_img_path: Path, edit_instructions: str, last_constraint_content: List[Dict[str, str]]) -> bool:
    """
    Generate constraints for a single scene using GPT
    """
    try:
        print(f"Generating constraints for scene {scene_index}...")
        
        # Generate spatial relationships using GPT
        relationships = generate_spatial_relationships_with_gpt(description, scene_data, scene_img_path, edit_instructions, last_constraint_content)
        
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
    parser.add_argument('--descriptions', '-d', type=str, required=True,
                       help='Path to JSON file containing scene descriptions')
    parser.add_argument('--scene-data-dir', '-s', type=str, required=True,
                       help='Directory containing /scene_xxxx/scene.json files')
    parser.add_argument('--output', '-o', type=str, default='constraints',
                       help='Output directory for constraint files')
    parser.add_argument('--scene-id', '-i', type=int, default=1,
                       help='Starting scene index (1-based)')
    parser.add_argument('--edit-instructions-dir', type=str,
                       help='Directory containing edit instructions for GPT')
    args = parser.parse_args()


    idx = args.scene_id
    edit_instructions = ""
    # Load edit instructions from file if it exists
    edit_instructions_path = Path(args.edit_instructions_dir) / f"edit_instructions_{idx:04d}.txt"
    if edit_instructions_path.exists():
        try:
            with open(edit_instructions_path, 'r', encoding='utf-8') as f:
                edit_instructions = f.read().strip()
        except Exception as e:
            print(f"Error reading edit instructions from {edit_instructions_path}: {e}")
    else:
        print(f"Warning: Edit instructions file {edit_instructions_path} not found. Using empty instructions.")
    if not edit_instructions:
        print("No edit instructions provided")
    
    edit_instructions = "The constraint(s) of " + edit_instructions + " caused bad results in the previous generated constraints. Please fix the relevant constraints to avoid the issues.\n\n"

    last_constraint_file = (Path(args.output) / f"constraint_{idx:04d}.json")
    last_constraint_content = []
    if last_constraint_file.exists():
        try:
            with open(last_constraint_file, 'r', encoding='utf-8') as f:
                last_constraint_content = json.load(f)
        except Exception as e:
            print(f"Error reading last constraint file {last_constraint_file}: {e}")


    # Load scene descriptions
    descriptions = load_scene_descriptions(args.descriptions)
    if not descriptions:
        print("No descriptions loaded. Exiting.")
        return
    print("scene description: ", descriptions[idx - 1] if idx - 1 < len(descriptions) else "N/A")

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    print(f"Output directory: {output_dir.absolute()}")
    

    
    scene_data_file = (
        Path(args.scene_data_dir)
        / f"scene_{idx :04d}"
        / "scene.json"
    )

    if not scene_data_file.exists():
        print(f"⚠️  Scene data file not found: {scene_data_file}")
    
    scene_data = load_scene_data(str(scene_data_file))
    if not scene_data:
        print(f"⚠️  No valid scene data found for scene {idx}. Exiting.")
        return
    
    scene_img_path = (
        Path(args.scene_data_dir)
        / f"scene_{idx :04d}"
        / "reference.png"
    )

    if idx - 1 < len(descriptions) and idx - 1 >= 0:
        generate_constraints_for_scene(
            idx, 
            descriptions[idx - 1], 
            scene_data, 
            output_dir, 
            scene_img_path, 
            edit_instructions, 
            last_constraint_content
        )
    else:
        print(f"⚠️  Invalid scene index {idx}. No description available.")
        return

    print("Last constraint content:", last_constraint_content)
    print("Edit instructions:", edit_instructions)

if __name__ == "__main__":
    main() 