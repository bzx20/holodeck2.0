import sys
import json
from pathlib import Path
import re

def to_snake_case(name: str) -> str:
    s = name.lower()
    s = re.sub(r'[^a-z0-9]+', '_', s)
    s = re.sub(r'__+', '_', s)
    return s.strip('_')

def process_scene_json(json_path: Path):
    data = json.loads(json_path.read_text(encoding='utf-8'))
    items = data.get('items', [])
    if not items:
        return 0

    # Determine the corresponding Assets directory by replacing 'Json/references' with 'Assets'
    scene_dir = json_path.parent
    assets_dir = Path(str(scene_dir).replace('Json/references', 'Assets'))

    for item in items:
        name_snake = to_snake_case(item.get('name', ''))
        # Find .glb files matching the pattern *_<name>_textured.glb
        hits = list(assets_dir.glob(f"*_{name_snake}_textured.glb"))
        if hits:
            # Use the first matching file found
            item['filepath'] = str(hits[0])
        else:
            # Set to None if no matching file is found
            item['filepath'] = None

    # Write the updated JSON back to file
    json_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding='utf-8'
    )
    return len(items)

def main():
    if len(sys.argv) not in (2, 4):
        print(f"Usage: {sys.argv[0]} /path/to/Json/references [start_id end_id]")
        sys.exit(1)

    refs_dir = Path(sys.argv[1])
    if not refs_dir.is_dir():
        print(f"Error: directory {refs_dir} does not exist")
        sys.exit(1)

    # Parse optional start/end scene range parameters
    start_id = end_id = None
    if len(sys.argv) == 4:
        try:
            start_id = int(sys.argv[2])
            end_id   = int(sys.argv[3])
        except ValueError:
            print("Error: start_id and end_id must be integers")
            sys.exit(1)

    total = 0
    for sub in refs_dir.iterdir():
        # Only process directories named 'scene_XXXX'
        if not sub.name.startswith("scene_"):
            continue

        # If a range is specified, filter by scene ID
        if start_id is not None:
            sid = int(sub.name.split("_")[1])
            if sid < start_id or sid > end_id:
                continue

        scene_json = sub / 'scene.json'
        if scene_json.is_file():
            n = process_scene_json(scene_json)
            print(f"{sub.name}: updated {n} items")
            total += n

    print(f"✅ Done: processed {total} items")

if __name__ == '__main__':
    main()
