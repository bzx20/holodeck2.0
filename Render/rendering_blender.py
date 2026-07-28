import argparse
import math
import os
import random
import sys
from typing import Callable, Dict, Generator, Literal, Optional, Tuple

import bpy
import numpy as np
from PIL import Image
from mathutils import Vector, Euler
import json

# Map file extensions to the corresponding Blender import operators
IMPORT_FUNCTIONS: Dict[str, Callable] = {
    "obj": bpy.ops.wm.obj_import,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "usd": bpy.ops.import_scene.usd,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.import_mesh.stl,
    "usda": bpy.ops.import_scene.usda,
    "dae": bpy.ops.wm.collada_import,
    "ply": bpy.ops.import_mesh.ply,
    "abc": bpy.ops.wm.alembic_import,
    "blend": bpy.ops.wm.append,
}


def add_ground_plane(texture_path: str):
    """Create a large tiled ground plane under the scene using the given texture."""
    import bpy, os
    from mathutils import Vector

    # Compute scene bounding box and derive base tile size
    bbox_min, bbox_max = scene_bbox()
    tile_width = (bbox_max.x - bbox_min.x) * 2
    tile_depth = (bbox_max.y - bbox_min.y) * 2
    scene_center = (bbox_min + bbox_max) / 2

    # Number of tiles to repeat across the plane
    repeat_tiles = 10

    # Add a plane at scene center and scale it to cover all objects
    bpy.ops.mesh.primitive_plane_add(
        size=1, 
        enter_editmode=False,
        location=(scene_center.x, scene_center.y, 0)
    )
    plane = bpy.context.active_object
    plane.name = "GroundPlane"
    plane.scale = (tile_width * repeat_tiles, tile_depth * repeat_tiles, 1)

    # Create a new material with nodes for the ground texture
    material = bpy.data.materials.new("GroundMaterial")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links

    # Remove default nodes
    for node in list(nodes):
        nodes.remove(node)

    # Create shader nodes
    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-800, 0)
    mapping = nodes.new(type="ShaderNodeMapping")
    mapping.location = (-600, 0)
    image_node = nodes.new(type="ShaderNodeTexImage")
    image_node.location = (-400, 0)
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (-200, 0)
    output = nodes.new(type="ShaderNodeOutputMaterial")
    output.location = (0, 0)

    # Load the image texture and set it to repeat
    image_node.image = bpy.data.images.load(os.path.abspath(texture_path), check_existing=True)
    image_node.extension = 'REPEAT'

    # Set the mapping node to tile the texture
    mapping.inputs['Scale'].default_value = (repeat_tiles, repeat_tiles, 1.0)

    # Connect nodes: UV -> Mapping -> Image -> BSDF -> Output
    links.new(tex_coord.outputs['UV'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], image_node.inputs['Vector'])
    links.new(image_node.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])

    # Assign material to the plane
    plane.data.materials.append(material)

    # Ensure the plane has UV coordinates for proper tiling
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")


def reset_cameras() -> None:
    """Delete all existing cameras and add a new default camera."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="CAMERA")
    bpy.ops.object.delete()
    bpy.ops.object.camera_add()
    cam = bpy.context.active_object
    cam.name = "Camera"
    bpy.context.scene.camera = cam


def sample_spherical(
    radius_min: float = 1.5,
    radius_max: float = 2.0,
    max_z: float = 1.6,
    min_z: float = -0.75
) -> np.ndarray:
    """
    Randomly sample a point on a spherical shell between radius_min and radius_max,
    constrained by z-axis limits.
    """
    while True:
        direction = np.random.uniform(-1, 1, 3)
        distance = np.random.uniform(radius_min, radius_max)
        direction = direction / np.linalg.norm(direction) * distance
        if min_z < direction[2] < max_z:
            return direction


def compute_safe_distance(camera, radius: float = None) -> float:
    """
    Estimate a camera distance so that the scene's bounding sphere fits fully in view,
    with a safety margin.
    """
    bbox_min, bbox_max = scene_bbox()
    diagonal = (Vector(bbox_max) - Vector(bbox_min)).length
    scene_radius = diagonal / 2

    # Compute distance from field of view and aspect ratio
    fov_y = camera.data.angle
    aspect = (
        bpy.context.scene.render.resolution_x /
        bpy.context.scene.render.resolution_y
    )
    distance = scene_radius / math.tan(fov_y / 2) / math.cos(math.atan(aspect))

    # Add 20% margin to avoid clipping
    return distance * 1.2


def fixed_camera(
    elevation_deg: float = 35.0,
    azimuth_deg: float = 45.0
) -> bpy.types.Object:
    """
    Position the camera at a fixed spherical coordinate defined by elevation and azimuth,
    ensuring the entire scene is framed.
    """
    cam = bpy.data.objects["Camera"]
    elev = math.radians(elevation_deg)
    azim = math.radians(azimuth_deg)

    # Direction on the unit sphere
    x = math.cos(elev) * math.cos(azim)
    y = math.cos(elev) * math.sin(azim)
    z = math.sin(elev)
    direction = Vector((x, y, z))

    # Compute distance so that the scene fits in view
    distance = compute_safe_distance(cam)

    # Calculate scene center
    bbox_min, bbox_max = scene_bbox()
    scene_center = (Vector(bbox_min) + Vector(bbox_max)) / 2

    # Place camera at scene_center + direction * distance
    cam.location = scene_center + direction * distance

    return cam


def create_light(
    name: str,
    light_type: Literal['POINT', 'SUN', 'SPOT', 'AREA'],
    location: Tuple[float, float, float],
    rotation: Tuple[float, float, float],
    energy: float
) -> bpy.types.Object:
    """Create a light object with the given parameters and link it to the scene."""
    light_data = bpy.data.lights.new(name=name, type=light_type)
    light_obj = bpy.data.objects.new(name, light_data)
    bpy.context.collection.objects.link(light_obj)
    light_obj.location = location
    light_obj.rotation_euler = rotation
    light_data.energy = energy
    return light_obj


def randomize_lighting() -> None:
    """Clear existing lights and add a standard key/fill/rim/back lighting setup."""
    # Remove all current lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()

    # Key light (main directional light)
    create_light(
        name='Key_Light',
        light_type='SUN',
        location=(0, 0, 0),
        rotation=(0.7854, 0, -0.7854),
        energy=random.choice([3, 4, 5])
    )
    # Fill light (softens shadows)
    create_light(
        name='Fill_Light',
        light_type='SUN',
        location=(0, 0, 0),
        rotation=(0.7854, 0, 2.3562),
        energy=random.choice([2, 3, 4])
    )
    # Rim light (highlights edges)
    create_light(
        name='Rim_Light',
        light_type='SUN',
        location=(0, 0, 0),
        rotation=(-0.7854, 0, -3.9270),
        energy=random.choice([3, 4, 5])
    )
    # Back light (separates object from background)
    create_light(
        name='Back_Light',
        light_type='SUN',
        location=(0, 0, 0),
        rotation=(3.1416, 0, 0),
        energy=random.choice([1, 2, 3])
    )


def reset_scene() -> None:
    """Remove all non-camera/non-light objects and clear all materials and images."""
    # Delete meshes and armatures
    for obj in list(bpy.data.objects):
        if obj.type not in {'CAMERA', 'LIGHT'}:
            bpy.data.objects.remove(obj, do_unlink=True)
    # Remove all materials
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    # Remove all textures
    for tex in list(bpy.data.textures):
        bpy.data.textures.remove(tex)
    # Remove all images
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)


def load_object(object_path: str) -> None:
    """
    Import a 3D model based on its file extension, applying any necessary
    import operator options and handling special cases.
    """
    ext = os.path.splitext(object_path)[1].lower().lstrip(".")
    if not ext or ext not in IMPORT_FUNCTIONS:
        raise ValueError(f"Unsupported file type: {object_path}")

    # Handle USDZ with a separate plugin if needed
    if ext == "usdz":
        script_dir = os.path.dirname(os.path.realpath(__file__))
        usdz_zip = os.path.join(script_dir, "io_scene_usdz.zip")
        bpy.ops.preferences.addon_install(filepath=usdz_zip)
        bpy.ops.preferences.addon_enable(module="io_scene_usdz")
        from io_scene_usdz.import_usdz import import_usdz
        import_usdz(
            bpy.context, filepath=object_path,
            materials=True, animations=True
        )
        return

    import_op = IMPORT_FUNCTIONS[ext]
    kwargs = {"filepath": object_path}

    # Enable vertex merging for glTF formats if supported
    if ext in {"glb", "gltf"} and "merge_vertices" in {
        p.identifier for p in import_op.get_rna_type().properties
    }:
        kwargs["merge_vertices"] = True

    # Add axis conversion if supported by the operator
    props = {p.identifier for p in import_op.get_rna_type().properties}
    if "axis_forward" in props and "axis_up" in props:
        kwargs.update(axis_forward="-Y", axis_up="Z")

    # Special handling for .blend files: clear meshes first
    if ext == "blend":
        bpy.ops.object.mode_set(mode="OBJECT")
        reset_cameras()
        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.object.select_by_type(type="MESH")
        bpy.ops.object.delete()

    # Execute the import operation
    import_op(**kwargs)


def scene_bbox(
    single_obj: Optional[bpy.types.Object] = None,
    ignore_matrix: bool = False
) -> Tuple[Vector, Vector]:
    """
    Compute the world-space bounding box (min and max corners) of all mesh objects
    in the scene, or of a single object if provided.
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found_mesh = False

    objects = (
        [single_obj] if single_obj is not None
        else list(bpy.context.scene.objects)
    )
    for obj in objects:
        if obj.type == "MESH":
            found_mesh = True
            for corner in obj.bound_box:
                point = Vector(corner)
                if not ignore_matrix:
                    point = obj.matrix_world @ point
                bbox_min = tuple(min(a, b) for a, b in zip(bbox_min, point))
                bbox_max = tuple(max(a, b) for a, b in zip(bbox_max, point))

    if not found_mesh:
        raise RuntimeError("No mesh objects found in scene for bounding box.")

    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene() -> None:
    """
    Center the scene objects and uniformly scale them to fit within a unit cube
    of size [-0.5, 0.5] along each axis.
    """
    # Group all root objects under a new empty parent if multiple roots exist
    roots = [o for o in bpy.context.scene.objects if not o.parent]
    if len(roots) > 1:
        parent_empty = bpy.data.objects.new('ParentEmpty', None)
        bpy.context.scene.collection.objects.link(parent_empty)
        for obj in roots:
            if obj != parent_empty:
                obj.parent = parent_empty

    bbox_min, bbox_max = scene_bbox()
    max_dim = max((bbox_max - bbox_min))
    scale_factor = 1.0 / max_dim

    # Scale all root objects
    for obj in [o for o in bpy.context.scene.objects if not o.parent]:
        obj.scale *= scale_factor
    bpy.context.view_layer.update()

    # Recompute bounding box and translate to center at origin
    bbox_min, bbox_max = scene_bbox()
    center_offset = -(bbox_min + bbox_max) / 2
    for obj in [o for o in bpy.context.scene.objects if not o.parent]:
        obj.matrix_world.translation += center_offset

    # Ensure camera is not parented
    bpy.ops.object.select_all(action='DESELECT')
    bpy.data.objects['Camera'].parent = None


_mesh_singletons: Dict[str, bpy.types.Mesh] = {}


def align_axes_to_world(obj: bpy.types.Object):
    """
    Apply the object's rotation to its geometry so that its local axes align
    with world axes, resetting rotation to zero.
    """
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(
        location=False,  # keep world position
        rotation=True,   # bake rotation into vertices
        scale=False      # leave scale unchanged
    )
    obj.select_set(False)


def render_object(
    scene_json_path: str,
    output_dir: str,
    background_img: str
) -> None:
    """
    Load a scene description from JSON, import and place models,
    configure lighting and camera, add ground plane, and save .blend file.
    """
    reset_scene()
    os.makedirs(output_dir, exist_ok=True)

    with open(scene_json_path, 'r') as f:
        scene_data = json.load(f)

    # Iterate over each item in the scene description
    for item in scene_data.get('items', []):
        filepath = item.get('filepath')
        if not filepath or not os.path.exists(filepath):
            print(f"⚠️  Skipping item {item.get('id')}: file not found")
            continue

        bpy.ops.object.select_all(action='DESELECT')
        # Import the model file
        load_object(filepath)

        # Collect imported meshes or armatures
        imported_objs = [
            o for o in bpy.context.selected_objects
            if o.type in {'MESH', 'ARMATURE'}
        ]
        if not imported_objs:
            continue

        model_name = item.get('name', f"Model_{item.get('id', 'unknown')}")

        # Align axes and rename each imported object
        for obj in imported_objs:
            align_axes_to_world(obj)
            obj.name = model_name

        # Join all imported parts into one object
        bpy.ops.object.select_all(action='DESELECT')
        for obj in imported_objs:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = imported_objs[0]
        bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active

        # Scale the joined mesh to match target size in JSON
        target_size = item['size']
        current_dims = joined.dimensions
        scale_factor = target_size['z'] / current_dims.z
        joined.scale *= scale_factor
        bpy.context.view_layer.update()

        # Set origin to geometry center for accurate placement
        bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
        bpy.context.view_layer.update()

        # Apply rotation specified in JSON (degrees)
        rotation = item.get('rotation', {'x': 0, 'y': 0, 'z': 0})
        joined.rotation_mode = 'XYZ'
        joined.rotation_euler = Euler((
            math.radians(rotation['x']),
            math.radians(rotation['y']),
            math.radians(rotation['z'])
        ), 'XYZ')
        bpy.context.view_layer.update()

        # Compute geometry center after rotation
        bbox_min, bbox_max = scene_bbox(joined, ignore_matrix=False)
        geometry_center = (bbox_min + bbox_max) / 2

        # Translate the mesh to its target position
        position = item['position']
        offset = Vector((position['x'], position['y'], position['z'])) - geometry_center
        joined.matrix_world.translation += offset

    # Configure the camera parameters
    cam = bpy.data.objects['Camera']
    cam.data.angle = math.radians(60)
    cam.data.lens = 35
    cam.data.sensor_width = 32

    # Apply normalization and lighting
    randomize_lighting()
    fixed_camera(elevation_deg=30, azimuth_deg=-90)

    # Add textured ground plane
    add_ground_plane(background_img)

    # Save the entire Blender scene packed into a single .blend file
    scene_id = os.path.basename(output_dir)
    blend_path = os.path.join(output_dir, f'full_scene_{scene_id}.blend')
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"✅ Blender scene saved to {blend_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Batch render Objaverse models and compute CLIP embeddings'
    )
    parser.add_argument(
        '--input_dir', required=True,
        help='Directory containing 3D model JSON files'
    )
    parser.add_argument(
        '--output_dir', required=True,
        help='Directory where renders and .blend files will be saved'
    )
    parser.add_argument(
        '--reference_dir', required=True,
        help='Directory containing reference background images'
    )
    parser.add_argument(
        '--scene_idx', type=int, default=None,
        help='Specific scene index to process'
    )
    parser.add_argument(
        '--start_idx', type=int, default=1,
        help='Starting index for batch processing'
    )
    parser.add_argument(
        '--end_idx', type=int, default=1,
        help='Ending index for batch processing'
    )
    parser.add_argument(
        '--engine', choices=['CYCLES', 'BLENDER_EEVEE_NEXT'],
        default='CYCLES', help='Render engine to use'
    )

    # Parse arguments after the '--' separator in Blender
    try:
        argv = sys.argv[sys.argv.index('--') + 1:]
    except ValueError:
        argv = []
    args = parser.parse_args(argv)

    scene = bpy.context.scene
    render = scene.render

    # Enable GPU rendering when using Cycles engine
    if args.engine == 'CYCLES':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'  # Use CUDA for NVIDIA GPUs
        prefs.get_devices()
        for device in prefs.devices:
            device.use = True
        scene.cycles.device = 'GPU'

    render.engine = args.engine
    render.image_settings.file_format = 'PNG'
    render.image_settings.color_mode = 'RGBA'
    render.image_settings.color_depth = '16'
    render.resolution_x = 3840
    render.resolution_y = 2160
    render.resolution_percentage = 100

    # Set Cycles sampling settings
    scene.cycles.samples = 1024
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = 3
    scene.cycles.transmission_bounces = 3
    scene.cycles.filter_width = 0.01
    scene.cycles.use_denoising = True
    scene.render.film_transparent = False

    # Determine scene indices to process
    if args.scene_idx is not None:
        indices = [args.scene_idx]
    else:
        indices = range(args.start_idx, args.end_idx + 1)

    # Process each scene in the specified range
    for scene_idx in indices:
        input_file = os.path.join(
            args.input_dir, f'scene_dfs_result_{scene_idx:04d}.json'
        )
        output_subdir = os.path.join(args.output_dir, f'{scene_idx:04d}')
        background_img = os.path.join(
            args.reference_dir, f'scene_{scene_idx:04d}', 'background.png'
        )

        render_object(
            scene_json_path=input_file,
            output_dir=output_subdir,
            background_img=background_img
        )
