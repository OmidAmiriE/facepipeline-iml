"""
Standalone Blender utility: lists all blendshape/shape-key names from an
FBX file.

This is NOT part of the facepipeline package and can't be imported into it -
it depends on `bpy`, which only exists inside Blender's own bundled Python
interpreter, so it stays here as a sibling script instead.

Run with Blender's own Python, not your regular venv:
    blender --background --python blender_tools/get_shapes.py -- path/to/model.fbx
"""

import bpy
import sys

# 1. Parse the command line arguments to get the FBX path
argv = sys.argv
argv = argv[argv.index("--") + 1:]
fbx_path = argv[0]

# 2. Clear the default Blender scene (delete the default cube, camera, etc.)
bpy.ops.wm.read_factory_settings(use_empty=True)

# 3. Import the FBX
bpy.ops.import_scene.fbx(filepath=fbx_path)

blendshapes = []

# 4. Loop through all objects in the scene
for obj in bpy.context.scene.objects:
    if obj.type == 'MESH' and obj.data.shape_keys:
        # Loop through the shape keys (blendshapes)
        for key_block in obj.data.shape_keys.key_blocks:
            # Skip the 'Basis' key, which is just the default neutral face
            if key_block.name != "Basis":
                blendshapes.append(key_block.name)

print("\n" + "="*50)
print(f"FOUND {len(blendshapes)} BLENDSHAPES")
print("="*50)

print("\n--- Python List (Copy/Paste this into your dictionary) ---")
print(blendshapes)
print("\n" + "="*50 + "\n")
