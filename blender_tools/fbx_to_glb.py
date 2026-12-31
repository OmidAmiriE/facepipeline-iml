"""
Standalone Blender utility: converts an FBX head (with blendshapes) into a .glb for the panel's
Face view window.

Like get_shapes.py, this needs Blender's own Python (bpy), so run it with Blender, not the project venv:
    blender --background --python blender_tools/fbx_to_glb.py -- path/to/head.fbx [path/to/head.glb]

The output keeps the mesh and its shape keys (blendshapes) and their names. Animations, cameras and
lights are left out. Without a second path it writes next to the FBX with the .glb extension.
"""

import sys
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if not argv:
    sys.exit("usage: blender --background --python fbx_to_glb.py -- head.fbx [head.glb]")
src = Path(argv[0]).resolve()
dst = Path(argv[1]).resolve() if len(argv) > 1 else src.with_suffix(".glb")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(src))

shape_count = 0
for obj in bpy.context.scene.objects:
    if obj.type == "MESH" and obj.data.shape_keys:
        shape_count += len(obj.data.shape_keys.key_blocks) - 1  # minus 'Basis'

bpy.ops.export_scene.gltf(
    filepath=str(dst),
    export_format="GLB",
    export_morph=True,          # shape keys -> morph targets (names go in extras.targetNames)
    export_morph_normal=True,
    export_animations=False,
    export_cameras=False,
    export_lights=False,
    export_apply=False,         # applying modifiers would drop the shape keys
)

print("\n" + "=" * 50)
print(f"Wrote {dst}")
print(f"Shape keys exported: {shape_count}")
print("=" * 50)
