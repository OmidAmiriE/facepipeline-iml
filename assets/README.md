# 3D Head Assets (`.glb`)

The 3D face preview window (`facepipeline/panel/face_view.py`) and the interactive exhibition kiosk (`exhibition/exhibit_app.py`) render any **glTF Binary (`.glb`)** head mesh that includes **ARKit-compatible blendshapes** (morph targets).

Proprietary Character Creator meshes used during development are intentionally omitted from this repository to respect third-party asset licenses.

## Using Your Own 3D Head

1. **Direct `.glb` file**: Place any ARKit-rigged `.glb` head inside `assets/` and select it in the Enrollment Panel via **Choose head (.glb)** (or set `"face_model_path"` in `settings.json` / `exhibition/exhibit_settings.json`).
2. **Convert a generic FBX head**:
   ```bash
   blender --background --python blender_tools/fbx_to_glb.py -- path/to/head.fbx assets/my_head.glb
   ```
3. **Convert a Reallusion Character Creator (CC3/CC4) FBX**:
   ```bash
   blender --background --python blender_tools/cc_head_to_glb.py -- path/to/character.fbx assets/my_head.glb
   ```
   This script strips clothes/hair/skeleton, builds the 52 ARKit blendshapes (including baking jaw and eye-bone rotations into morph targets), and exports a lightweight clay-shaded head.
4. **Inspect blendshape names in an FBX**:
   ```bash
   blender --background --python blender_tools/get_shapes.py -- path/to/model.fbx
   ```
