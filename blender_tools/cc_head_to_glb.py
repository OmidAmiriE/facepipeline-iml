"""
Standalone Blender utility: turns a Character Creator (CC3/CC4, Reallusion) character FBX into a
light head-only .glb for the panel's Face view window.

What it does:
  - keeps the face parts: the body mesh cut off at the neck, the eyes (without the corneas), the
    teeth and the tongue. Clothes, shoes, hair, jewellery, eyelash cards and the transparent eye
    overlays (EyeOcclusion, TearLine) are dropped, since they don't draw well as plain clay.
  - builds the 52 ARKit blendshapes from the CC shape keys (e.g. browInnerUp = Brow_Raise_Inner_L +
    Brow_Raise_Inner_R) and removes the rest, so the file only holds what the panel sends.
  - CC opens the jaw and turns the eyes with bones, not shape keys. The script adds the jaw-bone turn
    to jawOpen (face, teeth, tongue) and turns each eyeball about its centre for the eyeLook keys,
    so they move in the viewer too. The eyes get a plain dark iris so you can see where they look.
  - gives every part a plain colour (no textures) and removes the skeleton.

Needs Blender's Python (bpy). Run with Blender, or with the `bpy` pip package:
    blender --background --python blender_tools/cc_head_to_glb.py -- character.fbx [head.glb]
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

# ARKit name -> the CC shape keys that make it up (summed).
CC_TO_ARKIT = {
    "browDownLeft": ["Brow_Drop_L"], "browDownRight": ["Brow_Drop_R"],
    "browInnerUp": ["Brow_Raise_Inner_L", "Brow_Raise_Inner_R"],
    "browOuterUpLeft": ["Brow_Raise_Outer_L"], "browOuterUpRight": ["Brow_Raise_Outer_R"],
    "cheekPuff": ["Cheek_Puff_L", "Cheek_Puff_R"],
    "cheekSquintLeft": ["Cheek_Raise_L"], "cheekSquintRight": ["Cheek_Raise_R"],
    "eyeBlinkLeft": ["Eye_Blink_L"], "eyeBlinkRight": ["Eye_Blink_R"],
    "eyeLookDownLeft": ["Eye_L_Look_Down"], "eyeLookDownRight": ["Eye_R_Look_Down"],
    "eyeLookInLeft": ["Eye_L_Look_R"], "eyeLookInRight": ["Eye_R_Look_L"],
    "eyeLookOutLeft": ["Eye_L_Look_L"], "eyeLookOutRight": ["Eye_R_Look_R"],
    "eyeLookUpLeft": ["Eye_L_Look_Up"], "eyeLookUpRight": ["Eye_R_Look_Up"],
    "eyeSquintLeft": ["Eye_Squint_L"], "eyeSquintRight": ["Eye_Squint_R"],
    "eyeWideLeft": ["Eye_Wide_L"], "eyeWideRight": ["Eye_Wide_R"],
    "jawForward": ["Jaw_Forward"], "jawLeft": ["Jaw_L"], "jawRight": ["Jaw_R"], "jawOpen": ["Jaw_Open"],
    "mouthClose": ["Mouth_Close"],
    "mouthDimpleLeft": ["Mouth_Dimple_L"], "mouthDimpleRight": ["Mouth_Dimple_R"],
    "mouthFrownLeft": ["Mouth_Frown_L"], "mouthFrownRight": ["Mouth_Frown_R"],
    "mouthFunnel": ["Mouth_Funnel_Up_L", "Mouth_Funnel_Up_R", "Mouth_Funnel_Down_L", "Mouth_Funnel_Down_R"],
    "mouthLeft": ["Mouth_L"], "mouthRight": ["Mouth_R"],
    "mouthLowerDownLeft": ["Mouth_Down_Lower_L"], "mouthLowerDownRight": ["Mouth_Down_Lower_R"],
    "mouthPressLeft": ["Mouth_Press_L"], "mouthPressRight": ["Mouth_Press_R"],
    "mouthPucker": ["Mouth_Pucker_Up_L", "Mouth_Pucker_Up_R", "Mouth_Pucker_Down_L", "Mouth_Pucker_Down_R"],
    "mouthRollLower": ["Mouth_Roll_In_Lower_L", "Mouth_Roll_In_Lower_R"],
    "mouthRollUpper": ["Mouth_Roll_In_Upper_L", "Mouth_Roll_In_Upper_R"],
    "mouthShrugLower": ["Mouth_Shrug_Lower"], "mouthShrugUpper": ["Mouth_Shrug_Upper"],
    "mouthSmileLeft": ["Mouth_Smile_L"], "mouthSmileRight": ["Mouth_Smile_R"],
    "mouthStretchLeft": ["Mouth_Stretch_L"], "mouthStretchRight": ["Mouth_Stretch_R"],
    "mouthUpperUpLeft": ["Mouth_Up_Upper_L"], "mouthUpperUpRight": ["Mouth_Up_Upper_R"],
    "noseSneerLeft": ["Nose_Sneer_L"], "noseSneerRight": ["Nose_Sneer_R"],
    "tongueOut": ["Tongue_Out"],
}

COLORS = {  # plain colours, linear RGB
    "skin": (0.86, 0.72, 0.64), "eye": (0.93, 0.92, 0.90), "iris": (0.22, 0.15, 0.11),
    "hair": (0.16, 0.11, 0.08),
    "teeth": (0.95, 0.93, 0.86), "tongue": (0.72, 0.38, 0.38),
}
EYE_H_DEG, EYE_V_DEG = 30.0, 25.0  # how far the eyes turn at eyeLook = 1
IRIS_DEG = 27.0  # iris size, as the angle from the front of the eyeball
JAW_DEG = 22.0  # how far the jaw bone turns at jawOpen = 1
WITH_FACE_DETAIL = True  # eyebrows and lips from the skin texture
WITH_HAIR_CAP = True     # a solid cap from the scalp of the hair mesh (no hair strands)


def find(name):
    """The mesh called name (ignoring a Blender '.001'-style suffix)."""
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and o.name.split(".")[0] == name:
            return o
    return None


def eval_coords(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    me = obj.evaluated_get(dg).to_mesh()
    co = [v.co.copy() for v in me.vertices]
    obj.evaluated_get(dg).to_mesh_clear()
    return co


def ensure_basis(obj):
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)


def add_posed_key(obj, arm, bone, rot_euler, name, only=None):
    """Adds to shape key 'name' on obj (made if missing) the change in shape when 'bone' is rotated by
    rot_euler (bone-local axes). Only the vertices in 'only' are changed, if given."""
    import numpy as np
    pb = arm.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    rest = np.array([tuple(c) for c in eval_coords(obj)], np.float32)
    pb.rotation_euler = rot_euler
    bpy.context.view_layer.update()
    posed = np.array([tuple(c) for c in eval_coords(obj)], np.float32)
    pb.rotation_euler = Euler((0, 0, 0))
    bpy.context.view_layer.update()
    delta = posed - rest
    if only is not None:
        mask = np.zeros(len(delta), bool)
        mask[list(only)] = True
        delta[~mask] = 0
    ensure_basis(obj)
    n = len(obj.data.vertices)
    if name not in obj.data.shape_keys.key_blocks:
        obj.shape_key_add(name=name, from_mix=False)
    co = np.empty(n * 3, np.float32)
    obj.data.shape_keys.key_blocks[name].data.foreach_get("co", co)
    co += delta.reshape(-1)
    obj.data.shape_keys.key_blocks[name].data.foreach_set("co", co)
    obj.data.update()


def rotated_key(obj, verts, axis, deg, name):
    """Shape key 'name' on obj that turns the given vertices (one eyeball) about their own centre,
    about a world axis ('X' or 'Z')."""
    import numpy as np
    from mathutils import Matrix
    ensure_basis(obj)
    n = len(obj.data.vertices)
    base = np.empty(n * 3, np.float32)
    obj.data.shape_keys.key_blocks[0].data.foreach_get("co", base)
    base = base.reshape(-1, 3)
    mw = np.array(obj.matrix_world, np.float64)
    mwi = np.linalg.inv(mw)
    idx = np.array(sorted(verts))
    w = base[idx] @ mw[:3, :3].T + mw[:3, 3]
    c = (w.min(0) + w.max(0)) / 2
    r = np.array(Matrix.Rotation(math.radians(deg), 3, axis), np.float64)
    w2 = (w - c) @ r.T + c
    out = base.copy()
    out[idx] = (w2 @ mwi[:3, :3].T + mwi[:3, 3]).astype(np.float32)
    obj.shape_key_add(name=name, from_mix=False)
    obj.data.shape_keys.key_blocks[name].data.foreach_set("co", out.reshape(-1))
    obj.data.update()


def best_axis(obj, arm, bone, verts, direction, probe_deg=10.0):
    """The bone-local rotation axis/sign that moves the given vertices most along 'direction' (world)."""
    pb = arm.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    rest = eval_coords(obj)
    best = None
    for ax in range(3):
        for sign in (1, -1):
            e = [0.0, 0.0, 0.0]
            e[ax] = math.radians(probe_deg) * sign
            pb.rotation_euler = Euler(e)
            bpy.context.view_layer.update()
            posed = eval_coords(obj)
            mw = obj.matrix_world.to_3x3()
            d = sum((mw @ (posed[i] - rest[i]) for i in verts), Vector()) / max(len(verts), 1)
            score = d.dot(direction)
            if best is None or score > best[0]:
                best = (score, ax, sign)
    pb.rotation_euler = Euler((0, 0, 0))
    bpy.context.view_layer.update()
    return best[1], best[2]


def euler_for(ax, sign, deg):
    e = [0.0, 0.0, 0.0]
    e[ax] = math.radians(deg) * sign
    return Euler(e)


def delete_faces(obj, test):
    """Deletes the faces for which test(face) is true, plus vertices left unused."""
    import bmesh
    # Edit mode keeps the shape keys (a plain bmesh round trip would drop them).
    bpy.context.view_layer.objects.active = obj
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    kill = [f for f in bm.faces if test(f, obj)]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")


def build_arkit_keys(obj):
    """Leaves the mesh with ARKit-named keys only. A key that already has its ARKit name (some characters
    come with them, e.g. made with the Faceit add-on) is kept as it is; the others are mixed from the CC
    keys. Every other key is removed. Returns (all ARKit names now on the mesh, the ones that were already there)."""
    import numpy as np
    if not obj.data.shape_keys:
        return [], set()
    n = len(obj.data.vertices)

    def coords(name):
        a = np.empty(n * 3, np.float32)
        obj.data.shape_keys.key_blocks[name].data.foreach_get("co", a)
        return a

    names = [kb.name for kb in obj.data.shape_keys.key_blocks]
    basis_name = names[0]
    basis = coords(basis_name)
    # Work out every ARKit shape first (as basis + summed CC offsets), from the untouched CC keys.
    mixed, native = {}, set()
    for ark, srcs in CC_TO_ARKIT.items():
        if ark in names[1:]:
            mixed[ark] = coords(ark)
            native.add(ark)
            continue
        have = [s for s in srcs if s in names]
        if have:
            mixed[ark] = basis + sum(coords(s) - basis for s in have)
    # Remove all CC keys (looked up by name each time - key pointers go stale when keys change).
    for name in names[1:]:
        obj.shape_key_remove(obj.data.shape_keys.key_blocks[name])
    for ark, co in mixed.items():
        obj.shape_key_add(name=ark, from_mix=False)
        obj.data.shape_keys.key_blocks[ark].data.foreach_set("co", co)
    obj.data.update()
    return list(mixed), native



# ---------------------------------------------------------------- face details and hair cap
def material_image(mat, prefer=("diffuse", "basecolor", "albedo"), socket="Base Color"):
    """The image plugged into a material's colour (or another socket), else the first image whose
    name contains one of 'prefer'."""
    if mat is None or not mat.use_nodes:
        return None
    imgs = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED" and n.inputs.get(socket) and n.inputs[socket].is_linked:
            src = n.inputs[socket].links[0].from_node
            if src.type == "TEX_IMAGE" and src.image is not None:
                return src.image
    for im in imgs:
        if any(k in im.name.lower() for k in prefer):
            return im
    return None


def image_array(img, size=1024):
    """Image pixels as a numpy array (rows bottom-up, like Blender), scaled to size x size, RGB 0..1."""
    import numpy as np
    if img is None or img.size[0] == 0:
        return None
    img = img.copy()
    img.scale(size, size)
    a = np.empty(size * size * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(size, size, 4)[:, :, :3]


def box_blur(a, r):
    import numpy as np
    if r < 1:
        return a
    out = a
    for axis in (0, 1):
        c = np.cumsum(np.pad(out, [(r + 1, r) if i == axis else (0, 0) for i in range(out.ndim)], mode="edge"), axis=axis)
        hi = np.take(c, range(2 * r + 1, c.shape[axis]), axis=axis)
        lo = np.take(c, range(0, c.shape[axis] - 2 * r - 1), axis=axis)
        out = (hi - lo) / (2 * r + 1)
    return out


def grow(m, r):
    import numpy as np
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out = np.maximum(out, np.roll(np.roll(m, dy, 0), dx, 1))
    return out


def face_detail_image(diffuse, clay, size=1024):
    """A texture that is plain clay colour except for the eyebrows and the lips, which are taken from
    the character's own skin texture. The areas searched
    follow the standard Character Creator head UV layout."""
    import numpy as np
    rgb = image_array(diffuse, size)
    if rgb is None:
        return None
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    rows = 1.0 - (np.arange(size) + 0.5) / size        # 0 = top of the image (rows are bottom-up)
    cols = (np.arange(size) + 0.5) / size
    Y, X = np.meshgrid(rows, cols, indexing="ij")
    clay = np.array(clay, np.float32)
    out = np.ones((size, size, 3), np.float32)

    # Eyebrows: clearly darker than the skin around them, in the brow band.
    skin = box_blur(lum, size // 40)
    dark = np.clip((skin - lum) / np.maximum(skin, 1e-4) * 5.0 - 0.6, 0, 1)  # ignores freckles and pores
    brow_box = (Y > 0.27) & (Y < 0.348) & (X > 0.33) & (X < 0.67)
    brow = grow(np.where(brow_box, dark, 0), max(1, size // 400))
    brow = np.clip(box_blur(brow, max(1, size // 512)) * 1.6, 0, 1)
    if brow.max() > 0:
        sel = brow > 0.5
        brow_col = rgb[sel].mean(0) * 0.7 if sel.any() else np.array([0.2, 0.14, 0.1], np.float32)
        out = out * (1 - brow[..., None]) + np.clip(brow_col / clay, 0, 1) * brow[..., None]

    # Lips: redder than the skin, in the mouth area.
    red = rgb[..., 0] - 0.5 * (rgb[..., 1] + rgb[..., 2])
    red_skin = box_blur(red, size // 40)
    lip_box = (Y > 0.465) & (Y < 0.56) & (X > 0.42) & (X < 0.58)
    lip = np.clip((red - red_skin) * 12.0, 0, 1) * lip_box
    lip = np.clip(box_blur(lip, max(1, size // 300)) * 1.3, 0, 1) * 0.7
    if lip.max() > 0:
        sel = lip > 0.35
        lip_col = rgb[sel].mean(0) if sel.any() else np.array([0.7, 0.4, 0.4], np.float32)
        out = out * (1 - lip[..., None]) + np.clip(lip_col / clay, 0, 1) * lip[..., None]

    out = np.clip(out * clay, 0, 1)  # bake the clay colour in (the glTF export can't multiply colours)
    img = bpy.data.images.new("Clay_Face_Detail", size, size)
    img.pixels.foreach_set(np.dstack([out, np.ones((size, size, 1), np.float32)]).reshape(-1))
    img.pack()
    return img


def textured_material(color, image, name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image  # already holds the clay colour
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.6
    return mat


def hair_cap(scalp_obj):
    """Keeps only the scalp faces of a hair mesh where its opacity map says there is hair, as a solid
    cap (a short-hair look), lifted a little off the skin so it doesn't flicker through it."""
    mats = scalp_obj.data.materials
    scalp_slots = {i for i, m in enumerate(mats) if m and "scalp" in m.name.lower()}
    op_img = None
    for i in scalp_slots:
        op_img = material_image(mats[i], prefer=("opacity", "alpha"), socket="Alpha") or op_img
    op = image_array(op_img, 512)
    op = op[..., 0] if op is not None else None
    uvl = scalp_obj.data.uv_layers.active

    if scalp_obj.data.shape_keys:
        scalp_obj.shape_key_clear()
    # Only the scalp faces, subdivided so the hairline cut below is smoother.
    delete_faces(scalp_obj, lambda f, o: f.material_index not in scalp_slots)
    bpy.context.view_layer.objects.active = scalp_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.subdivide(number_cuts=2, smoothness=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    uvl = scalp_obj.data.uv_layers.active
    keep_faces = set()
    if op is not None and uvl is not None:
        for poly in scalp_obj.data.polygons:
            if poly.material_index in scalp_slots:
                u = sum(uvl.data[li].uv[0] for li in poly.loop_indices) / poly.loop_total
                v = sum(uvl.data[li].uv[1] for li in poly.loop_indices) / poly.loop_total
                px = min(max(int((u % 1.0) * 511), 0), 511)
                py = min(max(int((v % 1.0) * 511), 0), 511)
                if op[py, px] > 0.5:
                    keep_faces.add(poly.index)
    else:
        keep_faces = {p.index for p in scalp_obj.data.polygons if p.material_index in scalp_slots}
    delete_faces(scalp_obj, lambda f, o: f.index not in keep_faces)
    # Lift along the normals by ~1.5 mm (in the mesh's own units).
    scale = scalp_obj.matrix_world.to_scale().x or 1.0
    lift = 0.0015 / scale
    for v in scalp_obj.data.vertices:
        v.co += v.normal * lift
    return len(keep_faces)


def plain_material(obj, color, name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if not argv:
        sys.exit("usage: blender --background --python cc_head_to_glb.py -- character.fbx [head.glb]")
    src = Path(argv[0]).resolve()
    dst = Path(argv[1]).resolve() if len(argv) > 1 else src.with_name(src.stem + "_head.glb")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(src))
    arm = next((o for o in bpy.context.scene.objects if o.type == "ARMATURE"), None)
    body, eyes, teeth, tongue = find("CC_Base_Body"), find("CC_Base_Eye"), find("CC_Base_Teeth"), find("CC_Base_Tongue")
    if body is None:
        sys.exit("No CC_Base_Body mesh found - this does not look like a Character Creator character.")
    scalp = next((o for o in bpy.context.scene.objects if o.type == "MESH"
                  and any(m and "scalp" in m.name.lower() for m in o.data.materials)), None) if WITH_HAIR_CAP else None
    keep = [o for o in (body, eyes, teeth, tongue, scalp) if o is not None]
    report = []

    # 1. ARKit keys on every face part (ready-made ARKit keys kept, the rest mixed from the CC keys).
    native = {}
    for o in (body, tongue, teeth, eyes):
        if o is not None:
            made, native[o.name] = build_arkit_keys(o)
            if made:
                report.append(f"{o.name}: {len(made)} ARKit shape keys ({len(native[o.name])} were already there)")

    def has(o, key):
        return o is not None and key in native.get(o.name, set())

    # 2. The jaw opens with a bone in CC (the Jaw_Open shape key only shapes the lips around it), so
    #    the bone turn is added to jawOpen on the face, tongue and teeth.
    jaw_needed = [o for o in (body, tongue, teeth) if o is not None and not has(o, "jawOpen")]
    if arm is not None and "CC_Base_JawRoot" in arm.pose.bones and teeth is not None and jaw_needed:
        mw = teeth.matrix_world
        lower = {i for p in teeth.data.polygons
                 if "Lower" in teeth.data.materials[p.material_index].name for i in p.vertices}
        front = sorted(lower, key=lambda i: (mw @ teeth.data.vertices[i].co).y)[:20]  # CC faces -Y
        ax, sign = best_axis(teeth, arm, "CC_Base_JawRoot", front, Vector((0, 0, -1)))
        rot = euler_for(ax, sign, JAW_DEG)
        if teeth in jaw_needed:
            add_posed_key(teeth, arm, "CC_Base_JawRoot", rot, "jawOpen", only=lower)
        if body in jaw_needed:
            add_posed_key(body, arm, "CC_Base_JawRoot", rot, "jawOpen")
        if tongue is not None and tongue in jaw_needed:
            add_posed_key(tongue, arm, "CC_Base_JawRoot", rot, "jawOpen")
        report.append(f"jawOpen: jaw bone turned {JAW_DEG:.0f} degrees on the face, teeth and tongue")

    # 3. Remove the skeleton: the meshes are stored in their rest shape, so dropping the armature
    #    modifier keeps them as they are.
    for o in keep:
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
        mwx = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mwx
    for o in list(bpy.context.scene.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)

    # 4. Eyes: drop the corneas, colour an iris on the front of each eyeball, and turn each eyeball
    #    about its own centre for the eyeLook keys (CC turns the eyes with bones).
    if eyes is not None:
        delete_faces(eyes, lambda f, o: "Cornea" in o.data.materials[f.material_index].name)
        mw = eyes.matrix_world
        plain_material(eyes, COLORS["eye"], "Clay_Eye")
        iris_mat = bpy.data.materials.new("Clay_Iris")
        iris_mat.use_nodes = True
        iris_mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*COLORS["iris"], 1.0)
        eyes.data.materials.append(iris_mat)
        for side in ("Left", "Right"):
            # The character's left eye is at +X (CC characters face -Y).
            verts = [i for i, v in enumerate(eyes.data.vertices) if ((mw @ v.co).x > 0) == (side == "Left")]
            if not verts:
                continue
            ws = [mw @ eyes.data.vertices[i].co for i in verts]
            lo = Vector((min(w.x for w in ws), min(w.y for w in ws), min(w.z for w in ws)))
            hi = Vector((max(w.x for w in ws), max(w.y for w in ws), max(w.z for w in ws)))
            c = (lo + hi) / 2
            vset = set(verts)
            for poly in eyes.data.polygons:
                if poly.vertices[0] in vset:
                    d = (mw @ poly.center) - c
                    if d.length > 0 and d.normalized().dot(Vector((0, -1, 0))) > math.cos(math.radians(IRIS_DEG)):
                        poly.material_index = 1
            out = 1 if side == "Left" else -1
            for name, axis, deg in ((f"eyeLookOut{side}", "Z", EYE_H_DEG * out), (f"eyeLookIn{side}", "Z", -EYE_H_DEG * out),
                                    (f"eyeLookUp{side}", "X", -EYE_V_DEG), (f"eyeLookDown{side}", "X", EYE_V_DEG)):
                if not has(eyes, name):  # ready-made eye keys are kept
                    rotated_key(eyes, verts, axis, deg, name)
        report.append("eyes: iris coloured, eyeLook up/down/in/out added for both eyes")

    # 5. Body: keep the head and neck only (cut below the chin and either side of the neck, which
    #    also removes the arms of a T/A-pose), and drop the eyelash cards.
    head_z = max((body.matrix_world @ v.co).z for v in body.data.vertices)
    if teeth is not None:
        tb = [teeth.matrix_world @ Vector(c) for c in teeth.bound_box]
        mouth_z = min(v.z for v in tb)
        cx = sum(v.x for v in tb) / 8
    else:
        mouth_z, cx = head_z - 0.15, 0.0
    cut = mouth_z - 0.45 * (head_z - mouth_z)
    half_w = 0.45 * (head_z - mouth_z)

    def outside(f, o):
        ws = [o.matrix_world @ v.co for v in f.verts]
        return max(w.z for w in ws) < cut or max(abs(w.x - cx) for w in ws) > half_w

    delete_faces(body, lambda f, o: "Eyelash" in o.data.materials[f.material_index].name or outside(f, o))

    # 6. Colours: plain clay, with the eyebrows and lips from the character's skin texture on the face.
    head_slots = [i for i, m in enumerate(body.data.materials) if m and "skin_head" in m.name.lower()]
    diffuse = material_image(body.data.materials[head_slots[0]]) if head_slots else None
    plain = bpy.data.materials.new("Clay_Skin")
    plain.use_nodes = True
    plain.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*COLORS["skin"], 1.0)
    detail = face_detail_image(diffuse, COLORS["skin"]) if (diffuse is not None and WITH_FACE_DETAIL) else None
    face_mat = textured_material(COLORS["skin"], detail, "Clay_Face") if detail is not None else plain
    for i in range(len(body.data.materials)):
        body.data.materials[i] = face_mat if i in head_slots else plain
    report.append("face: eyebrows and lips taken from the skin texture" if face_mat is not plain
                  else "face: no skin texture found, plain clay")
    if scalp is not None:
        n = hair_cap(scalp)
        plain_material(scalp, COLORS["hair"], "Clay_Hair")
        report.append(f"hair: cap from the scalp ({n} faces)")
    if teeth is not None:
        plain_material(teeth, COLORS["teeth"], "Clay_Teeth")
    if tongue is not None:
        plain_material(tongue, COLORS["tongue"], "Clay_Tongue")

    bpy.ops.export_scene.gltf(
        filepath=str(dst), export_format="GLB", export_morph=True, export_morph_normal=False,
        export_animations=False, export_cameras=False, export_lights=False, export_apply=False,
        export_skins=False, export_materials="EXPORT",
    )
    print("\n" + "=" * 50)
    for line in report:
        print(line)
    print(f"Wrote {dst}")
    print("=" * 50)


main()
