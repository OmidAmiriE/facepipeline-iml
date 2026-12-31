"""
3D face preview for the enrollment panel.

Shows the face values the panel would send out (after zero resting face, Rhubarb and Boost all) on a
3D head with ARKit-style blendshapes, in its own window. The head is a .glb file (glTF binary) with
morph targets ("shape keys" in Blender, "blend shapes" in Unity/FBX). An FBX head can be turned into
a .glb with blender_tools/fbx_to_glb.py.

Rendering: OpenGL through moderngl when it is installed (pip install moderngl), drawn off-screen and
shown as an image in a Tk canvas. Without moderngl a slower software renderer is used (flat shading,
fine for checking but not smooth).

The look is plain "clay" shading (no textures): it shows the movement clearly and hides a rough model.
"""

import json
import math
import re
import struct
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import numpy as np
from PIL import Image, ImageDraw, ImageTk

try:
    import moderngl
    HAVE_GL = True
except Exception:  # not installed, or no OpenGL
    moderngl = None
    HAVE_GL = False

HEAD_NAMES = ("HeadPitch", "HeadYaw", "HeadRoll")

# The 52 ARKit blendshape names (MediaPipe gives 51 of them plus "_neutral").
ARKIT_NAMES = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft",
    "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)

CLAY = (0.86, 0.72, 0.64)  # skin-tone clay for parts without their own plain colour
BG_RGB = (244, 244, 246)   # matches the panel's PANEL colour


# ------------------------------------------------------------------ name matching
def _norm(name):
    """'blendShape1.eyeBlink_L' -> 'blendshape1eyeblinkleft'. Lower case, no separators, _L/_R spelled out."""
    s = name.strip()
    s = re.sub(r"[_\.\- ]L$", "Left", s)
    s = re.sub(r"[_\.\- ]R$", "Right", s)
    s = re.sub(r"[_\.\- ]l$", "left", s)
    s = re.sub(r"[_\.\- ]r$", "right", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


_ARKIT_NORM = sorted(((_norm(n), n) for n in ARKIT_NAMES), key=lambda p: -len(p[0]))


def match_arkit(target_name):
    """The ARKit name a model's morph target stands for, or None. Matches the end of the name, so prefixes
    such as 'blendShape1.' or 'Face_' don't matter; the longest match wins (eyeBlinkLeft before ...Left)."""
    n = _norm(target_name)
    for an, orig in _ARKIT_NORM:
        if n == an or n.endswith(an):
            return orig
    return None


# ------------------------------------------------------------------ glTF loading
_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_glb(path):
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        raise ValueError("not a .glb file (export it as glTF Binary)")
    off, js, bin_ = 12, None, b""
    while off < len(data):
        ln, kind = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + ln]
        if kind == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif kind == 0x004E4942:
            bin_ = chunk
        off += 8 + ln
    if js is None:
        raise ValueError("no JSON chunk in the .glb")
    return js, bin_


def _view_array(js, bin_, view_idx, byte_offset, ctype, ncomp, count):
    bv = js["bufferViews"][view_idx]
    if bv.get("buffer", 0) != 0:
        raise ValueError("external buffers are not supported (export as a single .glb)")
    dt = np.dtype(_CTYPE[ctype])
    start = bv.get("byteOffset", 0) + byte_offset
    stride = bv.get("byteStride", 0) or dt.itemsize * ncomp
    if stride == dt.itemsize * ncomp:
        arr = np.frombuffer(bin_, dtype=dt, count=count * ncomp, offset=start)
    else:
        rows = np.frombuffer(bin_, dtype=np.uint8, count=stride * (count - 1) + dt.itemsize * ncomp, offset=start)
        arr = np.lib.stride_tricks.as_strided(rows, shape=(count, dt.itemsize * ncomp), strides=(stride, 1))
        arr = np.ascontiguousarray(arr).view(dt)
    return arr.reshape(count, ncomp) if ncomp > 1 else arr.reshape(count)


def _accessor(js, bin_, idx):
    a = js["accessors"][idx]
    ncomp, count, ctype = _NCOMP[a["type"]], a["count"], a["componentType"]
    if "bufferView" in a:
        arr = _view_array(js, bin_, a["bufferView"], a.get("byteOffset", 0), ctype, ncomp, count).astype(np.float64)
    else:
        arr = np.zeros((count, ncomp) if ncomp > 1 else count, dtype=np.float64)
    if a.get("normalized") and ctype != 5126:
        arr = arr / float(np.iinfo(_CTYPE[ctype]).max)
    sp = a.get("sparse")
    if sp:
        n = sp["count"]
        ind = sp["indices"]
        val = sp["values"]
        ii = _view_array(js, bin_, ind["bufferView"], ind.get("byteOffset", 0), ind["componentType"], 1, n)
        vv = _view_array(js, bin_, val["bufferView"], val.get("byteOffset", 0), ctype, ncomp, n).astype(np.float64)
        arr = arr.copy()
        arr[ii.astype(np.int64)] = vv
    return arr


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def _image(js, bin_, tex_index):
    """The PIL image behind a glTF texture (embedded in the .glb), or None."""
    import io
    try:
        src = js["textures"][tex_index]["source"]
        im = js["images"][src]
        bv = js["bufferViews"][im["bufferView"]]
        data = bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None


class Part:
    """One drawable piece of the head (a glTF primitive), already in world space."""

    def __init__(self, pos, nrm, idx, color, targets, tnormals, uv=None, texture=None):
        self.uv = uv                                 # (V,2) texture coordinates, or None
        self.texture = texture                       # PIL RGB image multiplied with color, or None
        self.pos = pos.astype(np.float32)            # (V,3) neutral positions
        self.nrm = nrm                               # (V,3) neutral normals, or None
        self.idx = idx.astype(np.uint32)             # (T*3,)
        self.color = color                           # (r,g,b) 0..1
        self.targets = targets                       # ARKit name -> (V,3) position offsets
        self.tnormals = tnormals                     # ARKit name -> (V,3) normal offsets (not used for drawing)
        self.weld = weld_index(self.pos)
        self._rest_n = None

    def deform(self, weights):
        """Posed positions and normals. Normals are worked out again from the posed shape (welded across
        UV seams, so no seam lines), which stays right whatever the file's morph normals are like."""
        p = self.pos.copy()
        moved = False
        for name, w in weights.items():
            if w == 0.0:
                continue
            d = self.targets.get(name)
            if d is not None:
                p += np.float32(w) * d
                moved = True
        if not moved and self._rest_n is not None:
            return p, self._rest_n
        n = vertex_normals(p, self.idx, self.weld)
        if not moved:
            self._rest_n = n
        return p, n


def weld_index(pos):
    """Index of each vertex's position group: vertices at the same place (split at UV seams) share one."""
    key = np.round(pos / max(float(np.ptp(pos)), 1e-9) * 1e6).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def vertex_normals(p, idx, weld=None):
    tri = idx.reshape(-1, 3)
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    g = tri if weld is None else weld[tri]
    m = int(g.max()) + 1
    n = np.zeros((m, 3), dtype=np.float64)
    for k in range(3):
        for ax in range(3):
            n[:, ax] += np.bincount(g[:, k], weights=fn[:, ax], minlength=m)
    if weld is not None:
        n = n[weld]
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-12)).astype(np.float32)


class FaceModel:
    """A head loaded from a .glb: its parts, which ARKit names it can show, and its size."""

    def __init__(self, path):
        js, bin_ = _read_glb(path)
        self.path = str(path)
        self.parts = []
        self.unmatched = []
        meshes = js.get("meshes", [])
        nodes = js.get("nodes", [])
        materials = js.get("materials", [])

        def walk(ni, parent):
            node = nodes[ni]
            m = parent @ _node_matrix(node)
            if "mesh" in node:
                # A skinned mesh is drawn in its bind pose, which is its own (mesh) space.
                self._add_mesh(js, bin_, meshes[node["mesh"]], np.eye(4) if "skin" in node else m, materials)
            for c in node.get("children", []):
                walk(c, m)

        scene = js.get("scenes", [{}])[js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(nodes)))}
        for ni in scene.get("nodes", []):
            walk(ni, np.eye(4))
        if not self.parts:
            raise ValueError("no meshes found in the file")
        allp = np.concatenate([p.pos for p in self.parts])
        lo, hi = allp.min(0), allp.max(0)
        # Framing: a head-and-neck model is shown from about mid-neck up, centred a little above
        # its middle, so the face fills the view.
        hgt = float(hi[1] - lo[1]) or 1.0
        self.center = np.array([(lo[0] + hi[0]) / 2, lo[1] + 0.6 * hgt, (lo[2] + hi[2]) / 2], dtype=np.float64)
        self.size = max(0.8 * hgt, float(hi[0] - lo[0]), 1e-6)
        # Neck pivot for head rotation: centre, low in the head.
        self.pivot = np.array([self.center[0], lo[1] + 0.15 * (hi[1] - lo[1]), self.center[2]], dtype=np.float32)
        self.names = sorted({n for p in self.parts for n in p.targets})
        self.unmatched = sorted(set(self.unmatched))

    def _add_mesh(self, js, bin_, mesh, m, materials):
        tnames = mesh.get("extras", {}).get("targetNames") or []
        lin = m[:3, :3]
        nmat = np.linalg.inv(lin).T
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                continue  # only triangle lists
            pos = _accessor(js, bin_, prim["attributes"]["POSITION"])
            pos = pos @ lin.T + m[:3, 3]
            nrm = None
            if "NORMAL" in prim["attributes"]:
                nrm = _accessor(js, bin_, prim["attributes"]["NORMAL"]) @ nmat.T
                nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            if "indices" in prim:
                idx = _accessor(js, bin_, prim["indices"]).astype(np.uint32)
            else:
                idx = np.arange(len(pos), dtype=np.uint32)
            color, uv, tex = CLAY, None, None
            mi = prim.get("material")
            if mi is not None and mi < len(materials):
                pbr = materials[mi].get("pbrMetallicRoughness", {})
                f = pbr.get("baseColorFactor")
                bct = pbr.get("baseColorTexture")
                if bct is not None and "TEXCOORD_0" in prim["attributes"]:
                    tex = _image(js, bin_, bct["index"])
                    if tex is not None:
                        uv = _accessor(js, bin_, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
                        color = tuple(float(c) for c in (f or [1, 1, 1])[:3])
                # Without a texture, use the material's plain colour unless it is plain white
                # (white usually means "colour comes from a texture" we don't have).
                if tex is None and f and not all(c > 0.97 for c in f[:3]):
                    color = tuple(float(c) for c in f[:3])
            targets, tnormals = {}, {}
            for ti, t in enumerate(prim.get("targets", [])):
                raw = tnames[ti] if ti < len(tnames) else f"target{ti}"
                name = match_arkit(raw)
                if name is None:
                    self.unmatched.append(raw)
                    continue
                if "POSITION" in t:
                    targets[name] = (_accessor(js, bin_, t["POSITION"]) @ lin.T).astype(np.float32)
                if "NORMAL" in t:
                    tnormals[name] = (_accessor(js, bin_, t["NORMAL"]) @ nmat.T).astype(np.float32)
            self.parts.append(Part(pos, nrm, idx, color, targets, tnormals, uv, tex))


# ------------------------------------------------------------------ camera maths
def _rot(pitch, yaw, roll):
    """Rotation matrix from degrees: pitch about X, yaw about Y, roll about Z (applied roll, pitch, yaw)."""
    p, y, r = (math.radians(a) for a in (pitch, yaw, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return (ry @ rx @ rz).astype(np.float32)


def _perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    return np.array([
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0],
    ], dtype=np.float32)


class Scene:
    """Turns face values into posed vertices; shared by both renderers."""

    def __init__(self, model):
        self.model = model
        self.orbit_yaw, self.orbit_pitch, self.zoom = 0.0, 0.0, 1.0

    def posed(self, values, head_range_deg=30.0):
        values = values or {}
        w = {n: float(v) for n, v in values.items() if n not in HEAD_NAMES}
        head = [(float(values.get(n, 0.5)) - 0.5) * 2 * head_range_deg for n in HEAD_NAMES]
        r_head = _rot(*head)
        m = self.model
        out = []
        for part in m.parts:
            p, n = part.deform(w)
            p = (p - m.pivot) @ r_head.T + m.pivot
            n = n @ r_head.T
            out.append((part, p, n))
        return out

    def view(self):
        """World -> camera: centre the head, scale to unit size, apply the orbit, step back."""
        m = self.model
        r = _rot(self.orbit_pitch, self.orbit_yaw, 0.0)
        s = 1.0 / m.size
        return r, s, np.float32(2.2 / self.zoom)


# ------------------------------------------------------------------ renderers
_VS = """
#version 330
uniform mat4 proj;
uniform mat3 rot;
uniform vec3 center;
uniform float scale;
uniform float dist;
in vec3 in_pos;
in vec3 in_nrm;
in vec2 in_uv;
out vec3 v_nrm;
out vec3 v_view;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    vec3 p = rot * ((in_pos - center) * scale);
    p.z -= dist;
    v_nrm = rot * in_nrm;
    v_view = -p;
    gl_Position = proj * vec4(p, 1.0);
}
"""

_FS = """
#version 330
uniform vec3 color;
uniform sampler2D tex;
uniform bool use_tex;
in vec3 v_nrm;
in vec3 v_view;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 base = use_tex ? color * texture(tex, v_uv).rgb : color;
    vec3 n = normalize(v_nrm);
    vec3 v = normalize(v_view);
    if (dot(n, v) < 0.0) n = -n;               // two-sided
    vec3 key = normalize(vec3(0.5, 0.6, 0.8));
    vec3 fill = normalize(vec3(-0.6, 0.1, 0.6));
    float d = max(dot(n, key), 0.0) * 0.75 + max(dot(n, fill), 0.0) * 0.25;
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.25;
    vec3 h = normalize(key + v);
    float spec = pow(max(dot(n, h), 0.0), 40.0) * 0.12;
    vec3 c = base * (0.28 + d) + vec3(rim + spec);
    f_color = vec4(pow(c, vec3(1.0 / 1.1)), 1.0);
}
"""


class GLRenderer:
    SS = 2  # supersampling factor (smooth edges)

    def __init__(self, scene):
        self.scene = scene
        try:
            self.ctx = moderngl.create_standalone_context()
        except Exception:
            self.ctx = moderngl.create_standalone_context(backend="egl")  # Linux without a display
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.size = None
        self.fbo = None
        self.bufs = []
        for part in scene.model.parts:
            vbo = self.ctx.buffer(reserve=len(part.pos) * 24, dynamic=True)
            uv = part.uv if part.uv is not None else np.zeros((len(part.pos), 2), np.float32)
            uvbo = self.ctx.buffer(uv.astype(np.float32).tobytes())
            ibo = self.ctx.buffer(part.idx.tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_nrm"), (uvbo, "2f", "in_uv")], ibo)
            gtex = None
            if part.texture is not None:
                im = part.texture
                gtex = self.ctx.texture(im.size, 3, im.tobytes())
                gtex.build_mipmaps()
                gtex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.bufs.append((vbo, vao, gtex))

    def _ensure_fbo(self, w, h):
        if self.size != (w, h):
            if self.fbo is not None:
                self.fbo.release()
            self.fbo = self.ctx.simple_framebuffer((w * self.SS, h * self.SS), components=3)
            self.size = (w, h)

    def render(self, values, w, h):
        self._ensure_fbo(w, h)
        sc = self.scene
        r, s, dist = sc.view()
        self.fbo.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.fbo.clear(*(c / 255 for c in BG_RGB), 1.0)
        self.prog["proj"].write(_perspective(30, w / h, 0.05, 20).T.tobytes())
        self.prog["rot"].write(r.T.astype(np.float32).tobytes())
        self.prog["center"].value = tuple(float(c) for c in sc.model.center)
        self.prog["scale"].value = float(s)
        self.prog["dist"].value = float(dist)
        for (part, p, n), (vbo, vao, gtex) in zip(sc.posed(values), self.bufs):
            vbo.write(np.hstack([p, n]).astype(np.float32).tobytes())
            self.prog["color"].value = part.color
            self.prog["use_tex"].value = gtex is not None
            if gtex is not None:
                gtex.use(0)
                self.prog["tex"].value = 0
            vao.render(moderngl.TRIANGLES)
        img = Image.frombytes("RGB", self.fbo.size, self.fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
        return img.resize((w, h), Image.LANCZOS)

    def release(self):
        try:
            self.ctx.release()
        except Exception:
            pass


class SoftRenderer:
    """No-OpenGL fallback: flat-shaded triangles, back to front. Slower, but needs only numpy and PIL."""

    def __init__(self, scene):
        self.scene = scene

    def render(self, values, w, h):
        sc = self.scene
        r, s, dist = sc.view()
        proj = _perspective(30, w / h, 0.05, 20)
        img = Image.new("RGB", (w, h), BG_RGB)
        draw = ImageDraw.Draw(img)
        key = np.array([0.5, 0.6, 0.8]); key /= np.linalg.norm(key)
        fill = np.array([-0.6, 0.1, 0.6]); fill /= np.linalg.norm(fill)
        polys, depths, cols = [], [], []
        for part, p, _n in sc.posed(values):
            q = ((p - sc.model.center) * s) @ r.T
            q[:, 2] -= dist
            clip = np.hstack([q, np.ones((len(q), 1), np.float32)]) @ proj.T
            xy = clip[:, :2] / clip[:, 3:4]
            sx = (xy[:, 0] * 0.5 + 0.5) * w
            sy = (1 - (xy[:, 1] * 0.5 + 0.5)) * h
            tri = part.idx.reshape(-1, 3)
            a, b, c = q[tri[:, 0]], q[tri[:, 1]], q[tri[:, 2]]
            fn = np.cross(b - a, c - a)
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            cen = (a + b + c) / 3
            facing = np.einsum("ij,ij->i", fn, -cen) > 0
            fn[~facing] *= -1  # two-sided, like the GL path
            d = np.clip(fn @ key, 0, 1) * 0.75 + np.clip(fn @ fill, 0, 1) * 0.25
            base = np.repeat(np.array(part.color, np.float64)[None, :], len(tri), axis=0)
            if part.texture is not None and part.uv is not None:
                tx = getattr(part, "_tex_np", None)
                if tx is None:
                    small = part.texture.copy()
                    small.thumbnail((512, 512))
                    tx = part._tex_np = np.asarray(small, dtype=np.float64) / 255.0
                cu = part.uv[tri].mean(axis=1)
                px = np.clip((cu[:, 0] % 1.0) * (tx.shape[1] - 1), 0, tx.shape[1] - 1).astype(int)
                py = np.clip((cu[:, 1] % 1.0) * (tx.shape[0] - 1), 0, tx.shape[0] - 1).astype(int)
                base = base * tx[py, px]
            col = np.clip((base * (0.28 + d[:, None])) * 255, 0, 255).astype(np.uint8)
            pts = np.stack([sx[tri], sy[tri]], axis=2)  # (T,3,2)
            polys.append(pts)
            depths.append(cen[:, 2])
            cols.append(col)
        if not polys:
            return img
        pts = np.concatenate(polys)
        dep = np.concatenate(depths)
        col = np.concatenate(cols)
        for i in np.argsort(dep):  # far (more negative z) first
            pp = pts[i]
            c = tuple(int(x) for x in col[i])
            draw.polygon([(pp[0, 0], pp[0, 1]), (pp[1, 0], pp[1, 1]), (pp[2, 0], pp[2, 1])], fill=c, outline=c)
        return img

    def release(self):
        pass


def make_renderer(scene):
    """OpenGL if possible, else software. Returns (renderer, 'OpenGL' or 'software (...)')."""
    if HAVE_GL:
        try:
            return GLRenderer(scene), "OpenGL"
        except Exception as e:
            return SoftRenderer(scene), f"software (OpenGL failed: {e})"
    return SoftRenderer(scene), "software (pip install moderngl for smooth 3D)"


# ------------------------------------------------------------------ pane and window
class FaceViewPane(tk.Frame):
    """The 3D face as a Tk frame (to put inside the panel). Call show(values) whenever the output
    values change. Drag to turn the head, double-click to reset. Zoom: the mouse wheel, or Ctrl+wheel
    when wheel_zoom is False (so the plain wheel can scroll whatever the pane sits in)."""

    FRAME_S = 1 / 30      # at most ~30 redraws a second with OpenGL
    SOFT_FRAME_S = 1 / 8  # the software renderer is slow, so it redraws less often

    def __init__(self, master, model_path=None, on_model_chosen=None, wheel_zoom=True,
                 bg="#ffffff", fg="#1c1c1e", dim="#5a5a60", panel="#f4f4f6", compact=False, **kw):
        super().__init__(master, bg=bg, **kw)
        self._on_model_chosen = on_model_chosen
        self.scene = None
        self.renderer = None
        self._values = {}
        self._last_draw = 0.0
        self._pending = None
        self._photo = None
        self._drag = None

        bar = tk.Frame(self, bg=bg)
        bar.pack(fill="x", padx=(0 if compact else 10), pady=(2 if compact else 8, 2))
        bfont = ("Helvetica", 8) if compact else None
        b1 = tk.Button(bar, text="Choose head (.glb)", command=self.choose_model, relief="flat", bd=0, padx=6,
                       bg=panel if compact else None)
        b2 = tk.Button(bar, text="Reset view", command=self.reset_view, relief="flat", bd=0, padx=6,
                       bg=panel if compact else None)
        for b in (b1, b2):
            if bfont:
                b.configure(font=bfont)
            b.pack(side="left", padx=(0, 6))
        self.info_var = tk.StringVar(value="")
        self._info = tk.Label(bar if compact else self, textvariable=self.info_var, bg=bg, fg=dim,
                              font=("Helvetica", 8 if compact else 9), anchor="w", justify="left")
        if compact:
            self._info.pack(side="left", fill="x", expand=True)
        else:
            self._info.configure(wraplength=460)
            self._info.pack(fill="x", padx=10)
        self.canvas = tk.Canvas(self, bg=panel, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=(0 if compact else 10), pady=(2, 0 if compact else 10))
        self.canvas.bind("<Configure>", lambda e: self._schedule(0))
        self.canvas.bind("<Map>", lambda e: self._schedule(0))  # scrolled back into view
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<Double-Button-1>", lambda e: self.reset_view())
        zoom_ev = "<MouseWheel>" if wheel_zoom else "<Control-MouseWheel>"
        self.canvas.bind(zoom_ev, self._wheel)             # Windows / macOS
        self.canvas.bind("<Control-Button-4>" if not wheel_zoom else "<Button-4>", lambda e: self._zoom_by(1.1))  # Linux
        self.canvas.bind("<Control-Button-5>" if not wheel_zoom else "<Button-5>", lambda e: self._zoom_by(1 / 1.1))

        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            self.info_var.set("No head loaded. Choose a .glb head with ARKit-style blendshapes.")

    # ---- model
    def choose_model(self):
        path = filedialog.askopenfilename(parent=self, title="Choose a head model",
                                          filetypes=[("glTF binary", "*.glb"), ("All files", "*.*")])
        if path and self.load_model(path) and self._on_model_chosen:
            self._on_model_chosen(path)

    def load_model(self, path):
        try:
            model = FaceModel(path)
        except Exception as e:
            self.info_var.set(f"Could not load {Path(path).name}: {e}")
            return False
        if self.renderer:
            self.renderer.release()
        self.scene = Scene(model)
        self.renderer, how = make_renderer(self.scene)
        missing = [n for n in ARKIT_NAMES if n not in model.names and n != "tongueOut"]
        txt = f"{Path(path).name}: {len(model.names)}/52 blendshapes, {how}."
        if missing:
            txt += f" Missing: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}."
        self.info_var.set(txt)
        self._schedule(0)
        return True

    # ---- drawing
    def show(self, values):
        """New face values (name -> 0..1, plus HeadPitch/Yaw/Roll as 0..1 if head movement is shown)."""
        self._values = dict(values or {})
        step = self.SOFT_FRAME_S if isinstance(self.renderer, SoftRenderer) else self.FRAME_S
        self._schedule(step - (time.perf_counter() - self._last_draw))

    def _schedule(self, delay_s):
        if self._pending is not None:
            return
        self._pending = self.after(max(0, int(delay_s * 1000)), self._draw)

    def _draw(self):
        self._pending = None
        self._last_draw = time.perf_counter()
        if not self.scene or not self.winfo_exists() or not self.winfo_ismapped():
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 20 or h < 20:
            return
        try:
            img = self.renderer.render(self._values, w, h)
        except Exception as e:
            if isinstance(self.renderer, GLRenderer):  # fall back once
                self.renderer.release()
                self.renderer = SoftRenderer(self.scene)
                self.info_var.set(f"OpenGL drawing failed ({e}); using the software renderer.")
                return self._schedule(0)
            self.info_var.set(f"Drawing failed: {e}")
            return
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self._photo, anchor="nw")

    # ---- view controls
    def reset_view(self):
        if self.scene:
            self.scene.orbit_yaw = self.scene.orbit_pitch = 0.0
            self.scene.zoom = 1.0
            self._schedule(0)

    def _drag_start(self, e):
        self._drag = (e.x, e.y)

    def _drag_move(self, e):
        if not self.scene or self._drag is None:
            return
        dx, dy = e.x - self._drag[0], e.y - self._drag[1]
        self._drag = (e.x, e.y)
        self.scene.orbit_yaw += dx * 0.5
        self.scene.orbit_pitch = max(-80.0, min(80.0, self.scene.orbit_pitch + dy * 0.5))
        self._schedule(0)

    def _wheel(self, e):
        self._zoom_by(1.1 if e.delta > 0 else 1 / 1.1)
        return "break"  # don't also scroll what the pane sits in

    def _zoom_by(self, f):
        if self.scene:
            self.scene.zoom = max(0.3, min(5.0, self.scene.zoom * f))
            self._schedule(0)
        return "break"

    def release(self):
        if self._pending is not None:
            try:
                self.after_cancel(self._pending)
            except Exception:
                pass
            self._pending = None
        if self.renderer:
            self.renderer.release()
            self.renderer = None

    def destroy(self):
        self.release()
        super().destroy()


class FaceViewWindow(tk.Toplevel):
    """The same 3D face in its own window (wheel zooms)."""

    def __init__(self, master, model_path=None, on_close=None, on_model_chosen=None,
                 bg="#ffffff", fg="#1c1c1e", dim="#5a5a60", panel="#f4f4f6"):
        super().__init__(master)
        self.title("Face view")
        self.geometry("480x560")
        self.configure(bg=bg)
        self._on_close_cb = on_close
        self.pane = FaceViewPane(self, model_path=model_path, on_model_chosen=on_model_chosen,
                                 bg=bg, fg=fg, dim=dim, panel=panel)
        self.pane.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def show(self, values):
        self.pane.show(values)

    def close(self):
        cb = self._on_close_cb
        self.destroy()
        if cb:
            cb()
