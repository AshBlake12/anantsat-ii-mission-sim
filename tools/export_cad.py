"""Exports the AnantSAT-II FreeCAD models to viewer/models/cubesat_<A-E>.glb.

    freecad.cmd tools/export_cad.py        (reads ../AnantSAT-II_CubeSat, or $CUBESAT_CAD)
    CUBESAT_ONLY=E freecad.cmd tools/export_cad.py      one model

Each GLB is in metres in the sim body frame (origin at the geometric centre, +Z = hinge end).
Nodes: "Bus", "Wing +X".., "Antenna +X".. and "Patch +Y" (model E). Every moving mesh is in its hinge frame
(hinge axis = local Y) in the STOWED pose, and its node holds the stowed placement; the viewer turns
the node about local Y. Meshes are merged per surface finish, so a model needs few draw calls.
"""
import ast
import json
import os
import re
import struct
import sys

import FreeCAD as App
import MeshPart
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAD = os.environ.get("CUBESAT_CAD") or os.path.join(os.path.dirname(ROOT), "AnantSAT-II_CubeSat")
OUT = os.path.join(ROOT, "viewer", "models")
TOL, ANG = 0.25, 0.45  # tessellation: deviation in mm, angle in rad (Shape.tessellate has a much finer fixed angle)
MOVING = re.compile(r"^(Wing|Antenna|Patch)(?: \dU| flap)? ([+-][XY])$")


def finishes():
    """FINISH table {name: (rgb, metallic, roughness)} from the CAD build script."""
    src = open(os.path.join(CAD, "source", "build_cubesat.py")).read()
    return ast.literal_eval(re.search(r"^FINISH = (\{.*?^\})", src, re.S | re.M).group(1))


def mesh(shape):
    """Vertices (mm), area-weighted normals and triangles; normals are smooth inside a face only."""
    P, N, T, n0 = [], [], [], 0
    for f in shape.Faces:
        v, t = MeshPart.meshFromShape(Shape=f, LinearDeflection=TOL, AngularDeflection=ANG, Relative=False).Topology
        if not t:
            continue
        v, t = np.array([tuple(p) for p in v]), np.array(t)
        fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        n = np.zeros_like(v)
        for k in range(3):
            np.add.at(n, t[:, k], fn)
        P.append(v)
        N.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
        T.append(t + n0)
        n0 += len(v)
    return (np.vstack(P), np.vstack(N), np.vstack(T)) if P else None


def collect(obj, pl, sink, cache):
    """Adds every visible solid below obj to sink[finish]. pl is the placement of obj's parent frame."""
    if obj.TypeId == "App::Link":
        # LinkTransform is off: the link placement replaces that of the target
        contents(obj.LinkedObject, pl * obj.Placement, sink, cache, linked=True)
    else:
        contents(obj, pl * obj.Placement, sink, cache)


def contents(obj, pl, sink, cache, linked=False):
    if obj.TypeId == "App::Part":
        for c in obj.Group:
            if c.Visibility:
                collect(c, pl, sink, cache)
    elif hasattr(obj, "Shape") and not obj.Shape.isNull():
        if obj.Name not in cache:
            s = obj.Shape.copy(True, False)  # without the mesh stored in the document
            s.Placement = App.Placement()
            cache[obj.Name] = mesh(s)
        if cache[obj.Name]:
            p, n, t = cache[obj.Name]
            M = np.array(pl.toMatrix().A).reshape(4, 4)
            sink.setdefault(obj.Finish, []).append((p @ M[:3, :3].T + M[:3, 3], n @ M[:3, :3].T, t))


def pad4(b, c=b"\0"):
    return b + c * (-len(b) % 4)


def write_glb(path, nodes, finish):
    """nodes: [(name, placement or None, {finish: [(p, n, t)]})]. int16 positions, int8 normals."""
    used = sorted({m for _, _, s in nodes for m in s})
    g = dict(asset=dict(version="2.0", generator="tools/export_cad.py"), scene=0, scenes=[dict(nodes=[])], nodes=[],
             meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[],
             extensionsUsed=["KHR_mesh_quantization"], extensionsRequired=["KHR_mesh_quantization"])
    for m in used:
        rgb, metal, rough = finish[m]
        lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb]
        g["materials"].append(dict(name=m, pbrMetallicRoughness=dict(
            baseColorFactor=[round(x, 5) for x in lin] + [1], metallicFactor=metal, roughnessFactor=rough)))
    blob, tris = bytearray(), 0

    def view(data, target, stride=None):
        g["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target,
                                     **({"byteStride": stride} if stride else {})))
        blob.extend(pad4(data))
        return len(g["bufferViews"]) - 1

    for name, pl, sink in nodes:
        half = max(np.abs(p).max() for parts in sink.values() for p, _, _ in parts)  # mm, quantisation range
        prims = []
        for m in used:
            if m not in sink:
                continue
            p = np.vstack([x[0] for x in sink[m]])
            n = np.vstack([x[1] for x in sink[m]])
            off = np.cumsum([0] + [len(x[0]) for x in sink[m]][:-1])
            t = np.vstack([x[2] + o for x, o in zip(sink[m], off)])
            q = np.zeros((len(p), 4), "<i2")
            q[:, :3] = np.round(p / half * 32767)
            nq = np.zeros((len(n), 4), "i1")
            nq[:, :3] = np.round(n * 127)
            it, ct = ("<u2", 5123) if len(p) < 65535 else ("<u4", 5125)
            a = len(g["accessors"])
            g["accessors"] += [
                dict(bufferView=view(q.tobytes(), 34962, 8), componentType=5122, normalized=True, count=len(p), type="VEC3",
                     min=[int(x) for x in q[:, :3].min(0)], max=[int(x) for x in q[:, :3].max(0)]),
                dict(bufferView=view(nq.tobytes(), 34962, 4), componentType=5120, normalized=True, count=len(n), type="VEC3"),
                dict(bufferView=view(t.astype(it).tobytes(), 34963), componentType=ct, count=t.size, type="SCALAR")]
            prims.append(dict(attributes=dict(POSITION=a, NORMAL=a + 1), indices=a + 2, material=used.index(m)))
            tris += len(t)
        g["meshes"].append(dict(name=name, primitives=prims))
        # the outer node carries the hinge placement, the inner one the quantisation scale
        g["nodes"].append(dict(name=name + " mesh", mesh=len(g["meshes"]) - 1, scale=[half * 1e-3] * 3))
        outer = dict(name=name, children=[len(g["nodes"]) - 1])
        if pl:
            outer["translation"] = [x * 1e-3 for x in pl.Base]
            outer["rotation"] = list(pl.Rotation.Q)
        g["nodes"].append(outer)
        g["scenes"][0]["nodes"].append(len(g["nodes"]) - 1)
    g["buffers"].append(dict(byteLength=len(blob)))
    js = pad4(json.dumps(g, separators=(",", ":")).encode(), b" ")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
    print(f"{os.path.basename(path)}: {tris} triangles, {os.path.getsize(path) / 1e6:.2f} MB, nodes "
          + ", ".join(n for n, _, _ in nodes))


def export(fcstd, key, finish):
    doc = App.openDocument(fcstd)
    doc.getObject("Deployment").Deploy = 0          # stowed
    doc.recompute()
    sat = next(o for o in doc.Objects if o.TypeId == "App::Part" and o.Label.startswith("Exhibit"))
    cache, bus, nodes = {}, {}, []

    def walk(o, pl):
        m = MOVING.match(o.Label)
        if m:
            sink = {}
            contents(o.LinkedObject, App.Placement(), sink, cache)
            nodes.append((f"{m[1]} {m[2]}", pl * o.Placement, sink))
        elif o.TypeId == "App::Part":
            for c in o.Group:
                if c.Visibility:
                    walk(c, pl * o.Placement)
        else:
            collect(o, pl, bus, cache)

    walk(sat, App.Placement())
    write_glb(os.path.join(OUT, f"cubesat_{key}.glb"), [("Bus", None, bus)] + nodes, finish)
    App.closeDocument(doc.Name)


os.makedirs(OUT, exist_ok=True)
fin = finishes()
for n in sorted(os.listdir(CAD)):
    k = re.match(r"CubeSat_([A-Z])_.*\.FCStd$", n)
    if k and k[1] in os.environ.get("CUBESAT_ONLY", k[1]):
        export(os.path.join(CAD, n), k[1], fin)
sys.stdout.flush()
