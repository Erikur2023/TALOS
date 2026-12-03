"""Export d'une scene MuJoCo vers Blender (rejeu photorealiste d'un run deja simule).

  python -m talos2.blender.export_scene --poses results/recon_g1_demo_mission/poses.npz --out results/blender_demo

Ecrit dans --out : scene.json (corps, geometries, materiaux, pieces), meshes/*.obj (sommets, normales, UV tels que
compiles par MuJoCo), textures/*.png, et reprend poses.npz (positions et quaternions de chaque corps a chaque image).
Le rejeu ne recalcule rien : il reproduit exactement les poses du run MuJoCo (meme trajectoire, meme porte)."""
import argparse
import json
import os
import shutil

import mujoco
import numpy as np
from PIL import Image

from ..recon_g1.building import G_CEIL, G_COL, build
from ..recon_g1.demo_mission import add_demo_objects

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GTYPE = {int(mujoco.mjtGeom.mjGEOM_PLANE): "plane", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
         int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
         int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_MESH): "mesh"}


def robot_bodies(m):
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    ids = set()
    for b in range(m.nbody):
        a = b
        while a > 0 and a != root:
            a = m.body_parentid[a]
        if a == root:
            ids.add(b)
    return ids


def export_texture(m, tid, outdir, cache):
    if tid in cache:
        return cache[tid]
    w, h, c = int(m.tex_width[tid]), int(m.tex_height[tid]), int(m.tex_nchannel[tid])
    if m.tex_type[tid] != mujoco.mjtTexture.mjTEXTURE_2D or w * h == 0:
        cache[tid] = None
        return None
    adr = int(m.tex_adr[tid])
    data = np.asarray(m.tex_data[adr:adr + w * h * c], np.uint8).reshape(h, w, c)
    fn = f"tex_{tid}.png"
    Image.fromarray(data[..., :3] if c >= 3 else data[..., 0]).save(os.path.join(outdir, "textures", fn))
    cache[tid] = fn
    return fn


def export_mesh(m, mid, outdir, cache):
    if mid in cache:
        return cache[mid]
    va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
    fa, fnum = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
    v = m.mesh_vert[va:va + vn]
    f = m.mesh_face[fa:fa + fnum]
    ta, tn = int(m.mesh_texcoordadr[mid]), int(m.mesh_texcoordnum[mid])
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    if ta >= 0 and tn > 0:
        uv = m.mesh_texcoord[ta:ta + tn]
        ft = m.mesh_facetexcoord[fa:fa + fnum]
        lines += [f"vt {a:.6f} {1.0 - b:.6f}" for a, b in uv]
        lines += [f"f {a + 1}/{p + 1} {b + 1}/{q + 1} {c + 1}/{r + 1}" for (a, b, c), (p, q, r) in zip(f, ft)]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in f]
    fn = f"mesh_{mid}.obj"
    with open(os.path.join(outdir, "meshes", fn), "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    cache[mid] = fn
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default=os.path.join(ROOT, "results", "recon_g1_demo_mission", "poses.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "blender_demo"))
    a = ap.parse_args()
    for sub in ("meshes", "textures"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    b = build(0, look="presentation", extras=add_demo_objects)
    m = b.model
    robot = robot_bodies(m)
    tcache, mcache, geoms = {}, {}, []
    for g in range(m.ngeom):
        grp, body = int(m.geom_group[g]), int(m.geom_bodyid[g])
        if grp in (G_COL, G_CEIL, 3):
            continue
        if body in robot and grp != 1:          # robot : geometries visuelles (groupe 1) seulement, pas les doublons
            continue
        if body not in robot and grp == 1:
            continue
        mat = int(m.geom_matid[g])
        rgba = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()
        if rgba[3] <= 0.01:
            continue
        tex = None
        rep, uni = [1.0, 1.0], False
        if mat >= 0:
            tid = int(m.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
            if tid >= 0:
                tex = export_texture(m, tid, a.out, tcache)
                rep, uni = m.mat_texrepeat[mat].tolist(), bool(m.mat_texuniform[mat])
        e = {"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}", "body": body,
             "type": GTYPE.get(int(m.geom_type[g]), "box"), "size": m.geom_size[g].tolist(),
             "pos": m.geom_pos[g].tolist(), "quat": m.geom_quat[g].tolist(), "rgba": rgba, "texture": tex,
             "texrepeat": rep, "texuniform": uni,
             "specular": float(m.mat_specular[mat]) if mat >= 0 else 0.3,
             "reflectance": float(m.mat_reflectance[mat]) if mat >= 0 else 0.0}
        if e["type"] == "mesh":
            e["mesh"] = export_mesh(m, int(m.geom_dataid[g]), a.out, mcache)
        geoms.append(e)
    scene = {"bodies": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}" for i in range(m.nbody)],
             "robot_bodies": sorted(robot), "geoms": geoms,
             "rooms": {k: list(map(float, v)) for k, v in b.plan.rooms.items()},
             "wall_height": 2.5, "fps": 25}
    with open(os.path.join(a.out, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f)
    shutil.copy(a.poses, os.path.join(a.out, "poses.npz"))
    z = np.load(a.poses)
    assert z["xpos"].shape[1] == m.nbody, "poses.npz ne correspond pas a cette scene"
    print(f"export : {len(geoms)} geometries, {len(mcache)} maillages, {len([t for t in tcache.values() if t])} textures, "
          f"{z['xpos'].shape[0]} images -> {a.out}")


if __name__ == "__main__":
    main()
