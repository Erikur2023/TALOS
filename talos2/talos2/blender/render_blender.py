"""Rendu photorealiste dans Blender d'un run MuJoCo exporte par export_scene.py (a lancer PAR Blender).

  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b -P talos2/blender/render_blender.py -- \
      --scene results/blender_demo --frames 0,170,300 --samples 64
  (ajouter --anim 0:370:2 pour une sequence d'images ; --device GPU si la carte graphique est libre)

Reconstruit les geometries (maillages OBJ, boites, plans, cylindres), les materiaux (couleur, texture photo CC0 en
projection boite pour murs et sols), anime chaque corps avec les poses enregistrees (aucun recalcul physique), ajoute
soleil, lampes par piece et camera suiveuse au-dessus des murs, puis rend avec Cycles."""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector


def args():
    import argparse
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--frames", default="0")
    ap.add_argument("--anim", default="")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def material(g, root, cache):
    key = (tuple(round(c, 3) for c in g["rgba"]), g["texture"], tuple(g["texrepeat"]), g["texuniform"], g["type"])
    if key in cache:
        return cache[key]
    mat = bpy.data.materials.new(f"mat_{len(cache)}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    rgb = [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in g["rgba"][:3]]   # sRGB -> lineaire
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = float(np.clip(0.9 - 0.9 * g["specular"], 0.25, 0.9))
    if g["reflectance"] > 0.05:
        bsdf.inputs["Roughness"].default_value = 0.3
    if g["texture"]:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.join(root, "textures", g["texture"]), check_existing=True)
        if g["type"] != "mesh":                       # murs, sols : projection boite en metres, comme texuniform
            coord = nt.nodes.new("ShaderNodeTexCoord")
            mapn = nt.nodes.new("ShaderNodeMapping")
            r = g["texrepeat"]
            mapn.inputs["Scale"].default_value = (r[0], r[1], r[0])
            tex.projection = "BOX"
            tex.projection_blend = 0.25
            nt.links.new(coord.outputs["Object"], mapn.inputs["Vector"])
            nt.links.new(mapn.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    cache[key] = mat
    return mat


def make_geom(g, root):
    t, s = g["type"], g["size"]
    if t == "mesh":
        bpy.ops.wm.obj_import(filepath=os.path.join(root, "meshes", g["mesh"]), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        try:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.shade_auto_smooth(angle=math.radians(35))
        except Exception:
            pass
        return obj
    if t == "box":
        bpy.ops.mesh.primitive_cube_add(size=2)
        obj = bpy.context.active_object
        k = (hash(g["name"]) % 7) * 0.0015      # murs qui se recouvrent : casse les faces coplanaires (bandes noires)
        obj.scale = (s[0] * (1 + k), s[1] * (1 + k), s[2] * (1 + k))
    elif t == "plane":
        bpy.ops.mesh.primitive_plane_add(size=2)
        obj = bpy.context.active_object
        obj.scale = (s[0] or 50, s[1] or 50, 1)
    elif t in ("cylinder", "capsule"):
        bpy.ops.mesh.primitive_cylinder_add(radius=s[0], depth=2 * s[1], vertices=24)
        obj = bpy.context.active_object
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=s[0])
        obj = bpy.context.active_object
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def main():
    a = args()
    root = os.path.abspath(a.scene)
    S = json.load(open(os.path.join(root, "scene.json"), encoding="utf-8"))
    z = np.load(os.path.join(root, "poses.npz"))
    xpos, xquat = z["xpos"], z["xquat"]
    nf = xpos.shape[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    moving = sorted({g["body"] for g in S["geoms"] if g["body"] != 0})
    emps = {}
    for i in moving:
        e = bpy.data.objects.new(f"corps_{S['bodies'][i]}", None)
        sc.collection.objects.link(e)
        e.rotation_mode = "QUATERNION"
        emps[i] = e
    cache = {}
    for g in S["geoms"]:
        obj = make_geom(g, root)
        obj.name = g["name"][:60]
        obj.data.materials.clear()
        obj.data.materials.append(material(g, root, cache))
        obj.rotation_mode = "QUATERNION"
        obj.location = g["pos"]
        obj.rotation_quaternion = g["quat"]
        if g["body"] != 0:
            obj.parent = emps[g["body"]]
    for f in range(nf):                                   # poses du run MuJoCo, image par image
        for i, e in emps.items():
            e.location = xpos[f, i].tolist()
            e.rotation_quaternion = xquat[f, i].tolist()
            e.keyframe_insert("location", frame=f)
            e.keyframe_insert("rotation_quaternion", frame=f)
    # camera suiveuse au-dessus des murs (comme la video MuJoCo), cap lisse
    pel = S["bodies"].index("pelvis")
    target = bpy.data.objects.new("cible", None)
    sc.collection.objects.link(target)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    sc.collection.objects.link(cam)
    cam.data.lens = 28
    c = cam.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    az = None
    for f in range(nf):
        w, x, y, zq = xquat[f, pel]
        yaw = math.atan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
        az = yaw if az is None else az + 0.08 * ((yaw - az + math.pi) % (2 * math.pi) - math.pi)
        look = Vector((xpos[f, pel, 0], xpos[f, pel, 1], 0.9))
        el, dist = math.radians(-52), 4.2
        fwd = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        target.location = look
        cam.location = look - dist * fwd
        target.keyframe_insert("location", frame=f)
        cam.keyframe_insert("location", frame=f)
    sc.camera = cam
    # lumieres : soleil, lampe par piece, ciel doux
    sun = bpy.data.objects.new("soleil", bpy.data.lights.new("soleil", "SUN"))
    sc.collection.objects.link(sun)
    sun.data.energy, sun.data.angle = 2.0, math.radians(3)
    sun.rotation_euler = (math.radians(35), math.radians(10), math.radians(30))
    for name, (x0, y0, x1, y1) in S["rooms"].items():
        L = bpy.data.objects.new(f"lampe_{name}", bpy.data.lights.new(f"lampe_{name}", "AREA"))
        sc.collection.objects.link(L)
        L.data.shape, L.data.size, L.data.size_y = "RECTANGLE", 0.6 * (x1 - x0), 0.6 * (y1 - y0)
        L.data.energy = 10.0 * (x1 - x0) * (y1 - y0)
        L.data.color = (1.0, 0.92, 0.82)
        L.location = ((x0 + x1) / 2, (y0 + y1) / 2, S["wall_height"] - 0.05)
    world = bpy.data.worlds.new("monde")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.62, 0.72, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    # rendu
    sc.render.engine = "CYCLES"
    sc.cycles.device = a.device
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    rx, ry = map(int, a.res.split("x"))
    sc.render.resolution_x, sc.render.resolution_y = rx, ry
    sc.render.fps = S.get("fps", 25)
    sc.view_settings.exposure = -0.3
    try:
        sc.view_settings.view_transform = "AgX"
    except Exception:
        pass
    out = os.path.abspath(a.out or os.path.join(root, "rendus"))
    os.makedirs(out, exist_ok=True)
    if a.anim:
        f0, f1, st = map(int, a.anim.split(":"))
        sc.frame_start, sc.frame_end, sc.frame_step = f0, min(f1, nf - 1), st
        sc.render.filepath = os.path.join(out, "anim_")
        sc.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(animation=True)
    else:
        for f in [int(v) for v in a.frames.split(",")]:
            sc.frame_set(min(f, nf - 1))
            sc.render.filepath = os.path.join(out, f"image_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"rendu {sc.render.filepath}", flush=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "scene_talos.blend"))


main()
