"""Download and convert curated CC0 Poly Haven 3D models and textures for Presentation mode.

All downloaded assets are CC0 (Public Domain) from https://polyhaven.com and
cached under `talos2/assets/presentation/` with attribution in `CREDITS.md`.
"""
import json
import os
import urllib.request
import numpy as np
from PIL import Image

ASSETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "assets", "presentation")
)
UA = {"User-Agent": "TALOS-Sim/1.0 (Hackathon Robotics Presentation)"}

MODELS = [
    "fern_02",
    "grass_medium_01",
    "tree_stump_01",
    "dead_tree_trunk_02",
    "boulder_01",
    "namaqualand_boulder_02",
    "namaqualand_boulder_03",
    "old_military_crate",
    "ammo_box",
    "Barrel_01",
    "concrete_road_barrier",
]

TEXTURES = [
    "forrest_ground_01",
    "brown_mud_02",
    "bicolour_gravel",
    "burned_ground_01",
    "bark_brown_02",
    "corrugated_iron_02",
]


def _get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _download(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r, open(dst, "wb") as f:
        f.write(r.read())


def _convert_gltf_to_mujoco(gltf_path, out_dir, name, max_faces=1800):
    """Load glTF scene, rotate Y-up -> Z-up, ground at z=0, export parts as .obj + .png."""
    import trimesh

    meta_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    scene = trimesh.load(gltf_path, force="scene")
    # glTF is Y-up; MuJoCo is Z-up -> rotate +90 deg around X
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])

    parts = []
    # Collect meshes with their world transforms
    raw_meshes = []
    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name].copy()
        geom.apply_transform(transform)
        geom.apply_transform(rot)
        raw_meshes.append((geom_name, geom))

    if not raw_meshes:
        return []

    # Compute overall bounding box to ground at z=0 and center XY
    all_v = np.vstack([g.vertices for _, g in raw_meshes if len(g.vertices)])
    cx = float((all_v[:, 0].min() + all_v[:, 0].max()) * 0.5)
    cy = float((all_v[:, 1].min() + all_v[:, 1].max()) * 0.5)
    zmin = float(all_v[:, 2].min())

    # Group by material texture/name to keep geom count low
    for idx, (gname, geom) in enumerate(raw_meshes):
        if len(geom.faces) == 0 or len(geom.vertices) < 4:
            continue
        geom.vertices[:, 0] -= cx
        geom.vertices[:, 1] -= cy
        geom.vertices[:, 2] -= zmin

        # Decimate very dense meshes if quadric decimation is available
        if len(geom.faces) > max_faces:
            try:
                geom = geom.simplify_quadric_decimation(face_count=max_faces)
            except Exception:
                pass

        part_name = f"{name}_p{idx}"
        obj_path = os.path.join(out_dir, f"{part_name}.obj")
        tex_path = None
        rgba = [1.0, 1.0, 1.0, 1.0]

        mat = getattr(geom.visual, "material", None)
        if mat is not None:
            img = getattr(mat, "baseColorTexture", None)
            if img is None and hasattr(mat, "image"):
                img = mat.image
            if img is not None:
                tex_path = os.path.join(out_dir, f"{part_name}.png")
                im = img.convert("RGB")
                if max(im.size) > 512:
                    im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                im.save(tex_path, "PNG")
            bcf = getattr(mat, "baseColorFactor", None)
            if bcf is not None and len(bcf) == 4:
                rgba = [float(x) / 255.0 if max(bcf) > 1.0 else float(x) for x in bcf]

        # Export clean OBJ (vertices, normals, UVs, faces) without external .mtl dependency
        obj_txt = trimesh.exchange.obj.export_obj(geom, include_normals=True, include_texture=True)
        # Strip mtllib/usemtl lines so MuJoCo loads pure geometry + UV cleanly
        lines = [ln for ln in obj_txt.splitlines() if not ln.startswith(("mtllib ", "usemtl "))]
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        parts.append({
            "name": part_name,
            "obj": f"{part_name}.obj",
            "tex": f"{part_name}.png" if tex_path else None,
            "rgba": rgba,
            "bounds": [geom.bounds[0].tolist(), geom.bounds[1].tolist()],
        })

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(parts, f, indent=2)
    return parts


def fetch_all(verbose=True):
    os.makedirs(ASSETS_DIR, exist_ok=True)
    tex_dir = os.path.join(ASSETS_DIR, "textures")
    mod_dir = os.path.join(ASSETS_DIR, "models")
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(mod_dir, exist_ok=True)

    # 1. Textures (1k Diffuse JPG)
    for tid in TEXTURES:
        dst = os.path.join(tex_dir, f"{tid}.jpg")
        if os.path.exists(dst):
            continue
        try:
            d = _get_json(f"https://api.polyhaven.com/files/{tid}")
            diff = d.get("Diffuse", {}).get("1k", {})
            info = diff.get("jpg") or diff.get("png")
            if info:
                _download(info["url"], dst)
                if verbose:
                    print(f"[tex] {tid} OK")
        except Exception as e:
            if verbose:
                print(f"[tex] {tid} ERR: {e}")

    # 2. Models (1k glTF -> Z-up OBJ + PNG)
    for mid in MODELS:
        mdir = os.path.join(mod_dir, mid)
        raw_dir = os.path.join(mdir, "_raw")
        manifest = os.path.join(mdir, "manifest.json")
        if os.path.exists(manifest):
            continue
        try:
            d = _get_json(f"https://api.polyhaven.com/files/{mid}")
            g = d.get("gltf", {}).get("1k", {}).get("gltf")
            if not g:
                continue
            os.makedirs(raw_dir, exist_ok=True)
            gltf_path = os.path.join(raw_dir, os.path.basename(g["url"]))
            _download(g["url"], gltf_path)
            for rel, inc in g.get("include", {}).items():
                low = rel.lower()
                # Skip heavy PBR maps not needed for MuJoCo RGB diffuse export
                if any(k in low for k in ("_nor_", "_arm", "_rough", "_ao", "_disp", "_mask")):
                    continue
                if inc.get("size", 0) > 15_000_000:
                    raise RuntimeError(f"bin too large ({inc['size']} bytes)")
                _download(inc["url"], os.path.join(raw_dir, rel))
            parts = _convert_gltf_to_mujoco(gltf_path, mdir, mid)
            if verbose:
                print(f"[mod] {mid} OK ({len(parts)} parts)", flush=True)
        except Exception as e:
            if verbose:
                print(f"[mod] {mid} ERR: {e}", flush=True)

    # 3. Credits file (required by hackathon rules)
    credits_path = os.path.join(ASSETS_DIR, "CREDITS.md")
    with open(credits_path, "w", encoding="utf-8") as f:
        f.write("# Third-Party CC0 Assets Credits\n\n")
        f.write("All 3D models and photoscanned textures in this directory are **CC0 (Public Domain)** from **Poly Haven** (https://polyhaven.com).\n\n")
        f.write("## 3D Models\n")
        for mid in MODELS:
            f.write(f"- `{mid}`: https://polyhaven.com/a/{mid}\n")
        f.write("\n## Textures\n")
        for tid in TEXTURES:
            f.write(f"- `{tid}`: https://polyhaven.com/a/{tid}\n")


if __name__ == "__main__":
    fetch_all(verbose=True)
