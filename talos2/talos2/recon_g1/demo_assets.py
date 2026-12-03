"""Repliques d'armes pour la demo (Quaternius « Ultimate Gun Pack », CC0, https://opengameart.org/content/low-poly-guns-pack).

  python -m talos2.recon_g1.demo_assets        # telecharge le pack et convertit 2 modeles -> assets/recon/models/<id>/

Convertit l'OBJ (un sous-maillage par materiau, couleurs Kd) au format des modeles de la scene (manifest.json + OBJ),
a l'echelle reelle : fusil d'assaut ~0,9 m, pistolet ~0,2 m. Le modele est pose a plat (epaisseur verticale)."""
import json
import os
import urllib.request
import zipfile

import numpy as np

from .fetch import MODELS_DIR

URL = "https://opengameart.org/sites/default/files/ultimate_gun_pack_by_quaternius.zip"
PACK = "Ultimate Gun Pack - July 2019/OBJ/"
REPLICAS = {"replique_fusil": ("AssaultRifle_1", 0.90), "replique_pistolet": ("Pistol_1", 0.20)}   # id -> (modele, longueur m)
CREDIT = "Quaternius, Ultimate Gun Pack (CC0), https://opengameart.org/content/low-poly-guns-pack"


def _zip_path():
    d = os.path.join(os.path.dirname(MODELS_DIR), "_downloads")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "ultimate_gun_pack_by_quaternius.zip")
    if not os.path.exists(p):
        req = urllib.request.Request(URL, headers={"User-Agent": "TALOS-Sim/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(p + ".part", "wb") as f:
            f.write(r.read())
        os.replace(p + ".part", p)
    return p


def prepare(verbose=True):
    import trimesh
    z = zipfile.ZipFile(_zip_path())
    for rid, (name, length) in REPLICAS.items():
        out = os.path.join(MODELS_DIR, rid)
        if os.path.exists(os.path.join(out, "manifest.json")):
            continue
        tmp = os.path.join(out, "_src")
        os.makedirs(tmp, exist_ok=True)
        for ext in ("obj", "mtl"):
            with z.open(PACK + f"{name}.{ext}") as src, open(os.path.join(tmp, f"{name}.{ext}"), "wb") as dst:
                dst.write(src.read())
        scene = trimesh.load(os.path.join(tmp, f"{name}.obj"), force="scene")
        geoms = [(k, g.copy()) for k, g in scene.geometry.items() if len(g.faces)]
        allv = np.vstack([g.vertices for _, g in geoms])
        lo, hi = allv.min(0), allv.max(0)
        s = length / float((hi - lo).max())
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        parts = []
        for i, (k, g) in enumerate(geoms):
            g.vertices = (g.vertices - c) * s
            # pose a plat : l'axe d'epaisseur (z du modele) reste vertical, l'arme repose sur sa face laterale
            kd = np.array(getattr(g.visual.material, "diffuse", [40, 40, 40, 255]), float)[:3] / 255.0
            rgb = np.clip(kd * 1.6 + 0.05, 0, 1)                 # couleurs du pack tres sombres : leger eclaircissement
            fn = f"{rid}_p{i}.obj"
            with open(os.path.join(out, fn), "w", encoding="utf-8") as f:
                txt = trimesh.exchange.obj.export_obj(g, include_normals=True, include_texture=False)
                f.write("\n".join(l for l in txt.splitlines() if not l.startswith(("mtllib", "usemtl"))) + "\n")
            parts.append({"name": f"{rid}_p{i}", "obj": fn, "tex": None, "rgba": [*rgb.tolist(), 1.0],
                          "bounds": [g.bounds[0].tolist(), g.bounds[1].tolist()]})
        with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(parts, f, indent=1)
        if verbose:
            ext = np.max([p["bounds"][1] for p in parts], 0) - np.min([p["bounds"][0] for p in parts], 0)
            print(f"[replique] {rid} <- {name} : {len(parts)} pieces, {np.round(ext, 3)} m")


if __name__ == "__main__":
    prepare()
