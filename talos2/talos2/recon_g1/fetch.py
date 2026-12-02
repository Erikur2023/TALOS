"""Telecharge les objets a detecter (Poly Haven, CC0) et le detecteur YOLOX (ONNX officiel, Apache-2.0).

  python -m talos2.recon_g1.fetch

Mobilier : glTF 1k Poly Haven -> OBJ + PNG Z-up (convertisseur de talos2.mujoco_g1.fetch_assets, reutilise tel quel),
cache dans talos2/assets/recon/models/<id>/ (ignore par git, credits dans talos2/assets/recon/CREDITS.md).
Detecteur : release officielle Megvii-BaseDetection/YOLOX 0.1.1rc0. Format ONNX (graphe + poids, aucun pickle, aucun
code execute au chargement). La release ne publie pas d'empreinte : on verifie la taille annoncee par l'API GitHub,
on valide le graphe avec onnx.checker, et on epingle le SHA-256 obtenu au premier telechargement (WEIGHTS_SHA256)."""
import hashlib
import os
import urllib.request

from ..mujoco_g1.fetch_assets import _convert_gltf_to_mujoco, _download, _get_json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS = os.path.join(ROOT, "assets", "recon")
MODELS_DIR = os.path.join(ASSETS, "models")
WEIGHTS_DIR = os.path.join(ASSETS, "weights")

# id Poly Haven -> classe COCO attendue (verite terrain pour les metriques)
MODELS = {
    "ArmChair_01": "chair",
    "dining_chair_02": "chair",
    "plastic_monobloc_chair_01": "chair",
    "Sofa_01": "couch",
    "sofa_03": "couch",
    "GothicBed_01": "bed",
    "dining_table": "dining table",
    "WoodenTable_01": "dining table",
    "Television_01": "tv",
    "television_02": "tv",
    "potted_plant_01": "potted plant",
    "potted_plant_02": "potted plant",
    "potted_plant_04": "potted plant",
    "ceramic_vase_01": "vase",
    "vintage_suitcase": "suitcase",
    "classic_laptop": "laptop",
    "wine_bottles_01": "bottle",
    "vintage_microwave": "microwave",
    "painted_wooden_bench": "bench",
    "wall_clock": "clock",
    "old_military_crate": None,      # leurre hors COCO : ne doit rien declencher
    "ammo_box": None,
}

# Textures CC0 Poly Haven (diffuse 1k) du rendu « presentation » (sols, murs) : n'affectent pas le rendu par defaut
TEXTURES = {"laminate_floor_02": "sol des pieces", "floor_tiles_06": "sol du couloir", "plastered_wall_04": "murs"}
TEXTURES_DIR = os.path.join(ASSETS, "textures")

YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{name}.onnx"
YOLOX_SIZE = {"yolox_s": 35858002, "yolox_m": 101259744, "yolox_tiny": 20219662, "yolox_nano": 3659407}
# Epingle au premier telechargement (2 dec. 2026) ; un fichier different est refuse.
WEIGHTS_SHA256 = {
    "yolox_s": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    "yolox_m": "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def weights_path(name="yolox_s"):
    return os.path.join(WEIGHTS_DIR, name + ".onnx")


def fetch_weights(name="yolox_s"):
    dst = weights_path(name)
    if not os.path.exists(dst):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        tmp = dst + ".part"
        req = urllib.request.Request(YOLOX_URL.format(name=name), headers={"User-Agent": "TALOS-Sim/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, dst)
    verify_weights(name)
    return dst


def verify_weights(name="yolox_s"):
    """Taille de la release + graphe ONNX valide + empreinte epinglee. Leve une erreur sinon."""
    import onnx
    p = weights_path(name)
    size = os.path.getsize(p)
    if size != YOLOX_SIZE[name]:
        raise RuntimeError(f"{p}: taille {size} != {YOLOX_SIZE[name]} (release officielle)")
    h = sha256(p)
    if name in WEIGHTS_SHA256 and h != WEIGHTS_SHA256[name]:
        raise RuntimeError(f"{p}: SHA-256 {h} != empreinte epinglee {WEIGHTS_SHA256[name]}")
    onnx.checker.check_model(p)
    return h


def fetch_models(verbose=True):
    os.makedirs(MODELS_DIR, exist_ok=True)
    for mid in MODELS:
        mdir = os.path.join(MODELS_DIR, mid)
        if os.path.exists(os.path.join(mdir, "manifest.json")):
            continue
        try:
            d = _get_json(f"https://api.polyhaven.com/files/{mid}")
            g = d.get("gltf", {}).get("1k", {}).get("gltf")
            if not g:
                print(f"[mod] {mid}: pas de glTF 1k")
                continue
            raw = os.path.join(mdir, "_raw")
            os.makedirs(raw, exist_ok=True)
            gltf = os.path.join(raw, os.path.basename(g["url"]))
            _download(g["url"], gltf)
            for rel, inc in g.get("include", {}).items():
                if any(k in rel.lower() for k in ("_nor_", "_arm", "_rough", "_ao", "_disp", "_mask", "_metal")):
                    continue
                _download(inc["url"], os.path.join(raw, rel))
            parts = _convert_gltf_to_mujoco(gltf, mdir, mid, max_faces=6000)
            if verbose:
                print(f"[mod] {mid} OK ({len(parts)} pieces)", flush=True)
        except Exception as e:                                   # un modele manquant n'arrete pas la mission
            print(f"[mod] {mid} ERREUR : {e}", flush=True)
    write_credits()


def fetch_textures(verbose=True):
    os.makedirs(TEXTURES_DIR, exist_ok=True)
    for tid in TEXTURES:
        dst = os.path.join(TEXTURES_DIR, f"{tid}.jpg")
        if os.path.exists(dst):
            continue
        try:
            d = _get_json(f"https://api.polyhaven.com/files/{tid}")
            diff = d.get("Diffuse", {}).get("1k", {})
            info = diff.get("jpg") or diff.get("png")
            _download(info["url"], dst)
            if verbose:
                print(f"[tex] {tid} OK", flush=True)
        except Exception as e:
            print(f"[tex] {tid} ERREUR : {e}", flush=True)
    write_credits()


def write_credits():
    with open(os.path.join(ASSETS, "CREDITS.md"), "w", encoding="utf-8") as f:
        f.write("# Credits des objets de la scene batiment (recon_g1)\n\n")
        f.write("Modeles 3D **CC0 (domaine public)** de **Poly Haven** (https://polyhaven.com), convertis en OBJ/PNG.\n\n")
        for mid in MODELS:
            f.write(f"- `{mid}` : https://polyhaven.com/a/{mid}\n")
        f.write("\nTextures CC0 Poly Haven (rendu presentation) :\n")
        for tid, use in TEXTURES.items():
            f.write(f"- `{tid}` ({use}) : https://polyhaven.com/a/{tid}\n")
        f.write("\nDetecteur : YOLOX (Megvii, Apache-2.0), https://github.com/Megvii-BaseDetection/YOLOX, "
                "poids ONNX officiels de la release 0.1.1rc0, entraines sur COCO 2017 (annotations CC BY 4.0).\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolox_s,yolox_m")
    a = ap.parse_args()
    fetch_models()
    fetch_textures()
    for n in a.weights.split(","):
        p = fetch_weights(n)
        print(f"[yolox] {n} OK sha256={sha256(p)}")
