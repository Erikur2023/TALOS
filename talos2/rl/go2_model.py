"""Modele Unitree Go2 au format du Go1 de MuJoCo Playground (memes noms de corps, sites, capteurs, actionneurs), pour
reutiliser l'environnement Go1Joystick, nos politiques (memes obs/actions) et la pile mission CPU (quad.py).

Source des parametres Go2 : MuJoCo Menagerie `unitree_go2/go2_mjx.xml` (BSD-3, Unitree / Google DeepMind) :
masses et inerties de chaque corps, positions des hanches et cuisses, debattements articulaires, rayon du pied,
position de l'IMU. Couples max : URDF Unitree `unitree_rl_gym/resources/robots/go2/urdf/go2.urdf` (BSD-3) = 23,7 Nm
hanches/cuisses, 35,55 Nm genoux, identiques au Go1 Playground : on garde donc ses actionneurs (PD Kp 35).
Les maillages visuels restent ceux du Go1 (sans effet sur la physique). Corps racine garde le nom `trunk`.

Usage (WSL, venv Playground) : python go2_model.py  -> ecrit rl/models/go2/ (assets + scene.xml) et
rl/models/go2_pg/*.xml (pour l'entrainement, voir use_go2())."""
import os, re, json
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CPU = os.path.join(HERE, "models", "go2")
OUT_PG = os.path.join(HERE, "models", "go2_pg")
SIDES = ("FR", "FL", "RR", "RL")


def go2_params(go2_xml_text):
    r = ET.fromstring(go2_xml_text)
    P = {"inertial": {}, "pos": {}}
    for b in r.iter("body"):
        name = "trunk" if b.get("name") == "base" else b.get("name")
        P["pos"][name] = b.get("pos")
        i = b.find("inertial")
        if i is not None:
            P["inertial"][name] = dict(i.attrib)
    for b in r.iter("body"):
        if b.get("name") == "base":
            for s in b.findall("site"):
                if s.get("name") == "imu":
                    P["imu"] = s.get("pos")
    return P


RANGES = {"abduction": "-1.0472 1.0472", "hip": "-1.5708 3.4907", "knee": "-2.7227 -0.83776"}
# Aligne sur le modele OFFICIEL Unitree utilise pour la validation Innov8 (unitree_mujoco/unitree_robots/go2/go2.xml) :
# rayon de pied 0,022 m, couple genou 45,43 Nm (site Unitree : ~45 Nm), frottement sec articulaire 0,2 Nm.
# (Avant le 30/11 13 h 30 : pied 0,0175 Menagerie, genou 35,55 Nm, frottement Go1 0,3 / 1,0.)
FOOT_R = "0.022"
KNEE_FORCE = "-45.43 45.43"
FRICTIONLOSS = "0.2"


def make_go2(go1_text, go2_text):
    P = go2_params(go2_text)
    t = go1_text
    t = t.replace('model="go1', 'model="go2_as_go1')
    r = ET.fromstring(t)
    for d in r.iter("default"):                                   # debattements articulaires Go2
        c = d.get("class")
        if c in RANGES:
            j = d.find("joint")
            j.set("range", RANGES[c])
            j.set("frictionloss", FRICTIONLOSS)
            if c == "knee":
                pos = d.find("position")
                if pos is None:
                    pos = ET.SubElement(d, "position")
                pos.set("forcerange", KNEE_FORCE)
    for b in r.iter("body"):
        n = b.get("name")
        if n in P["pos"] and n != "trunk":
            b.set("pos", P["pos"][n])
        if n in P["inertial"]:
            i = b.find("inertial")
            for k in list(i.attrib):
                del i.attrib[k]
            for k, v in P["inertial"][n].items():
                i.set(k, v)
        for s in b.findall("site"):
            if s.get("name") == "imu" and "imu" in P:
                s.set("pos", P["imu"])
    for g in r.iter("geom"):                                      # rayon des pieds
        if g.get("name") in SIDES:
            g.set("size", FOOT_R)
    return ET.tostring(r, encoding="unicode")


def main():
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src.locomotion.go1 import base as go1base, go1_constants as C1
    go1_feet = (C1.ROOT_PATH / "xmls" / "go1_mjx_feetonly.xml").read_text()
    go2_text = (mjx_env.MENAGERIE_PATH / "unitree_go2" / "go2_mjx.xml").read_text()
    go2_feet = make_go2(go1_feet, go2_text)
    os.makedirs(OUT_PG, exist_ok=True)
    open(os.path.join(OUT_PG, "go2_mjx_feetonly.xml"), "w").write(go2_feet)
    for task, xml in (("flat", C1.FEET_ONLY_FLAT_TERRAIN_XML), ("rough", C1.FEET_ONLY_ROUGH_TERRAIN_XML)):
        s = xml.read_text().replace("go1_mjx_feetonly.xml", "go2_mjx_feetonly.xml")
        open(os.path.join(OUT_PG, "scene_go2_%s.xml" % task), "w").write(s)
    # copie CPU (meme organisation que rl/models/go1, export_models.py)
    assets = go1base.get_assets()
    assets["go2_mjx_feetonly.xml"] = go2_feet.encode()
    for k, v in assets.items():
        p = os.path.join(OUT_CPU, "assets", k)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(v)
    scene = C1.FEET_ONLY_FLAT_TERRAIN_XML.read_text().replace("go1_mjx_feetonly.xml", "go2_mjx_feetonly.xml")
    open(os.path.join(OUT_CPU, "scene.xml"), "w").write(scene)
    json.dump({"scene": "go2 (Menagerie params) in go1 Playground layout", "n_assets": len(assets)},
              open(os.path.join(OUT_CPU, "info.json"), "w"))
    print("ok", OUT_PG, OUT_CPU)


def use_go2():
    """A appeler AVANT registry.load('Go1Joystick...') : l'environnement Go1 charge alors le modele Go2."""
    from mujoco_playground._src.locomotion.go1 import base as go1base, go1_constants as C1
    get0 = go1base.get_assets

    def get_assets():
        a = get0()
        a["go2_mjx_feetonly.xml"] = open(os.path.join(OUT_PG, "go2_mjx_feetonly.xml"), "rb").read()
        return a
    go1base.get_assets = get_assets
    paths = {"flat_terrain": os.path.join(OUT_PG, "scene_go2_flat.xml"),
             "rough_terrain": os.path.join(OUT_PG, "scene_go2_rough.xml")}
    from etils import epath
    C1.task_to_xml = lambda task_name: epath.Path(paths[task_name])


if __name__ == "__main__":
    main()
