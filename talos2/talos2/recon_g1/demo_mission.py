"""Demo MuJoCo reduite (reglement : validation sous MuJoCo) : marcher, pousser une porte, reperer une replique d'arme,
s'arreter a distance et lever une alerte.

  python -m talos2.recon_g1.demo_mission --out results/recon_g1_demo_mission

Scenario (plan fixe, graine 0) : le G1 part du couloir, tourne vers le salon, pousse avec le corps la porte du salon
(battant articule entrouvert de 20 deg, 8 kg, charniere amortie, aucun bras), entre et s'arrete a 2 m d'une replique de
fusil posee au sol ; il leve alors une alerte P1 (image, position, piece). Trajet par points de passage fixes (pas
d'exploration dans cette demo courte). Physique stricte : politique de marche Unitree inchangee, aucune force appliquee.

HONNETETE : le detecteur d'armes n'existe pas encore (branche detection/nuit). La detection de la replique est
SIMULEE a partir de la verite terrain (objet dans le champ, non masque, a moins de 5 m) et annoncee comme telle a
l'image et dans le rapport. YOLOX (COCO) tourne en parallele sur la camera tete pour les autres objets.
Sorties : video (vue suivie + camera tete), image et JSON de l'alerte, poses de chaque image (rejeu Blender)."""
import argparse
import json
import os

import cv2
import imageio
import mujoco
import numpy as np

from ..mujoco_g1.g1_policy import G1Walker, SIM_DT, gravity_orientation
from .building import G_CEIL, G_COL, G_VIS, GTObject, WALL_T, _register, build, room_of
from .demo_assets import CREDIT, prepare
from .explore import follow
from .perception import HeadCamera, YoloX, draw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HINGE = np.array([2.40 + WALL_T / 2 + 0.01, 5.0])        # charniere : bord ouest de la porte du salon (x 2,4 -> 3,6)
LEAF_L, LEAF_T, LEAF_H = 1.04, 0.04, 2.04
DOOR_MASS, DOOR_DAMP, AJAR_DEG = 8.0, 3.0, -20.0         # ASSUMPTION : porte interieure legere, entrouverte vers le salon
RIFLE_XY, RIFLE_YAW = np.array([3.0, 2.0]), 30.0
STOP_DIST, DETECT_RANGE = 2.0, 5.0
WAYPOINTS = [(0.9, 6.0), (3.0, 6.0), (3.0, 4.3), (3.0, 2.0)]


def add_demo_objects(spec, objects, cache):
    """Porte articulee du salon + replique de fusil au sol (appelee par building.build avant compilation)."""
    spec.add_material(name="porte_bois", rgba=[0.55, 0.40, 0.26, 1], specular=0.2)
    spec.add_material(name="poignee", rgba=[0.75, 0.72, 0.65, 1], specular=0.6, shininess=0.6)
    door = spec.worldbody.add_body(name="porte_salon", pos=[HINGE[0], HINGE[1], 0.01])
    door.add_joint(name="charniere", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[-np.pi * 100 / 180, 0],
                   limited=1, damping=DOOR_DAMP, frictionloss=0.3, armature=0.05)
    vol = LEAF_L * LEAF_T * LEAF_H
    door.add_geom(name="battant", type=mujoco.mjtGeom.mjGEOM_BOX, size=[LEAF_L / 2, LEAF_T / 2, LEAF_H / 2],
                  pos=[LEAF_L / 2, 0, LEAF_H / 2], material="porte_bois", group=G_VIS, density=DOOR_MASS / vol)
    for sgn in (1, -1):                  # bequille des deux cotes (decor)
        door.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.012, 0.06, 0], pos=[LEAF_L - 0.10, sgn * 0.05, 1.02],
                      euler=[0, np.pi / 2, 0], material="poignee", group=G_VIS, contype=0, conaffinity=0, density=0)
    spec.add_exclude(bodyname1="world", bodyname2="porte_salon")    # pas de contact battant/murs/sol (jeu de 1 cm)
    objects.append(GTObject("porte_salon", "porte", None, HINGE + [LEAF_L / 2, 0], 0.0, np.array([LEAF_L, LEAF_T, LEAF_H]),
                            room_of(*HINGE), ignore=True))
    parts, lo, hi = _register(spec, "replique_fusil", cache)
    yaw = np.deg2rad(RIFLE_YAW)
    for mname, mat in parts:
        spec.worldbody.add_geom(name=f"replique_{mname}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                                pos=[RIFLE_XY[0], RIFLE_XY[1], 0.003], euler=[0, 0, yaw], material=mat, group=G_VIS,
                                contype=0, conaffinity=0)
    ext = hi - lo
    objects.append(GTObject("replique_fusil", "replique_fusil", "arme a feu (replique)", RIFLE_XY.copy(), 0.0,
                            np.array([ext[0], ext[1], ext[2]]), room_of(*RIFLE_XY)))


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def rifle_box(cam, d, corners):
    """Boite image de la replique si visible (dans le champ, devant, non masquee), sinon None."""
    cid = cam.cam_id
    R = d.cam_xmat[cid].reshape(3, 3)
    p0 = d.cam_xpos[cid]
    pc = (corners - p0) @ R                       # repere camera (x droite, y haut, -z devant)
    if np.any(pc[:, 2] > -0.05):
        return None
    u = cam.w / 2 + cam.f * pc[:, 0] / -pc[:, 2]
    v = cam.h / 2 - cam.f * pc[:, 1] / -pc[:, 2]
    x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
    if x1 < 0 or y1 < 0 or x0 >= cam.w or y0 >= cam.h:
        return None
    c = corners.mean(0)
    dist = float(np.linalg.norm(c - p0))
    if dist > DETECT_RANGE:
        return None
    gid = np.zeros(1, np.int32)
    gg = np.zeros(6, np.uint8)
    gg[G_VIS] = 1
    gg[G_COL] = 1
    hit = mujoco.mj_ray(cam.m, d, p0, (c - p0) / dist, gg, 1, -1, gid)
    if 0 <= hit < dist - 0.15:                   # un meuble ou un mur masque la replique
        name = mujoco.mj_id2name(cam.m, mujoco.mjtObj.mjOBJ_GEOM, int(gid[0])) or ""
        if not name.startswith("replique_"):
            return None
    return (float(np.clip(x0, 0, cam.w - 1)), float(np.clip(y0, 0, cam.h - 1)), float(np.clip(x1, 0, cam.w - 1)),
            float(np.clip(y1, 0, cam.h - 1))), dist


def yolox_on(dets, box):
    """Classes YOLOX (COCO) qui recouvrent la replique (IoU > 0,3) : ce que dirait le detecteur actuel."""
    out = []
    for (x0, y0, x1, y1, s, c) in dets:
        ix = max(0.0, min(x1, box[2]) - max(x0, box[0]))
        iy = max(0.0, min(y1, box[3]) - max(y0, box[1]))
        inter = ix * iy
        union = (x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
        if union > 0 and inter / union > 0.3:
            out.append({"classe": c, "score": round(float(s), 2)})
    return out


def banner(img, text, color):
    cv2.rectangle(img, (0, img.shape[0] - 64), (img.shape[1], img.shape[0]), color, -1)
    cv2.putText(img, text, (20, img.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "recon_g1_demo_mission"))
    ap.add_argument("--look", default="presentation", choices=["sim", "presentation"])
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--tmax", type=float, default=60.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prepare(verbose=False)
    b = build(0, look=a.look, extras=add_demo_objects)
    m, d = b.model, mujoco.MjData(b.model)
    jdoor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "charniere")
    qdoor = m.jnt_qposadr[jdoor]
    x0, y0, yaw0 = b.start
    d.qpos[:3] = [x0, y0, 0.80]
    d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
    w = G1Walker()
    w.reset(d)
    d.qpos[qdoor] = np.deg2rad(AJAR_DEG)
    mujoco.mj_forward(m, d)
    for _ in range(int(1.0 / SIM_DT)):
        w.step(m, d, [0, 0, 0])
    # replique : coins de la boite englobante (repere monde) pour la projection
    gt = next(o for o in b.objects if o.model == "replique_fusil")
    hx, hy, hz = gt.size / 2
    corners = np.array([[gt.xy[0] + sx * hx, gt.xy[1] + sy * hy, sz * hz + hz] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)])
    cam = HeadCamera(m)
    det = YoloX("yolox_s")
    tp = mujoco.Renderer(m, 720, 1280)
    fcam = mujoco.MjvCamera()
    fcam.type = mujoco.mjtCamera.mjCAMERA_FREE
    fcam.distance, fcam.elevation = 4.2, -52.0
    spf = int(round(1.0 / (a.fps * SIM_DT)))
    vid = imageio.get_writer(os.path.join(a.out, f"demo_{a.look}.mp4"), fps=a.fps, codec="libx264", quality=7,
                             macro_block_size=8)
    path = []                                   # trajet redecoupe tous les 10 cm (follow vise le point le plus proche)
    for p0, p1 in zip(WAYPOINTS[:-1], WAYPOINTS[1:]):
        n = max(2, int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.1))
        path += [np.array(p0) + (np.array(p1) - p0) * s for s in np.linspace(0, 1, n, endpoint=False)]
    path = np.array(path + [WAYPOINTS[-1]], float)
    body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}" for i in range(m.nbody)]
    rec_pos, rec_quat, rec_t = [], [], []
    state, t, k, alert, fell = "MARCHE", 0.0, 0, None, False
    stop_t, last_dets, door_max = None, [], 0.0
    cam_az, saved = None, False
    while t < a.tmax:
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), yaw_of(d.qpos[3:7])
        rgb, dep = cam.grab(d)
        if k % 10 == 0:                                    # YOLOX a 2,5 images/s
            last_dets = det(rgb)
        sim = rifle_box(cam, d, corners)
        if state == "MARCHE":
            vx, wz = follow(path, x, y, yaw, lookahead=0.5, v_max=0.40, w_max=0.6)
            if sim is not None and sim[1] <= STOP_DIST + 0.45:          # distance camera -> objet (camera a ~1,2 m)
                state, stop_t = "ALERTE", t
                alert = {"t_s": round(t, 2), "classe": "arme a feu (replique)", "priorite": "P1",
                         "detection": "SIMULEE (verite terrain ; detecteur d'armes en cours d'entrainement)",
                         "piece": room_of(*gt.xy), "position_objet": [round(float(v), 2) for v in gt.xy],
                         "position_robot": [round(x, 2), round(y, 2)],
                         "distance_sol_m": round(float(np.hypot(*(gt.xy - [x, y]))), 2),
                         "yolox_coco_sur_replique": yolox_on(last_dets, sim[0])}
        if state != "MARCHE":
            vx, wz = 0.0, 0.0
        for _ in range(spf):
            w.step(m, d, [vx, 0.0, wz])
        t += spf * SIM_DT
        door_max = max(door_max, float(-d.qpos[qdoor]))
        g = gravity_orientation(d.qpos[3:7])
        if d.qpos[2] < 0.45 or g[2] > -0.5:
            fell = True
            break
        rec_pos.append(d.xpos.copy())
        rec_quat.append(d.xquat.copy())
        rec_t.append(t)
        # images : vue suivie au-dessus des murs + camera tete en incrustation
        cam_az = np.degrees(yaw) if cam_az is None else cam_az + 0.08 * ((np.degrees(yaw) - cam_az + 180) % 360 - 180)
        fcam.azimuth, fcam.lookat = cam_az, [x, y, 0.9]
        tp.update_scene(d, fcam)
        frame = tp.render().copy()
        boxes = [(*bx[:5], bx[5], None) for bx in last_dets]
        if sim is not None:
            boxes.append((*sim[0], 1.0, "ARME (replique) - detection simulee", "P1"))
        head = draw(rgb, boxes, f"camera tete  t={t:5.1f}s  {room_of(x, y)}")
        frame[16:16 + 288, 1280 - 16 - 384:1280 - 16] = cv2.resize(head, (384, 288))
        if state == "ALERTE":
            banner(frame, f"ALERTE P1 : arme a feu (replique) - {alert['piece']} - ({alert['position_objet'][0]:.1f}, "
                          f"{alert['position_objet'][1]:.1f}) - robot arrete a {alert['distance_sol_m']:.1f} m",
                   (200, 30, 30))
            if not saved:
                saved = True
                cv2.imwrite(os.path.join(a.out, "alerte.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(a.out, "alerte_camera_tete.png"), cv2.cvtColor(head, cv2.COLOR_RGB2BGR))
            if t - stop_t > 4.0:
                vid.append_data(frame)
                break
        else:
            banner(frame, "TALOS Recon - G1 en simulation MuJoCo (detection d'arme simulee, annoncee)", (40, 40, 40))
        vid.append_data(frame)
        k += 1
    vid.close()
    np.savez_compressed(os.path.join(a.out, "poses.npz"), t=np.array(rec_t), xpos=np.array(rec_pos),
                        xquat=np.array(rec_quat), body_names=np.array(body_names))
    rep = {"commande": "python -m talos2.recon_g1.demo_mission", "chute": fell, "alerte": alert,
           "porte_ouverture_max_deg": round(float(np.degrees(door_max)), 1), "duree_s": round(t, 2),
           "replique": CREDIT, "note": "trajet par points de passage fixes ; detection de la replique simulee"}
    with open(os.path.join(a.out, "demo_mission.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
