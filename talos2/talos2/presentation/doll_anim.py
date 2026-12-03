"""Vidéo « maison en coupe » d'une fouille complète : le G1 rejoué avec sa vraie posture (enregistrée pendant la fouille,
TALOS_QPOS_LOG=1) dans la maison habillée, vue de dessus, avec la trace de son vrai trajet qui s'allonge.

Rien n'est inventé : chaque image remet le robot (et les portes) dans l'état exact enregistré par la simulation physique
(`qpos.npz`), sur la même maison housegen. Seuls l'éclairage, le décor sans collision et le cadrage sont ajoutés.

    TALOS_QPOS_LOG=1 python -m talos2.fouille --maison 2 --out results/fouille/maison_2
    python -m talos2.presentation.doll_anim --res results/fouille/maison_2/maison_2

Sorties : simulation_complete_maison_<N>.mp4 et .gif dans results/presentation/ (ou --out)."""
import argparse
import os

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from talos2.presentation import cine as C

FREE = int(mujoco.mjtJoint.mjJNT_FREE)
BALL = int(mujoco.mjtJoint.mjJNT_BALL)


def _qsize(jtype):
    return 7 if jtype == FREE else 4 if jtype == BALL else 1


def joint_map(m, names, adr_src):
    """[(adresse dans m, adresse dans l'enregistrement, taille)] par nom d'articulation ; base flottante sans nom :
    première articulation libre de part et d'autre."""
    src = {str(n): int(a) for n, a in zip(names, adr_src) if str(n)}
    out = []
    free_src = [int(a) for n, a in zip(names, adr_src) if not str(n)]
    for j in range(m.njnt):
        n, t, a = m.joint(j).name, int(m.jnt_type[j]), int(m.jnt_qposadr[j])
        if n in src:
            out.append((a, src[n], _qsize(t)))
        elif not n and t == FREE and free_src:
            out.append((a, free_src.pop(0), 7))
    return out


def hud(img, lines, sub):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    fp = C.police()
    f_big = ImageFont.truetype(fp, 30) if fp else ImageFont.load_default()
    f_small = ImageFont.truetype(fp, 20) if fp else ImageFont.load_default()
    dr.rectangle([0, 0, im.width, 56], fill=(8, 10, 14))
    dr.text((22, 12), lines, font=f_big, fill=(235, 240, 245))
    dr.rectangle([0, im.height - 40, im.width, im.height], fill=(8, 10, 14))
    dr.text((22, im.height - 33), sub, font=f_small, fill=(170, 190, 200))
    return np.asarray(im)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default=os.path.join(C.RACINE, "results", "fouille", "maison_2", "maison_2"))
    ap.add_argument("--maison", type=int, default=2)
    ap.add_argument("--speed", type=float, default=24.0, help="secondes simulées par seconde de vidéo")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out", default=C.OUT)
    ap.add_argument("--gif-width", type=int, default=720)
    ap.add_argument("--hud", action="store_true", help="bandeaux de texte (temps, détections) ; sans : image propre")
    a = ap.parse_args(argv)
    C.SS = 1
    C.set_out(a.out)

    q = np.load(os.path.join(a.res, "qpos.npz"))
    tr = np.load(os.path.join(a.res, "trajectoire.npz"))
    t_rec, Q, nobj = q["t"], q["qpos"], q["n_obj"]
    path = tr["vrai"]
    keep = [(float(x), float(y), 0.45) for x, y in path[::20, :2]]
    b = C.combat_scene(a.maison, keep_clear=keep)
    m = b.model
    C.mood(m, warm_rooms=["salon", "cuisine", "reserve", "bureau 2", "chambre", "bureau"], cool_rooms=["couloir"])
    m.light_diffuse[C.light(m, "sun")] = [0.42, 0.42, 0.45]
    jm = joint_map(m, q["joint_names"], q["joint_qposadr"])
    d = mujoco.MjData(m)
    c = C.cam([10.0, 6.0, 0.0], 25.0, -62, -52)

    T = float(t_rec[-1])
    times = np.arange(0.0, T, a.speed / a.fps)
    frames = []
    for k, tt in enumerate(times):
        i = int(np.searchsorted(t_rec, tt).clip(0, len(t_rec) - 1))
        for da, sa, n in jm:
            d.qpos[da:da + n] = Q[i, sa:sa + n]
        mujoco.mj_forward(m, d)
        rgb, dep, pose = C.render(b, d, c, ceiling=False, fovy=40)
        n_path = int(np.searchsorted(tr["t"], tt))
        if n_path > 1:
            P = np.c_[path[:n_path, :2], np.full(n_path, 0.06)][::2]
            rgb = C.overlay_polyline(rgb, dep, pose, P, width=5, glow=8)
        img = C.grade(rgb, dep, fog=(0.10, 0.09, 0.085), fog_k=0.018, exposure=1.45, vignette=0.6, seed=4)
        img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        u, v, z = C.project(np.array([[d.qpos[0], d.qpos[1], 1.9]]), pose)   # repere au-dessus du robot
        if z[0] > 0 and a.hud:                         # repère cyan seulement avec --hud
            import cv2
            cu, cv_ = int(u[0]), int(v[0])
            cv2.circle(img, (cu, cv_), 16, (45, 224, 255), 3, cv2.LINE_AA)
            cv2.line(img, (cu, cv_ + 16), (cu, cv_ + 34), (45, 224, 255), 3, cv2.LINE_AA)
            if a.hud:
                cv2.putText(img, "G1", (cu + 22, cv_ + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (45, 224, 255), 2, cv2.LINE_AA)
        if a.hud:
            mm, ss = divmod(int(tt), 60)
            img = hud(img, f"TALOS  ·  fouille autonome  ·  T+{mm:02d}:{ss:02d}  ·  détections : {int(nobj[i])}",
                      f"Simulation MuJoCo, physique réelle · G1 autonome, sans GPS ni téléopération · accéléré x{a.speed:.0f}")
        frames.append(img)
        if k % 20 == 0:
            print(f"image {k + 1}/{len(times)}  t={tt:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"simulation_complete_maison_{a.maison}")
    with imageio.get_writer(base + ".mp4", fps=a.fps, codec="libx264", quality=8) as w:
        for f in frames:
            w.append_data(f)
    gw = a.gif_width
    small = [np.asarray(Image.fromarray(f).resize((gw, int(gw * f.shape[0] / f.shape[1])), Image.LANCZOS))
             for f in frames]
    imageio.mimsave(base + ".gif", small, duration=1000 / a.fps, loop=0)
    print("ecrit", base + ".mp4", "et", base + ".gif", f"({len(frames)} images)")


if __name__ == "__main__":
    main()
