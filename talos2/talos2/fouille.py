"""« Fouille cette maison » : une seule commande, le G1 fouille seul toute la maison et rend un rapport.

    python -m talos2.fouille --maison 3 --out results/fouille/maison_3

Étapes (plan d'équipe, PLAN_EQUIPE_FOUILLE_MAISON.md § 3) :
  1. mission de fouille autonome (recon_g1.mission, maison aléatoire housegen, localisation KISS-ICP --pose slam,
     sorties de carte --sorties-fouille quand la mission les propose) ;
  2. pièces (recon_g1.pieces, Yurii) : grille.npz -> pieces.json + pieces.png ;
  3. carte 3D (talos2.carte3d) : nuage_3d.npz -> carte_3d.ply + carte_3d.png ;
  4. rapport (ihm/generate.py, Yurii) : un seul fichier rapport.html autonome.
Une étape dont la brique n'est pas encore disponible est SAUTÉE et notée dans resume.json et dans la sortie console :
la commande ne s'arrête que si la mission elle-même échoue.
Sorties : DOSSIER/rapport.html, DOSSIER/fouille.json (étapes, fichiers), DOSSIER/maison_N/ (tout ce que la mission et
les étapes écrivent), DOSSIER/resume.json (résumé propre à la mission).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))      # dossier talos2/ (contient ihm/)


def _log(msg):
    print(f"[fouille {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _python(args, cwd=RACINE):
    """Lance `python <args>` depuis talos2/ en relayant la sortie ; retourne le code de retour."""
    env = dict(os.environ)
    env["PYTHONPATH"] = RACINE + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.call([sys.executable] + args, cwd=cwd, env=env)


def _aide_mission():
    env = dict(os.environ, PYTHONPATH=RACINE + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-m", "talos2.recon_g1.mission", "--help"], cwd=RACINE, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout


def _module_existe(nom):
    sys.path.insert(0, RACINE)
    try:
        return importlib.util.find_spec(nom) is not None
    except ModuleNotFoundError:
        return False


def _ajouter_reference(grille_path: str, maison: int) -> str:
    """Ajoute à grille.npz la clé `reference_libre` (sol libre du VRAI plan housegen, rasterisé sur la même grille),
    lue par recon_g1.pieces pour la seule mesure de couverture du rapport. Jamais utilisée par le robot."""
    import numpy as np
    from .recon_g1 import housegen
    from .recon_g1.building import WALL_T, _wall_segments
    z = dict(np.load(grille_path, allow_pickle=False))
    if "reference_libre" in z:
        return "deja presente"
    plan = housegen.random_plan(maison)
    res, org = float(z["resolution"]), np.asarray(z["origine"], float)
    shape = z["seen"].shape
    x, y = np.meshgrid(org[0] + (np.arange(shape[0]) + .5) * res, org[1] + (np.arange(shape[1]) + .5) * res,
                       indexing="ij")
    libre = (x > 0) & (x < plan.W) & (y > 0) & (y < plan.H)
    for x0, y0, x1, y1, doors in plan.walls:          # même rastérisation que recon_g1/eval_rooms.py (Yurii)
        for centre, demi, d in _wall_segments(x0, y0, x1, y1, doors):
            le_long = (x - centre[0]) * d[0] + (y - centre[1]) * d[1]
            travers = (x - centre[0]) * -d[1] + (y - centre[1]) * d[0]
            libre &= ~((abs(le_long) <= demi) & (abs(travers) <= WALL_T / 2))
    z["reference_libre"] = libre
    np.savez_compressed(grille_path, **z)
    return f"ajoutee ({int(libre.sum())} cases libres dans le plan)"


SECTION_VIDEO = """
<h2>Vidéo de la fouille</h2>
<p>Caméra de la tête du robot pendant toute la fouille, avec les détections. Vitesse :
 <span id="vitesses"></span> <span id="vit-actuelle" style="margin-left:.6rem;color:#52666d"></span></p>
<video id="video-fouille" src="{src}" controls preload="metadata" style="width:100%;max-width:960px;background:#000;
 border-radius:8px"></video>
<script>
(function () {{
  var v = document.getElementById('video-fouille'), z = document.getElementById('vitesses'),
      a = document.getElementById('vit-actuelle');
  [0.5, 1, 2, 4, 8, 16].forEach(function (r) {{
    var b = document.createElement('button');
    b.textContent = '×' + String(r).replace('.', ',');
    b.style.cssText = 'margin:0 .2rem;padding:.25rem .6rem;border:1px solid #9fb3ba;border-radius:6px;' +
                      'background:white;cursor:pointer';
    b.onclick = function () {{ v.playbackRate = r; v.play(); }};
    z.appendChild(b);
  }});
  function maj() {{ a.textContent = 'actuelle : ×' + String(v.playbackRate).replace('.', ','); }}
  v.addEventListener('ratechange', maj); maj();
}})();
</script>
"""


def _ajouter_video(rapport: str, src: str) -> str:
    """Insère dans rapport.html (fait par ihm/generate.py, Yurii, non modifié) un lecteur vidéo avec boutons de vitesse,
    juste avant la section « Limites ». La vidéo reste un fichier à côté du rapport (chemin relatif)."""
    s = open(rapport, encoding="utf-8").read()
    if "video-fouille" in s:
        return "deja presente"
    bloc = SECTION_VIDEO.format(src=src)
    cle = "<h2>6. Limites</h2>"
    s = s.replace(cle, bloc + cle, 1) if cle in s else s.replace("</main>", bloc + "</main>", 1)
    open(rapport, "w", encoding="utf-8").write(s)
    return "ajoutee"


def fouiller(maison: int, out: str, tmax: float = 1500.0, detecteur: str = "yolox_s", pose: str = "slam",
             video: bool = True, strategie: str = "proche") -> dict:
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    seed_dir = os.path.join(out, f"maison_{maison}")          # dossier écrit par la mission avec --houses
    res = dict(maison=maison, pose=pose, detecteur=detecteur, tmax_s=tmax, strategie=strategie, etapes={}, fichiers={})
    t0 = time.time()

    # 1. mission de fouille ------------------------------------------------------------------------------------
    aide = _aide_mission()
    args = ["-m", "talos2.recon_g1.mission", "--houses", "--seeds", str(maison), "--tmax", str(tmax),
            "--detector", detecteur, "--out", out]
    if pose != "vrai":
        if "--pose" in aide:
            args += ["--pose", pose]
        else:
            res["etapes"]["localisation"] = "option --pose absente de la mission : pose du simulateur utilisee"
            pose = res["pose"] = "vrai"
    if strategie != "proche":
        if "--strategie" in aide:
            args += ["--strategie", strategie]
        else:
            res["etapes"]["strategie"] = "option --strategie absente de la mission : strategie d'origine utilisee"
            res["strategie"] = "proche"
    if "--sorties-fouille" in aide:
        args.append("--sorties-fouille")
    else:
        res["etapes"]["sorties_carte"] = "option --sorties-fouille pas encore disponible (Arlann) : pas de grille ni de nuage 3D"
    if not video:
        args.append("--no-video")
    _log(f"1/4 mission de fouille, maison {maison}, pose {pose} : python {' '.join(args)}")
    t = time.time()
    code = _python(args)
    res["etapes"]["mission"] = dict(code=code, duree_calcul_s=round(time.time() - t, 1))
    det_path = os.path.join(seed_dir, "detections.json")
    if code != 0 or not os.path.exists(det_path):
        res["fin"] = "echec de la mission"
        _ecrire(out, res)
        raise SystemExit(f"mission en échec (code {code}) : voir la sortie ci-dessus")
    det = json.load(open(det_path, encoding="utf-8"))
    res["mission"] = dict(fin=det.get("fin"), metriques=det.get("metriques"))

    # 2. pièces ------------------------------------------------------------------------------------------------
    grille = os.path.join(seed_dir, "grille.npz")
    if not os.path.exists(grille):
        res["etapes"]["pieces"] = "sautee : grille.npz absente (sorties de fouille de la mission pas encore disponibles)"
    elif not _module_existe("talos2.recon_g1.pieces"):
        res["etapes"]["pieces"] = "sautee : module recon_g1.pieces pas encore disponible (Yurii)"
    else:
        try:
            res["etapes"]["reference_couverture"] = _ajouter_reference(grille, maison) + " : rapport seulement"
        except Exception as e:             # la couverture reste « non disponible », le reste continue
            res["etapes"]["reference_couverture"] = f"echec : {e!r}"
        _log("2/4 pieces")
        code = _python(["-m", "talos2.recon_g1.pieces", seed_dir])
        res["etapes"]["pieces"] = "ok" if code == 0 else f"echec (code {code})"
    _log(f"2/4 pieces : {res['etapes']['pieces']}")

    # 3. carte 3D ----------------------------------------------------------------------------------------------
    if os.path.exists(os.path.join(seed_dir, "nuage_3d.npz")):
        _log("3/4 carte 3D")
        from .carte3d import carte3d
        try:
            res["carte_3d"] = carte3d(seed_dir)
            res["etapes"]["carte_3d"] = "ok"
        except Exception as e:                    # le rapport doit sortir même si la 3D échoue
            res["etapes"]["carte_3d"] = f"echec : {e!r}"
    else:
        res["etapes"]["carte_3d"] = "sautee : nuage_3d.npz absent (sorties de fouille de la mission pas encore disponibles)"
    _log(f"3/4 carte 3D : {res['etapes']['carte_3d']}")

    # 4. rapport -----------------------------------------------------------------------------------------------
    rapport = os.path.join(out, "rapport.html")
    gen = os.path.join(RACINE, "ihm", "generate.py")
    if os.path.exists(gen):
        _log("4/4 rapport")
        code = _python([gen, seed_dir, "-o", rapport])
        res["etapes"]["rapport"] = "ok" if code == 0 and os.path.exists(rapport) else f"echec (code {code})"
        vid = os.path.join(seed_dir, "camera_yolo.mp4")
        if res["etapes"]["rapport"] == "ok" and os.path.exists(vid):
            res["etapes"]["video_rapport"] = _ajouter_video(rapport, f"maison_{maison}/camera_yolo.mp4")
    else:
        res["etapes"]["rapport"] = "saute : ihm/generate.py absent"
    _log(f"4/4 rapport : {res['etapes']['rapport']}")

    for nom in ("rapport.html",):
        if os.path.exists(os.path.join(out, nom)):
            res["fichiers"][nom] = os.path.join(out, nom)
    for nom in ("detections.json", "carte.png", "camera_yolo.mp4", "grille.npz", "pieces.json", "pieces.png",
                "nuage_3d.npz", "carte_3d.ply", "carte_3d.png", "trajectoire.npz"):
        p = os.path.join(seed_dir, nom)
        if os.path.exists(p):
            res["fichiers"][nom] = p
    res["fin"] = "fouille terminee"
    res["duree_calcul_totale_s"] = round(time.time() - t0, 1)
    _ecrire(out, res)
    return res


def _ecrire(out, res):
    # « fouille.json » : la mission écrit déjà son propre resume.json dans le même dossier
    json.dump(res, open(os.path.join(out, "fouille.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fouille autonome d'une maison et rapport de sortie (une commande).")
    ap.add_argument("--maison", type=int, default=0, help="graine de la maison aléatoire (housegen.random_plan)")
    ap.add_argument("--out", default=None, help="dossier de sortie (défaut : results/fouille/maison_<N>)")
    ap.add_argument("--tmax", type=float, default=1500.0, help="durée maximale de la fouille, en s simulées")
    ap.add_argument("--detecteur", default="yolox_s")
    ap.add_argument("--pose", default="slam", choices=["slam", "vrai"],
                    help="slam : localisation LiDAR sans pose du simulateur (défaut)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--strategie", default="proche", choices=["proche", "pieces"],
                    help="proche : cible la plus proche (d'origine) ; pieces : finir la pièce, puis la suivante, puis les recoins")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(RACINE, "results", "fouille", f"maison_{a.maison}")
    res = fouiller(a.maison, out, a.tmax, a.detecteur, a.pose, video=not a.no_video, strategie=a.strategie)
    _log("terminé")
    print(json.dumps({k: res[k] for k in ("maison", "pose", "etapes", "fin")}, ensure_ascii=False, indent=1))
    if "rapport.html" in res["fichiers"]:
        _log(f"rapport : {res['fichiers']['rapport.html']}")


if __name__ == "__main__":
    main()
