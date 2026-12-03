"""Habillage « caméra tête » et planche de preuves pour le pitch (pas de simulation ici : retouche d'images).

    python -m talos2.presentation.habillage --preuves 13_bureau_2_laptop.jpg 30_reserve_suitcase.jpg \
        00_cuisine_bottle.jpg 09_cuisine_microwave.jpg
    python -m talos2.presentation.habillage --pov-poignee pov_handle.png --pov-ouverture pov_push.png

--pov-* : images extraites de la vidéo de la démo porte (moitié droite = caméra tête du G1, 1280x480), par exemple avec
ffmpeg -ss <t> -i demo.mp4 -frames:v 1 pov_handle.png. Les chiffres affichés sont ceux de la démo (à mettre à jour).
--preuves : 4 photos prises par le robot pendant une fouille (RES/images), assemblées en planche 2x2.
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from talos2.presentation.cine import OUT, RACINE, police

CY = (34, 211, 238)


def grade(a):
    x = a.astype(np.float32) / 255
    x = x * np.array([0.92, 0.98, 1.06]) * 0.85
    x = np.clip((x - 0.04) * 1.12, 0, 1)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / np.sqrt(2)
    x = x * (1 - 0.6 * r[..., None] ** 2)
    x += np.random.default_rng(0).normal(0, 0.012, x.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def _ft(size):
    p = police()
    return ImageFont.truetype(p, size) if p else ImageFont.load_default(size)


def pov(src, out, box, lines, title):
    im = np.asarray(Image.open(src).convert("RGB"))
    im = im[24:480, 640:1280]                       # moitié droite = caméra tête, sans le bandeau texte
    im = cv2.resize(im, (1440, 1048), interpolation=cv2.INTER_LANCZOS4)
    im = Image.fromarray(grade(im))
    d = ImageDraw.Draw(im)
    ft, fs = _ft(30), _ft(22)
    if box:
        x0, y0, x1, y1 = box
        L = 28
        for (ax, ay, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            d.line([(ax, ay), (ax + sx * L, ay)], fill=CY, width=4)
            d.line([(ax, ay), (ax, ay + sy * L)], fill=CY, width=4)
        for i, t in enumerate(lines):
            d.text((x0, y1 + 16 + 34 * i), t, font=ft if i == 0 else fs, fill=CY if i == 0 else (200, 230, 240))
    d.text((36, 30), title, font=fs, fill=(148, 163, 184))
    d.ellipse((36, 990, 52, 1006), fill=(239, 68, 68))
    d.text((64, 984), "REC  G1 HEAD CAMERA  |  MUJOCO SIMULATION", font=fs, fill=(203, 213, 225))
    im.save(out, quality=95)
    print("ecrit", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pov-poignee", help="image de la démo porte : robot arrêté devant la poignée")
    ap.add_argument("--pov-ouverture", help="image de la démo porte : main qui pousse")
    ap.add_argument("--res", default=os.path.join(RACINE, "results", "fouille", "maison_2", "maison_2"),
                    help="dossier de la fouille (images/)")
    ap.add_argument("--preuves", nargs=4, metavar="IMG", help="4 noms de fichiers de RES/images pour la planche")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.pov_poignee:
        pov(a.pov_poignee, os.path.join(a.out, "pov_poignee.jpg"), (610, 700, 1090, 930),
            ["HANDLE LOCATED", "depth camera + LiDAR, no training data", "measured error in demo: 0.8 to 0.9 cm"],
            "CLOSED DOOR  >  STOP AT 1 M  >  MEASURE")
    if a.pov_ouverture:
        pov(a.pov_ouverture, os.path.join(a.out, "pov_ouverture.jpg"), None, [],
            "OUVERTURE  >  MAIN DEX5-1 (SIMULATION)")
    if a.preuves:
        tiles = [grade(cv2.resize(np.asarray(Image.open(os.path.join(a.res, "images", n)).convert("RGB")), (640, 480)))
                 for n in a.preuves]
        strip = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
        p = os.path.join(a.out, "preuves.jpg")
        Image.fromarray(strip).save(p, quality=95)
        print("ecrit", p)
    if not (a.pov_poignee or a.pov_ouverture or a.preuves):
        ap.error("rien à faire : passer --pov-poignee, --pov-ouverture ou --preuves")


if __name__ == "__main__":
    main()
