"""Lance l'affinage D-FINE-S sur le sous-ensemble Open Images TALOS (un seul GPU, Windows ou Linux).

    python -m talos2.detection.train_dfine --dfine ../data/D-FINE --data ../data/openimages --epochs 24 --out ../data/dfine_runs/s_talos

D-FINE (Apache-2.0) n'est pas copié dans le dépôt : on le clone à côté (``git clone https://github.com/Peterande/D-FINE``,
commit noté dans les notes). Ce script remplit ``dfine_s_talos.yml``, le dépose dans la config D-FINE et lance
``train.py`` ; le journal complet va dans ``<out>/train.log``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dfine", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3, help="processus DataLoader (~2 Go de mémoire engagée chacun sous Windows)")
    ap.add_argument("--name", default="talos_s", help="nom du fichier de config déposé dans D-FINE (un par entraînement)")
    ap.add_argument("--resume", type=Path, default=None)
    a = ap.parse_args(argv)
    dfine, data, out = a.dfine.resolve(), a.data.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stop_aug = max(1, a.epochs - 2)                  # 2 dernières époques sans augmentation forte (comme D-FINE)
    import json
    ncls = len(json.loads((data / "train.json").read_text())["categories"])
    cfg = (HERE / "dfine_s_talos.yml").read_text(encoding="utf-8").replace("NUM_CLASSES", str(ncls))
    for k, v in {"OUTPUT_DIR": out.as_posix(), "EPOCHS": str(a.epochs), "BATCH": str(a.batch), "WORKERS": str(a.workers), "LR_DROP": str(int(a.epochs * 0.8)),
                 "STOP_AUG": str(stop_aug), "IMG_DIR": (data / "images").as_posix(),
                 "TRAIN_JSON": (data / "train.json").as_posix(), "VAL_JSON": (data / "validation.json").as_posix()}.items():
        cfg = cfg.replace(k, v)
    dst = dfine / "configs" / "dfine" / "custom" / f"{a.name}.yml"
    dst.write_text(cfg, encoding="utf-8")
    cmd = [sys.executable, str(HERE / "_dfine_entry.py"), "train.py", "-c", str(dst), "--use-amp", "--seed", str(a.seed)]
    if a.resume:
        cmd += ["-r", str(a.resume.resolve())]
    print(" ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    with open(out / "train.log", "a", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        return subprocess.call(cmd, cwd=dfine, stdout=log, stderr=subprocess.STDOUT, env=env)


if __name__ == "__main__":
    sys.exit(main())
