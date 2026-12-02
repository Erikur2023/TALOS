"""Fusionne les parts d'un benchmark reparti entre plusieurs PC (benchmark.py --shard k/N).
Usage : python -m talos2.mujoco_g1.merge_shards <dossier contenant shard_*_of_N.json>  -> <dossier>/benchmark.json
Refuse de fusionner si une part manque ou si les parts n'ont pas les memes reglages (robot, politique, mode, relief)."""
import glob, json, os, sys

from talos2.mujoco_g1.benchmark import summarize


def merge(folder):
    files = sorted(glob.glob(os.path.join(folder, "shard_*_of_*.json")))
    if not files:
        raise SystemExit("aucune part shard_*_of_*.json dans %s" % folder)
    n = {int(f.rsplit("_of_", 1)[1].split(".")[0]) for f in files}
    if len(n) != 1:
        raise SystemExit("parts de decoupages differents : %s" % sorted(n))
    n = n.pop()
    have = {int(os.path.basename(f).split("_")[1]) for f in files}
    missing = sorted(set(range(n)) - have)
    if missing:
        raise SystemExit("parts manquantes : %s sur %d" % (missing, n))
    parts = [json.load(open(f)) for f in files]
    keys = ("relief_scale", "mode", "robot", "policy")
    ref = {k: parts[0].get(k) for k in keys}
    for f, p in zip(files, parts):
        if {k: p.get(k) for k in keys} != ref:
            raise SystemExit("reglages differents dans %s : %s != %s" % (f, {k: p.get(k) for k in keys}, ref))
    rows = [r for p in parts for r in p["runs"]]
    out = dict(ref, seeds=sorted(s for p in parts for s in p["seeds"]),
               with_map_matching=summarize([r for r in rows if r["matching"]]),
               dead_reckoning_only=summarize([r for r in rows if not r["matching"]]),
               runs=sorted(rows, key=lambda r: (r.get("seed", 0), not r["matching"])),
               wall_s=max(p["wall_s"] for p in parts), shards=n)
    json.dump(out, open(os.path.join(folder, "benchmark.json"), "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    o = merge(sys.argv[1])
    print(json.dumps({"seeds": len(o["seeds"]), "parts": o["shards"], "statuses": o["with_map_matching"].get("statuses")}))
