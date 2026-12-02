"""Analyse des CSV de capability_sweep.py : heatmaps PNG, enveloppes sures, ajustement de la fonction de danger.
Sortie : experiments/data/capability/*.png + capability_tables.md (fragment inclus dans capability_map.md) + hazard_params.json
Usage : python experiments/capability_report.py [policy ...]"""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "capability")
NOM = dict(slope=0, cross=0, vx=0.5, wz=0.0, mu=0.8, mud=0, payload=3.0, step_h=0.0)
LAB = ["slope", "cross", "vx", "wz", "mu", "mud", "payload", "step_h"]


def load(pol):
    d = pd.read_csv(os.path.join(D, pol + ".csv"))
    d["step_h"] = d["step_h"].astype(float)
    # progression : rapport vitesse avant mesuree / consigne (ou yaw_rate/wz pour virage sur place)
    pr = np.where(d.vx > 0, d.vfwd / d.vx.replace(0, np.nan), np.where(d.wz != 0, d.yaw_rate.abs() / d.wz.abs().replace(0, np.nan), np.nan))
    d["prog"] = pr
    # pente montante : la vitesse le long de l'axe du plan est la vraie progression ; vfwd est dans le repere corps
    d["fail"] = ((d.fell == 1) | (d.prog < 0.5) | ((d.vx > 0) & (d.prog > 1.8)) | ((d.vx > 0) & (d.wz == 0) & (d.speed < 0.3 * d.vx))).astype(int)
    d.loc[(d.step_h > 0) & (d.crossed == 0), "fail"] = 1
    return d


def cellstats(d):
    g = d.groupby(["cell", "group"] + LAB).agg(n=("fell", "size"), fall=("fell", "mean"), fail=("fail", "mean"), speed=("speed", "mean"),
                                             prog=("prog", "mean"), torque=("torque", "mean"), tfall=("t_fall", "min")).reset_index()
    return g


def sel(g, **kw):
    q = g
    for k in LAB:
        v = kw.get(k, NOM[k]); q = q[np.isclose(q[k], v)]
    return q


def curve(g, var, vals, **fix):
    out = []
    for v in vals:
        q = sel(g, **{**fix, var: v})
        out.append((v, q.fall.iloc[0], q.fail.iloc[0], q.prog.iloc[0], int(q.n.iloc[0])) if len(q) else (v, np.nan, np.nan, np.nan, 0))
    return pd.DataFrame(out, columns=[var, "fall", "fail", "prog", "n"])


AXES = {"slope": [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25], "cross": [0, 5, 10, 15, 20], "vx": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "wz": [0.0, 0.2, 0.4, 0.6, 0.8], "mu": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 1.0], "step_h": [0.0, 0.03, 0.04, 0.05, 0.06, 0.10, 0.15],
        "payload": [0.0, 3.0, 6.0]}


def envelope(c, var, thr=0.10, key="fail"):
    """plage contigue autour du nominal ou le taux d'echec < thr (valeurs testees)."""
    c = c.dropna(subset=[key]); nomv = NOM[var]
    ok = c[key] < thr
    if not len(c) or nomv not in list(c[var]) or not ok[c[var] == nomv].all(): return None
    vals = list(c[var]); i0 = vals.index(nomv); lo = hi = i0
    while lo > 0 and ok.iloc[lo - 1]: lo -= 1
    while hi < len(vals) - 1 and ok.iloc[hi + 1]: hi += 1
    return vals[lo], vals[hi], (vals[lo - 1] if lo > 0 else None), (vals[hi + 1] if hi < len(vals) - 1 else None)


def fig1d(pol, g):
    fig, ax = plt.subplots(2, 4, figsize=(17, 7)); ax = ax.ravel()
    for a, (var, vals) in zip(ax, AXES.items()):
        c = curve(g, var, vals)
        if var == "vx": c2 = c
        a.plot(c[var], c["fail"] * 100, "o-", c="tab:red", label="échec (chute|bloqué)")
        a.plot(c[var], c["fall"] * 100, "s--", c="k", ms=4, label="chute")
        a.set_ylim(-5, 105); a.set_xlabel({"step_h": "marche (m)"}.get(var, var)); a.set_ylabel("%"); a.grid(alpha=.3)
        a2 = a.twinx(); a2.plot(c[var], c["prog"], "^:", c="tab:blue", ms=4); a2.set_ylim(-0.3, 1.3); a2.set_ylabel("progression v/consigne", color="tab:blue")
        a.axhline(10, c="gray", lw=.5)
    ax[0].legend(fontsize=7)
    a = ax[-1]; a.axis("off")
    fig.suptitle("%s - profils 1D (autres variables au nominal : pente 0, devers 0, vx .5, wz 0, mu .8, 3 kg), 6 essais/cellule" % pol)
    fig.tight_layout(); fig.savefig(os.path.join(D, "%s_1d.png" % pol), dpi=110); plt.close(fig)


def heat(a, g, xvar, xs, yvar, ys, fix, title, key="fail"):
    M = np.full((len(ys), len(xs)), np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            q = sel(g, **{**fix, xvar: x, yvar: y})
            if len(q): M[i, j] = q[key].iloc[0]
    a.imshow(M, origin="lower", cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(len(xs))); a.set_xticklabels(xs, fontsize=7); a.set_yticks(range(len(ys))); a.set_yticklabels(ys, fontsize=7)
    a.set_xlabel(xvar); a.set_ylabel(yvar); a.set_title(title, fontsize=9)
    for i in range(len(ys)):
        for j in range(len(xs)):
            a.text(j, i, "·" if np.isnan(M[i, j]) else "%d" % round(M[i, j] * 100), ha="center", va="center", fontsize=6)


def fig2d(pol, g):
    fig, ax = plt.subplots(2, 3, figsize=(16, 8)); ax = ax.ravel()
    heat(ax[0], g, "slope", AXES["slope"], "cross", AXES["cross"], {}, "échec % : pente x devers")
    heat(ax[1], g, "slope", AXES["slope"], "mu", [0.2, 0.3, 0.4, 0.6, 0.8], {}, "échec % : pente x mu (sol dur)")
    heat(ax[2], g, "slope", AXES["slope"], "vx", [0.3, 0.5, 0.7], {}, "échec % : pente x vx")
    heat(ax[3], g, "vx", AXES["vx"], "wz", [0.0, 0.2, 0.4, 0.6, 0.8], {}, "échec % : vx x wz (·=non testé)")
    heat(ax[4], g, "slope", [-10, -5, 0, 5, 10], "mud", [0, 1, 2], {"mu": 0.6}, "échec % : pente x boue (mu .6)")
    heat(ax[5], g, "cross", AXES["cross"], "mu", [0.2, 0.3, 0.4, 0.6, 0.8], {}, "échec % : devers x mu (pente 0)")
    fig.suptitle("%s - cartes 2D (valeur = %% d'essais en échec sur 6 ; · = cellule NON testée)" % pol)
    fig.tight_layout(); fig.savefig(os.path.join(D, "%s_2d.png" % pol), dpi=110); plt.close(fig)


# ---------------- modele de danger ----------------
def feats(d):
    sl = d.slope.values.astype(float); cr = d.cross.values.astype(float)
    up = np.maximum(sl, 0) / 10; dn = np.maximum(-sl, 0) / 10; cx = np.abs(cr) / 10
    th = np.degrees(np.arctan(np.sqrt(np.tan(np.radians(sl)) ** 2 + np.tan(np.radians(cr)) ** 2)))
    mu_eff = d.mu.values.astype(float) * np.where(d.mud.values > 0, 1.0, 1.0)
    r = np.tan(np.radians(th)) / mu_eff                       # rapport pente/adherence
    return dict(up=up, dn=dn, cx=cx, vx=d.vx.values.astype(float), wz=np.abs(d.wz.values.astype(float)), r=r, mud=d.mud.values.astype(float),
                low_mu=np.maximum(0, 0.5 - d.mu.values.astype(float)) / 0.1, pay=(d.payload.values.astype(float) - 3) / 3, th=th)


MODELS = {"C_phys_r": ["r"], "D_phys_r_up": ["r", "up"],
          "A_additif": ["up", "dn", "cx", "vx", "wz", "low_mu", "mud"],
          "B_adherence": ["r", "up", "dn", "cx", "vx", "wz", "mud"]}


def sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logit(X, y, l2=0.05):
    X1 = np.c_[np.ones(len(X)), X]
    def f(b):
        z = X1 @ b; p = sig(z)
        return -np.sum(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)) + l2 * np.sum(b[1:] ** 2)
    b0 = np.zeros(X1.shape[1]); b0[0] = -3
    return minimize(f, b0, method="L-BFGS-B").x


def logloss(y, p): return float(-np.mean(y * np.log(p + 1e-6) + (1 - y) * np.log(1 - p + 1e-6)))


def fit_hazard(d, cols):
    """echec ~ logistique(features) sur les essais sans marche ; validation croisee leave-one-cell-out."""
    dd = d[(d.step_h == 0) & (d.group != "stamina")].reset_index(drop=True)
    F = feats(dd); out = {}
    for name, cols in MODELS.items():
        X = np.c_[[F[c] for c in cols]].T; y = dd.fail.values.astype(float)
        b = fit_logit(X, y)
        ps = []
        cells = dd.cell.unique()
        P = np.zeros(len(dd))
        for ce in cells:
            m = (dd.cell == ce).values
            bb = fit_logit(X[~m], y[~m]); P[m] = sig(np.c_[np.ones(m.sum()), X[m]] @ bb)
        # AUC (rang) en LOCO
        pos, neg = P[y == 1], P[y == 0]
        auc = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])) if len(pos) and len(neg) else np.nan
        out[name] = dict(cols=cols, beta=[float(x) for x in b], loco_logloss=logloss(y, P), loco_brier=float(np.mean((P - y) ** 2)), loco_auc=auc,
                         base_rate=float(y.mean()), n=int(len(y)))
    return out


def fit_speed(d):
    """rapport vitesse le long du plan / consigne, sur essais non tombes avec vx>0 (regression lineaire)."""
    dd = d[(d.fail == 0) & (d.vx > 0) & (d.step_h == 0) & (d.group != "stamina") & (d.wz == 0)]
    F = feats(dd); ratio = (dd.vfwd / dd.vx).values
    X = np.c_[np.ones(len(dd)), F["up"], F["up"] ** 2, F["dn"], F["cx"]]
    b, *_ = np.linalg.lstsq(X, ratio, rcond=None)
    res = ratio - X @ b
    return dict(cols=["1", "up", "up2", "dn", "cx"], beta=[float(x) for x in b], rmse=float(np.sqrt(np.mean(res ** 2))), n=int(len(dd)))


def fit_step(d):
    s = d[d.step_h > 0]
    if s.empty: return None
    h = s.step_h.values * 100; y = s.fail.values.astype(float)
    b = fit_logit(h[:, None] - 5, y, l2=0.001)
    return dict(h50_cm=float(5 - b[0] / b[1]) if b[1] != 0 else None, k_per_cm=float(b[1]), by_h={float(k): float(v) for k, v in s.groupby("step_h").fail.mean().items()})


def main():
    pols = sys.argv[1:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D, "go1_*.csv")))
    md = []; haz = {}
    for pol in pols:
        d = load(pol); g = cellstats(d)
        fig1d(pol, g); fig2d(pol, g)
        haz[pol] = dict(hazard=fit_hazard(d, None), speed=fit_speed(d), step=fit_step(d), n_trials=int(len(d)), n_cells=int(g.shape[0]))
        md.append("### %s  (%d essais, %d cellules)\n" % (pol, len(d), len(g)))
        md.append("| variable (autres au nominal) | enveloppe sûre (échec<10 %) | 1ère valeur testée hors enveloppe | chute seule<10 % |")
        md.append("|---|---|---|---|")
        for var, vals in AXES.items():
            c = curve(g, var, vals)
            e = envelope(c, var); e2 = envelope(c, var, key="fall")
            fmt = lambda e: "nominal non sûr / non testé" if e is None else "%g … %g" % (e[0], e[1])
            out = "—" if e is None else "%s / %s" % (("%g" % e[2]) if e[2] is not None else "borne de grille", ("%g" % e[3]) if e[3] is not None else "borne de grille")
            md.append("| %s | %s | %s | %s |" % (var, fmt(e), out, fmt(e2)))
        md.append("\nLimites de pente selon mu (sol dur, vx .5, devers 0) ; '·' = non testé ; case = taux d'échec % :\n")
        sl = [-25, -20, -15, -10, -5, 5, 10, 15, 20, 25]
        md.append("| mu | " + " | ".join("%+d°" % s for s in sl) + " |"); md.append("|---|" + "---|" * len(sl))
        for mu in (0.1, 0.2, 0.3, 0.4, 0.6, 0.8):
            row = []
            for s in sl:
                q = sel(g, slope=s, mu=mu); row.append("·" if q.empty else "%d" % round(q.fail.iloc[0] * 100))
            md.append("| %g | " % mu + " | ".join(row) + " |")
        md.append("\nDevers x mu (pente 0), taux d'échec % :\n"); md.append("| mu | " + " | ".join("%d°" % x for x in (5, 10, 15, 20)) + " |"); md.append("|---|---|---|---|---|")
        for mu in (0.2, 0.3, 0.4, 0.6, 0.8):
            row = []
            for x in (5, 10, 15, 20):
                q = sel(g, cross=x, mu=mu); row.append("·" if q.empty else "%d" % round(q.fail.iloc[0] * 100))
            md.append("| %g | " % mu + " | ".join(row) + " |")
        s = g[g.group == "stamina"]
        if len(s):
            sd = d[d.group == "stamina"]
            md.append("\nEndurance 120 s à vx 0,5 sur plat (3 graines, poussée latérale toutes les 30 s) : chutes %d/%d ; vitesse moyenne %.2f m/s ; premier t de chute %s.\n"
                      % (int(sd.fell.sum()), len(sd), sd.speed.mean(), "aucune" if not sd.fell.any() else "%.0f s" % sd[sd.fell == 1].t_fall.min()))
    json.dump(haz, open(os.path.join(D, "hazard_params.json"), "w"), indent=1)
    open(os.path.join(D, "capability_tables.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md)); print(json.dumps(haz, indent=1)[:6000])


if __name__ == "__main__":
    main()
