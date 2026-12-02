"""Analyse de risque de chute / blocage a partir de experiments/data/missions/*.npz. [M]
  python experiments/hazard_analysis.py  -> imprime les tables et ecrit experiments/data/hazard_tables.md
Risque de chute = evenements de chute / exposition (secondes ou metres parcourus) par classe de facteur.
Modeles : regression de Poisson (log-lien, offset log exposition) sur les echantillons 5 Hz, et logistique
'chute dans les 5 s suivantes' ; implementation numpy (Newton + L2) car sklearn absent."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.2


def load():
    D = {}
    for f in sorted(glob.glob(os.path.join(HERE, "data", "missions", "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        if meta["cause"] == "stuck" and meta["success"]:      # but atteint, bloque ensuite pendant le depot
            meta["cause"] = "arrived_then_stuck_in_delivery"
        fl = [str(s) for s in z["fields"]]
        a = z["series"]
        if len(a) < 5:
            continue
        d = {k: a[:, i] for i, k in enumerate(fl)}
        d["meta"] = meta
        D.setdefault(meta["policy"], []).append(d)
    return D


def stack(ms):
    """Echantillons empiles (hors phase depot : arrived=0), avec pas parcouru et etiquette pre-chute 5 s."""
    keys = ["t", "speed", "vc", "wc", "upright", "slope_along", "slope_cross", "slope_mag", "mud", "tree_d", "slip",
            "recovery", "stuck_proxy", "fell"]
    cols = {k: [] for k in keys + ["step_m", "prefall", "mission", "t_to_fall"]}
    for i, m in enumerate(ms):
        keep = m["arrived"] < 0.5
        n = len(m["t"])
        step = np.r_[0.0, np.hypot(np.diff(m["x"]), np.diff(m["y"]))]
        tf = np.full(n, np.inf)
        fi = np.where(m["fell"] > 0.5)[0]
        if len(fi):
            tf = m["t"][fi[0]] - m["t"]
        for k in keys:
            cols[k].append(m[k][keep])
        cols["step_m"].append(step[keep]); cols["prefall"].append((tf <= 5.0)[keep] & (tf >= 0)[keep])
        cols["t_to_fall"].append(tf[keep]); cols["mission"].append(np.full(keep.sum(), i))
    return {k: np.concatenate(v) for k, v in cols.items()}


def hazard_table(S, name, x, edges, labels=None, fmt="%.2f"):
    out = ["| %s | exposition (s) | distance (m) | chutes | /h | /100 m |" % name, "|---|---|---|---|---|---|"]
    for j in range(len(edges) - 1):
        sel = (x >= edges[j]) & (x < edges[j + 1])
        e_s, e_m, ev = sel.sum() * DT, S["step_m"][sel].sum(), int(S["fell"][sel].sum())
        lab = labels[j] if labels else "[%s, %s)" % (fmt % edges[j], fmt % edges[j + 1])
        if e_s < 30:
            out.append("| %s | %.0f | %.0f | %d | (exposition insuffisante) | |" % (lab, e_s, e_m, ev)); continue
        out.append("| %s | %.0f | %.0f | %d | %.2f | %.2f |" % (lab, e_s, e_m, ev, ev / e_s * 3600, ev / max(e_m, 1) * 100))
    return out


def newton(X, y, off=None, kind="logit", l2=1.0, it=60):
    n, p = X.shape
    b = np.zeros(p)
    off = np.zeros(n) if off is None else off
    for _ in range(it):
        eta = np.clip(X @ b + off, -30, 30)
        if kind == "logit":
            mu = 1 / (1 + np.exp(-eta)); W = mu * (1 - mu)
        else:
            mu = np.exp(eta); W = mu
        g = X.T @ (y - mu) - l2 * np.r_[0, b[1:]]
        H = (X * W[:, None]).T @ X + l2 * np.diag(np.r_[0, np.ones(p - 1)])
        step = np.linalg.solve(H + 1e-9 * np.eye(p), g)
        b += step
        if np.abs(step).max() < 1e-7:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H + 1e-9 * np.eye(p))))
    return b, se


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def features(S):
    sa, sc = S["slope_along"], S["slope_cross"]
    F = {"pente_montante (along>0)": np.maximum(sa, 0), "pente_descendante (along<0)": np.maximum(-sa, 0),
         "|pente_transversale|": np.abs(sc), "vx_cmd": S["vc"], "|wz_cmd|": np.abs(S["wc"]),
         "boue": S["mud"], "|vitesse_vraie|": np.abs(S["speed"]), "glissement_pieds": S["slip"],
         "recul(recovery)": S["recovery"]}
    return F


def main():
    D = load()
    D["TOUTES"] = [m for ms in list(D.values()) for m in ms]
    L = ["# Tables auto-generees (hazard_analysis.py) [M]", ""]
    P = lambda s="": (L.append(s), print(s))
    for pol, ms in D.items():
        S = stack(ms)
        n = len(ms)
        causes = {}
        for m in ms:
            causes[m["meta"]["cause"]] = causes.get(m["meta"]["cause"], 0) + 1
        tfall = [m["meta"]["time_s"] for m in ms if m["meta"]["cause"] == "fall"]
        P("## Politique %s : %d missions, causes %s [M]" % (pol, n, causes))
        P("- exposition totale (hors depot) %.1f h, %.1f km ; chutes %d ; temps de chute median %s s [M]" % (
            len(S["t"]) * DT / 3600, S["step_m"].sum() / 1000, int(S["fell"].sum()),
            "%.0f" % np.median(tfall) if tfall else "n/a"))
        P()
        for t in (hazard_table(S, "pente le long du cap", S["slope_along"], [-0.6, -0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 0.6]),
                  hazard_table(S, "|pente transversale|", np.abs(S["slope_cross"]), [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.6]),
                  hazard_table(S, "vx commande", S["vc"], [-0.4, -0.01, 0.2, 0.3, 0.4, 0.5, 0.7]),
                  hazard_table(S, "|wz commande|", np.abs(S["wc"]), [0, 0.05, 0.15, 0.3, 0.5, 0.8]),
                  hazard_table(S, "boue", S["mud"], [0, 0.5, 1.5], ["sol sec", "boue"]),
                  hazard_table(S, "vitesse vraie", S["speed"], [-1, -0.01, 0.1, 0.25, 0.4, 0.6, 1.5]),
                  hazard_table(S, "distance arbre le + proche (m)", S["tree_d"], [0, 1, 2, 4, 8, 1e3], fmt="%.0f")):
            for ln in t:
                P(ln)
            P()
        # pente x boue
        P("| classe pente |along| x boue | exposition (s) | chutes | /h |"); P("|---|---|---|---|---|")
        for mud, ml in ((0, "sec"), (1, "boue")):
            for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.6)):
                sel = (np.abs(S["slope_along"]) >= lo) & (np.abs(S["slope_along"]) < hi) & (S["mud"] == mud)
                e = sel.sum() * DT; ev = int(S["fell"][sel].sum())
                P("| %s, |along| [%.1f,%.1f) | %.0f | %d | %s |" % (ml, lo, hi, e, ev, "%.2f" % (ev / e * 3600) if e > 30 else "n/a"))
        P()
        # croisement descente x rotation, et part de temps bloque par classe
        P("| pente le long du cap | |wz| cmd | exposition (s) | chutes | /h |"); P("|---|---|---|---|---|")
        for sl_, (a0, a1) in (("descente <-0.10", (-9, -0.10)), ("quasi plat", (-0.10, 0.10)), ("montee >0.10", (0.10, 9))):
            for wl, (w0, w1) in (("<0.15", (0, 0.15)), ("0.15-0.4", (0.15, 0.4)), (">=0.4", (0.4, 9))):
                sel = (S["slope_along"] >= a0) & (S["slope_along"] < a1) & (np.abs(S["wc"]) >= w0) & (np.abs(S["wc"]) < w1)
                e = sel.sum() * DT; ev = int(S["fell"][sel].sum())
                P("| %s | %s | %.0f | %d | %s |" % (sl_, wl, e, ev, "%.2f" % (ev / e * 3600) if e > 60 else "n/a"))
        P()
        stk = np.isfinite(S["stuck_proxy"])
        lowp = stk & (S["stuck_proxy"] < 1.5) & (S["recovery"] < 0.5)
        P("| facteur | classe | temps analyse (s) | part en blocage |"); P("|---|---|---|---|")
        for nm, x, edges in (("pente cap", S["slope_along"], [-0.6, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 0.6]),
                             ("|pente transv.|", np.abs(S["slope_cross"]), [0, 0.1, 0.2, 0.6]),
                             ("boue", S["mud"], [0, 0.5, 1.5]), ("dist. arbre", S["tree_d"], [0, 1, 2, 4, 1e3])):
            for j in range(len(edges) - 1):
                sel = stk & (x >= edges[j]) & (x < edges[j + 1])
                if sel.sum() * DT > 60:
                    P("| %s | [%.2f, %.2f) | %.0f | %.1f %% |" % (nm, edges[j], edges[j + 1], sel.sum() * DT, 100 * lowp[sel].mean()))
        P()
        # modeles
        F = features(S)
        names = list(F)
        fell = S["fell"] > 0.5
        ok = np.isfinite(S["vc"]) & np.isfinite(S["slope_along"])
        Z = np.column_stack([(F[k] - F[k][ok].mean()) / (F[k][ok].std() + 1e-9) for k in names])
        X = np.c_[np.ones(len(Z)), Z][ok]
        if fell[ok].sum() >= 5:
            b, se = newton(X, fell[ok].astype(float), off=np.log(np.full(ok.sum(), DT)), kind="poisson", l2=1.0)
            P("Regression de Poisson (taux de chute /s, variables standardisees, L2=1) [M] :")
            P("| variable | coef | e.s. | rapport de taux par +1 ecart-type |"); P("|---|---|---|---|")
            for k, nm in enumerate(names):
                P("| %s | %.2f | %.2f | x%.2f |" % (nm, b[k + 1], se[k + 1], np.exp(b[k + 1])))
            P()
        pf = S["prefall"][ok]
        if pf.sum() >= 20:
            b, se = newton(X, pf.astype(float), kind="logit", l2=5.0)
            P("Logistique 'chute dans les 5 s' [M] (echantillons correles : e.s. optimistes) :")
            P("| variable | coef | e.s. | AUC univariee |"); P("|---|---|---|---|")
            for k, nm in enumerate(names):
                P("| %s | %.2f | %.2f | %.2f |" % (nm, b[k + 1], se[k + 1], auc(Z[ok][:, k], pf)))
            P("AUC modele complet (en echantillon, sans validation croisee) : %.2f [M]" % auc(X @ b, pf))
            # validation par mission (2 plis)
            mi = S["mission"][ok]; um = np.unique(mi)
            sc = np.zeros(len(pf))
            rng = np.random.default_rng(0); fold = rng.integers(0, 2, len(um))
            for f_ in (0, 1):
                te = np.isin(mi, um[fold == f_])
                bb, _ = newton(X[~te], pf[~te].astype(float), kind="logit", l2=5.0)
                sc[te] = X[te] @ bb
            P("AUC validation croisee par mission (2 plis) : %.2f [M]" % auc(sc, pf))
            P()
        # pre-chute : valeurs moyennes dans les 10 s avant chute vs tout
        pre = np.isfinite(S["t_to_fall"]) & (S["t_to_fall"] <= 10) & (S["t_to_fall"] >= 0)
        if pre.sum() > 10:
            P("Moyennes dans les 10 s avant chute vs reste (hors depot) [M] :")
            P("| variable | 10 s avant chute | reste |"); P("|---|---|---|")
            for nm, v in (("pente le long du cap", S["slope_along"]), ("|pente transv.|", np.abs(S["slope_cross"])),
                          ("vx cmd", S["vc"]), ("|wz cmd|", np.abs(S["wc"])), ("boue (part)", S["mud"]),
                          ("vitesse vraie", S["speed"]), ("glissement pieds", S["slip"]), ("recul (part)", S["recovery"]),
                          ("verticalite", S["upright"])):
                P("| %s | %.3f | %.3f |" % (nm, np.nanmean(v[pre]), np.nanmean(v[~pre])))
            P()
        # blocages : echantillons sans progres (>= 1,5 m en 15 s) hors recul
        st = np.isfinite(S["stuck_proxy"])
        low = st & (S["stuck_proxy"] < 1.5) & (S["recovery"] < 0.5)
        P("Blocage (progres < 1,5 m vers le but sur 15 s, hors recul) : %.1f %% du temps analyse [M]" % (100 * low.sum() / max(st.sum(), 1)))
        if low.sum() > 30:
            for nm, v in (("pente le long du cap", S["slope_along"]), ("|pente transv.|", np.abs(S["slope_cross"])),
                          ("boue (part)", S["mud"]), ("distance arbre (m)", S["tree_d"]), ("vx cmd", S["vc"]),
                          ("vitesse vraie", S["speed"])):
                P("  - %s : blocage %.3f vs mouvement %.3f" % (nm, np.nanmean(v[low]), np.nanmean(v[st & ~low])))
        # episodes
        eps = []
        for m in ms:
            s = np.isfinite(m["stuck_proxy"]) & (m["stuck_proxy"] < 1.5) & (m["recovery"] < 0.5) & (m["arrived"] < 0.5)
            i = 0
            while i < len(s):
                if s[i]:
                    j = i
                    while j < len(s) and s[j]:
                        j += 1
                    if (j - i) * DT >= 5:
                        eps.append(((j - i) * DT, np.nanmean(np.abs(m["slope_along"][i:j])), np.nanmean(m["mud"][i:j]),
                                    float(m["tree_d"][i:j].min())))
                    i = j
                else:
                    i += 1
        if eps:
            e = np.array(eps)
            P("Episodes de blocage (>=5 s) : %d, duree mediane %.0f s, |pente| moyenne %.2f, part boue %.2f, dist. arbre min mediane %.1f m [M]" % (
                len(e), np.median(e[:, 0]), e[:, 1].mean(), e[:, 2].mean(), np.median(e[:, 3])))
        P("Recoveries moyens par mission : %.2f ; replans moyens : %.1f [M]" % (
            np.mean([m["meta"]["stuck_recoveries"] for m in ms]), np.mean([m["meta"]["replans"] for m in ms])))
        P()
    open(os.path.join(HERE, "data", "hazard_tables.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
