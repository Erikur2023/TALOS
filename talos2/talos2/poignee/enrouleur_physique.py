"""Enrouleur SIMULÉ PHYSIQUEMENT (remplace les « tricheries » de la variante hanche, enrouleur.py) :

- la corde n'est plus un trait droit (tendon) qui traverse la porte, le sol et le robot : c'est une chaîne de N
  segments rigides de 8 cm (capsules de 4 mm, 50 g/m), corps libres reliés par des liaisons ponctuelles, avec contacts
  contre le sol, la porte, le cadre et le robot ;
- treuil : le brin entre la sortie du treuil et le bout de la chaîne fait au plus un segment (corde dans la sortie,
  tendon de longueur pilotée, dessiné) ; quand le treuil dévide, un segment SORT du stock et rejoint la chaîne ; quand
  il enroule, le dernier segment ENTRE dans le stock (soudé dans le boîtier, sans contact, masse conservée). Le moteur
  a une force et une vitesse limitées (embrayage qui patine) ;
- matériel : boîtier d'enrouleur au flanc droit du bassin (stock), gaine le long de l'extérieur de la jambe droite,
  treuil-bloqueur à la cheville droite (sortie de la corde pendant la pose, le recul et la traction : force au ras du
  sol). Au retour, la gaine s'ouvre (fente) : la corde qu'elle contenait devient libre le long de la jambe et
  l'enrouleur du bassin ramène le crochet jusqu'à son boîtier ;
- boîtiers SOLIDES (contacts avec le bras, le crochet, la corde) ;
- reprise du crochet : le verrou de l'outil ne se referme que si le crochet est VRAIMENT dans l'outil (écart à la
  position de prise < 2,5 cm et < 35 deg) ; la liaison reprend alors la pose nominale de prise (pas de « soudure à
  distance » dans la pose courante).
Hypothèses à vérifier sur un vrai matériel : forces, vitesses, masses, rayon de corde, discrétisation à 8 cm.

    python -m talos2.poignee.enrouleur_physique --graine 40000017 --out results/poignee/enrouleur_physique
"""
from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

from . import outil as O

DT = 0.02
SEG, RAYON, MASSE = 0.08, 0.004, 0.004
N = 36                                    # 2,88 m : 1,9 m dehors à l'abri + 0,8 m dans la gaine + marge
F_TRACTION = float(os.environ.get("ENR_F", "110"))
V_TRACTION = float(os.environ.get("ENR_V", "0.25"))
F_REMBOB, V_REMBOB, F_COINCE, T_COINCE = 25.0, 0.3, 120.0, 3.0
TOL_PRISE_M, TOL_PRISE_DEG = 0.025, 35.0
# élasticité de la corde (nylon : quelques % sous 150 N sur ~2 m, soit ~5 kN/m), portée par le brin du treuil ; une
# corde infiniment raide donnait des à-coups de plusieurs centaines de N qui arrachaient le crochet
MU_CROCHET = float(os.environ.get("ENR_MU_CROCHET", 0.6))
DECOR_DUR = int(os.environ.get("ENR_DECOR_DUR", 1))      # rigides : 1 crochet-décor fixe, 2 crochet-béquille (essai : 4/15 portes au lieu de 6)
DECOR_TC = float(os.environ.get("ENR_DECOR_TC", 0.004))  # s, constante de temps du contact crochet-décor
ROULIS_DEPART_G = float(os.environ.get("ENR_ROULIS_DEPART_G", 0.30))   # rad, épaule gauche au départ seulement
DECOR_FIXE = ("floor", "jamb_hinge", "jamb_strike", "keeper", "door_stop", "wall_l", "wall_r")
K_CORDE = 5000.0
# contraintes de la corde (liaisons entre segments, brin du treuil) RIGIDES : une raideur « absolue » (solref
# négatif) est en fait multipliée par la masse effective (4 g par segment) -> la corde s'allongeait comme un
# élastique (brin +34 cm et liaisons +10 cm sous 50 N). Ici : constante de temps 2 pas de calcul, impédance 0,99+ ;
# l'allongement réel (nylon, ~5 kN/m) et l'amortisseur du bloqueur sont calculés explicitement par le moteur
SOLREF_RIGIDE = [0.004, 1.0]
SOLIMP_RIGIDE = [0.99, 0.9999, 0.001, 0.5, 2.0]
F_TENDU, V_TENDU = float(os.environ.get("ENR_F_TENDU", 1.0)), 0.5
# amortisseur du treuil-bloqueur (ressort en série avec la corde) : sans lui, chaque pas de la cheville donnait un
# à-coup > F_TRACTION, le bloqueur patinait et la corde ressortait (2,5 m de marche, 45 N au plus)
K_AMORT = float(os.environ.get("ENR_K_AMORT", 500.0))
B_AMORT = float(os.environ.get("ENR_B_AMORT", 30.0))
F_LIBRE = float(os.environ.get("ENR_F_LIBRE", 0.5))
MOU_RECUL = float(os.environ.get("ENR_MOU_RECUL", 0.40))  # crochet posé : un peu de mou pendant le recul (corde
                                          # tendue entre crochet et cheville : son poids faisait basculer le crochet)
MOU_LIBRE = 0.05                          # m de mou en roue libre : la corde pend, elle ne s'étale pas au sol
# bras droit au repos : l'ancienne pose (0,05 ; -0,15 ; 0 ; 1,3) mettait le poignet DANS le boîtier d'enrouleur et le
# crochet tenu 4 cm dans la cuisse ; celle-ci laisse >= 5 cm entre bras + crochet et bassin, cuisse, boîtier
BRAS_REPOS = np.array([-0.2, -0.3, 0.0, 0.9, 0.0, 0.0, 0.0])
ARM_J = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
         "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
STOCK_POS = [0.0, -0.215, -0.02]          # stock (dans le boîtier du bassin), repère pelvis
SORTIES = {"treuil": "sortie_treuil", "enrouleur": "sortie_enrouleur"}


def _eq(s, typ, b1, b2, name, data):
    e = s.add_equality(name=name, type=typ, name1=b1, name2=b2, objtype=mujoco.mjtObj.mjOBJ_BODY)
    dd = np.zeros(mujoco.mjNEQDATA)
    dd[:len(data)] = data
    e.data = list(dd)
    return e


def robot_spec_physique(forme="n"):
    s = O.robot_spec("cheville", False, forme)
    t = s.tendon("corde")                                 # tendon d'origine : inutilisé (ni limite ni dessin)
    t.range, t.rgba, t.limited = [0.0, 1000.0], [0, 0, 0, 0], False
    noir, gris = [0.12, 0.12, 0.13, 1], [0.30, 0.31, 0.33, 1]
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    # boîtiers solides : contype 4 / conaffinity 1 -> contacts avec le bras, le crochet, le décor ; pas avec la corde,
    # qui sort par un trou du boîtier (sinon elle bute sur sa propre sortie)
    pel = s.body("pelvis")
    pel.add_geom(name="enrouleur_patte", type=box, pos=[0.0, -0.13, -0.02], size=[0.02, 0.06, 0.012], mass=0.08,
                 rgba=gris, contype=4, conaffinity=1)
    pel.add_geom(name="enrouleur_boitier", type=cyl, pos=[0.0, -0.215, -0.02], size=[0.05, 0.025, 0],
                 euler=[1.5708, 0, 0], mass=0.40, rgba=noir, contype=4, conaffinity=1)
    pel.add_site(name="sortie_enrouleur", pos=[0.0, -0.215, -0.085], size=[0.006, 0, 0], rgba=[0.9, 0.6, 0.1, 1])
    s.body("right_knee_link").add_geom(name="gaine_tibia", type=box, pos=[0.012, -0.075, -0.12],
                                       size=[0.015, 0.018, 0.012], mass=0.01, rgba=gris, contype=0, conaffinity=0)
    s.body("right_knee_link").add_site(name="guide_genou", pos=[0.012, -0.093, -0.12], size=[0.004, 0, 0])
    s.body("right_ankle_roll_link").add_geom(name="treuil_bloqueur", type=box, pos=[0.02, -0.055, 0.0],
                                             size=[0.03, 0.018, 0.022], mass=0.15, rgba=noir, contype=4, conaffinity=1)
    s.body("right_ankle_roll_link").add_site(name="sortie_treuil", pos=[0.02, -0.085, 0.0], size=[0.004, 0, 0])
    # pieds : le G1 n'a pour collision que 7 sphères sous chaque semelle ; le pied dessiné (maillage) ne touchait rien
    # et la corde le traversait. Boîte englobant le maillage du pied, en contact avec la corde SEULEMENT
    # (contype 0 / conaffinity 2 : ni sol ni robot, la marche n'est pas modifiée), sans masse.
    for cote in ("left", "right"):
        s.body(f"{cote}_ankle_roll_link").add_geom(name=f"{cote}_pied_corde", type=box, pos=[0.038, 0.0, -0.0055],
                                                   size=[0.104, 0.038, 0.0295], density=0.0, contype=0,
                                                   conaffinity=2, group=3, rgba=[0, 0, 0, 0])
    # crochet gainé de caoutchouc (silicone sur métal : frottement ~1) ; nu (0,6), il glissait le long de la béquille
    # inclinée vers son bout dès ~55 N de traction
    for g in s.body("crochet").geoms:
        g.friction = [MU_CROCHET, 0.005, 0.0001]
        # contacts durs (essai, désactivé) : ils suppriment l'enfoncement du crochet (2,2 cm dans le sol quand il est
        # traîné, 1,4 cm dans la béquille au décrochage) mais le robot marche dessus et tombe (5 chutes sur 15) ;
        # à 0,01 s : 4 portes ouvertes au lieu de 7
        if int(os.environ.get("ENR_CROCHET_DUR", 0)):
            g.priority, g.solref = 1, [float(os.environ.get("ENR_CROCHET_TC", 0.01)), 1.0]
        if MU_CROCHET > 0.7:
            g.rgba = [0.12, 0.12, 0.12, 1]
    # gaine le long de la jambe (dessin : la corde qu'elle contient est dans le stock)
    g = s.add_tendon(name="gaine", width=0.007, rgba=[0.15, 0.15, 0.15, 1])
    for w in ("sortie_treuil", "guide_genou", "sortie_enrouleur"):
        g.wrap_site(w)
    jaune = [0.85, 0.62, 0.12, 1]
    oeil = list(s.site("oeillet").pos)
    for i in range(N):
        b = s.worldbody.add_body(name=f"corde_{i}", pos=[5.0 + i * SEG, 5.0, 0.02])
        b.add_freejoint(name=f"corde_{i}_libre")
        # contype 2 / conaffinity 1 : contacts avec tout le décor et le robot, pas entre segments (calcul)
        b.add_geom(name=f"corde_{i}_g", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-SEG / 2, 0, 0, SEG / 2, 0, 0],
                   size=[RAYON, 0, 0], mass=MASSE, rgba=jaune, friction=[0.8, 0.005, 0.0001], condim=3,
                   contype=2, conaffinity=1, priority=1, solref=SOLREF_RIGIDE,
                   solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
        # contact « dur » en absolu (30 kN/m) : avec la raideur par défaut, relative à la masse (4 g par segment),
        # un bras ou une jambe enfonçait la corde de 1 à 2 cm dans le robot
        b.add_site(name=f"corde_{i}_b", pos=[SEG / 2, 0, 0], size=[0.002, 0, 0])
        if i:
            e = _eq(s, mujoco.mjtEq.mjEQ_CONNECT, f"corde_{i - 1}", f"corde_{i}", f"corde_eq_{i}",
                    [SEG / 2, 0, 0, -SEG / 2, 0, 0])
            e.solref, e.solimp = SOLREF_RIGIDE, SOLIMP_RIGIDE
        _eq(s, mujoco.mjtEq.mjEQ_WELD, "pelvis", f"corde_{i}", f"corde_stock_{i}",
            [0, 0, 0] + STOCK_POS + [1, 0, 0, 0, 1.0])
        for k, site in SORTIES.items():
            tt = s.add_tendon(name=f"brin_{k}_{i}", limited=True, range=[0.0, 1000.0], width=RAYON, rgba=jaune,
                              solref_limit=SOLREF_RIGIDE, solimp_limit=SOLIMP_RIGIDE)
            tt.wrap_site(site)
            tt.wrap_site(f"corde_{i}_b")
    e = _eq(s, mujoco.mjtEq.mjEQ_CONNECT, "crochet", "corde_0", "corde_eq_crochet", oeil + [-SEG / 2, 0, 0])
    e.solref, e.solimp = SOLREF_RIGIDE, SOLIMP_RIGIDE
    s.add_exclude(bodyname1="crochet", bodyname2="corde_0")
    for i in range(1, N):
        s.add_exclude(bodyname1=f"corde_{i - 1}", bodyname2=f"corde_{i}")
    if DECOR_DUR & 1:
        # crochet contre le DÉCOR fixe (sol, montants, murs) : contacts rigides par paires explicites ; souples, le
        # crochet traîné par la corde s'enfonçait de 2,2 cm dans le sol. Les contacts crochet-pied restent souples
        # (rigides, le robot marchait sur le crochet et tombait)
        s.add_exclude(bodyname1="world", bodyname2="crochet")
        for g in s.body("crochet").geoms:
            for w in DECOR_FIXE:
                s.add_pair(geomname1=g.name, geomname2=w, condim=3, friction=[0.8, 0.8, 0.005, 0.0001, 0.0001],
                           solref=[DECOR_TC, 1.0], solimp=SOLIMP_RIGIDE)
    return s


def scene_kw_physique(attache="cheville", renvoi=False, forme="n"):
    return dict(robot_spec=lambda: robot_spec_physique(forme), palm_pos=O.PALM_POS)


def _quat_x_vers(u):
    """Quaternion qui envoie l'axe x du segment sur u."""
    u = np.asarray(u, float)
    u = u / (np.linalg.norm(u) + 1e-12)
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, u)
    qx = np.zeros(4)
    mujoco.mju_mulQuat(qx, q, np.array([np.cos(-np.pi / 4), 0, np.sin(-np.pi / 4), 0]))
    return qx


class RobotPhysique(O.RobotOutil):
    L_MIN = 0.012
    dernier = None                     # dernière instance (pour la vidéo de présentation)

    def __init__(self, m):
        super().__init__(m)
        self.jq = [m.joint(f"corde_{i}_libre").qposadr[0] for i in range(N)]
        self.jd = [m.joint(f"corde_{i}_libre").dofadr[0] for i in range(N)]
        self.geo = [m.geom(f"corde_{i}_g").id for i in range(N)]
        self.sb = [m.site(f"corde_{i}_b").id for i in range(N)]
        self.eq_ch = [None] + [m.equality(f"corde_eq_{i}").id for i in range(1, N)]
        # cou de la béquille rigide (au décrochage, le crochet glissait vers la racine et s'y enfonçait de 1,3 cm) ;
        # béquille elle-même rigide seulement avec le bit 2 (essai : 4/15 portes ouvertes au lieu de 6)
        for nom in (("handle_neck",) if DECOR_DUR & 1 else ()) + (("handle_lever",) if DECOR_DUR & 2 else ()):
            g = m.geom(nom).id
            m.geom_priority[g] = 3
            m.geom_solref[g], m.geom_solimp[g] = SOLREF_RIGIDE, SOLIMP_RIGIDE
        self.eq_st = [m.equality(f"corde_stock_{i}").id for i in range(N)]
        self.brin = {k: [m.tendon(f"brin_{k}_{i}").id for i in range(N)] for k in SORTIES}
        self.sortie_site = {k: m.site(v).id for k, v in SORTIES.items()}
        self.t_gaine = m.tendon("gaine").id
        self.m_ = m
        RobotPhysique.dernier = self
        self._f_ext, self._f_rappel, self._f_ressort = None, 0.0, 0.0
        self.mode = "libre"
        self.pel = m.body("pelvis").id
        self.eq_cro = m.equality("corde_eq_crochet").id
        self.arm_q = [m.joint(j).qposadr[0] for j in ARM_J]
        for i in range(N):
            m.dof_damping[self.jd[i]:self.jd[i] + 6] = 0.002
            m.dof_armature[self.jd[i]:self.jd[i] + 6] = 0.001
        # points d'attache côté corps 2 (le compilateur les recalcule depuis la pose initiale : on les impose)
        for i in range(1, N):
            m.eq_data[self.eq_ch[i], 0:6] = [SEG / 2, 0, 0, -SEG / 2, 0, 0]
        m.eq_data[self.eq_cro, 3:6] = [-SEG / 2, 0, 0]
        for i in range(N):
            m.eq_data[self.eq_st[i], 0:11] = [0, 0, 0] + STOCK_POS + [1, 0, 0, 0, 1.0]
        self.prise_nominale = m.eq_data[self.eq_prise].copy()
        self.mode, self.coupee, self._coince = "libre", False, 0.0
        self.sortie, self.k, self.L = "treuil", 1, 0.05
        self.journal = []
        self._force, self._ref = False, 1e9
        self.mou_libre = MOU_LIBRE

    # ------------------------------------------------------------------ état de la corde
    def _pose_stock(self, m, d, i):
        Rp = d.xmat[self.pel].reshape(3, 3)
        d.qpos[self.jq[i]:self.jq[i] + 3] = d.xpos[self.pel] + Rp @ np.array(STOCK_POS)
        d.qpos[self.jq[i] + 3:self.jq[i] + 7] = d.xquat[self.pel]
        d.qvel[self.jd[i]:self.jd[i] + 6] = 0

    def _visible(self, m, i, oui):
        m.geom_contype[self.geo[i]] = 2 if oui else 0
        m.geom_conaffinity[self.geo[i]] = 1 if oui else 0
        m.geom_rgba[self.geo[i], 3] = 1.0 if oui else 0.0

    def _brin(self):
        return self.brin[self.sortie][self.k - 1]

    def _activer_brin(self, m):
        for k in SORTIES:
            for t in self.brin[k]:
                m.tendon_range[t] = [0.0, 1000.0]
                m.tendon_rgba[t, 3] = 0.0
        t = self._brin()
        m.tendon_rgba[t, 3] = 1.0
        m.tendon_range[t] = [0.0, self.L]

    def _placer(self, m, d, i, p0, p1, v=None):
        """Segment i de p0 (bout a, côté crochet) à p1 (bout b)."""
        u = np.asarray(p1, float) - p0
        u = u / (np.linalg.norm(u) + 1e-12)
        d.qpos[self.jq[i]:self.jq[i] + 3] = np.asarray(p0) + u * SEG / 2
        d.qpos[self.jq[i] + 3:self.jq[i] + 7] = _quat_x_vers(u)
        d.qvel[self.jd[i]:self.jd[i] + 6] = 0
        if v is not None:
            d.qvel[self.jd[i]:self.jd[i] + 3] = v

    def _liberer(self, m, d, i):
        d.eq_active[self.eq_st[i]] = 0
        if i:
            d.eq_active[self.eq_ch[i]] = 1
        self._visible(m, i, True)

    def _stocker(self, m, d, i):
        if i:
            d.eq_active[self.eq_ch[i]] = 0
        self._visible(m, i, False)
        self._pose_stock(m, d, i)
        d.eq_active[self.eq_st[i]] = 1

    def _poser_le_long(self, m, d, pts, i0):
        """Libère des segments à partir de i0 le long de la polyligne pts (pts[0] = bout b du segment i0 - 1).
        Renvoie le nombre de segments posés et la longueur restante jusqu'au dernier point."""
        pts = np.asarray(pts, float)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        n = int(L[-1] // SEG)
        n = min(n, N - i0)

        def pt(s):
            return np.array([np.interp(s, L, pts[:, c]) for c in range(3)])
        for j in range(n):
            p0 = pt(j * SEG)
            p1 = pt((j + 1) * SEG)
            p1 = p0 + (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-12) * SEG
            self._placer(m, d, i0 + j, p0, p1)
            self._liberer(m, d, i0 + j)
        return n, float(L[-1] - n * SEG)

    def reset(self, m, d, xy=(0.0, 0.0), yaw=0.0):
        super().reset(m, d, xy, yaw)
        self.arm_tgt[7:] = BRAS_REPOS
        d.qpos[self.arm_q] = BRAS_REPOS
        # essai, désactivé : bras gauche plus écarté (0,30 rad au lieu de 0,15) ; au départ, le pouce de la main
        # gauche entre de 3,6 cm dans la hanche pendant 0,2 s (pose d'origine du contrôleur). Écarté : plus de
        # contact, mais 3/15 portes ouvertes au lieu de 6/15 sur les portes de test
        if int(os.environ.get("ENR_BRAS_G", 0)):
            self.arm_tgt[1] = 0.30
            d.qpos[self.qadr[16]] = 0.30
        else:
            # pose de DÉPART du bras gauche un peu écartée (consigne inchangée, 0,15 rad) : à 0,15 rad, le pouce gauche
            # commençait 4,7 cm DANS la hanche (repoussé par le contact en 0,1 s). Replier le pouce pour tout
            # l'épisode changeait la marche (3 portes de test sur 15 au lieu de 6)
            d.qpos[self.qadr[16]] = ROULIS_DEPART_G
        self.placer_crochet_en_main(m, d)
        self.mode, self.coupee, self._coince, self.journal = "libre", False, 0.0, []
        self.mou_libre = MOU_LIBRE
        self.sortie = "treuil"
        m.tendon_rgba[self.t_gaine, 3] = 1.0
        for i in range(N):
            self._stocker(m, d, i)
        d.eq_active[self.eq_cro] = 1
        # au départ : le moins de corde possible, de l'œillet (crochet en main) à la sortie du treuil, par l'extérieur
        # du genou (au plus court sans traverser la jambe)
        a = d.site_xpos[m.site("oeillet").id].copy()
        b = d.site_xpos[self.sortie_site["treuil"]].copy()
        Rp = d.xmat[self.pel].reshape(3, 3)
        ext = -Rp[:, 1]                                        # côté droit du robot
        mil = d.site_xpos[m.site("guide_genou").id] + ext * 0.04
        d.eq_active[self.eq_cro] = 1
        self._placer(m, d, 0, a, a + (mil - a) / np.linalg.norm(mil - a) * SEG)
        self._liberer(m, d, 0)
        p = a + (mil - a) / np.linalg.norm(mil - a) * SEG
        n, reste = self._poser_le_long(m, d, [p, mil, b], 1)
        self.k = 1 + n
        mujoco.mj_forward(m, d)
        self.L = float(d.ten_length[self._brin()]) + 0.01
        self._activer_brin(m)
        mujoco.mj_forward(m, d)
        self.prise_nominale = m.eq_data[self.eq_prise].copy()

    # ------------------------------------------------------------------ interface (comme RobotHanche)
    def enrouleur(self, mode):
        for k in SORTIES:                                          # ressort de l'amortisseur débrayé
            for tt in self.brin[k]:
                self.m_.tendon_stiffness[tt] = self.m_.tendon_damping[tt] = 0.0
        self.mode = mode
        self._a_bloquer = mode == "bloque"
        if mode == "rembobinage":
            self._coince, self._force, self._ref = 0.0, False, 1e9

    def tension_corde(self, m, d):
        t = self._brin()
        f = 0.0
        for i in range(d.nefc):
            if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON and d.efc_id[i] == t:
                f += abs(d.efc_force[i])
        return f + getattr(self, "_f_ressort", 0.0)

    def longueur_dehors(self, m, d):
        return self.k * SEG + float(d.ten_length[self._brin()])

    def ouvrir_renvoi(self, m, d):
        """La gaine s'ouvre : la corde qu'elle contenait sort le long de la jambe ; la sortie devient le boîtier du
        bassin (l'enrouleur ramène le crochet jusqu'à lui)."""
        if self.coupee:
            return
        p = d.site_xpos[self.sb[self.k - 1]].copy()
        pts = [p, d.site_xpos[self.sortie_site["treuil"]], d.site_xpos[m.site("guide_genou").id],
               d.site_xpos[self.sortie_site["enrouleur"]]]
        n, reste = self._poser_le_long(m, d, pts, self.k)
        self.k += n
        self.sortie = "enrouleur"
        m.tendon_rgba[self.t_gaine, 3] = 0.0
        mujoco.mj_forward(m, d)
        self.L = float(d.ten_length[self._brin()]) + 0.003
        self._activer_brin(m)
        self.journal.append(("gaine ouverte", n))

    def couper(self, m, d):
        self.coupee = True
        for k in SORTIES:
            for t in self.brin[k]:
                m.tendon_range[t] = [0.0, 1000.0]
                m.tendon_rgba[t, 3] = 0.0

    def _moteur(self, m, d):
        if self.coupee:
            return
        t = self._brin()
        ln, f = float(d.ten_length[t]), self.tension_corde(m, d)
        L = self.L
        self._f_rappel = self._f_ressort = 0.0
        if self.mode in ("libre", "tendu"):
            # bobine à ressort de rappel à force constante (comme un mètre ruban) : « libre » 0,5 N tant qu'il y a plus
            # de mou_libre de mou (la corde pend sans s'étaler au sol), « tendu » 1 N au-delà de 15 cm. Le ressort est
            # une FORCE appliquée au bout de la corde (et sa réaction à la sortie) ; la longueur du brin n'est qu'une
            # butée lâche (8 cm de marge) : la corde, raide, file sans à-coup
            mou_max, f_res = (self.mou_libre + 0.03, F_LIBRE) if self.mode == "libre" else (0.15, F_TENDU)
            oe_ = d.site_xpos[m.site("oeillet").id]
            ex_ = d.site_xpos[self.sortie_site[self.sortie]]
            mou = self.longueur_dehors(m, d) - np.linalg.norm(oe_ - ex_)
            self._f_rappel = f_res if mou > mou_max else 0.0
            L = ln + 0.08
        elif self.mode == "traction":                # enroule tant que la tension < F (sinon l'embrayage patine)
            L = L - V_TRACTION * DT if f < F_TRACTION else L + 0.004
        elif self.mode == "bloque":
            # treuil-bloqueur fermé : la bobine ne tourne plus, c'est le robot qui tire en marchant. La corde passe par
            # un amortisseur (ressort K_AMORT + amortissement B_AMORT, course limitée) qui lisse les à-coups des pas ;
            # au-delà de F_TRACTION l'embrayage patine (la corde glisse) : la cheville n'est pas arrachée
            # (ressort et amortisseur = raideur / amortissement du tendon du brin, calculés à chaque pas de calcul)
            t_ = self._brin()
            if self._a_bloquer:
                self._L0, self._a_bloquer = ln, False
                m.tendon_stiffness[t_], m.tendon_damping[t_] = K_AMORT, B_AMORT
            if ln - self._L0 > F_TRACTION / K_AMORT:                  # embrayage : patine
                self._L0 = ln - F_TRACTION / K_AMORT
            m.tendon_lengthspring[t_] = [0.0, self._L0]              # ressort actif seulement en extension
            self._f_ressort = float(K_AMORT * max(ln - self._L0, 0.0))
            L = self._L0 + F_TRACTION / K_AMORT + 0.03               # butée de fin de course (filet de sécurité)
        elif self.mode == "rembobinage":
            # 25 N ; si rien ne vient pendant T_COINCE (crochet accroché), on force jusqu'à F_COINCE ; si rien ne vient
            # encore, la ligne est libérée (crochet abandonné)
            f_max = F_COINCE if self._force else F_REMBOB
            if ln < L - 0.005:
                L = max(ln + 0.002, L - 1.0 * DT)
            elif f < f_max:
                L -= V_REMBOB * DT
            else:
                L += 0.002
            lo = self.longueur_dehors(m, d)
            if lo < self._ref - 0.03:
                self._ref, self._coince = lo, 0.0
            else:
                self._coince += DT
            if self._coince > T_COINCE:
                if not self._force:
                    self._force, self._coince = True, 0.0
                    self.journal.append(("crochet accroche : force", round(lo, 2)))
                else:
                    self.journal.append(("crochet coince : ligne liberee", round(lo, 2)))
                    self.couper(m, d)
                    return
        # roue libre : la bobine file tant que la corde n'a pas de mou (elle se pose au sol au pied du robot au lieu
        # de pendre tendue entre le crochet et la cheville : son poids et sa tension faisaient tomber le crochet)
        oe = d.site_xpos[m.site("oeillet").id]
        ex = d.site_xpos[self.sortie_site[self.sortie]]
        if (self.mode == "libre" and self.k < N and ln > 0.02
                and self.longueur_dehors(m, d) < np.linalg.norm(oe - ex) + self.mou_libre):
            p0 = d.site_xpos[self.sb[self.k - 1]].copy()
            u = p0 - ex
            u[2] = min(u[2], 0.0) - 0.5 * np.linalg.norm(u)          # vers le bas : la corde tombe de la bobine
            self._placer(m, d, self.k, p0, p0 + u)
            self._liberer(m, d, self.k)
            self.k += 1
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_tendon(m, d)
            L = float(d.ten_length[self._brin()]) + 0.02
            self._activer_brin(m)
        # dévidage : la corde sort d'un segment (le brin dépasse un segment)
        elif ln > SEG + 0.04 and L > SEG + 0.04 and self.k < N and self.mode != "bloque":   # hystérésis
            ex = d.site_xpos[self.sortie_site[self.sortie]].copy()
            p0 = d.site_xpos[self.sb[self.k - 1]].copy()
            v = d.qvel[self.jd[self.k - 1]:self.jd[self.k - 1] + 3].copy()
            self._placer(m, d, self.k, p0, ex, v)
            self._liberer(m, d, self.k)
            self.k += 1
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_tendon(m, d)
            L = float(d.ten_length[self._brin()]) + (L - ln)          # mou ou étirement conservé
            self._activer_brin(m)
        # enroulement : le dernier segment entre dans le stock (le brin est à zéro)
        elif self.k > 1 and (L < self.L_MIN or (ln < 0.025 and (L < ln + 0.005 or self._f_rappel > 0))):
            self._stocker(m, d, self.k - 1)
            self.k -= 1
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_tendon(m, d)
            L = float(d.ten_length[self._brin()]) + min(0.001, L - ln)   # étirement de la corde conservé
            self._activer_brin(m)
        self.L = max(self.L_MIN, L)
        # allongement élastique explicite (ressort en série) : corde nylon, plus l'amortisseur du bloqueur fermé
        self._f_filtre = 0.7 * getattr(self, "_f_filtre", 0.0) + 0.3 * f
        m.tendon_range[self._brin()] = [0.0, self.L + self._f_filtre / K_CORDE]

    def _ressort(self, m, d):
        """Ressort de rappel de la bobine : force au bout de la corde, vers la sortie ; réaction sur le corps porteur."""
        if self._f_ext is not None:
            d.qfrc_applied[:] -= self._f_ext
            self._f_ext = None
        f_tot = getattr(self, "_f_rappel", 0.0)
        if self.coupee or f_tot <= 0.0:
            return
        site = self.sortie_site[self.sortie]
        p = d.site_xpos[self.sb[self.k - 1]].copy()
        u = d.site_xpos[site] - p
        n = np.linalg.norm(u)
        if n < 1e-6:
            return
        F = f_tot * u / n
        q = np.zeros(m.nv)
        mujoco.mj_applyFT(m, d, F, np.zeros(3), p, m.body(f"corde_{self.k - 1}").id, q)
        mujoco.mj_applyFT(m, d, -F, np.zeros(3), d.site_xpos[site].copy(), m.site_bodyid[site], q)
        d.qfrc_applied[:] += q
        self._f_ext = q

    def step(self, m, d):
        self._moteur(m, d)
        self._ressort(m, d)
        super().step(m, d)

    # ------------------------------------------------------------------ reprise du crochet par l'outil
    def cible_prise(self, m, d):
        """Pose du site palm qui mettrait le crochet, tel qu'il est, dans l'outil (prise nominale)."""
        cb = m.body("crochet").id
        Rc = d.xmat[cb].reshape(3, 3)
        return d.xpos[cb].copy(), Rc @ O.R_CROCHET.T

    def ecart_prise(self, m, d):
        p, Rt = self.cible_prise(m, d)
        Rs = d.site_xmat[self.palm].reshape(3, 3)
        dp = float(np.linalg.norm(d.site_xpos[self.palm] - p))
        c = (np.trace(Rs.T @ Rt) - 1) / 2
        return dp, float(np.degrees(np.arccos(np.clip(c, -1, 1))))

    def reprendre_crochet(self, m, d):
        """Le verrou se ferme SEULEMENT si le crochet est dans l'outil ; liaison = pose nominale de prise."""
        dp, da = self.ecart_prise(m, d)
        if dp > TOL_PRISE_M or da > TOL_PRISE_DEG:
            return False
        m.eq_data[self.eq_prise] = self.prise_nominale
        self.grip = 1.0
        return True


# réglage de la séquence (comme enrouleur.PRM)
PRM = dict(gy=0.08394668649280733, stand_x=0.44, stand_y=0.16, pre_h=0.08, v_desc=0.015,
           dist_traction=0.8, course=1.4, seuil=1000.0, v_traction=0.25631975955689884)


class _VideoDouble:
    """Vidéo de présentation : vue d'ensemble + gros plan sur la béquille, côte à côte, avec la phase, la tension de
    la corde et les angles de la béquille et de la porte (mesurés dans la simulation, rien n'est ajouté)."""

    def __init__(self, porte, w=960, h=540, wg=540):
        self.porte, self.w, self.h, self.wg = porte, w, h, wg
        self.frames, self.n = [], 0

    def __call__(self, t, label, m, d):
        import cv2
        if self.n == 0:
            self.r1, self.r2 = mujoco.Renderer(m, self.h, self.w), mujoco.Renderer(m, self.h, self.wg)
            mf = m.geom_matid[m.geom("floor").id]
            if mf >= 0:
                m.mat_reflectance[mf] = 0.0
            y0 = float(d.xpos[m.body("handle").id][1])
            self.c1 = mujoco.MjvCamera()
            self.c1.lookat[:] = [self.porte.door_x - 1.0, y0, 0.8]
            self.c1.distance, self.c1.azimuth, self.c1.elevation = 3.6, 25, -22
            self.c2 = mujoco.MjvCamera()
            self.c2.distance, self.c2.azimuth, self.c2.elevation = 0.5, -35, -20
            self.hq = m.joint("handle_hinge").qposadr[0]
            self.dq = m.body("door_leaf").jntadr[0]
            self.dq = m.jnt_qposadr[self.dq]
        self.n += 1
        if self.n % 2:
            return
        self.c2.lookat[:] = d.xpos[m.body("handle").id]
        self.r1.update_scene(d, self.c1)
        self.r2.update_scene(d, self.c2)
        img = np.concatenate([self.r1.render(), self.r2.render()], axis=1).copy()
        from . import enrouleur_physique as _ep     # (lancé par -m, ce module est __main__ : la séquence
        R = _ep.RobotPhysique.dernier                # utilise la classe du module importé)
        f = R.tension_corde(m, d) if R is not None and not R.coupee else 0.0
        lignes = [label, f"corde : {f:5.0f} N   ({R.mode if R is not None else ''})",
                  f"bequille : {np.degrees(d.qpos[self.hq]):5.1f} deg   porte : {np.degrees(d.qpos[self.dq]):5.1f} deg",
                  f"t = {t:5.1f} s"]
        for i, s in enumerate(lignes):
            cv2.putText(img, s, (14, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, s, (14, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "gros plan bequille", (self.w + 14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    cv2.LINE_AA)
        self.frames.append(img)


def main(argv=None):
    from . import sequence_physique as SE
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=40_000_017)
    ap.add_argument("--out", default=os.path.join("results", "poignee", "enrouleur_physique"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--simple", action="store_true", help="vidéo vue d'ensemble seule (sans gros plan ni texte)")
    a = ap.parse_args(argv)
    p = SE.Porte.tirer_varie(np.random.default_rng(a.graine))
    p.sens, p.cote, p.a_cle, p.closer_k = "tirer", "droite", False, 0.0
    os.makedirs(a.out, exist_ok=True)
    chemin = os.path.join(a.out, f"enrouleur_physique_{a.graine}.mp4")
    double = None if (a.no_video or a.simple) else _VideoDouble(p)
    r = SE.episode_crochet(p, SE.ParamsCrochet(**PRM), seed=a.graine,
                           video=chemin if (a.simple and not a.no_video) else None, cam_w=960, cam_h=540,
                           hook=double)
    if double is not None and double.frames:
        import imageio
        imageio.mimwrite(chemin, double.frames, fps=25, quality=8, macro_block_size=1)
    r = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}
    json.dump(r, open(os.path.join(a.out, f"enrouleur_physique_{a.graine}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    print(json.dumps(r, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
