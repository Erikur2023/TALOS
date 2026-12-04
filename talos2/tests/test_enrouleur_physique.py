"""Enrouleur simulé physiquement (talos2/poignee/enrouleur_physique.py) : pas de « triche ».

- la corde est une chaîne continue de segments avec contacts (elle ne traverse ni la porte ni le robot) ;
- les boîtiers sont solides pour le bras et le crochet ;
- le treuil dévide / enroule segment par segment, sans casser la chaîne ;
- le verrou de l'outil ne se referme PAS sur un crochet qui n'est pas dans l'outil ;
- la béquille ne bouge pas si rien ne la touche ;
- la corde est raide (elle ne s'étire pas comme un élastique sous 80 N) ;
- les pieds sont solides pour la corde (le G1 n'a que des sphères sous la semelle).
"""
import mujoco
import numpy as np
import pytest

from talos2.poignee import enrouleur_physique as EP
from talos2.poignee.scene import Porte, build


def _monde(graine=40_000_017):
    p = Porte.tirer_varie(np.random.default_rng(graine))
    p.sens, p.cote, p.a_cle, p.closer_k = "tirer", "droite", False, 0.0
    m, info = build(p, visuel=False, **EP.scene_kw_physique())
    d = mujoco.MjData(m)
    R = EP.RobotPhysique(m)
    R.reset(m, d, xy=(p.door_x - 0.44, 0.0))
    return p, m, info, d, R


def _collisionnent(m, g1, g2):
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))


def _chaine_continue(m, d, R, tol=0.01):
    for i in range(1, R.k):
        a = d.site_xpos[R.sb[i - 1]]
        Ri = d.xmat[m.body(f"corde_{i}").id].reshape(3, 3)
        b = d.xpos[m.body(f"corde_{i}").id] + Ri @ np.array([-EP.SEG / 2, 0, 0])
        assert np.linalg.norm(a - b) < tol, f"chaine coupee entre {i - 1} et {i}"


def test_corde_a_des_contacts_avec_porte_et_robot():
    _, m, _, d, R = _monde()
    porte = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in ("door_leaf", "handle")
             and m.geom_contype[g]]
    jambe = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "right_knee_link" and m.geom_contype[g]]
    for i in range(R.k):                                   # segments dehors : contacts avec la porte et la jambe
        assert any(_collisionnent(m, R.geo[i], g) for g in porte)
        assert any(_collisionnent(m, R.geo[i], g) for g in jambe)
    for i in range(R.k, EP.N):                             # segments dans le stock : ni contact ni dessin
        assert m.geom_contype[R.geo[i]] == 0 and m.geom_rgba[R.geo[i], 3] == 0
    _chaine_continue(m, d, R)


def test_boitiers_solides_pour_le_bras_et_le_crochet():
    _, m, _, _, _ = _monde()
    bras = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "right_wrist_pitch_link"
            and m.geom_contype[g]]
    crochet = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "crochet"]
    for nom in ("enrouleur_boitier", "treuil_bloqueur"):
        g = m.geom(nom).id
        assert any(_collisionnent(m, g, b) for b in bras), nom
        assert all(_collisionnent(m, g, c) for c in crochet), nom


def test_treuil_devide_et_enroule_sans_casser_la_chaine():
    _, m, _, d, R = _monde()
    k0 = R.k
    R.enrouleur("tendu")
    R.grip = 0.0                                           # crochet lâché et tenu fixe (comme posé sur la béquille)
    cq, cd = R.crochet_q, R.crochet_d
    fixe = d.qpos[cq:cq + 7].copy()
    # le robot s'éloigne de 0,6 m (base déplacée à la main, bras et jambes tenus par le contrôleur)
    for _ in range(30):
        d.qpos[0] -= 0.02
        R.cmd[:] = 0
        R.step(m, d)
        d.qpos[cq:cq + 7], d.qvel[cd:cd + 6] = fixe, 0
    assert R.k > k0, "la corde n'a pas ete devidee"
    _chaine_continue(m, d, R)
    k1 = R.k
    R.enrouleur("rembobinage")
    for _ in range(100):
        R.cmd[:] = 0
        R.step(m, d)
        d.qpos[0] += 0.006                                 # il revient vers le crochet
        d.qpos[cq:cq + 7], d.qvel[cd:cd + 6] = fixe, 0
    assert R.k < k1, "la corde n'a pas ete enroulee"
    _chaine_continue(m, d, R)


def test_verrou_ne_se_ferme_pas_sur_un_crochet_loin_de_l_outil():
    _, m, _, d, R = _monde()
    R.grip = 0.0
    d.eq_active[R.eq_prise] = 0
    cq = R.crochet_q
    d.qpos[cq:cq + 3] += [0.0, -0.10, 0.0]                 # crochet à 10 cm de l'outil
    mujoco.mj_forward(m, d)
    assert not R.reprendre_crochet(m, d)
    assert R.grip == 0.0
    d.qpos[cq:cq + 3] -= [0.0, -0.10, 0.0]                 # crochet remis dans l'outil : le verrou se ferme
    mujoco.mj_forward(m, d)
    assert R.reprendre_crochet(m, d)
    np.testing.assert_allclose(m.eq_data[R.eq_prise], R.prise_nominale)


def test_bequille_immobile_sans_contact():
    _, m, info, d, R = _monde()
    for _ in range(50):                                    # 1 s debout devant la porte, crochet en main
        R.cmd[:] = 0
        R.step(m, d)
    assert abs(np.degrees(d.qpos[info["handle_q"]])) < 1.0
    assert abs(np.degrees(d.qpos[info["door_q"]])) < 1.0


def test_corde_raide_sous_traction():
    """80 N tirés au milieu de la corde, crochet tenu, bloqueur fermé : la chaîne ne s'ouvre pas (< 3 mm par
    liaison) et le brin ne s'allonge pas au-delà de sa butée (avant : +34 cm de brin et +10 cm de liaisons à 50 N)."""
    _, m, _, d, R = _monde()
    R.enrouleur("bloque")
    i = R.k // 2
    b = m.body(f"corde_{i}").id
    for _ in range(15):
        R.cmd[:] = 0
        q = np.zeros(m.nv)
        mujoco.mj_applyFT(m, d, np.array([0.0, -80.0, 0.0]), np.zeros(3), d.xpos[b].copy(), b, q)
        d.qfrc_applied[:] = q
        R.step(m, d)
    d.qfrc_applied[:] = 0
    _chaine_continue(m, d, R, tol=0.003)
    t = R._brin()
    assert d.ten_length[t] <= m.tendon_range[t, 1] + 0.01


def test_pieds_solides_pour_la_corde_seulement():
    _, m, _, _, R = _monde()
    sol = m.geom("floor").id
    for cote in ("left", "right"):
        g = m.geom(f"{cote}_pied_corde").id
        assert _collisionnent(m, g, R.geo[0])
        assert not _collisionnent(m, g, sol)
        assert m.geom_rgba[g, 3] == 0                      # invisible : le pied dessiné est le maillage du G1


def test_crochet_ne_traverse_ni_sol_ni_cou_de_bequille():
    """Crochet appuyé à 110 N (force maxi du treuil) sur le sol : enfoncement < 3 mm (garde-fou ; en épisode, traîné
    par la corde avec le contact souple d'origine, il s'enfonçait de 2,2 cm). Le cou de la béquille est rigide : le
    « décrochage » de la version précédente passait au travers (1,3 cm)."""
    _, m, _, d, R = _monde()
    R.grip = 0.0
    d.eq_active[R.eq_prise] = 0
    d.eq_active[m.equality("corde_eq_crochet").id] = 0             # crochet seul (corde détachée pour l'essai)
    cq, cd, cb = R.crochet_q, R.crochet_d, m.body("crochet").id
    d.qpos[cq:cq + 3] = [d.qpos[0] - 0.6, d.qpos[1], 0.05]        # loin du robot et de la porte
    d.qvel[cd:cd + 6] = 0
    sol = m.geom("floor").id
    pire = 0.0
    for k in range(300):
        d.xfrc_applied[cb, :3] = [0.0, 0.0, -110.0]
        mujoco.mj_step(m, d)
        if k < 100:                                                # posé, puis appuyé (régime établi)
            continue
        for c in d.contact[:d.ncon]:
            if sol in (c.geom1, c.geom2) and cb in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                pire = min(pire, c.dist)
    d.xfrc_applied[cb] = 0
    assert pire > -0.003, f"crochet {100 * pire:.1f} cm dans le sol"
    cou = m.geom("handle_neck").id
    assert m.geom_solref[cou, 0] <= 0.005 and m.geom_priority[cou] > 0
