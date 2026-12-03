import numpy as np

from talos2.recon_g1 import explore as X
from talos2.recon_g1.strategie import StrategiePieces, creer


def _carte_deux_pieces():
    """Maison 8 x 4 m : pièce A (x < 4) et pièce B (x > 4), cloison en x = 4 avec une porte de 1 m (y 1,5..2,5).
    A est connue ; tout A a été vu par la caméra SAUF un recoin au fond (x < 1,2, y > 2,6).
    B n'est connue que sur 1,2 m derrière la porte, pas vue par la caméra, au-delà inconnue (frontière)."""
    M = X.GridMap(8.0, 4.0)
    ii, jj = np.meshgrid(np.arange(M.shape[0]), np.arange(M.shape[1]), indexing="ij")
    c = X.to_xy(np.stack([ii, jj], -1))
    x, y = c[..., 0], c[..., 1]
    dedans = (x > 0.1) & (x < 7.9) & (y > 0.1) & (y < 3.9)
    mur = ~dedans | ((np.abs(x - 4.0) < 0.06) & ~((y > 1.5) & (y < 2.5)))
    connu_a = dedans & (x < 4.0)
    connu_b = dedans & (x >= 4.0) & (x < 5.2)
    libre = (connu_a | connu_b) & ~mur
    M.passes[libre] = 5
    M.hits[mur & ((x < 5.2) | ~dedans) & (x > -0.5) & (x < 8.5) & (y > -0.5) & (y < 4.5)] = 5
    M.seen[connu_a & ~((x < 1.2) & (y > 2.6))] = True
    return M


def test_finit_la_piece_avant_de_passer_la_porte():
    M = _carte_deux_pieces()
    robot = (3.4, 2.0)                    # dans A, à 0,6 m de la porte
    g = M.plan_graph(robot)
    proche = M.choose_goal(g, robot)
    # stratégie d'origine : vers la porte (la cible de B la plus proche est juste devant la porte, côté A)
    assert proche is not None and np.hypot(proche[0][0] - 4.0, proche[0][1] - 2.0) < 0.8
    s = StrategiePieces()
    ch = s.choose_goal(M, g, robot)
    assert ch is not None and ch[0][0] < 2.0 and ch[0][1] > 2.0   # pièces : d'abord le recoin du fond de A
    assert s.journal[-1]["choix"] == "meme piece"


def test_passe_a_la_piece_suivante_quand_la_sienne_est_finie():
    M = _carte_deux_pieces()
    M.seen[:] |= M.free() & (X.to_xy(np.argwhere(np.ones(M.shape, bool))).reshape(*M.shape, 2)[..., 0] < 4.0)
    robot = (3.4, 2.0)
    g = M.plan_graph(robot)
    s = StrategiePieces()
    ch = s.choose_goal(M, g, robot)
    assert ch is not None and np.hypot(ch[0][0] - 4.0, ch[0][1] - 2.0) < 0.8     # vers la porte de B
    assert s.journal[-1]["choix"] == "piece suivante"


def test_creer():
    assert creer(None) is None and creer("proche") is None
    assert isinstance(creer("pieces"), StrategiePieces)


def test_seconde_chance_une_seule_fois():
    M = _carte_deux_pieces()
    ii, jj = np.meshgrid(np.arange(M.shape[0]), np.arange(M.shape[1]), indexing="ij")
    x = X.to_xy(np.stack([ii, jj], -1))[..., 0]
    y = X.to_xy(np.stack([ii, jj], -1))[..., 1]
    dedans = (x > 0.1) & (x < 7.9) & (y > 0.1) & (y < 3.9)
    M.passes[dedans & (x >= 4.06)] = 5                    # B entièrement connue (plus de frontière)...
    M.hits[~dedans & (x > -0.5) & (x < 8.5) & (y > -0.5) & (y < 4.5)] = 5
    M.seen[M.free() & (x >= 4.0)] = True                   # ... et vue ; il ne reste que le recoin de A, bloqué
    M.blocked[:] = False
    M.blocked |= M.free() & ~M.seen                         # la mission a « bloqué » le recoin sans l'avoir vu
    robot = (3.4, 2.0)
    g = M.plan_graph(robot)
    assert M.choose_goal(g, robot) is None                  # stratégie d'origine : fouille finie, recoin oublié
    s = StrategiePieces()
    ch = s.choose_goal(M, g, robot)
    assert ch is not None and ch[0][0] < 2.0 and s.journal[-1]["choix"] == "seconde chance"
    M.blocked |= M.free() & ~M.seen                         # re-bloqué sans être vu : pas de troisième essai
    g = M.plan_graph(robot)
    assert s.choose_goal(M, g, robot) is None
