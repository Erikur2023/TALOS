import mujoco
import numpy as np

from talos2.recon_g1.radar_mur import Personne, RadarMur

XML = """<mujoco><worldbody>
<geom name="sol" type="plane" size="10 10 0.1"/>
<geom name="mur" type="box" size="0.05 3 1.2" pos="1.0 0 1.2"/>
</worldbody></mujoco>"""


def test_mur_compte_et_taux_de_detection():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    radar = RadarMur(m, np.random.default_rng(1))
    radar_pos = np.array([0.5, 0.0, 1.0])
    assert radar._murs_traverses(d, radar_pos, np.array([3.0, 0.0, 1.0])) == 1
    assert radar._murs_traverses(d, radar_pos, np.array([0.9, 0.0, 1.0])) == 0
    pres = [Personne(np.array([3.0, 0.0, 1.0]), "respiration")]
    n = sum(any(not x.fausse_alerte for x in radar.mesure(d, radar_pos, 0.0, pres)) for _ in range(400))
    attendu = 0.80 * np.exp(-2.5 / 15.0) * 0.75
    assert abs(n / 400 - attendu) < 0.08
    loin = [Personne(np.array([6.0, 0.0, 1.0]), "respiration")]          # au-delà de la portée respiration (4 m)
    assert not any(not x.fausse_alerte for _ in range(100) for x in radar.mesure(d, radar_pos, 0.0, loin))
