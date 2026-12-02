"""Recompense de DEMARCHE inspiree de la biologie des quadrupedes, pour Go1/Go2 Joystick (MuJoCo Playground).

Version 1 (abandonnee) : trot impose a toute vitesse et penalite « 4 pieds au sol ». Resultat : trot parfait sur le
plat mais 0/64 missions. A l'arret ou en marche lente, un animal a justement 3-4 pieds au sol : c'est ce qui le tient.

Version 2 (30/11) : la demarche depend de la vitesse, comme chez le chien ou le cheval (Hildebrand ; Alexander,
« Principles of Animal Locomotion ») :
- arret (consigne ~0) : les 4 pieds au sol, recompenses ;
- marche lente (< ~0,3 m/s) et rotation sur place : marche a 4 temps, facteur d'appui ~0,75 (3 pieds au sol en moyenne),
  aucune synchronisation imposee ;
- vitesse moyenne et haute (>= ~0,6 m/s) : trot, facteur d'appui ~0,5 (une diagonale au sol), diagonales synchrones.
Entre les deux, melange continu par s = clip((v - 0,2) / 0,4, 0, 1).
Par pas (contacts c dans l'ordre FR, FL, RR, RL de Playground) :
    appui = exp(-((n_au_sol/4 - d*) / 0,2)^2)   avec d* = 0,75 - 0,25 s
    trot  = s * moyenne(1[c_FR == c_RL], 1[c_FL == c_RR])
    gait  = 0,5 appui + 0,5 trot            si on bouge
          = 1[4 pieds au sol]               a l'arret
Echelle : TROT_SCALE (defaut 0,8 dans train.py), feet_air_time : TROT_AIR.

Version 3 (01/12, apres video) : deux defauts vus a l'oeil.
- Genoux trop bas, petits pas precipites qui accrochent : feet_clearance / feet_height de Playground mesurent l'altitude
  MONDE du pied (foot_z - 0,1 m). Sur le relief de mission ce signal est faux. Remplace par la garde au sol relative au
  terrain sous le pied (heightfield), cible TROT_FOOTH (0,10 m), echelle TROT_CLEAR (-2,0 = defaut Playground) ;
  feet_height (pic absolu) mis a 0.
- Marche lente « rapide puis attente » : le suivi de vitesse Playground (sigma 0,25) tolere ces a-coups. Ajout de
  « pace » = exp(-|v_xy - consigne|^2 / 0,01) quand on bouge (echelle TROT_PACE, 0,5) : allure reguliere."""
import os
import jax.numpy as jp


def trot_reward(contact, command):
    return gait_reward(contact, command, 0.2, 0.6)


def gait_reward(contact, command, v_lo=0.2, v_hi=0.6):
    c = contact.astype(jp.float32)
    v = jp.linalg.norm(command[:2])
    w = jp.abs(command[2])
    still = (v < 0.1) & (w < 0.2)
    s = jp.clip((v - v_lo) / (v_hi - v_lo), 0.0, 1.0)
    duty = 0.75 - 0.25 * s
    support = jp.exp(-jp.square((jp.mean(c) - duty) / 0.2))
    diag = 0.5 * ((c[0] == c[3]).astype(jp.float32) + (c[1] == c[2]).astype(jp.float32))
    moving_r = 0.5 * support + 0.5 * s * diag
    return jp.where(still, jp.prod(c), moving_r)


def set_scales(scales):
    """Echelles de la v3, a fixer dans la config AVANT registry.load (config verrouillee ensuite)."""
    if os.environ.get("TROT_V3", "1") == "1":
        scales["feet_clearance"] = float(os.environ.get("TROT_CLEAR", "-2.0"))
        scales["feet_height"] = 0.0
        scales["pace"] = float(os.environ.get("TROT_PACE", "0.5"))


def apply_trot_reward(env):
    """A appeler APRES l'application du terrain (le heightfield sert a la garde au sol)."""
    from heightscan import make_height_fn
    height = make_height_fn(env._mj_model)
    foot_h = float(os.environ.get("TROT_FOOTH", "0.10"))
    v3 = os.environ.get("TROT_V3", "1") == "1"
    orig = env._get_reward

    def _get_reward(data, action, info, metrics, done, first_contact, contact):
        r = dict(orig(data, action, info, metrics, done, first_contact, contact))
        r["trot"] = trot_reward(contact, info["command"])
        if v3:
            fp = data.site_xpos[env._feet_site_id]
            clear = fp[:, 2] - height(fp[:, 0], fp[:, 1])
            fv = data.sensordata[env._foot_linvel_sensor_adr][..., :2]
            r["feet_clearance"] = jp.sum(jp.abs(clear - foot_h) * jp.sqrt(jp.linalg.norm(fv, axis=-1)))
            cmd = info["command"]
            moving = jp.linalg.norm(cmd[:3]) > 0.1
            err = jp.sum(jp.square(env.get_local_linvel(data)[:2] - cmd[:2]))
            r["pace"] = jp.exp(-err / 0.01) * moving
        return r
    env._get_reward = _get_reward
    return env
