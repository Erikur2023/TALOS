# Brief Yurii — marche du robot et analyse méthodique des pièces

Branche : **`marche/yurii`**, créée depuis `origin/slam/nuit` (c'est la version la plus récente de `mission.py` et
`explore.py` ; partir de `main` donnerait des conflits avec la PR #4). Fusionner `origin/codex/nuit` dedans pour
récupérer `rooms.py`. PR brouillon vers `main` quand la partie A ou B donne un premier chiffre.

```powershell
git fetch origin
git switch -c marche/yurii origin/slam/nuit
git merge origin/codex/nuit
cd talos2 ; python -m pytest -q
```

Cadre inchangé : robot de reconnaissance défensive, il décrit ce qu'il voit, un humain décide. Physique honnête :
gravité −9,81, aucune force extérieure, pas de téléportation, chute = échec. Toute hypothèse marquée `ASSUMPTION`.

## Ce que fait le code aujourd'hui
- Marche : `mujoco_g1/g1_policy.py` (`G1Walker`, politique 12 ddl `motion.pt` d'unitree_rl_gym, commande
  `[vx, vy, wz]`). **Ne pas modifier ce fichier** (Mathis/Antigravity l'ont changé sur `g1-equilibre`, PR #3).
- Suivi de chemin : `explore.follow()` = poursuite pure, `vx ≤ 0,45 m/s`, `wz ≤ 0,6 rad/s`, `vy` jamais utilisé, arrêt
  complet pour tourner si l'écart de cap > 0,9 rad.
- Exploration : `GridMap.choose_goal()` prend la zone-cible (frontière LiDAR ou sol pas encore vu par la caméra) la
  plus proche. Glouton : rien n'empêche de quitter une pièce à moitié vue puis d'y revenir.
- Métriques de mission (`mission.py`, `metrics.json`) : trouvés / posés, faux positifs, contacts, chutes, durée,
  distance, `pieces_visitees`, `couverture_camera_sol`. Plateau de référence : README (plan fixe graines 0–5,
  maisons 0–11).

## Partie A — la marche (`talos2/talos2/marche/`, nouveau paquet)
But : marcher plus vite et plus proprement **sans chute**, et le prouver par des chiffres.
1. `marche/banc.py` : banc de mesure sur sol plat et dans le couloir du plan fixe. Pour une liste de consignes
   (`vx` 0,2→0,8 m/s, `vy` ±0,3, `wz` ±1,0, combinaisons) : vitesse réellement obtenue (suivi de consigne), dérive
   latérale, chutes, contacts mur, temps pour tourner de 90° / 180°. Plusieurs graines, sortie JSON +
   tableau Markdown. C'est la référence avant toute amélioration.
2. `marche/suivi.py` : un meilleur suiveur que `follow()`, même signature + `vy` :
   tourner en marchant au lieu de s'arrêter, ralentir avant les virages et près des obstacles
   (`GridMap.clearance()`), pas latéraux pour se recentrer dans une porte. Vitesses max réglées **par le banc**,
   pas au jugé.
3. (si le temps le permet) comparer la politique 12 ddl et la marche GR00T-WholeBodyControl 29 ddl déjà utilisée par
   Mathis (`equilibre/policies_29h.py`, `poignee/mission_porte.py`, poids sous licence NVIDIA Open Model) sur le
   même banc. Ne pas copier les poids dans git.

Critère : sur les missions du plan fixe (graines 0–5) avec le nouveau suiveur, même nombre d'objets trouvés ou
plus, **0 chute**, contacts ≤ référence, durée ou distance pour la même couverture en baisse.

## Partie B — analyser les pièces de façon méthodique (`recon_g1/strategie.py`, nouveau)
But : visiter **pièce par pièce**, finir une pièce avant d'en sortir, et regarder chaque pièce depuis peu de points
bien choisis.
1. Brancher `rooms.segment_grid()` sur la `GridMap` **pendant la mission** (toutes les ~2 s) : pièce courante,
   portes candidates, pièces connues pas encore finies. Mesurer d'abord la segmentation sur les vraies cartes
   LiDAR (bruitées, partielles, mobilier) — l'évaluation actuelle n'utilise que des cartes parfaites.
2. Pièce « finie » = sol de la pièce vu par la caméra au-delà d'un seuil (p. ex. 90 %) ou plus de cible atteignable.
   Tant que la pièce courante n'est pas finie, on ne choisit des cibles que dedans.
3. Points de vue : pour la pièce courante, choisir peu de positions qui couvrent le plus de sol non vu (glouton
   « couverture maximale » sur des positions candidates, rayon caméra et murs pris en compte), puis un tour sur place.
   Pas un balayage cellule par cellule.
4. Ordre des pièces : à la sortie d'une pièce, aller à la porte de la pièce non finie la plus proche (distance sur
   le graphe), ou ordre type plus court circuit si toutes les pièces sont connues.
5. Option `--strategie {frontiere,pieces}` dans `mission.py` (défaut `frontiere` = comportement actuel). Le crochet
   dans `mission.py` doit rester petit (appel à `strategie.py`) ; prévenir Arlann avant de toucher `mission.py` /
   `explore.py` (PR #4 en cours sur ces fichiers).

Critère : tableau `frontiere` vs `pieces` sur plan fixe 0–5 et maisons 0–11 : trouvés, faux positifs, chutes,
contacts, durée, distance, couverture caméra, **nombre de retours dans une pièce déjà quittée**, temps pour voir
90 % des objets. Gagner en temps/distance à couverture égale, sans perdre d'objets.

## Livrables
- `talos2/nuit/NOTES_yurii.md` : ce qui a été fait, chiffres, commandes exactes, ce qui ne marche pas.
- Résultats dans `talos2/results/marche_banc/`, `talos2/results/recon_g1_pieces/`.
- Tests dans `talos2/tests/test_marche.py`, `test_strategie.py` (rapides, < 30 s).
- Commit + push sur `marche/yurii` au moins toutes les heures ; jamais `main`, jamais `--force`.

## Ne pas toucher
`perception.py`, `slam.py`, `lidar3d_sim.py`, `detection/*` (Arlann) ; `poignee/*`, `equilibre/*`,
`mujoco_g1/g1_policy.py`, `blender/*` (Mathis).
