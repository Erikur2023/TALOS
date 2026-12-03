# Brief Mathis — intégration de la démo finale

La poignée est faite (95/100 portes inédites, mission « sortir par la porte » sur `demo/nuit`). Le reste de l'équipe
ne refait pas la poignée. Ce qui manque maintenant, c'est **une seule démo qui enchaîne tout** et des PR propres.

Branche : `demo/nuit` (la tienne) ; branche d'intégration **`integration/demo`** créée depuis `demo/nuit` quand les
autres PR sont prêtes. Jamais `main`, jamais `--force`.

## 1. Mettre les branches au propre (court)
- PR `demo/nuit` → `main` (brouillon) avec NOTES_demo.md comme description. Elle contient déjà la copie
  `codex/yurii` : vérifier avec Yurii si son commit « Test Dex5 and filter close detections » doit y aller.
- PR #3 `g1-equilibre` : décider si `stable_stand=True` reste le défaut (la non-régression dit oui : 0 chute / 30).
  Yurii va mesurer la marche dans le paquet `talos2/marche/` sans toucher `g1_policy.py` : garder ce fichier stable.
- PR #6 (script d'évaluation de la poignée, Arlann) : la prendre ou la fermer.

## 2. Démo finale enchaînée
Scénario : entrée dans le bâtiment → reconnaissance pièce par pièce (cartes, objets, alertes) → porte fermée à
béquille → ouverture → passage → rapport final. Points d'entrée existants :
- reco : `python -m talos2.recon_g1.mission` (`--pose slam` sur `slam/nuit` pour ne pas utiliser la pose du
  simulateur) ;
- porte : `python -m talos2.poignee.mission_porte` (jambes GR00T-WBC 29 ddl) ;
- rapport : `ihm/generate.py` (Yurii, `codex/nuit`).
Difficulté connue : la reco tourne en 12 ddl (`motion.pt`), la porte en 29 ddl + main. Choisir et écrire dans les
notes : soit un passage de relais assumé et annoncé (deux segments filmés), soit tout en 29 ddl si la marche GR00T
tient les 30 missions de non-régression.

Critère : une commande qui produit la vidéo complète + le rapport, 0 chute, sur au moins 3 graines ; ce qui est
simulé (détection de la béquille aujourd'hui) **dit à l'écran**.

## 3. Ce qui arrive des autres (à brancher quand c'est prêt)
- Arlann : détecteur D-FINE (ONNX, Open Images, PR #5), puis **détecteur de poignée** (classes « Door handle » /
  « Door » d'Open Images) pour remplacer la détection simulée de `mission_porte.py`. Interface prévue : une fonction
  qui prend l'image caméra tête et rend les boîtes poignée/porte avec un score.
- Yurii : exploration pièce par pièce (`--strategie pieces`) et meilleur suiveur de chemin.

## 4. Présentation
Vidéo de démo (Blender ou MuJoCo), chiffres honnêtes (taux de réussite, chutes, limites), pitch. Copie sur
`\\100.92.119.114\talos_shared\nuit\demo\`.

## Ne pas toucher
`slam.py`, `lidar3d_sim.py`, `detection/*`, `perception.py` (Arlann) ; `talos2/marche/*`, `recon_g1/strategie.py`,
`rooms.py` (Yurii). `mission.py` / `explore.py` : modifiés par la PR #4, prévenir avant d'y toucher.
