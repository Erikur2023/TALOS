# Notes de nuit : démo MuJoCo réduite et rendu (Claude, PC 1, branche `demo/nuit`)

## 1. Démo réduite : porte poussée, réplique d'arme, alerte — FAIT
Commande : `python -m talos2.recon_g1.demo_mission` (plan fixe, graine 0, rendu présentation).
Résultat (`results/recon_g1_demo_mission/demo_mission.json`, run reproductible, identique sur 3 lancements) :
- aucune chute ; le G1 pousse avec le corps la porte du salon (battant articulé 8 kg, entrouvert de 20°) jusqu'à 77,9° ;
- à t = 10,8 s il repère la réplique de fusil au sol, s'arrête à 2,22 m et lève l'alerte P1 (salon, (3,0 ; 2,0)) ;
- **détection SIMULÉE** à partir de la vérité terrain (objet dans le champ, non masqué, < 5 m), annoncée à l'image ;
- donnée utile : sur cette réplique, YOLOX COCO répond « airplane » (0,70) → il faut le détecteur d'armes (branche
  `detection/nuit`).
- Trajet par points de passage fixes (pas d'exploration dans cette démo de 15 s).
Fichiers : `alerte.png` (vue suivie + caméra tête + bandeau), `alerte_camera_tete.png`, `demo_mission.json`,
`poses.npz` (poses de tous les corps à 25 images/s, pour le rejeu Blender). Vidéo (hors git) :
`\\100.92.119.114\talos_shared\nuit\demo\demo_presentation.mp4`.
Réplique : Quaternius, Ultimate Gun Pack (CC0), convertie par `python -m talos2.recon_g1.demo_assets`.

## Suite
- rendu présentation (couloir moins sombre, plinthes, cadres de porte) ;
- rejeu photoréaliste Blender à partir de `poses.npz` ;
- pitch deck.

## 2. Rejeu photoréaliste Blender — FAIT (images), vidéo en cours
- `python -m talos2.blender.export_scene` : exporte la scène de la démo (144 géométries, 106 maillages, 75 textures) et
  les poses des 371 images (`results/blender_demo/`, 68 Mo, hors git).
- `blender -b -P talos2/blender/render_blender.py -- --scene results/blender_demo --frames 60,170,300 --samples 64` :
  reconstruit la scène dans Blender 5.3, anime chaque corps avec les poses MuJoCo (aucun recalcul physique), lumières
  et caméra suiveuse, rendu Cycles sur CPU (le GPU est pris par l'entraînement d'Antigravity) : ~20 s par image à 64
  échantillons en 1280 × 720. Images : `results/blender_images/`. Corrections : couleurs sRGB → linéaire, puissance
  des lampes, faces coplanaires des murs (bandes noires).
- Séquence (une image sur deux, 32 échantillons) puis vidéo `demo_blender.mp4` : dossier partagé `nuit/demo/`.

## 02:05 : vidéo Blender et poignée
- `demo_blender.mp4` (Cycles CPU, 32 échantillons, 1280x720, 186 images à 12,5 i/s) dans `\...\talos_shared\nuit\demo\`.
- Poignée (`talos2/poignee/`) : entraînement CEM `python -m talos2.poignee.entrainement --gens 60 --pop 48 --portes 6 --procs 15`.
  Génération 4 : meilleur candidat 5/6 portes ouvertes (>= 30°), 0 chute dans toute la population ; 21 % de succès sur
  toute la population. Journal : `results/poignee/entrainement_log.txt`.

## Poignée : fin d'entraînement (CEM, 60 générations, 17 280 épisodes, 95 min)
- Entraînement : 100 % de réussite sur les portes d'entraînement, 0 chute dans toute la population.
- Évaluation sur 100 portes jamais vues (graines >= 10 000 000) : **95/100 ouvertes, 0 chute**
  (`results/poignee/evaluation_100.json`). Le repli « codé en dur » n'est pas nécessaire.
- Vidéos : `results/poignee/poignee_vue.mp4`, `poignee_gros_plan.mp4` (copiées dans `talos_shared\nuit\poignee\`).

## 3 déc. : poignée Dex5-1, mission complète, détection par capteurs — état honnête
- **Main Dex5-1** (fichier officiel Unitree, BSD-3) montée sur le G1, réentraînée (CEM). Portes variées (forme et
  frottement de béquille, écart béquille/porte, ressorts, couleurs) : 7 à 8/10 portes inédites ouvertes, 0 chute.
- **Porte fermée à clé** : détectée (vantail immobile 1,5 s malgré la poussée) et abandonnée : 5/5, 0 faux abandon
  sur 5 portes normales (béquille à droite).
- **Béquille à gauche, bras droit croisé** : test statique correct (`test_main.py`), mais en dynamique **0 %**. Piste
  abandonnée ; la main gauche reste à faire.
- **Détection de la béquille par les capteurs** (`perception_porte.py`) : caméra de profondeur de la tête + LiDAR,
  sans apprentissage, sans vérité terrain. Banc 20 portes à 1–3 m : 18/20 vues, côté juste 18/18, axe à 1,1 cm
  (médiane). La commande d'ouverture (`sequence.episode(percu=...)`) et la mission n'utilisent plus que cette détection.
- **Mission « sortir par la porte »** (`python -m talos2.poignee.mission_porte --graine 3 --video ...`) : recherche,
  détection (2,6 à 3,9 m, axe à ~1 cm), approche (placement ~1 cm), ouverture. **Limite** : porte ouverte à ~29° puis
  robot bloqué dans le passage ; à corriger (main libre qui tient le vantail).
- **GPU (MuJoCo Warp)** : portage fait (`poignee/gpu/`), 542 contre 193 épisodes/min, mais CPU et GPU divergent sur
  9 portes sur 20 : non utilisé.

## 3 déc., fin d'après-midi : SIMULATION COMPLÈTE (démo finale)
Commande : `python -m talos2.poignee.fusion --main dex5 --percu --graine 0 --out results/poignee/fusion_dex5_capteurs`
Un seul G1 29 ddl (jambes GR00T-WBC, main droite Dex5-1), un seul plan, logement de 2 pièces :
ronde du salon (carte LiDAR, YOLOX sur la caméra tête) -> porte fermée : béquille détectée par la caméra de
profondeur + LiDAR (aucune vérité terrain dans la commande), béquille abaissée, porte poussée main à plat, le corps
accompagne la porte -> passage -> ronde de la chambre -> rapport (carte, objets).

| graine (bruit capteurs) | fin | erreur axe béquille | porte max | chute | durée |
|---|---|---|---|---|---|
| 0 | mission terminée, dans la chambre | 0,9 cm | 100,3° | non | 78,5 s |
| 1 | mission terminée, dans la chambre | 0,8 cm | 100,5° | non | 75,8 s |
| 2 | mission terminée, dans la chambre | 0,9 cm | 100,3° | non | 77,9 s |

Ce qui reste donné ou simulé (à dire) : plan de la ronde (points de passage fixes, pas d'exploration autonome dans
cette démo), point d'approche à ~1,2 m devant la porte, pose du robot lue dans le simulateur (odométrie), main Dex5-1
absente du robot réel (démonstration en simulation). YOLOX COCO fait des fausses détections (« person », « frisbee »).
Secours : `--main dex3` (sans --percu), même scénario, porte à 48°, terminée sans chute.
Vidéos : `\100.92.119.114\talos_shared\nuit\demo\simulation_complete_*.mp4`.
