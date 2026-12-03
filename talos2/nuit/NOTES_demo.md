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
