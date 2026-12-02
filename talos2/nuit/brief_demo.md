# Brief : démo MuJoCo réduite et rendu de présentation (Claude, PC 1, branche `demo/nuit`)

## Objectif de la nuit
1. **Démo MuJoCo réduite** (`recon_g1/demo_mission.py`) : le G1 marche, passe une porte légère qu'il pousse avec le corps
   (charnière articulée, amortissement, aucun bras), repère une réplique d'arme posée dans une pièce, s'arrête à
   distance et lève une alerte (image, position, pièce). Politique de marche Unitree inchangée, physique stricte.
   La réplique : modèle 3D sous licence vérifiée (Kenney Blaster Kit ou Quaternius Low Poly Guns, CC0) ; tant que le
   détecteur d'armes n'existe pas, la détection est simulée et ANNONCÉE comme telle, ou faite par YOLOX si une classe
   COCO convient. Vidéo en rendu présentation.
2. **Rendu présentation** : couloir moins sombre, plinthes, cadres de porte, caméra de démo.
3. **Rejeu photoréaliste** (`talos2/blender/`) : enregistrer une mission (poses des corps à chaque image), la rejouer
   dans Blender 5.3 (installé sur PC 1) avec les mêmes maillages, matériaux PBR et éclairage ; quelques plans fixes
   puis une courte vidéo.
4. **Présentation** : mettre à jour le pitch deck avec les chiffres vérifiés et les images de la nuit.

## Fichiers
À toi : `building.py`, `housegen.py`, `demo_render.py`, `demo_*.py`, `talos2/blender/`. Ne pas toucher `mission.py`,
`explore.py`, `perception.py`, `tracker.py`.
