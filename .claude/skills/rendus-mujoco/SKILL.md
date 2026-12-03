---
name: rendus-mujoco
description: Refaire ou créer des images « cinéma » des simulations MuJoCo TALOS (G1 dans une maison housegen habillée en zone de combat, points LiDAR, nuage 3D de fouille, carte tactique). À utiliser pour toute image de pitch, de one-pager ou de rapport tirée de la simulation.
---

# Rendus MuJoCo TALOS

Code : `talos2/talos2/presentation/` (doc complète : `README.md` du même dossier). Toujours lancer depuis `talos2/`.

## 1. Vérifier les prérequis
- `../unitree_rl_gym/resources/robots/g1_description/g1_12dof.xml` existe, sinon
  `git clone https://github.com/unitreerobotics/unitree_rl_gym.git` à la racine du dépôt.
- `assets/recon/textures/laminate_floor_02.jpg` existe, sinon `python -m talos2.recon_g1.fetch`.
- Pour `doll`, `nuage`, `carte_tactique`, `habillage --preuves` : `results/fouille/maison_2/maison_2/pieces.json`
  existe, sinon `python -m talos2.fouille --maison 2 --out results/fouille/maison_2` (mission longue : en arrière-plan).

## 2. Rendre
```bash
python -m talos2.presentation.plans --plans front,shoulder --ss 1     # aperçu (~20 s), --ss 2 pour la version finale
python -m talos2.presentation.plans --plans doll && python -m talos2.presentation.nuage
python -m talos2.presentation.carte_tactique                         # écrit aussi carte_tactique_chiffres.json
```
Sorties dans `results/presentation/` (ou `--out`). Regarder chaque image avant de la livrer.

## 3. Nouveau plan
Copier un bloc de `plans.py` : `b = C.combat_scene(graine, keep_clear=[(x, y, r)])`,
`d = C.walk_to(b, x, y, cap, secs, vx)` (pose par la vraie politique), `C.mood(b.model, warm_rooms=[...])`
(noms de pièces de `random_plan(graine).rooms`), `C.cam(lookat, distance, azimut, élévation)`,
`rgb, dep, pose = C.render(b, d, cam)`, superpositions `C.lidar_points` + `C.overlay_points` / `C.overlay_polyline`,
puis `C.save(C.grade(rgb, dep, ...), "nom.jpg")`.

## Règles
- Le robot, la maison et le LiDAR viennent de la simulation ; seuls éclairage, cadrage, étalonnage et décor sans
  collision sont ajoutés. Ne jamais déplacer le robot à la main pour « faire joli » sans le dire.
- Le scénario de la carte tactique est illustratif : l'écrire sur l'image et dans le texte qui l'accompagne.
- Chaque chiffre affiché cite sa commande et ses graines (maison housegen, `77 + graine` pour le décor).
- Ne pas commiter les images (`results/presentation/` est ignoré) ; vérifier avec `python -m pytest -q tests/test_presentation.py`.
