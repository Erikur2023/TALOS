# Rendus de présentation (images du pitch)

Images du pitch TALOS refaites à partir des **vraies scènes MuJoCo** (maison `housegen`, G1 posé par la vraie politique
de marche, LiDAR simulé) et des **vraies sorties d'une fouille** (grille, nuage 3D, trajectoire SLAM, pièces, photos).
Seuls l'éclairage, le cadrage, l'étalonnage des couleurs et le décor de « zone de combat » (gravats, suie, ruines :
géométrie sans collision, groupe visuel) sont ajoutés pour la présentation. À réutiliser librement dans l'équipe.

Toutes les commandes se lancent depuis le dossier `talos2/` du dépôt. Sorties par défaut : `results/presentation/`
(ignoré par git ; images lourdes sur le dossier partagé).

## Prérequis

- `unitree_rl_gym` cloné à la racine du dépôt (modèle G1 et politique, voir le README principal).
- Mobilier et textures Poly Haven : `python -m talos2.recon_g1.fetch` (les textures photo du rendu « presentation »).
- Pour `plans --plans doll`, `nuage`, `carte_tactique` et `habillage --preuves` : une fouille de la maison 2.

```bash
python -m talos2.fouille --maison 2 --out results/fouille/maison_2
```
Cela écrit `results/fouille/maison_2/maison_2/` (grille.npz, nuage_3d.npz, trajectoire.npz, detections.json,
pieces.json, images/), le dossier lu par défaut (`--res` pour en prendre un autre).

## Commandes

| Script | Sortie | Ce que c'est |
|---|---|---|
| `python -m talos2.presentation.plans` | `front.jpg`, `shoulder.jpg`, `lidar.jpg`, `test_couloir.jpg`, `doll.jpg` | plans fixes dans la maison 2 habillée ; `doll` = maison en coupe + trajet réel du robot |
| `python -m talos2.presentation.nuage` | `nuage.jpg` | vrai nuage LiDAR 3D de la fouille + trajectoire SLAM, vu de la caméra de `doll` (lancer `plans --plans doll` avant) |
| `python -m talos2.presentation.carte_tactique` | `carte_tactique.png`, `carte_tactique_chiffres.json` | vraie grille + vraies pièces + **scénario illustratif placé à la main** ; itinéraire le moins exposé calculé |
| `python -m talos2.presentation.habillage --preuves A B C D` | `preuves.jpg` | planche 2x2 de photos prises par le robot (`RES/images`) |
| `python -m talos2.presentation.habillage --pov-poignee X.png` | `pov_poignee.jpg` | habillage « caméra tête » d'une image de la démo porte |

Options utiles : `plans --plans front,lidar --ss 1` (aperçu rapide, 1x ; `--ss 2` par défaut, ~1 min par plan),
`--out DOSSIER`, `--maison N` (les cadrages de `plans` sont réglés pour la maison 2), `carte_tactique --dry`
(chiffres seulement), `carte_tactique --scenario '{"arme": [x, y], "personne": [x, y], "blesse": [x, y], "porte": [x, y]}'`.

Pour un nouveau plan : `cine.combat_scene(graine, keep_clear=[(x, y, r)])` construit la scène, `cine.walk_to` pose le
robot avec la politique de marche, `cine.mood` règle l'éclairage, `cine.cam` + `cine.render` rendent couleur et
profondeur, `cine.lidar_points` / `overlay_points` / `overlay_polyline` ajoutent LiDAR et trajets, `cine.grade` étalonne.

## Chiffres et reproductibilité

- Carte tactique du pitch (scénario par défaut) : chemin le plus court 23,1 m dont 1,4 m en vue d'une menace,
  itinéraire recommandé 23,5 m dont 0,8 m (−43 %). Mesuré sur la fouille `--pose slam --sorties-fouille` de la maison 2
  (graine housegen 2). Le scénario (arme, personne, blessé, porte) est **inventé** et doit être présenté comme tel.
- Graines : maison `housegen` 2 ; décor de combat `77 + graine` ; bruit d'image `seed` de `grade` ; LiDAR `seed=3`.

## Crédits

Rien de nouveau à livrer : MuJoCo (Apache-2.0), NumPy, SciPy (BSD-3), OpenCV (Apache-2.0), Matplotlib (PSF),
Pillow (HPND), textures et mobilier Poly Haven (CC0, `assets/recon/CREDITS.md`), G1 et politique `unitree_rl_gym`
(BSD-3), tous déjà crédités dans le README principal. Police : Bahnschrift si elle est installée (police système
Windows, **non redistribuée**), sinon DejaVu Sans livrée avec Matplotlib ; `TALOS_FONT=chemin.ttf` pour en imposer une.
La vidéo et le GIF du pitch ont été montés avec FFmpeg (GPL, utilisé à part comme programme externe, non livré).
