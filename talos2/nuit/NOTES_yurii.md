# Yurii — mesures de marche et segmentation LiDAR

## Portee et reproductibilite

Branche `marche/yurii`, base `slam/nuit` fusionnee avec `codex/nuit`. Les
essais sont uniquement en simulation MuJoCo, avec gravite -9,81 m/s². La
politique 12 ddl n'a pas ete reentrainee. Le fichier Unitree a ete verifie
contre le blob `91a042aa76f6f3ec0f47b6b8839ba9ce2ca060c9` du depot officiel
au commit `276801e` ; le banc verifie son SHA-256 avant chargement :
`cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d`.
Le modele et les poids ne sont pas inclus dans git. PyTorch disponible en CPU.

Commandes depuis `talos2/` (avec les dependances de `requirements.txt`,
`kiss-icp==1.3.0`, les assets Poly Haven et `yolox_s` verifies installes) :

```powershell
python -m talos2.marche.banc --seeds 0 1 2 --duration 8 --scenes flat corridor --out results/marche_banc
python -m talos2.marche.optimisation --train-seed 0 --validation-seeds 1 2 --out results/marche_banc/optimisation.json
python -m talos2.recon_g1.mission --seeds 0 --tmax 120 --no-video --out results/recon_g1_pieces/reference_courte
python -m talos2.recon_g1.eval_lidar_rooms --seed 0 --tmax 120 --interval 30 --out results/recon_g1_pieces/lidar_seed_0
python -m talos2.recon_g1.eval_lidar_rooms --seed 1 --tmax 120 --interval 30 --out results/recon_g1_pieces/lidar_seed_1
python -m talos2.recon_g1.calibrage_rooms --train results/recon_g1_pieces/lidar_seed_0 --validation results/recon_g1_pieces/lidar_seed_1 --out results/recon_g1_pieces/calibrage.json
python -m pytest -q
```

Les fichiers `resume.md` generes par `mission` omettent certaines options de
la ligne de commande ; utiliser la commande ci-dessus pour reproduire ce run.
Le modele Unitree doit etre present a la racine du worktree. Pour ces essais,
les dependances supplementaires ont ete placees dans un repertoire local isole.

## Banc de marche

- 102 essais de 8 s, 17 consignes, 2 scenes et 3 graines : aucune chute. Le
  couloir contient les murs du plan fixe mais pas les meubles. Les graines 1
  et 2 ne changent que legerement la pose de depart : elles ne representent
  pas une population de terrains ni de robots.
- Sur 51 essais de couloir, 18 comportent des contacts, surtout avec des
  consignes laterales ou combinees. Les 579 debuts de contact releves peuvent
  inclure des intermittences du solveur : ce n'est pas un nombre de collisions
  independantes. Aucun reglage n'est declare sur pour la mission sur cette base.
- Exemple sur sol plat, graine 0 : `vx=0,8` commande donne `vx=0,715 m/s` en
  moyenne sur 8 s. Les donnees et les temps de rotation sont dans `banc.json`.

## Reglage experimental du suivi

Quatre variantes, reference comprise, sont comparees sur un trajet defini :
couloir, porte et arrivee dans le salon, sans meubles et avec pose vraie. La
selection est faite sur la graine 0 ; les graines 1 et 2 sont reservees a la
validation. Une chute ou un contact mur arrete l'essai et exclut le reglage.
La variante retenue (`vmax=0,55`, gain=1,8, puissance=1) termine en 9,4 s
contre 10,7 s pour la reference sur chacune des deux graines de validation,
sans chute ni contact detecte ; sa distance est plus longue (environ 4,35 m
contre 4,20 m). Il s'agit d'une recherche de parametres sur un seul trajet,
pas d'un entrainement de reseau neuronal ni d'une preuve de generalisation.
Le controleur de mission n'a pas ete change.

## Mission courte et segmentation sur cartes LiDAR

Mission de reference limitee a 120 s, plan fixe graine 0, YOLOX-S et pose vraie :
11 objets trouves sur 21, 3 faux positifs, 0 chute, 1 contact, 23,4 m,
couverture du sol libre connu 68,2 %. La mission s'arrete sur la limite de
temps ; ces chiffres ne sont pas ceux d'une mission terminee.

Le script `eval_lidar_rooms` observe la carte sans changer les decisions de la
mission. Aux temps 30/60/90/120 s, il trouve 8/8/8/7 regions pour 5 pieces de
reference ayant du sol libre connu. L'affectation optimale des cellules libres
connues aux pieces du plan donne respectivement 91,6/92,8/91,5/91,7 %. Ce taux
ne mesure ni les zones encore inconnues ni la detection semantique des portes ;
les identifiants de regions peuvent changer entre les cartes. Les images NPZ
enregistrent libre, occupe, vu et etiquettes pour inspection.

Un balayage hors ligne des largeurs 1,0/1,2/1,4/1,6/1,8 m choisit 1,2 m
sur la graine 0. Le score de selection est la moyenne de la fraction de
cellules correctement affectees moins 0,02 par region en trop ou manquante
(ASSUMPTION de ponderation). Sur les quatre cartes de la graine 1, le score
passe de 0,7906 a 0,8015 par rapport a 1,4 m. Cela ne supprime pas la
fragmentation : avec 1,2 m, 6/8/10/10 regions pour 5 pieces partiellement
connues. Aucun seuil n'a ete modifie par defaut. La graine 1 a aussi ete
limitee a 120 s : 8/22 objets, 5 faux positifs, 0 chute et 0 contact.

## Restant

- Evaluer le suivi experimental sur des trajets et maisons inedits, mobilier,
  capteurs et pose SLAM ; comparer les missions entieres sur graines 0–5 et
  maisons 0–11 avant toute integration. Le temps et les contacts doivent etre
  evalues a couverture et detections comparables.
- Concevoir et tester la strategie `pieces` sur les cartes partielles, avec
  identites de pieces stables et vues atteignables ; mesurer retours et temps
  pour 90 % des objets. La fragmentation observee est un risque pour ce travail.
- Coordonner avec Arlann avant toute modification de `mission.py` ou
  `explore.py`, comme le demande le brief. Aucun fichier partage n'a ete modifie.
- Aucun resultat ne valide le fonctionnement reel ou un niveau industriel.
