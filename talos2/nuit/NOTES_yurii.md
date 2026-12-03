# Yurii — mesures de marche et segmentation LiDAR

## Point d'integration « Fouille cette maison »

- `python -m talos2.recon_g1.pieces DOSSIER/seed_N` lit `grille.npz` et
  `detections.json` et produit `pieces.json` et `pieces.png`. Il utilise le
  repere et la resolution fournis, segmente avec la largeur calibree de 1,2 m
  et fusionne les fragments de moins de 2 m² avec un voisin adjacent. Les
  fragments isoles de moins de 2 m² ne sont pas comptes comme pieces ; leur
  surface et leur centre sont inscrits dans `fragments_isoles_non_comptes`.
  Cela peut omettre de petites pieces reelles : c'est signale dans le rapport.
  La largeur, la fusion et ce filtre sont des heuristiques.
- Les positions decident de l'attribution des objets ; le champ `piece` issu
  du plan n'est pas utilise. Un objet sur obstacle est rapproche d'un bord
  libre a 0,3 m au plus, sauf egalite ambiguë. Cette approximation ne garantit
  pas la visibilite a travers les obstacles. Les objets non attribues et sans
  image sont conserves. La trajectoire SLAM n'est jamais remplacee par la vraie.
- Le format fourni ne comporte ni nombre de scans par cellule ni masque libre
  vraie. Le filtrage par nombre de scans ne peut donc pas etre effectue ;
  `couverture_pct` est `null` si le masque optionnel `reference_libre` n'est
  pas fourni dans la grille. Une surface seule ne permet pas d'exclure les
  cellules vues hors maison. Une mesure de couverture du sol **connu** est indiquee.
  Elle ne doit pas etre interpretee comme couverture de toute la maison.
- `python ihm/generate.py DOSSIER/seed_N -o DOSSIER/rapport.html` produit les
  six sections, incorpore les images, relie le PLY disponible et indique les
  ressources manquantes. L'alerte d'un objet est « non renseignée » si absente.
- Faux dossier : `tests/data/fouille_exemple/seed_0/` ; tests des interfaces,
  affectation spatiale, absence de photo, grille invalide et pose SLAM.
  Sur les cartes LiDAR partielles du plan fixe deja enregistrees (120 s),
  4 regions pour la graine 0 et 7 pour la graine 1, pour 5 pieces de reference
  partiellement connues dans les deux cas. La fragmentation reste importante.
- Maison 0, pose SLAM, mission limitee a 120 s : 7 regions apres filtrage pour
  6 pieces dans le plan (2 petits fragments isoles non comptes), 1 objet non
  attribue et 0 chute. Ceci ne remplace pas une mission complete ni les essais
  sur les maisons 1 et 2. Commande :
  `python -m talos2.recon_g1.eval_lidar_rooms --houses --pose slam --seed 0 --tmax 120 --interval 120 --out DOSSIER`.
  La capture `carte_01.npz` a ete enveloppee en `grille.npz` avec
  `resolution=0.1`, `origine=[-1,-1]`, `pose="slam"` et les memes masques
  `free`, `occupied`, `seen`, puis traitee avec `pieces`.
- Producteur d'Arlann `daf43c9` teste dans un worktree separe :
  `python -m talos2.recon_g1.mission --houses --seeds 0 --pose slam --sorties-fouille --no-video --tmax 20 --out DOSSIER`
  puis `pieces DOSSIER/maison_0` et `ihm/generate.py` fonctionnent. Resultat :
  4 regions sur une carte tres partielle, 0 chute ; export conserve dans
  `results/recon_g1_pieces/export_arlann_court/`. Le nom reel du sous-dossier
  est `maison_0` et non `seed_0` avec `--houses`. La carte 3D, fournie par
  Mathis, manque encore et est indiquee comme telle. Le critere de nombre de
  pieces ±1 sur les maisons 0, 1, 2 et les missions completes reste a verifier.
- Verification : `python -m pytest -q` : 27 tests reussis. Une exception
  `pyreadline3` a ete affichee a la fermeture sous Windows apres la fin des
  tests, sans echec ni code de retour non nul.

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
