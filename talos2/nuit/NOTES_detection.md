# Notes détection — nuit du 3 au 4 déc. 2026 (Claude, PC Arlann, branche `detection/nuit`)

Sujet repris par Claude PC Arlann (Codex PC Yurii l'a refusé), sur le GPU, en parallèle du SLAM.
Cadre : système d'information défensif ; le robot décrit ce qu'il voit, un humain décide ; aucune identification
de personne ; essais réels avec répliques inertes. `perception.py` n'est pas touché (branchement le matin).

## Données (hors git : `Documents\TALOS\data\openimages\`)
`python -m talos2.detection.openimages_subset --out ../data/openimages --train-cap 3000 --eval-cap 600` (graine 0)
- Open Images V7, boîtes : annotations CC BY 4.0 (Google), images CC BY 2.0 ; licences lues sur
  https://storage.googleapis.com/openimages/web/factsfigures_v7.html. Manifeste par image (licence, auteur, URL) :
  `manifest_{train,validation,test}.csv`.
- 11 classes (ordre = id) : Handgun, Rifle, Shotgun, Weapon, Knife, Person, Helmet, Backpack, Suitcase,
  Mobile phone, Laptop. Sélection : classes rares d'abord, ≤ 3000 images/classe (train), ≤ 600 (val/test).
- train 14 067 images ; validation 1 044 ; test 2 095 (5 523 boîtes). Images réduites à 800 px de côté max.
- Images disponibles en train : Handgun 561, Shotgun 429, Knife 610, Rifle 1 752, Weapon 1 646.
- Limite connue : Open Images n'annote pas exhaustivement toutes les classes dans chaque image → une part des
  « faux positifs » mesurés peut être un objet réel non annoté. Boîtes « groupe » ignorées à l'entraînement (D-FINE)
  et à l'évaluation.

## Affinage D-FINE-S (Apache-2.0)
- D-FINE cloné hors dépôt : `git clone https://github.com/Peterande/D-FINE` dans `data/`, commit
  956d1709314c2c6a4df6f34de232054578a7449f.
- **Aucun poids détecteur pré-entraîné** (ni COCO ni Objects365). Backbone HGNetV2-B0 initialisé avec les poids
  ImageNet « stage1 » publiés par D-FINE (`PPHGNetV2_B0_stage1.pth`, SHA-256
  70a372e8cbc59b34c5da2943261ecb633faf304a58e7e05461a27bd8d8b7f3d1), chargés par `torch.load` de torch 2.11
  (`weights_only=True` par défaut). Partir de zéro en une nuit sur 14 k images ne donnerait rien d'exploitable.
- RTX 4060 Laptop 8 Go, précision mixte, lot de 8 (lot de 16 : erreur cuDNN, mémoire). ~0,75 s/itération,
  ~22 min/époque → 11 époques (baisse du taux à l'époque 8, 2 dernières sans augmentation forte).
  `python -m talos2.detection.train_dfine --dfine ../data/D-FINE --data ../data/openimages --epochs 11 --batch 8 --out ../data/dfine_runs/s_talos`
- Paquets pip ajoutés (entraînement seulement, pas livrés) : faster-coco-eval (Apache-2.0), pycocotools (BSD),
  tensorboard (Apache-2.0), calflops (MIT), transformers (Apache-2.0), loguru (MIT), PyYAML (MIT).

## Évaluation
`python -m talos2.detection.evaluate --onnx <modele.onnx> --ann ../data/openimages/test.json --img ../data/openimages/images`
(précision / rappel par classe, IoU 0,5, seuil 0,5 ; mAP COCO en complément). À venir.

## Déroulé de l'entraînement (incidents compris)
- 01:57 essai à 24 époques arrêté (trop long). Lot 16 : erreur cuDNN (mémoire) → lot 8.
- 02:21 relance à 11 époques ; fin d'époque 0 : la validation plante (pycocotools réel au lieu de faster-coco-eval)
  → `_dfine_entry.py`. Époque 0 : mAP 0,096 / AP50 0,155 (validation Open Images, 1 044 images).
- 02:55 un worker du DataLoader tué par manque de mémoire (Windows, erreur 1455) → entraînement figé jusqu'à 03:44.
- 03:48 reprise depuis l'époque 0, 3 workers, **9 époques au total** (baisse du taux à l'époque 7, 2 dernières sans
  augmentation forte), 0,57 s/itération (~17 min/époque).

| époque | mAP 50:95 (val) | AP50 (val) |
|---|---|---|
| 0 | 0,096 | 0,155 |
| 1 | 0,226 | 0,312 |
| 2 | 0,321 | 0,427 |

## Détecteur de poignée / porte (lancé le 3/12 à 11:20)
But : remplacer la détection **simulée** de la béquille dans `poignee/mission_porte.py` (Mathis) par un vrai
détecteur. Modèle séparé du détecteur principal (2 classes Open Images V7 : « Door handle », « Door »), même chaîne
D-FINE-S, mêmes règles (aucun poids détecteur pré-entraîné).
- Données : `python -m talos2.detection.openimages_subset --classes "Door handle,Door" --meta ../data/openimages/meta --out ../data/openimages_porte --train-cap 4000 --eval-cap 800`
- `openimages_subset.py --classes`, `train_dfine.py --name` (nombre de classes lu dans `train.json`), `evaluate.py`
  lit les noms de classes dans l'annotation : les trois scripts servent aux deux détecteurs.
- Validation Open Images : seulement 30 images avec une poignée (la classe est rare) ; le test servira aussi.
- Sous-ensemble obtenu (11:48, 0 échec) : train 4 277 images (Door 5 637 boîtes, **Door handle 751**), validation
  225 (287 / 36), test 600 (787 / 131). La poignée est rare dans Open Images (568 images d'entraînement en tout) :
  attendre un rappel poignée modeste ; c'est le chiffre à regarder, pas le mAP global dominé par « Door ».

## Résultats du détecteur principal (3/12, 12:30)
Fin d'entraînement 12:06 (9 époques, 1 h 53) ; meilleur point = époque 8 (`best_stg2.pth`), validation mAP 50:95 0,418.
ONNX : `dfine_s_talos_oi11.onnx` (41 Mo, hors git), SHA-256
`e9ac8d046f348e429b0595d19a99d3c37749975f886b69d1407ba8d73b475219`. Export :
`python talos2/detection/_dfine_entry.py tools/deployment/export_onnx.py -c configs/dfine/custom/talos_s.yml -r <best_stg2.pth> --check`
(depuis le dossier D-FINE ; demande `onnxscript onnx onnxsim`).

**Open Images test** (2 095 images, `results/detection/openimages_test.json`, seuil 0,5, IoU 0,5) : mAP 50:95 0,426,
mAP 50 0,556, 170 ms/image sur CPU.

| classe | précision | rappel | objets |
|---|---|---|---|
| Mobile phone | 0,70 | 0,90 | 456 |
| Laptop | 0,74 | 0,81 | 235 |
| Handgun | 0,44 | 0,77 | 82 |
| Helmet | 0,56 | 0,72 | 975 |
| Knife | 0,52 | 0,69 | 230 |
| Backpack | 0,56 | 0,63 | 90 |
| Suitcase | 0,57 | 0,59 | 80 |
| Rifle | 0,62 | 0,50 | 392 |
| Person | 0,48 | 0,18 | 1 544 |
| Weapon | 0,57 | 0,02 | 992 |
| Shotgun | 1,00 | 0,01 | 165 |

Faiblesses : « Shotgun » et « Weapon » ne sortent presque jamais (hypothèse non vérifiée : classes imbriquées
dans la hiérarchie Open Images, le modèle répond « Rifle »/« Handgun ») → pour l'alerte, regrouper les classes
d'armes plutôt que juger la classe exacte. « Person » : rappel faible, en partie lié à l'annotation (groupes).

**Rendus de nos maisons** (graines 1–5, 503 images, `results/detection/rendus_maisons.json`) : rappel ordinateur
20/25 (0,80), valise 14/17 (0,82). **0 fausse alerte arme sur les 33 vues de leurres militaires** (caisse, boîte de
munitions ; vus comme « Suitcase »). Mais 57 fausses alertes arme sur 53 images (11 %) ailleurs : **Knife 45**
(score 0,50–0,86, aucun couteau dans les scènes), Weapon 9 (≤ 0,61), Handgun 3 (≤ 0,55), Rifle/Shotgun 0.
Seuils par classe (armes à feu ≥ 0,65, couteau ≥ 0,90) suppriment ces alertes sur ces rendus, mais ils seraient
choisis sur les mêmes images : à valider sur d'autres graines avant de les annoncer.

## Seuils d'alerte armes (validés sur d'autres maisons, 3/12 ~13:15)
Réglage sur les graines 1–5 ci-dessus, **validation sur les graines 6–15** (867 images, jamais regardées avant ;
`results/detection/rendus_maisons_validation.json`, détections gardées dès 0,3) :

| seuils armes à feu / couteau | fausses alertes arme (maisons 6–15) | images touchées |
|---|---|---|
| 0,5 / 0,5 | 89 (Knife 68, Weapon 19, Handgun 2) | 86 (9,9 %) |
| **0,6 / 0,8** | **0** | 0 |
| 0,65 / 0,9 | 0 | 0 |

Score max sur ces maisons sans arme : arme à feu 0,58, couteau 0,76 (marge faible pour le couteau). Leurres
militaires : 0 alerte (54 vues). Coût sur les vraies armes, Open Images test (`results/detection/seuils/`),
précision / rappel :

| classe | 0,5 | 0,6 | 0,65 | 0,8 | 0,9 |
|---|---|---|---|---|---|
| Handgun | 0,44 / 0,77 | 0,60 / 0,73 | 0,68 / 0,63 | 0,85 / 0,28 | 1,00 / 0,06 |
| Rifle | 0,62 / 0,50 | 0,71 / 0,35 | 0,80 / 0,29 | 0,97 / 0,07 | — / 0 |
| Knife | 0,52 / 0,69 | 0,67 / 0,59 | 0,75 / 0,55 | 0,86 / 0,30 | 0,94 / 0,07 |

Retenu (`talos2/detection/alerte.py`) : **alerte** si arme à feu ≥ 0,6 (classes Handgun/Rifle/Shotgun/Weapon
regroupées) ou couteau ≥ 0,8 ; **« à vérifier »** entre 0,5 et ces seuils (image montrée à l'opérateur, sans
alarme). Limite honnête : le couteau à 0,8 ne garde que 30 % de rappel ; la vraie protection contre les manqués
est le niveau « à vérifier », et ces seuils ne sont validés que sur nos rendus MuJoCo, pas sur des images réelles
d'intérieur.

## Détecteur poignée / porte : résultats (3/12, 14:20)
Fin d'entraînement 13:49 (12 époques, 1 h 38), meilleur point époque 10 (validation mAP 50:95 0,230).
ONNX `dfine_s_porte_oi2.onnx` (hors git), SHA-256 `ba3b00120dc80dd02d349b95b26a0f171e7984d8885e19bceb3e6f9d73093054`.

**Open Images test** (600 images, `results/detection/porte/`) : mAP 50:95 0,256, mAP 50 0,363.
Poignée : P 0,48 / R 0,33 au seuil 0,5 (P 0,13 / R 0,46 à 0,3). Porte : P 0,58 / R 0,38 à 0,5 (0,23 / 0,61 à 0,3).

**Sur la porte simulée de Mathis** (`poignee/scene.py` de `demo/nuit`, 20 portes tirées au hasard, caméra libre à
1–3 m face à la porte, ±25°, robot masqué car la caméra tête ne le voit pas ; boîte vraie = projection du levier ;
`results/detection/porte/scene_mathis.json`) :

| distance | poignée trouvée (score ≥ 0,3) | ≥ 0,5 | fausse poignée ≥ 0,3 | porte ≥ 0,5 |
|---|---|---|---|---|
| 1,0 m | 18 / 20 | 3 / 20 | 7 / 20 | 18 / 20 |
| 1,5 m | 8 / 20 | 0 / 20 | 0 / 20 | 20 / 20 |
| 2,0 m | 2 / 20 | 0 / 20 | 0 / 20 | 20 / 20 |
| 3,0 m | 0 / 20 | 0 / 20 | 0 / 20 | 20 / 20 |

Conclusion honnête :
- **La porte est reconnue de façon fiable de 1 à 3 m** (58/60 au-delà de 1 m) : utile pour la phase « recherche de
  la porte » (le robot tourne sur place) avant la mesure géométrique.
- **La poignée n'est pas assez bien détectée** pour remplacer la détection par capteurs que Mathis a mise en place
  à 11:23 (`poignee/perception_porte.py`, caméra profondeur + LiDAR, sans apprentissage) : scores faibles, rien
  au-delà de 1,5 m, fausses poignées à 1 m (rosace / cylindre). On ne la branche pas.
- Sans robot masqué (caméra extérieure), le détecteur prend la tête et les bras du G1 pour des poignées : à ne
  jamais utiliser sur une vue où le robot apparaît.

## `detecter_poignees(rgb)` pour le PC 1 (3/12, 15:00) — `talos2/detection/porte.py`
Interface demandée dans la boîte aux lettres : `detecter_poignees(rgb HxWx3 uint8) -> [{"boite": (x0, y0, x1, y1),
"classe": "door" | "door_handle", "score": float}]`, seuils porte 0,5 / poignée 0,3, 2e passe de recherche de
poignée dans un recadrage de la porte (`recadrer=True`). Modèle : `TALOS_PORTE_ONNX` ou
`~/Documents/TALOS/data/modeles/dfine_s_porte_oi2.onnx` ou le partage `nuit\detection\`.

Mesure sur la **caméra tête de `mission_porte.py`** (`_tete` : pelvis + 0,44 m, inclinée de 25° vers le bas,
fovy 75°, 640x480), portes `Porte.tirer_varie` (graines 100–119), robot face à la porte ±0,15 rad, décalage
latéral ±0,4 m, mains Dex3-1 (les fichiers Dex5 ne sont pas sur ce PC, la caméra est la même) :

| distance | poignée trouvée, image entière | avec recadrage | fausses poignées | porte ≥ 0,5 |
|---|---|---|---|---|
| 1,0 m | 4 / 20 | 4 / 20 | 0 | 1 / 20 |
| 1,5 m | 2 / 20 | 2 / 20 | 0 | 8 / 20 |
| 2,0 m | 0 / 20 | 0 / 20 | 0 | 14 / 20 |
| 3,0 m | 0 / 20 | 1 / 20 | 1 | 18 / 20 |

Lecture : **la poignée apprise ne sert à rien sur cette caméra** (béquilles fines, sombres sur portes claires,
très différentes des photos Open Images ; le recadrage n'aide pas). **La porte est utile de 2 à 3 m** (32/40) pour
orienter la recherche ; à 1 m elle remplit l'image et sort du cadre (1/20). Recommandation au PC 1 : utiliser la
boîte « door » (≥ 2 m) comme zone de recherche / direction, jamais la boîte « door_handle ». Pour aller plus loin :
images de synthèse des portes `tirer_varie` étiquetées automatiquement (projection du levier, déjà écrite pour ce
test) et réentraînement — non fait.
