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
