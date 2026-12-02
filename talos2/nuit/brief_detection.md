# Brief : détection armes, munitions, personnes (Codex, PC Yurii, branche `detection/nuit`)

## Pourquoi
Le détecteur actuel (YOLOX COCO) ne connaît aucune arme à feu, munition ni objet suspect : c'est ce qui donne au
système sa valeur opérationnelle (cahier des charges §8 et §9, exigences OBJ-01 à OBJ-08 et PER-01 à PER-07).

## Objectif de la nuit
1. **Données sous licence vérifiée** (hors git, dans `data/` ignoré ou le dossier partagé) : sous-ensemble d'Open Images
   V7 (annotations CC BY 4.0, images CC BY 2.0, https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
   pour Handgun, Rifle, Shotgun, Weapon, Knife, Person, Helmet, Backpack, Suitcase, Mobile phone, Laptop. Garder un
   manifeste (id d'image, licence, auteur) pour les crédits. Pas de Roboflow ni Kaggle sans licence lue et notée.
2. **Évaluation zéro-coup** : OWLv2 (Apache-2.0, `google/owlv2-base-patch16-ensemble`, poids en safetensors) sur une
   partie de validation d'Open Images et sur des images rendues de nos maisons (`python -m talos2.recon_g1.demo_render`
   ou les vidéos `results/`). Précision et rappel par classe, latence par image.
3. **Affinage** si le PC a un GPU NVIDIA : D-FINE-S ou DEIM-S (Apache-2.0, https://github.com/Peterande/D-FINE), sans
   les poids pré-entraînés sur Objects365 ; export ONNX ; sinon, rester sur l'évaluation et préparer le pipeline.
4. **Branchement** : nouveau backend optionnel dans `perception.py` (YOLOX reste le défaut), avec correspondance des
   classes vers les priorités P1 / P2 / P3 du cahier des charges. Personnes : « indéterminé » par défaut, catégorie
   « porteur d'arme » seulement par association arme-personne mesurée ; aucune reconnaissance faciale ni identification.

## Réussi si
- jeu de données téléchargé avec manifeste de licences ;
- tableau précision / rappel par classe (zéro-coup, et affiné si GPU), avec la commande et le découpage ;
- backend branché derrière une option, tests ajoutés, `python -m pytest -q` passe.

## Fichiers
À toi : `perception.py`, `tracker.py`, `fetch.py`, dossier `talos2/detection/`. Ne pas toucher `mission.py`,
`explore.py`, `building.py`. Interdit : Ultralytics, YOLO-World (GPL-3.0), SMPL-X, tout fichier pickle non vérifié.
Préparation du PC : comme `brief_slam.md` (cloner TALOS puis `unitree_rl_gym` à la racine, `pip install`, `fetch`, `pytest`).
