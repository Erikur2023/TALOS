"""Ouverture de porte à béquille par le G1 29 ddl avec mains Dex3-1 (MuJoCo).

- scene.py      : porte articulée (béquille à ressort, pêne couplé, gâche, ferme-porte) + G1 29 ddl mains Dex3-1
- controle.py   : jambes et taille tenues par NVIDIA GR00T-WholeBodyControl (Balance/Walk), bras droit par
                  cinématique inverse + PD, doigts Dex3-1 en PD
- sequence.py   : séquence « en dur » paramétrée (approche, saisie, abaisser, pousser), un épisode -> métriques
- entrainement.py : optimisation des paramètres de la séquence (CEM) sur des portes tirées au hasard, 16 cœurs
- evaluation.py : taux de réussite sur des portes jamais vues + vidéo
"""
