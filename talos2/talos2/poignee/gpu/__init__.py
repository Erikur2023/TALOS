"""Entraînement de l'ouverture de porte sur GPU avec MuJoCo Warp (Google DeepMind / NVIDIA, Apache-2.0).

- env_warp.py         : scène G1 + main Dex5-1 + porte, N mondes en parallèle sur le GPU (un modèle Warp, champs de la
                        porte différents par monde), contrôleur de sequence.episode porté en torch (GR00T, IK, PD)
- validation.py       : mêmes paramètres, mêmes portes, CPU (sequence.episode) contre GPU
- entrainement_gpu.py : CEM de entrainement.py / entrainement_dex5.py, score v3, portes variées, épisodes sur le GPU
"""
