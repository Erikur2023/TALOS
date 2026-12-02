# Reconnaissance de batiment G1 + YOLOX : resume

Commande : `python -m talos2.recon_g1.mission --houses --seeds 0 1 2 3 4 5 6 7 8 9 10 11 --detector yolox_s`

| graine | plan | zones visitees | trouves / poses | faux positifs (classe, leurre, rien) | doublons | chutes | contacts | blocages | duree (s) | fin | sol vu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | maison 0 | 5 / 6 | 15 / 17 | 7 (7, 0, 0) | 4 | 0 | 2 | 0 | 225.3 | exploration terminee (plus de cible atteignable) | 91% |
| 1 | maison 1 | 10 / 11 | 27 / 33 | 18 (17, 1, 0) | 6 | 0 | 1 | 0 | 517.0 | exploration terminee (plus de cible atteignable) | 84% |
| 2 | maison 2 | 11 / 11 | 37 / 40 | 12 (11, 0, 1) | 9 | 0 | 0 | 0 | 685.0 | exploration terminee (plus de cible atteignable) | 93% |
| 3 | maison 3 | 11 / 11 | 33 / 34 | 9 (9, 0, 0) | 5 | 0 | 1 | 0 | 578.4 | exploration terminee (plus de cible atteignable) | 90% |
| 4 | maison 4 | 8 / 8 | 26 / 28 | 14 (13, 1, 0) | 7 | 0 | 3 | 1 | 392.7 | exploration terminee (plus de cible atteignable) | 91% |
| 5 | maison 5 | 11 / 11 | 27 / 28 | 12 (11, 1, 0) | 2 | 0 | 0 | 0 | 522.3 | exploration terminee (plus de cible atteignable) | 93% |
| 6 | maison 6 | 8 / 8 | 21 / 21 | 8 (6, 2, 0) | 8 | 0 | 1 | 0 | 412.0 | exploration terminee (plus de cible atteignable) | 95% |
| 7 | maison 7 | 8 / 8 | 26 / 27 | 13 (13, 0, 0) | 6 | 0 | 0 | 0 | 533.8 | exploration terminee (plus de cible atteignable) | 93% |
| 8 | maison 8 | 9 / 9 | 25 / 28 | 17 (14, 2, 1) | 5 | 0 | 1 | 0 | 626.7 | exploration terminee (plus de cible atteignable) | 92% |
| 9 | maison 9 | 6 / 6 | 15 / 17 | 6 (6, 0, 0) | 3 | 0 | 6 | 0 | 314.1 | exploration terminee (plus de cible atteignable) | 91% |
| 10 | maison 10 | 10 / 11 | 24 / 31 | 16 (13, 2, 1) | 4 | 0 | 0 | 0 | 433.0 | exploration terminee (plus de cible atteignable) | 89% |
| 11 | maison 11 | 10 / 10 | 25 / 26 | 8 (8, 0, 0) | 5 | 0 | 0 | 0 | 318.4 | exploration terminee (plus de cible atteignable) | 92% |

Total : 301 / 330 objets trouves (rappel 91%), 140 faux positifs (precision 68%), 0 chute(s).
