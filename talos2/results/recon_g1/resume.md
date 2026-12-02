# Reconnaissance de batiment G1 + YOLOX : resume

Commande : `python -m talos2.recon_g1.mission --seeds 0 1 2 3 4 5 --detector yolox_s`

| graine | trouves / poses | faux positifs (classe, leurre, rien) | doublons | chutes | contacts | blocages | duree (s) | distance (m) | sol vu |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 16 / 21 | 10 (8, 2, 0) | 2 | 0 | 1 | 0 | 357.5 | 75.7 | 88% |
| 1 | 18 / 22 | 11 (8, 2, 1) | 4 | 0 | 1 | 1 | 384.0 | 79.0 | 90% |
| 2 | 17 / 21 | 13 (11, 1, 1) | 5 | 0 | 0 | 0 | 445.0 | 92.1 | 93% |
| 3 | 20 / 22 | 9 (6, 2, 1) | 2 | 0 | 0 | 1 | 360.1 | 75.4 | 89% |
| 4 | 19 / 22 | 6 (5, 0, 1) | 4 | 0 | 0 | 0 | 352.0 | 76.3 | 90% |
| 5 | 19 / 21 | 12 (8, 2, 2) | 4 | 0 | 0 | 0 | 397.5 | 82.5 | 89% |

Total : 109 / 129 objets trouves (rappel 84%), 61 faux positifs (precision 64%), 0 chute(s).
