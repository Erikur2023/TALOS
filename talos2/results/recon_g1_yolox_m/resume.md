# Reconnaissance de batiment G1 + YOLOX : resume

Commande : `python -m talos2.recon_g1.mission --seeds 0 1 2 3 4 5 --detector yolox_m`

| graine | trouves / poses | faux positifs (classe, leurre, rien) | doublons | chutes | contacts | blocages | duree (s) | distance (m) | sol vu |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 19 / 21 | 10 (8, 2, 0) | 4 | 0 | 1 | 0 | 357.5 | 75.7 | 88% |
| 1 | 21 / 22 | 10 (8, 2, 0) | 4 | 0 | 1 | 1 | 384.0 | 79.0 | 90% |
| 2 | 20 / 21 | 15 (13, 2, 0) | 6 | 0 | 0 | 0 | 445.0 | 92.1 | 93% |
| 3 | 21 / 22 | 7 (5, 2, 0) | 4 | 0 | 0 | 1 | 360.1 | 75.4 | 89% |
| 4 | 21 / 22 | 10 (8, 2, 0) | 4 | 0 | 0 | 0 | 352.0 | 76.3 | 90% |
| 5 | 20 / 21 | 11 (9, 2, 0) | 4 | 0 | 0 | 0 | 397.5 | 82.5 | 89% |

Total : 122 / 129 objets trouves (rappel 95%), 63 faux positifs (precision 66%), 0 chute(s).
