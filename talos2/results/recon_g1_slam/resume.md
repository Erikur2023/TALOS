# Reconnaissance de batiment G1 + YOLOX : resume

Commande : `python -m talos2.recon_g1.mission --seeds 0 1 2 3 4 5 --detector yolox_s`

| graine | plan | zones visitees | trouves / poses | faux positifs (classe, leurre, rien) | doublons | chutes | contacts | blocages | duree (s) | fin | sol vu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | plan fixe | 7 / 7 | 17 / 21 | 14 (11, 2, 1) | 2 | 0 | 4 | 0 | 354.3 | exploration terminee (plus de cible atteignable) | 88% |
| 1 | plan fixe | 7 / 7 | 18 / 22 | 11 (8, 2, 1) | 5 | 0 | 0 | 0 | 402.3 | exploration terminee (plus de cible atteignable) | 90% |
| 2 | plan fixe | 7 / 7 | 17 / 21 | 9 (8, 0, 1) | 6 | 0 | 2 | 0 | 433.8 | exploration terminee (plus de cible atteignable) | 92% |
| 3 | plan fixe | 7 / 7 | 20 / 22 | 11 (7, 2, 2) | 3 | 0 | 0 | 0 | 412.2 | exploration terminee (plus de cible atteignable) | 90% |
| 4 | plan fixe | 7 / 7 | 19 / 22 | 8 (7, 0, 1) | 4 | 0 | 1 | 0 | 342.0 | exploration terminee (plus de cible atteignable) | 90% |
| 5 | plan fixe | 7 / 7 | 20 / 21 | 13 (9, 2, 2) | 4 | 0 | 2 | 0 | 419.3 | exploration terminee (plus de cible atteignable) | 89% |

Total : 111 / 129 objets trouves (rappel 86%), 66 faux positifs (precision 63%), 0 chute(s).
