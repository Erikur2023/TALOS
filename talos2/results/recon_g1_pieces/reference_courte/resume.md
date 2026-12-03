# Reconnaissance de batiment G1 + YOLOX : resume

Commande : `python -m talos2.recon_g1.mission --seeds 0 --detector yolox_s`

| graine | plan | zones visitees | trouves / poses | faux positifs (classe, leurre, rien) | doublons | chutes | contacts | blocages | duree (s) | fin | sol vu |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | plan fixe | 4 / 7 | 11 / 21 | 3 (3, 0, 0) | 1 | 0 | 1 | 0 | 120.1 | temps max | 68% |

Total : 11 / 21 objets trouves (rappel 52%), 3 faux positifs (precision 79%), 0 chute(s).
