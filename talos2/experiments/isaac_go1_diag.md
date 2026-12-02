# Diagnostic : pourquoi la politique NVIDIA Isaac Lab Go1 (terrain accidenté) chute 16/16 sous MuJoCo

Date : 2026-11-28. CPU seul. Tout est reproductible avec `experiments/isaac_diag_run.py` (missions, facteurs `DIAG_*`),
`experiments/isaac_terrain_test.py` (hfield synthétique à 1 m), `experiments/lowspeed_flat.py` (sol plat), `experiments/scan_check.py`.
Journaux bruts : `experiments/out/*.json|txt`. Marqueur [M] = mesuré ici ; [H] = hypothèse non vérifiée.

## Verdict

**Cause identifiée en grande partie (cause immédiate) ; cause profonde restant non identifiée.**

1. **[M] Cause immédiate : la politique est instable pour une consigne de vitesse avant vx dans [0,15 ; 0,40[ m/s.** Sur sol
   plat, 25 s de marche : vx = 0,2 / 0,3 / 0,35 chute en 2 à 3 s (8/8 et toutes les variantes d'attente), vx = 0,4 chute ou non
   selon la durée de pose initiale, vx >= 0,42 ne chute pas, vx = 0,1 et vx = 0 tiennent (le robot reste quasi immobile).
   Or notre limiteur de vitesse en pente et nos ralentissements du Navigator envoient très souvent vx = 0,2-0,4 (les chutes de
   base ont `vc` = 0,24 / 0,35 / 0,38 / 0,40 au moment de tomber). Le robot s'affaisse (hauteur du tronc 0,27 -> 0,19 m), puis bascule.
   Ce n'est donc PAS (principalement) un problème de terrain : l'essai « plan incliné 0,2 m/m à 0,5 m/s » passe 8/8 ; l'ancien
   « marche bien sur pentes » était vrai parce que la consigne y était de 0,5 m/s.
2. **[M] Contributeur secondaire : `frictionloss` de Menagerie (0,3 Nm hanche/cuisse, 1,0 Nm mollet) en double compte** avec le
   réseau d'actionneurs (qui contient déjà le frottement). Le mettre à 0 : 12 -> 8 chutes sur 16 à 600 s (avec le plancher vx).
3. **[M] Aucun des réglages physiques testés (solveur, itérations, impratio, cône, pas de temps, frottement, solref) ne corrige
   le défaut bas régime** ; le terrain accidenté fin (bruit 0,2-0,3 m sur la maille de 1 m) cause quelques chutes en plus.
4. **[H]** Pourquoi la politique est instable à basse vitesse dans MuJoCo (alors qu'elle a été entraînée sur [-1 ; 1]) n'est pas
   établi. Pistes non testées : modèle Menagerie vs URDF Isaac (masses, inerties, hauteur de tronc par défaut), amortissement/
   raideur articulaire de l'USD, bruit d'observation d'entraînement, latence d'actionnement réelle d'Isaac (décimation 4, couples
   appliqués avec le réseau à chaque pas physique de 5 ms mais lectures du réseau historisées).

## Corrections (opt-in, défaut inchangé) dans `talos2/mujoco_g1/ext_policies.py`
- `TALOS_ISAAC_VMIN=0.5` : toute consigne vx dans ]0,05 ; vmin[ est relevée à vmin.
- `TALOS_ISAAC_NOFRICLOSS=1` : `dof_frictionloss` des 12 articulations = 0.

## Tableau de résultats

Protocole missions : graines 100-107 (8 essais), durée max 120 s sauf mention, Navigator + arrêt/replanification standard,
`run.run(robot="isaac_go1_rough", delivery=True)` ; « chutes » = statut `fall` ; le reste = timeout (tronqué par la durée max).
Un essai par graine (les trajectoires sont déterministes à graine fixe : pas de répétitions indépendantes).

### A. Missions, un facteur à la fois (8 graines, 120 s) [M]
| Condition | chutes/8 | t médian (s) | distance médiane (m) |
|---|---|---|---|
| base (réseau d'actionneurs, Newton 5 ms) | 6 | 60 | 27,6 |
| PD (Kp 25, Kd 0,5) au lieu du réseau | 5 | 44 | 24,0 |
| solveur CG | 6 | 64 | 29,3 |
| Newton 100 it / 50 ls | 6 | 60 | 27,6 (identique : déjà convergé) |
| pas physique 2 ms | 4 | 114 | 15,1 (4 timeouts de plus, mais lent : peu informatif) |
| impratio 10 | 6 | 63 | 28,4 |
| cône pyramidal | 6 | 60 | 27,6 (identique : c'est le défaut MuJoCo) |
| frottement pieds+sol 1,5 | 7 | 39 | 18,9 |
| frottement 0,5 | 6 | 60 | 27,6 (identique : MuJoCo prend le max avec le pied à 1,0, test non concluant) |
| plafond vx 0,3 | 8 | 3 | 0,7 (**chute immédiate**, confirme la plage instable) |
| plafond wz 0,2 | 6 | 47 | 20,8 |
| scan = valeur du plat (aveugle) | 7 | 54 | 21,8 |
| scan inversé de signe | 8 | 1 | 0,2 (la politique utilise bien le scan, signe correct) |
| arbres sans collision | 6 | 60 | 27,6 (identique : les arbres ne sont pas en cause) |
| filtre passe-bas action 0,5 | 6 | 57 | 26,8 |
| retard 1 pas de contrôle | 7 | 23 | 11,2 |
Non terminés (blocage du lanceur, interrompus) : plafond vx 0,2, wz = 0 forcé, solref 0,01.

Convention du scan vérifiée (`scan_check.py`) : 187 rayons, tous sur le hfield `terrain` (jamais le robot), valeur sur sol
plat -0,23, formule `z_tronc - z_sol - 0,5` bornée +-1 identique à Isaac Lab. Pas d'erreur de signe/plage trouvée.

### B. Terrain synthétique, hfield maille 1 m, 25 s, vx = 0,5 [M] (8 « essais » = 8 graines de bruit ; sans bruit ils sont identiques)
| Cas | chutes/8 |
|---|---|
| plat | 0/8 |
| montée 0,2 m/m (11°) | 0/8 |
| descente 0,2 | 0/8 |
| traversée 0,2 | 0/8 |
| montée 0,4 (22°) | 8/8 en 1,6 s (artefact de pose initiale sur forte pente, à ne pas interpréter) |
| bruit gaussien 0,1 m / maille | 0/8 |
| bruit 0,2 m | 1/8 |
| bruit 0,3 m | 3/8 |
| montée 0,2 + bruit 0,2 | 3/8 |
Pentes de la carte de mission (graine 100) : médiane 0,21 m/m, 90e centile 0,39 m/m (relief non atténué) : le terrain de
mission est plus raide que les pentes testées en général ; le relief lisse n'est pas en cause, mais 20 % > 0,39 m/m est rude.

### C. Sol plat, consigne vx seule (10 s, plusieurs durées de pose 25-75 pas) [M]
vx = 0,1 : tient ; 0,2 : chute à 3 s ; 0,3 : chute à 2-3 s ; 0,35 : chute 2-3 s ; 0,4 : chute (pose 25) / tient (pose >= 35) ;
0,42, 0,45, 0,5, 0,6, 0,8, 1,0 : tiennent. Rampe 0,6 -> 0,1 sur 30 s : chute à vx = 0,28.
Les variantes suivantes ne corrigent PAS vx = 0,3 / 0,2 : charge 0 kg, PD, frictionloss 0 (corrige seulement 0,4), armature 0,03,
amortissement 0,5, frottement 0,5 ou 1,5, filtre passe-bas 0,5, solveur CG ; pas 2 ms : retarde la chute (6-9 s) sans la supprimer.
Combinaisons : vx 0,45 avec wz <= -0,3 chute en 2 s ; rotation sur place (vx=0) tient 20 s pour |wz| <= 0,8 sauf un cas (vx 0, wz 0,5 : chute à 12 s).

### D. Missions 16 graines (100-115), le correctif plancher vx [M]
| Configuration | durée max | chutes | timeouts | t médian (s) | dist. médiane (m) | réussites |
|---|---|---|---|---|---|---|
| base | 600 s | 16 | 0 | 49 | 23,2 | 0 |
| TALOS_ISAAC_VMIN=0.5 | 600 s | 12 | 4 | 414 | 184,7 | 0 |
| VMIN 0,5 + plafond wz 0,3 | 600 s | 12 | 4 | 340 | 136,9 | 0 |
| VMIN 0,5 + frictionloss 0 | 600 s | 8 | 8 | 528 | 252,7 | 0 |
| VMIN 0,5 + NOFRICLOSS, mission complète | 1800 s | 11 | 0 (+1 bloqué) | 583 | 295,9 | **5/16** (4 arrivées + 1 `stuck` à portée du but) |
Le but est à ~347 m en ligne droite : à 0,5 m/s il faut >= 700 s, donc les essais à 600 s ne peuvent pas réussir.

Sur ces 16 missions complètes, 9 des 11 chutes restantes ont lieu avec une consigne de lacet wz = -0,5/-0,6 (rotation sur place
ou virage serré) ; 2 sont des chutes à t = 0 (pose initiale sur pente 0,43-0,49). Piste suivante (non testée) : asymétrie du
lacet négatif / rotation sur place, qui reste instable ; un plafond symétrique wz = 0,3 n'a PAS aidé (D, 3e ligne).
Référence : base 0/16 (ici et dans RECHERCHE §9) -> 5/16 avec les deux correctifs opt-in (même graines, mêmes réglages, mission complète 1800 s).

## Limites
- Les 8/16 graines partagent un terrain/Navigator déterministe : intervalles de confiance larges, aucune répétition indépendante.
- Les 2 chutes à t = 0 (graines 105, 114) sont probablement un artefact de pose initiale sur forte pente.
- Les chutes restantes se produisent surtout pendant les rotations sur place à wz = +-0,6 (vc = 0) ; non résolu.
- Beaucoup d'autres processus tournaient sur le CPU : les temps « mur » ne sont pas significatifs.
