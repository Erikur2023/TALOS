# Pourquoi les missions Go1 echouent : analyse de risque (chute / blocage)

Tous les chiffres sont des mesures [M] issues de `experiments/mission_logger.py` (journal ~5 Hz) et `experiments/hazard_analysis.py`
(tables completes : `experiments/data/hazard_tables.md`). Donnees : `experiments/data/missions/<politique>_<graine>.npz`, `experiments/data/summary.csv`.

## 1. Protocole [M]
- 3 politiques x graines 100-163 = 192 missions (191 exploitables : `go1_terrain_ua_v4_147` n'a que 4 echantillons), configuration du benchmark
  (robot go1, relief 1,0, recalage actif, phase de depot incluse), charge 3 kg. Journal sans toucher a run.py/quad.py : `QuadMission` est remplace
  par une sous-classe dont `advance()` enregistre l'etat, et un `nav_factory` conserve le Navigator.
- Mesures par echantillon : position/yaw/vitesse vraies, consigne (vx, wz), verticalite du tronc, pente le long du cap et transversale
  (grille du monde, cap vrai), boue, distance a l'arbre le plus proche (surface), glissement des pieds (vitesse horizontale des geoms en contact avec le
  sol), nombre de replans, recul, progres sur 15 s. La phase de depot (apres arrivee estimee) est exclue des taux.
- Cause d'arret : chute (verticalite < 0,5), blocage (< 1 m en 90 s, regle de run.py), timeout, arrivee. 9 missions "stuck" de run.py ont
  pourtant atteint le but (erreur 1-3,5 m) et ont bloque pendant le depot : classees `arrived_then_stuck_in_delivery`, comptees reussies.

## 2. Resultats globaux [M]
| politique | reussies | chutes | blocage (hors depot) | timeout | temps de chute median |
|---|---|---|---|---|---|
| go1_terrain_ua | 13/64 | 35 | 14 | 2 | 332 s |
| go1_terrain_ua_long | 25/64 | 23 | 12 | 3 | 760 s |
| go1_terrain_ua_v4 | 20/63 | 29 | 12 | 2 | 617 s |

Taux de chute : 2,8 /h et 2,1 /km (ua), 1,3 /h et 1,0 /km (long), 1,95 /h et 1,5 /km (v4) [M]. Sur les 87 chutes cumulees, le temps de chute
va de 105 s (10e percentile) a 1150 s (90e) : ce n'est pas un effet de "debut de mission", c'est un risque continu (~1,9 chute/h en moyenne).
Les chutes ne sont donc pas "60-90 s" typiques en general : la mediane est a 557 s [M].

## 3. Ce qui precede une chute [M] (toutes politiques, 45 h simulees, 59 km, 87 chutes)
1. **Les virages dominent.** |wz| commande >= 0,15 rad/s ne represente que ~20 % du temps mais contient 71 des 87 chutes (82 %).
   Taux : |wz|<0,05 : 0,34 /h ; 0,15-0,30 : 6,7 /h ; 0,30-0,50 : 14,9 /h ; >=0,50 : 6,9 /h. Rotation sur place (|wz|>=0,5, vx<0,1) : 11,6 % du temps, 32 chutes (6,1 /h) ;
   virage en marche (|wz|>=0,5, vx>=0,1) : 2,8 % du temps, 13 chutes (10,1 /h).
2. **La descente aggrave fortement, surtout combinee au virage.** Pente le long du cap < -0,10 (descente) x |wz|>=0,4 : 25,6 chutes/h (31 chutes en 4363 s) ;
   descente x |wz| 0,15-0,4 : 16,7 /h ; descente en ligne droite (|wz|<0,15) : 0,59 /h, quasi plat droit 0,30 /h, montee droite 0,45 /h.
   Par pente seule : < -0,30 : 6,7 /h (1,06 chute/100 m) ; -0,30..-0,20 : 3,2 /h ; -0,20..-0,10 : 2,4 /h ; plat : 1,3 /h ; montee 0,05-0,3 : 0,2-1,8 /h.
   Dans les 5 s avant la chute : descente moyenne < -0,1 pour 50 des 87 chutes ; virage >=0,4 pour 61 ; l'un ou l'autre pour 78 ; les deux pour 33 [M].
3. **Pente transversale** : monotone. |cross|<0,15 : ~1,0-1,4 /h ; 0,15-0,20 : 3,1 /h ; 0,20-0,30 : 4,0 /h ; >0,30 : 8,5 /h (0,71 chute/100 m).
4. **Boue : effet faible** : 2,2 /h en boue vs 1,9 /h hors boue (12 vs 75 chutes), bien inferieur a l'effet pente/virage. Le glissement de pieds n'est pas discriminant (coef. Poisson ~ 0).
5. **Vitesse** : la vitesse vraie et vx commande sont confondues avec le virage (vx bas = rotation sur place). Les rates par vx (vx 0,5-0,7 : 0,55 /h, 0,03 chute/100 m) ne
   signifient pas qu'aller vite est sur ; c'est la marche droite stationnaire qui est sure. Les chutes a vitesse vraie > 0,6 m/s (11, 7 /h) sont des descentes.
6. **Arbres** : pas d'effet net sur les chutes (1,2-2,5 /h pour toutes les classes ; le tronc ne collisionne pas, scene "feetonly").
- Dans les 10 s avant chute (moyennes vs reste) : pente cap -0,087 vs -0,008 ; |wz| 0,25 vs 0,13 ; vitesse 0,14 vs 0,34 m/s ; verticalite 0,958 vs 0,992 [M].

### Modeles [M]
- Poisson (taux/s, variables standardisees, L2) : rapport de taux par +1 e.t. : |wz| x3,0 ; vitesse vraie x4,2 (a conditionner : conditionnel au reste) ; |cross| x1,62 ;
  descente x1,56 ; vx x0,39 ; boue x1,16 (n.s.) ; glissement x1,07 (n.s.).
- Logistique "chute dans les 5 s" (echantillons correles, e.s. optimistes) : AUC en echantillon 0,81 ; validation croisee par mission (2 plis) 0,79. AUC univariees : descente 0,65, |wz| 0,63, |cross| 0,62,
  boue 0,47, glissement 0,58. Par politique : AUC CV 0,76 (ua), 0,73 (long).
- Limite : variables fortement colineaires (vx, vitesse vraie, wz). A ne pas lire comme causal (le Navigator choisit lui-meme wz selon la situation).

## 4. Blocages [M]
- 29,5 % du temps analyse a un progres < 1,5 m vers le but sur 15 s (hors recul) ; 1324 episodes >= 5 s (duree mediane 15 s) ; 3,35 recoveries et 42 replans en moyenne par mission.
- La part de temps bloque augmente avec : la pente montante (plat 23 % ; 0,10-0,20 : 34 % ; 0,20-0,30 : 40 % ; > 0,30 : 59 %), la pente transversale (<0,1 : 24 % ; >0,2 : 44 %)
  et surtout la proximite des arbres (<1 m : 66 % ; 1-2 m : 44 % ; 2-4 m : 28 % ; >4 m : 19 %). La boue n'augmente pas le blocage (26-30 %).
- Lecture : blocages = pentes montantes raides (> 0,2) + poches d'arbres (replanifications, reculs) ; chutes = descentes + virages. Ce sont deux modes distincts.
- Les 9 "stuck" de run.py avec but atteint sont des blocages de la phase depot.

## 5. Recommandation : carte de capacite
Construire une carte de cout a partir de ces taux [M] plutot que un seuil unique de pente :
1. **Cout par action et non par cellule** : le risque est fonction de (pente le long du cap, |wz|). Representer le cout d'une arete comme
   `cout = L * h(pente_cap, pente_transv) + n_virages * h_turn(pente_cap)` avec h en chutes/100 m. Valeurs de depart (toutes politiques) : plat/montee modere droit
   ~0,05-0,10 /100 m ; descente 0,2-0,3 : 0,45 ; < -0,3 : ~1 ; |cross| 0,2-0,3 : 0,34 ; > 0,3 : 0,7.
2. **Penaliser le virage en descente / en pente** : interdire ou fortement penaliser les rotations (|wz| > 0,15) quand pente cap < -0,10 ou |cross| > 0,15 ;
   ceci seul cible 71/87 chutes. Lisser le chemin (rayon de courbure minimal), limiter le taux de braquage wz en pente, pas de pivot sur place en descente : tourner en terrain plat avant d'engager une pente.
3. **Orienter la traversee** : preferer descente droite ou montee droite a la traversee ; |cross| > 0,2 a eviter (x3-4 de risque) ; au-dela de 0,30 /h interdit.
4. **Les blocages sont un autre critere** : cout supplementaire pour montee > 0,2 (40-59 % de temps bloque), distance < 2 m d'un arbre (44-66 % bloque) ; reduire la replanification dans les poches (42 replans/mission en moyenne).
5. **Ne pas investir dans un modele de boue** : effet faible sur les chutes (2,2 vs 1,9 /h) ; garder un facteur modeste.
6. **Cote politique/recompense** : l'entrainement devrait ajouter des cas de virage en pente descendante (|wz| 0,3-0,8 sur pente -0,1 a -0,3) ; sur sol plat la politique est stable (0,3 /h en ligne droite).
7. Test de validation a faire : integrer h() dans le planificateur et verifier que le taux de chute/km baisse (reference : 2,1 / 1,0 / 1,5 chutes/km pour ua / long / v4).

## 6. Verifie / non verifie
- Verifie [M] : le logger tourne sur 192 missions (191 exploitables), cause d'arret coherente avec les `status` de run.py ; tables, regressions reproductibles par `python experiments/hazard_analysis.py`.
- Non verifie / limites : (a) taux de chute par seconde dominés par peu de missions longues (87 evenements ; les e.s. des cases a < 5 chutes sont larges) ; (b) pente/cap lus sur le cap vrai
  et la grille 1 m du monde (resolution 1 m pour un robot de 30 cm : pente locale reelle sous les pieds differente) ; (c) correlation et non causalite (le Navigator choisit wz selon la situation) ;
  (d) "blocage" mesure par un proxy de 15 s, different du detecteur de run.py (90 s) ; (e) glissement de pieds = vitesse des geoms de contact, proxy brut ; (f) aucune intervention n'a ete testee : la recommandation
  n'est pas validee en simulation ; (g) une mission (v4_147) non exploitable ; (h) les benchs CPU et l'entrainement concurrents n'affectent pas la simulation (deterministe par graine), mais n'ont pas ete re-verifies par un 2e passage identique.
