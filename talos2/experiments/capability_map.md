# Carte de capacités du Go1 (politiques RL) — balayage MuJoCo CPU

Tout ce document est **[M] = mesuré en simulation MuJoCo CPU** (3 politiques, ~750 essais chacune, 125 cellules). Rien ici n'est mesuré sur robot réel.
Données brutes : `experiments/data/capability/<policy>.csv` (1 ligne = 1 essai : chute, temps de chute, vitesse, uprightness, couple moyen…).
Code : `experiments/capability_sweep.py` (balayage, reprenable) et `experiments/capability_report.py` (figures, tableaux, ajustement). Paramètres ajustés : `experiments/data/capability/hazard_params.json`.

## Protocole [M]
- Identique à `rl/eval_cpu.py:trial_go1` : Go1 + 3 kg (sauf cellules « charge »), lacet initial aléatoire ±0,1 rad, poussée latérale ±0,4 m/s à t = 5 s, 15 s par essai (14 s marches, 120 s endurance), **6 essais par cellule** (graine déterministe par cellule+essai ; 3 essais pour l'endurance).
- Plan incliné : pente le long du cap (+ = montée), devers = pente latérale. Frottement `mu` appliqué aux pieds ET au sol. « Boue » = sol mu 0,6 avec `solref` mou (0,06 ou 0,12 s) sur pieds+sol : c'est un sol qui s'enfonce élastiquement, **pas** un fluide visqueux avec succion.
- Marche : boîte de 3 m de long démarrant à x = 2 m (hauteur 3/4/5/6/10/15 cm). Dans la scène `feetonly` **seuls les pieds collisionnent** : le tronc traverse l'obstacle, le test ne mesure que le franchissement par les pieds.
- **Échec** = chute (tronc incliné de > 70° par rapport au plan, ou tronc à < 12 cm au-dessus du pied le plus bas) OU progression < 50 % de la consigne (robot bloqué / qui recule / qui ne tourne pas) OU glissade incontrôlée (> 1,8× la consigne, observée à ~5 m/s sur pente à faible adhérence sans chute) OU marche non franchie. « Chute seule » est aussi rapportée.
- Politiques : `go1_terrain_ua` (référence), `go1_terrain_ua_long`, `go1_terrain_ua_v4`. **v5a..v5e : pas de `policy.npz` au moment de l'exécution** (v5a n'a qu'un checkpoint) → non testées. Pour les ajouter : `python experiments/capability_sweep.py --policies go1_terrain_ua_v5a ... --workers 3` puis `python experiments/capability_report.py` (reprise incrémentale, ~8 min/politique).

## Résultats principaux [M]
1. **Le facteur dominant est le cône de frottement**, pas la pente seule : l'échec survient quand `tan(pente totale)/mu ≳ 0,8–0,9`, et il est quasi déterministe (0 % → 100 % en une case). Exemples : mu 0,2 → échec dès +10° (ou 10° de devers) ; mu 0,3 → échec à +15° et -15° (v4 : seulement +15°) et à 20° de devers ; mu 0,4 → échec à ±20° et à 20° de devers ; mu 0,8 → OK jusqu'à 20° (la référence est bloquée/recule à 25°, v4 passe à 25°). Les modes d'échec à faible mu sont des glissades (parfois à ~5 m/s) plus que des chutes.
2. **Sol plat à mu 0,1 : 0 échec** pour les trois politiques à vx 0,5 — le mu bas ne gêne qu'en combinaison avec pente/devers.
3. **Marche (pieds seuls)** : la hauteur franchissable à 100 % est **3 cm (référence), 5 cm (long), 4 cm (v4)** ; ≥ 6 cm : échec 100 % pour toutes (les pieds avant butent et le robot bascule). Les obstacles ≥ 6 cm doivent être des cases interdites pour le planificateur.
4. **Devers seul (mu 0,8) jusqu'à 20°, charge 0–6 kg, vx 0,2–0,8, wz 0–0,8, boue molle (mud 1/2) : 0 échec** pour les trois politiques (boue testée sur plat et ±5/±10°). Les consignes basses sont suivies avec perte : v_avant/consigne ≈ 0,71 / 0,62 / 0,59 à vx = 0,2 (réf./long/v4), ≈ 0,86 / 0,79 / 0,77 à 0,3, ≥ 0,9 à partir de 0,5 → éviter de commander < 0,3 m/s.
5. **Virage sur place (vx = 0)** : la référence ne tourne pas à wz = 0,2 ou 0,4 (rotation 0,06–0,07 rad/s, échec) mais tourne à 0,8 ; `long` tourne dès 0,2 ; v4 échoue à 0,2 seulement. Virage en marchant (vx ≥ 0,2) : OK partout, le yaw suit la consigne (0,17→0,79 rad/s pour wz 0,2→0,8).
6. **Endurance 120 s plat, vx 0,5, poussée de ±0,4 m/s toutes les 30 s, 3 graines : 0 chute (0/3) pour les 3 politiques** (vitesse 0,47 / 0,45 / 0,34 m/s le long du cap). Attention : v4 dérive latéralement d'environ 0,26 m/s en marche longue (crabe) : sa vitesse utile le long du cap est 0,34 m/s, le planificateur doit corriger en boucle fermée.
7. **Coût énergétique (proxy : couple articulaire moyen |tau|, N·m) [M]** : ≈ 3,4 à plat (référence), environ +0,035 par degré de montée (3,5 → 4,1 de 5° à 20°), 2,85 / 3,39 / 3,99 pour 0 / 3 / 6 kg. Descente : légèrement moins que le plat.
8. Cas combiné : pente +10° + devers 10° à mu 0,4 (gradient ≈ 14°, r ≈ 0,62) → échec 100 % (réf.), 50 % (long), 17 % (v4) ; en descente (−10° + devers 10°) 0 %. La marge dans la zone limite : v4 > long > référence.

## Figures
Par politique : profils 1D (`<policy>_1d.png`) et cartes 2D de % d'échec (`<policy>_2d.png` : pente×devers, pente×mu, pente×vx, vx×wz, pente×boue, devers×mu ; **cases blanches / « · » = NON testées**).
- `data/capability/go1_terrain_ua_1d.png`, `go1_terrain_ua_2d.png`
- `data/capability/go1_terrain_ua_long_1d.png`, `go1_terrain_ua_long_2d.png`
- `data/capability/go1_terrain_ua_v4_1d.png`, `go1_terrain_ua_v4_2d.png`

## Enveloppe sûre par politique (taux d'échec < 10 % sur 6 essais) [M]
Les enveloppes 1D ci-dessous sont calculées **autour du nominal (mu 0,8, autres axes nominaux)** : elles sont donc optimistes et ne voient pas le couplage pente×mu. Utiliser les tableaux « limites de pente selon mu » et la règle `r` de la section suivante. « borne de grille » = aucune valeur testée au-delà. Avec 6 essais par cellule, « 0 % d'échec » ne prouve pas un risque < 10 % (6 essais sans échec donnent encore une borne haute à 95 % d'environ 39 %) : c'est une observation, pas une garantie.

### go1_terrain_ua  (753 essais, 125 cellules)

| variable (autres au nominal) | enveloppe sûre (échec<10 %) | 1ère valeur testée hors enveloppe | chute seule<10 % |
|---|---|---|---|
| slope | -25 … 20 | borne de grille / 25 | -25 … 25 |
| cross | 0 … 20 | borne de grille / borne de grille | 0 … 20 |
| vx | 0.2 … 0.8 | borne de grille / borne de grille | 0.2 … 0.8 |
| wz | 0 … 0.8 | borne de grille / borne de grille | 0 … 0.8 |
| mu | 0.1 … 1 | borne de grille / borne de grille | 0.1 … 1 |
| step_h | 0 … 0.03 | borne de grille / 0.04 | 0 … 0.03 |
| payload | 0 … 6 | borne de grille / borne de grille | 0 … 6 |

Limites de pente selon mu (sol dur, vx .5, devers 0) ; '·' = non testé ; case = taux d'échec % :

| mu | -25° | -20° | -15° | -10° | -5° | +5° | +10° | +15° | +20° | +25° |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | · | · | · | · | 0 | 100 | · | · | · | · |
| 0.2 | · | · | 100 | 33 | 0 | 0 | 100 | 100 | · | · |
| 0.3 | · | · | 100 | 0 | 0 | 0 | 0 | 100 | · | · |
| 0.4 | 100 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 100 |
| 0.6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 33 | 100 |
| 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 |

Devers x mu (pente 0), taux d'échec % :

| mu | 5° | 10° | 15° | 20° |
|---|---|---|---|---|
| 0.2 | · | 100 | · | 100 |
| 0.3 | · | 0 | · | 100 |
| 0.4 | · | 0 | · | 100 |
| 0.6 | · | 0 | · | 0 |
| 0.8 | 0 | 0 | 0 | 0 |

Endurance 120 s à vx 0,5 sur plat (3 graines, poussée latérale toutes les 30 s) : chutes 0/3 ; vitesse moyenne 0.47 m/s ; premier t de chute aucune.

### go1_terrain_ua_long  (753 essais, 125 cellules)

| variable (autres au nominal) | enveloppe sûre (échec<10 %) | 1ère valeur testée hors enveloppe | chute seule<10 % |
|---|---|---|---|
| slope | -25 … 20 | borne de grille / 25 | -25 … 25 |
| cross | 0 … 20 | borne de grille / borne de grille | 0 … 20 |
| vx | 0.2 … 0.8 | borne de grille / borne de grille | 0.2 … 0.8 |
| wz | 0 … 0.8 | borne de grille / borne de grille | 0 … 0.8 |
| mu | 0.1 … 1 | borne de grille / borne de grille | 0.1 … 1 |
| step_h | 0 … 0.05 | borne de grille / 0.06 | 0 … 0.05 |
| payload | 0 … 6 | borne de grille / borne de grille | 0 … 6 |

Limites de pente selon mu (sol dur, vx .5, devers 0) ; '·' = non testé ; case = taux d'échec % :

| mu | -25° | -20° | -15° | -10° | -5° | +5° | +10° | +15° | +20° | +25° |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | · | · | · | · | 17 | 100 | · | · | · | · |
| 0.2 | · | · | 100 | 0 | 0 | 0 | 100 | 100 | · | · |
| 0.3 | · | · | 17 | 0 | 0 | 0 | 0 | 100 | · | · |
| 0.4 | 100 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 100 |
| 0.6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 |
| 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 50 |

Devers x mu (pente 0), taux d'échec % :

| mu | 5° | 10° | 15° | 20° |
|---|---|---|---|---|
| 0.2 | · | 100 | · | 100 |
| 0.3 | · | 0 | · | 100 |
| 0.4 | · | 0 | · | 100 |
| 0.6 | · | 0 | · | 0 |
| 0.8 | 0 | 0 | 0 | 0 |

Endurance 120 s à vx 0,5 sur plat (3 graines, poussée latérale toutes les 30 s) : chutes 0/3 ; vitesse moyenne 0.45 m/s ; premier t de chute aucune.

### go1_terrain_ua_v4  (753 essais, 125 cellules)

| variable (autres au nominal) | enveloppe sûre (échec<10 %) | 1ère valeur testée hors enveloppe | chute seule<10 % |
|---|---|---|---|
| slope | -25 … 25 | borne de grille / borne de grille | -25 … 25 |
| cross | 0 … 20 | borne de grille / borne de grille | 0 … 20 |
| vx | 0.2 … 0.8 | borne de grille / borne de grille | 0.2 … 0.8 |
| wz | 0 … 0.8 | borne de grille / borne de grille | 0 … 0.8 |
| mu | 0.1 … 1 | borne de grille / borne de grille | 0.1 … 1 |
| step_h | 0 … 0.04 | borne de grille / 0.05 | 0 … 0.04 |
| payload | 0 … 6 | borne de grille / borne de grille | 0 … 6 |

Limites de pente selon mu (sol dur, vx .5, devers 0) ; '·' = non testé ; case = taux d'échec % :

| mu | -25° | -20° | -15° | -10° | -5° | +5° | +10° | +15° | +20° | +25° |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | · | · | · | · | 0 | 100 | · | · | · | · |
| 0.2 | · | · | 100 | 0 | 0 | 0 | 100 | 100 | · | · |
| 0.3 | · | · | 0 | 0 | 0 | 0 | 0 | 100 | · | · |
| 0.4 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 100 |
| 0.6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 |
| 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Devers x mu (pente 0), taux d'échec % :

| mu | 5° | 10° | 15° | 20° |
|---|---|---|---|---|
| 0.2 | · | 100 | · | 100 |
| 0.3 | · | 0 | · | 100 |
| 0.4 | · | 0 | · | 100 |
| 0.6 | · | 0 | · | 0 |
| 0.8 | 0 | 0 | 0 | 0 |

Endurance 120 s à vx 0,5 sur plat (3 graines, poussée latérale toutes les 30 s) : chutes 0/3 ; vitesse moyenne 0.34 m/s ; premier t de chute aucune.


## Fonction de danger recommandée pour l'A* [M]
Variables : `s` pente le long du cap en degrés (+ = montée), `c` devers en degrés, `mu` adhérence estimée, `vx`, `wz` consignes.

```
tan_g  = sqrt(tan(s)^2 + tan(c)^2)           # gradient total du terrain sous le robot
r      = tan_g / mu                          # rapport pente / adhérence (cône de frottement)
up     = max(s, 0) / 10
lambda = sigmoid(b0 + b1*r + b2*up)          # P(échec en 15 s : chute, blocage ou glissade), modèle D
```
Paramètres ajustés (régression logistique L2, essais hors marches et hors endurance, 753 essais par politique ; AUC/Brier en validation croisée *leave-one-cell-out*) :

| politique | b0 | b1 | b2 | r50 = -b0/b1 | AUC (LOCO) | Brier (LOCO) | h50 marche (cm) | pente logistique marche (1/cm) |
|---|---|---|---|---|---|---|---|---|
| go1_terrain_ua | -5.64 | 6.74 | 0.70 | 0.84 | 0.89 | 0.050 | 4.2 | 7.6 |
| go1_terrain_ua_long | -11.84 | 13.50 | 1.42 | 0.88 | 0.99 | 0.024 | 5.5 | 11.2 |
| go1_terrain_ua_v4 | -7.09 | 7.58 | 0.72 | 0.94 | 0.92 | 0.035 | 4.8 | 7.6 |

- Lecture : r ≈ 0,84–0,94 donne 50 % d'échec. Taux empirique d'échec par plage de r (toutes cellules à vx>0, wz=0) : r ≤ 0,5 : 0 % ; 0,5–0,7 : 0–20 % (réf.) / 0–10 % (long) / 0–2 % (v4) ; 0,7–0,8 : 50 % ; 0,8–0,9 : 76 / 62 / 57 % ; > 0,9 : 80–100 %. **Règle simple de planification : interdire r > 0,6** (marge de sécurité pour les trois politiques), pénaliser fortement entre 0,45 et 0,6.
- Le terme `up` capture l'échec de montée raide à haute adhérence de la référence (bloquée à 25° avec mu 0,8, r = 0,58) ; il vaut 0 en descente.
- Marche / obstacle de hauteur h (cm) : `lambda_step = sigmoid(k*(h - h50))` avec h50 et k du tableau ; en pratique **bloquer h ≥ 4 cm** (3 cm pour la référence).
- vx / wz : aucun effet mesurable sur la chute dans 0,2–0,8 / 0–0,8 en marche ; ce sont des pénalités de **faisabilité** : vitesse effective `v_eff ≈ 0,90·vx` pour vx ≥ 0,4 (0,92/0,89/0,91 selon la politique), `v_eff ≈ 0,6–0,7·vx` à vx 0,2 ; éviter vx < 0,3 ; pas de virage sur place avec wz < 0,5 pour la référence (wz ≥ 0,8, ou tourner en avançant avec vx ≥ 0,2).
- Les modèles A (additif sur up, dn, cx, vx, wz, low_mu, mud) et B (avec r) sont aussi dans `hazard_params.json` ; ils sur-ajustent (coefficients vx/wz dominés par la zone « virage sur place » de la référence) : **modèle D recommandé**.

Coût d'arête suggéré (`C_fall` est un choix de conception **non mesuré**, par exemple 600 s) :
```
rho   = -ln(1 - min(lambda, 0.99)) / 15          # taux de danger par seconde
t     = L / v_eff
cost  = t * (1 + C_fall * rho)                   # arête interdite si lambda > 0.3 ou obstacle >= 4 cm
```
Ce λ est un mur « doux » : dans les données les transitions sont brutales (0 → 100 % en une case), donc ne pas l'interpréter comme une probabilité calibrée aux faibles valeurs.

## Limites et cellules non testées
- **Non testé** : v5a..v5e (pas de `policy.npz`) ; marches descendantes / escaliers ; terrain rugueux ; vrai fluide ou sol à succion (la « boue » n'a eu aucun effet : elle est trop peu pénalisante dans ce modèle, ne pas en déduire que la boue réelle est sans danger) ; charge × faible mu ; charge 0/6 kg × pente seulement à ±15° et mu 0,8 ; mu ≤ 0,3 × pentes intermédiaires (grille clairsemée, voir tableaux) ; devers 5° et 15° × mu < 0,8 (cases « · ») ; vx hors 0,2–0,8 ; commandes latérales `vy` ; vx 0,8 × pente seulement à ±15°, mu 0,8 ; wz × pente seulement ±10° ; collision tronc/obstacle (pieds seuls) ; bruit capteurs/latence ; poussée unique de 0,4 m/s (pas de poussées plus fortes) ; endurance seulement sur plat à mu 0,8 (pas sur pente ni à faible mu).
- Statistique : 6 essais par cellule, 3 pour l'endurance ; le bruit ne touche que le lacet initial et la poussée, les essais d'une même cellule sont donc très corrélés (taux 0 % ou 100 %, peu d'états intermédiaires). Les cellules à 17/33/50 % sont en bord de cône.
- Le frottement réel dépend du couple pied/sol et n'est pas connu du robot en ligne : le planificateur devra utiliser un mu estimé conservatif (par ex. 0,5 pour un sol non identifié) ; avec mu = 0,5, la règle r ≤ 0,6 autorise tan_g ≤ 0,3, soit ≈ 17° de gradient.
- Implication d'entraînement : les politiques n'ont de défaut net que sur (a) faible adhérence × pente, (b) marches ≥ 5–6 cm, (c) rotation lente sur place / vitesses < 0,3 m/s, (d) dérive latérale de v4 en marche longue. Le prochain entraînement devrait randomiser mu dans [0,2 ; 1,0] corrélé à la pente, ajouter des marches de 5–15 cm (levée de pied) et des commandes lentes.

## Reproduire
```
nice -n 10 python experiments/capability_sweep.py --policies go1_terrain_ua go1_terrain_ua_long go1_terrain_ua_v4 --workers 3
python experiments/capability_report.py
```
