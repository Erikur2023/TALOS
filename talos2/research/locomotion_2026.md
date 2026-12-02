# Locomotion 2026 : pistes nouvelles pour le Go1 TALOS (28/11/2026)

Complète `RECHERCHE.md` §3 et annexe B (non répété ici : épisodes longs, curriculum par succès, critique à carte de hauteurs,
`solref` boue, charge, Holosoma, mjlab rough). Légende : **[P]** chiffre publié ; **[C]** vérifié dans le code Playground
lu aujourd'hui (dépôt `google-deepmind/mujoco_playground`, dossier `rss2025/.../go1/`) ; **[E]** estimation de l'auteur.
Les coûts d'intégration (heures) sont des estimations pour notre pile (MJX/Brax PPO, WSL, RTX 5060 8 Go).
Limite honnête : plusieurs articles n'ont été lus qu'au niveau du résumé ou du HTML partiel ; la disponibilité du code est
indiquée « non trouvée » quand la page ne le mentionne pas, ce qui n'est pas la preuve qu'il n'existe pas.

## 1. Constat clé tiré du code Go1 de Playground [C]

Config par défaut de `Go1 Joystick` : `ctrl_dt=0.02`, `sim_dt=0.004`, `episode_length=1000`, `Kp=35`, `Kd=0.5`,
`action_scale=0.5`.

- **Poussées désactivées** : `pert_config.enable=False` (kicks 0–3 m/s prévus mais éteints).
- **Terminaison = robot retourné seulement** : `upvector_z < 0`.
- **Récompense d'orientation en repère monde** : `orientation = -5 · ||z_torse[:2]||²`.
  - Sur une pente de 15° la pénalité vaut ≈ 0,33 par pas, à 25° ≈ 0,9, contre 1,0 au maximum pour le suivi de vitesse.
  - Le robot est donc payé pour rester à plat sur un sol incliné. C'est une cause plausible des **blocages en pente**
    (hypothèse non testée) ; voir piste 1.
  - Même repère monde pour `lin_vel_z` (−0,5) et `ang_vel_xy` (−0,05).
- **Randomisation** (`randomize.py`) : frottement du sol U(0,4 ; 1,0) ; `frictionloss` ×U(0,9 ; 1,1) ; armature ×U(1,0 ; 1,05) ;
  décalage du centre de masse ±5 cm ; masses ×U(0,9 ; 1,1) ; torse +U(−1 ; 1) kg ; position initiale ±0,05 rad.
  **Absents** : Kp/Kd, latence, force du moteur, `solref`/`solimp`, frottement < 0,4.
- Le dépôt actuel (HEAD) porte `impl="warp"` par défaut ; notre version épinglée 0.0.5 peut différer (à vérifier dans `rl/`).

## 2. Tableau des 10 pistes, classées gain / coût

| # | Piste | Cible | Gain attendu | Coût [E] | Code / licence | Risque |
|---|---|---|---|---|---|---|
| 1 | Récompense d'orientation et de vitesse verticale **dans le repère de la pente** (normale du terrain) | pentes, blocages | élevé : lève une pénalité contraire à la montée | 3 h | idée dans PointWalker ; pas de code ; implémentation maison avec notre carte de hauteurs (annexe A) | faible |
| 2 | **Activer les poussées** (`pert_config`) + bruit de commande, retirées de la config par défaut | chutes à 60–90 s | moyen–élevé | 2 h | déjà dans Playground (Apache-2.0) | faible |
| 3 | **Élargir la randomisation** : frottement 0,1–1,2, Kp/Kd ±20 %, latence 0–2 pas, force moteur ±20 %, `frictionloss` | chutes, boue, glissant | moyen | 3 h | `randomize.py` à étendre | faible |
| 4 | **Récupération après chute** : détecter la chute en mission, enchaîner `Go1Getup`, rendre la main à la politique | 20 chutes sur 64 | élevé si le relevé marche | 6–8 h | Playground ; Getup transféré en réel [P] | moyen (annexe B : action relative, scène à collisions complètes) |
| 5 | **Constraints as Terminations (CaT)** : terminaison stochastique proportionnelle à la violation de contrainte | chutes, démarche brutale | moyen | 4–6 h | `github.com/gepetto/constraints-as-terminations` (licence non lue) | moyen |
| 6 | **Curriculum à rollback (HORIZON)** : élargir un axe à la fois, seulement si la politique reste récupérable | robustesse globale | moyen | 8–10 h | code non trouvé ; recette chiffrée dans le texte | moyen |
| 7 | **Boue molle sans entraînement depuis zéro** : partir de la politique rigide, sol mou introduit en curriculum | boue | moyen | 3–4 h | méthode de 2606.10273 (RaiSim, pas de code) | moyen |
| 8 | **Check-list sim-to-sim** (Kp, filtre d'action, ordre, `dt×decimation`, armature) | politiques tierces | faible pour nous, utile si on réessaie Isaac/Holosoma | 3 h | docs Isaac Lab ; dépôt de l'étude ANYmal (non lu) | faible |
| 9 | **Backend MuJoCo Warp** dans Playground (`--impl=warp`) pour plus de pas par heure | tout (plus de pas) | indirect, 1,5–2× [P] sur manipulation | 4–6 h | Apache-2.0 ; bêta | **élevé** : NaN sur heightfield, Blackwell |
| 10 | **Acteur aveugle + critique à descripteurs de terrain** (déjà planifié ; ajouter normale locale et pente) | pentes | moyen | 3 h en plus de l'annexe A | idée 2402.06143, 2607.07830 | faible |

Pistes écartées pour 48 h : migration mjlab (poids absents, tâche Go1 rough non vérifiée dans le README, risque Blackwell,
≥ 12 h), FastSAC/FastTD3 pour le Go1 (≥ 8 h, gain non démontré sur nos missions), politiques spécialisées par terrain
(+16 % [P], ≥ 10 h).

## 3. Fiches

### 1. Orientation dans le repère de la pente
- **Constat** : voir §1, `_cost_orientation(torso_zaxis) = sum(z[:2]²)` [C].
- **Source** : PointWalker (arXiv 2610.15548) ajuste un plan par moindres carrés aux hauteurs autour du corps et pénalise
  l'écart entre la gravité projetée et la normale du plan, poids −1,0, une seule récompense pour toutes les terrains.
  Curriculum de pente tan θ de 0,2 à 0,65 (11° à 33°) [P]. Résultats [P] : pente 96,3 % (plein), 97,2 % (carte de
  hauteurs), **84,1 % aveugle** ; moyenne 7 terrains 90,1 % contre 44,1 % aveugle.
- **Intégration** : calculer la normale par gradient bilinéaire de `hfield_data` au point du torse (annexe A de
  RECHERCHE), remplacer `z_torse[:2]` par le résidu `z_torse − n`, de même pour `lin_vel_z` (vitesse le long de la pente) et
  `ang_vel_xy`. Garder la normale comme entrée du critique (piste 10). Prévoir pente jusqu'à 25–30° dans le curriculum.
- **Test rapide** : évaluer l'ancien et le nouveau réseau sur des rampes de 10/15/20° (comme le test Holosoma) avant
  d'entraîner longtemps.
- **Gain** : élevé mais **non démontré chez nous** ; **coût** 3 h.

### 2. Poussées et perturbations
- Playground fournit `pert_config` (kick de vitesse 0–3 m/s, durée 0,05–0,2 s, attente 1–3 s), éteint par défaut [C].
- PA-LOCO (arXiv 2407.04224, Go1) entraîne avec forces horizontales ±60 N, verticale ±10 N, bruit ±2 N, couple externe
  2,5 rad/s toutes les 15 s ; temps de récupération après impact de 2,2 kg : 1,06 s (base) → 0,45 s ; à 4,6 kg : 1,98 s →
  0,75 s [P]. Code non trouvé.
- HORIZON (arXiv 2606.05143) : vitesse de poussée de base ±0,5 m/s, limite de curriculum ±5 m/s ; force externe jusqu'à
  ±1 N·u, décalage du centre de masse jusqu'à ±0,3 [P].
- **Pourquoi pour nous** : les chutes de la politique prolongée sont un aléa par mètre (médiane 140 m). Ce sont des
  événements rares que seules des perturbations et un terrain varié exposent à l'entraînement.
- **Recette** : activer `pert_config`, kicks 0–2 m/s au départ, monter à 3 m/s ; garder `episode_length` long.
  **Coût** 2 h.

### 3. Randomisation étendue
- Intervalles de HORIZON (Isaac Lab, rsl_rl) [P] : frottement 0,05–6 en limite de curriculum (base 0,4–2,0) ;
  amortissement 0,4–4 (base 0,9–1,1) ; raideur ×(20–80)/40 ; masse ×0,4–5 ; inertie ×0,5–2 ; vitesse articulaire initiale ±2.
- Résultat [P] : un **noyau compact** généralise mieux que « tout élargir » (OOD tous domaines 36,8 ± 2,5 % contre
  28,1 ± 1,8 % plein domaine ; distillation d'experts 16,5 %, ADR 14,7 %). Donc élargir peu d'axes, ceux qui
  correspondent à la mission : frottement (boue, glace), Kp/Kd, masse/centre de masse (charge), poussées.
- Frottement statique : omis dans la DR classique, il dégrade le transfert (arXiv 2503.01255, RMA) [P]. Playground
  randomise déjà `frictionloss` ×0,9–1,1 ; l'étendre à ×0,5–2.
- **Coût** 3 h ; **risque** : trop élargi, la politique devient prudente (conf. HORIZON).

### 4. Récupération après chute (Getup en mission)
- Playground a entraîné Go1 getup, handstand et footstand, transférés **zéro-shot** sur le vrai robot ; getup avec
  coupure de puissance 400 W puis réglage fin [P, arXiv 2502.08844].
- **Intégration** : machine à états côté mission : si `upvector_z < 0,3` pendant N pas, couper la politique de marche,
  lancer `Go1Getup` (50 M pas, obs 42, annexe B), repasser en marche quand le torse est à hauteur nominale.
- **Pièges** : action relative à la pose courante, scène à collisions complètes (la scène Joystick laisse traverser le sol).
  Il faut donc la même scène pour les deux politiques (voir annexe B de RECHERCHE).
- **Gain** : élevé (20 chutes sur 64) mais conditionné à un relevé fiable sur terrain accidenté. **Coût** 6–8 h.

### 5. Constraints as Terminations (CaT)
- Chane-Sane et al., IROS 2024 (arXiv 2403.18765, Solo-12 réel). Une contrainte violée n'ajoute pas une pénalité
  mais **termine** l'épisode avec une probabilité proportionnelle à la violation (modification minimale de PPO).
  Code : `github.com/gepetto/constraints-as-terminations` (licence à vérifier). Chiffres non lus.
- **Intégration** : dans `step`, `done |= bernoulli(p_max · clip(violation))` pour couple, vitesse articulaire, inclinaison,
  contact du corps. Le robot apprend à rester dans l'enveloppe sans régler 10 poids de pénalité.
- **Gain** moyen, plus de douceur ; **coût** 4–6 h ; incompatible avec la récompense « clip ≥ 0 » seulement si mal posé.

### 6. Curriculum à rollback (HORIZON)
- arXiv 2606.05143 (juin 2026, Isaac Lab, Go2 réel zéro-shot). Portes par phase : longueur de rollout ≥ 0,85·L_max,
  erreur de suivi ≤ 0,5, erreur ≤ 1,05× celle du checkpoint de référence et récompense ≥ R* − 0,05|R*| ; fenêtre de 500
  rollouts ; échec → retour au dernier checkpoint, intervalle fautif enregistré, un seul groupe de domaines modifié à la
  fois ; interpolation de repli f = f* + 0,4(f⁻ − f*). Couverture de la frontière : actionneurs 4,1 → 46,3 %,
  perturbations 4,0 → 54,7 %, centre de masse 3,0 → 42,8 % [P].
- **Intégration** : Brax PPO permet des phases (`restore_params`) ; script externe : entraîner 10–20 M pas, évaluer
  64 robots, élargir un axe si les portes passent, sinon revenir. **Coût** 8–10 h. Code non trouvé.

### 7. Boue molle : partir du rigide
- arXiv 2606.10273 (régolithe, RaiSim, Go quadrupède 13,5 kg) [P] : entraîner sur sol mou depuis zéro est instable
  (pas minuscules « de scarabée ») ; il faut un transfert depuis la politique rigide (800 épisodes), un curriculum doux,
  des pénalités couple/puissance séparées, et des pentes limitées (forces anormales à fort angle). Temps par épisode ×2.
- Pour nous : réutiliser la politique prolongée comme point de départ, introduire `solref` pied variable (RECHERCHE) en
  curriculum, ne pas combiner boue et pente > 15° au départ. Autres sources sur la boue : adaptation proprioceptive
  (arXiv 2504.19607, robot à nageoires, non transposable), GM-Loco granulaire (arXiv 2609.10286, humanoïde,
  encodeur VAE, MPM sous Newton). **Coût** 3–4 h.

### 8. Sim-to-sim Isaac → MuJoCo : pourquoi les politiques tierces tombent
- Étude ANYmal-C PhysX → MuJoCo (PPO rsl_rl, 4096 env, 11 min d'entraînement, MuJoCo 3.3.6) [P] : transfert stable mais
  dérive de position 0,41 m (x) et 0,46 m (y) sur 25 s, amplitude verticale plus grande dans MuJoCo (« moins
  d'amortissement ») ; il a fallu **Kp 40 → 100** et un **filtre exponentiel α = 0,2** sur les actions. Cause avancée :
  PhysX = coordonnées maximales, contacts durs, solveur itératif ; MuJoCo = coordonnées réduites, contacts mous convexes.
  Document étudiant, code ouvert annoncé (lien : `lorinachey.github.io/assets/pdf/Sim2SimTransferQuadrupedRobots-1.pdf`).
- Docs Isaac Lab (PhysX ↔ Newton/MJWarp) : ordre des articulations ET des corps à aligner (une chute en quelques
  dizaines de pas dans tous les environnements = ordre faux) ; trop peu d'amortissement donne du bang-bang ; l'armature
  ajoute de l'inertie réfléchie (réajuster l'amortissement) ; frottement à coefficient unique côté Newton ;
  conserver `dt × decimation` ; garder une évaluation nominale déterministe pour voir l'écart.
- Autre indice : trackers G1 qui tombent après 0,7 s sans DR et dont kp/kd doivent coller exactement (forum NVIDIA).
- **Application** : nos tests Isaac→MuJoCo (0/16 chutes à ~50 s) n'ont pas essayé le filtre d'action ni un Kp majoré ;
  piste peu coûteuse (1 h par essai) si l'on veut réhabiliter le Go1 NVIDIA. Pour notre politique MJX native, aucun gain.

### 9. MuJoCo Warp / Newton / mjlab
- Playground : `--impl=warp` disponible pour tous les environnements, bêta jusqu'à la 1.0.0 ; débit 1,5–2× sur
  manipulation [P] ; **heightfield : NaN possibles, contournés avec `legacy_gjk`** ; `nconmax`, `njmax` à ajuster
  (le Go1 rough HEAD fixe `naconmax = 8·8192`, `njmax = 60`) [C] ; pmap non supporté.
- Newton 1.0 GA (GTC 2026) : gain MuJoCo Warp / MJX de 252× en locomotion sur RTX PRO 6000 Blackwell (chiffre
  constructeur [P], non transposable à une 5060).
- mjlab (arXiv 2601.22074, Apache-2.0, GPU NVIDIA requis) : API Isaac Lab sur MuJoCo Warp, actionneurs PD idéal, moteur DC,
  MLP appris ; README ne liste que des tâches G1 ; les tâches Go1 rough (obs 235, critique 494 [P] selon un article tiers)
  ne sont pas vérifiées ; pas de release ni de poids. **Écarté** pour la durée de la compétition.

### 10. Aveugle contre perceptif : ordres de grandeur
| Étude | Aveugle | Perceptif | Notes |
|---|---|---|---|
| PointWalker 2610.15548, pentes | 84,1 % | 96,3–97,2 % | 7 terrains : 44,1 % contre 90,1 % |
| Escaliers G1 2605.09944 (sim) | 52 % | 88 % (carte) ; 96 % (paramètres de marches) | escaliers extérieurs irréguliers : 20 % contre 75–93 % |
| ANYmal escaliers (2022) | marches ≤ 17 cm | ≤ 32 cm | revue 2209.10118 |
| Spécialisation par terrain 2509.20635 | généraliste | +16 % de réussite avec politiques spécialisées | faible frottement et discontinuités |
| Carte + positions des pieds + CoP 2604.02744 | — | 77,0 % contre 69,8 % (CNN) | récompense de stabilité par centre de pression : 74,6 → 77,0 % |
Lecture : sur pente, l'aveugle perd ~12 points, peu comparé aux marches et aux trous (6–18 %). Notre bloc
« pentes + boue + cratères » justifie surtout l'information de terrain **au critique** (piste 10), pas un capteur au
déploiement. Pour un humanoïde sur pente : HumoSlope (arXiv 2607.07830, régularisateur ZMP sur plan incliné, 32,1 %
de... soit 62,7 % de pente = 32,1° en aveugle [P], code non trouvé).

## 4. Plan conseillé pour la prochaine nuit d'entraînement

1. Pistes 1 + 2 + 3 dans **un seul** réentraînement à partir du checkpoint prolongé (6–8 h de code, 1 nuit de calcul).
   Selon HORIZON, élargir peu d'axes : orientation pente, poussées, frottement, Kp/Kd.
2. En parallèle côté mission : piste 4 (Getup) sans réentraînement.
3. Évaluer sur les mêmes 64 missions ; garder l'ancien checkpoint si les chutes remontent.
4. Boue (7) et CaT (5) seulement si le temps restant le permet.

## 5. Bibliographie (URLs)

- HORIZON : https://arxiv.org/abs/2606.05143
- PointWalker : https://arxiv.org/abs/2610.15548
- PA-LOCO : https://arxiv.org/abs/2407.04224
- CaT : https://arxiv.org/abs/2403.18765 ; code https://github.com/gepetto/constraints-as-terminations
- MuJoCo Playground : https://arxiv.org/abs/2502.08844 ; code https://github.com/google-deepmind/mujoco_playground ; discussion Warp : https://github.com/google-deepmind/mujoco_playground/discussions/197
- mjlab : https://arxiv.org/abs/2601.22074 ; https://github.com/mujocolab/mjlab
- Sim-to-sim ANYmal-C PhysX → MuJoCo : https://lorinachey.github.io/assets/pdf/Sim2SimTransferQuadrupedRobots-1.pdf
- Isaac Lab, transfert PhysX ↔ Newton : https://isaac-sim.github.io/IsaacLab/main/source/how-to/transfer_policies_between_physx_and_newton.html
- Newton / Isaac Lab (NVIDIA) : https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton
- Simulator adaptation Go2 : https://arxiv.org/abs/2604.11090
- Too Much of a Good Thing (sim2real vs apprentissage) : https://arxiv.org/abs/2606.02636
- Frottement statique et sim2real : https://arxiv.org/abs/2503.01255
- Régolithe, contact mou : https://arxiv.org/abs/2606.10273
- Boue (nageoires) : https://arxiv.org/abs/2504.19607
- GM-Loco granulaire : https://arxiv.org/abs/2609.10286
- Spécialisation par terrain (aveugle) : https://arxiv.org/abs/2509.20635
- Escaliers G1, géométrie explicite : https://arxiv.org/abs/2605.09944
- Positions des pieds + stabilité CoP : https://arxiv.org/abs/2604.02744
- HumoSlope : https://arxiv.org/abs/2607.07830
- Escaliers aveugles, critique asymétrique : https://arxiv.org/abs/2402.06143
- FastTD3 : https://arxiv.org/abs/2505.22642 ; Holosoma 15 min : https://arxiv.org/abs/2512.01996
