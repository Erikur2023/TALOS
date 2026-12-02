# TALOS — Grande recherche du 28/11/2026 (état de l'art, pistes, feuille de route)

Méthode : 14 agents de recherche en 3 vagues, soit plus de 400 recherches et lectures de pages (arXiv, GitHub, Hugging Face,
presse défense), plus une vague de vérification croisée exigeant deux sources indépendantes. En parallèle, j'ai fait de
petits tests d'implémentation. Légende :
- **[P]** : chiffre tiré d'un papier ou d'un fabricant ;
- **[M]** : mesuré chez nous ;
- **[E]** : estimation.

---

## 1. Synthèse

**Le goulot de TALOS, c'est la marche, pas la navigation.**

Sur 64 missions MuJoCo, le Go1 de référence réussit 15 missions sur 64 (23 %), avec 32 chutes et 17 blocages **[M]**.
- **Chutes** : elles se comportent comme un aléa au mètre parcouru, avec une médiane après ≈ 140 m et 5,5 min de marche
  **[M]**.
- **Blocages** : les robots bloqués replanifient en boucle, avec une médiane de 45 replanifications **[M]**.
- **Localisation** : sans GNSS, l'erreur médiane est de 0,7 à 1,6 m. C'est déjà au niveau de la littérature pour un filtre
  particulaire sur carte aérienne, MCLoc3D annonçant 0,5 à 1,4 m **[P]**.

Les trois leviers les plus rentables d'ici le 2 décembre :

1. **Entraîner plus, et sur la distribution de la mission.**
   - La nuit dernière, +150 M pas d'entraînement ont fait passer le Go1 de **5 à 9 missions réussies sur 16, avec 11
     chutes ramenées à 5** sur les mêmes graines **[M]** ; sur 64 missions : **15 → 21 réussites, 32 → 20 chutes** (§ 9b).
   - Étape suivante : des épisodes de 40 à 60 s, au lieu des 20 s actuels, alors que les chutes surviennent après 60 à 90 s ;
     des tuiles extraites du relief de mission au pas de 1 m ; un curriculum piloté par le succès ; une randomisation
     « boue » (frottement bas et `solref` mou par pied).
2. **Rendre le planificateur conscient des capacités du robot.**
   - Il s'agit de remplacer le seuil de pente fixe (`plan_slope_max`) par une carte de risque λ(pente dans l'axe, dévers,
     rugosité, vx, wz).
   - Cette carte serait apprise à partir de nos propres simulations MuJoCo.
   - Elle sert à trois choses : choisir l'itinéraire, limiter la vitesse selon le risque, et détecter les blocages pour s'en
     sortir (recul, marquage de la zone, replanification avec hystérésis).
   - L'approche suit STATE-NAV, Feasibility-Net et TOP-Nav.
3. **Transformer les chutes en retards** grâce à une politique de relevage (`Go1Getup` de Playground) et à un superviseur
   qui bascule entre les politiques.

Pour la démo et le jury :
- **Résilience à la guerre électronique, démontrable en direct.**
  - Bascule automatique entre canaux de communication, et machine à états de perte de lien : continuer, puis se mettre à
    couvert, puis revenir sur sa trace.
  - Stockage des messages pendant la coupure et renvoi au retour du lien (store-and-forward).
  - Bouton « brouillage » dans l'interface de commande.
- **Copilote de mission LLM local et souverain.** Ministral 3 ou Qwen3 tournant sous Ollama, hors ligne, appelle des outils
  et ne pilote jamais le robot directement ; un validateur déterministe vérifie chaque ordre, puis l'opérateur valide.
- **Sortie Cursor-on-Target vers ATAK/WinTAK** (2 à 3 h de travail).
- **Guidage terminal en deux temps pour la dépose précise.** On approche à environ 1 m grâce à la navigation, puis on
  utilise un marqueur visuel AprilTag ou un réflecteur LiDAR. PhysHSI, sur un G1 réel, passe de 0,35 m à 0,05 m **[P]**.

Positionnement (contrôle croisé fait en vague 2) :
- **Ce qu'est TALOS** : une brique logicielle d'autonomie et de commande, indépendante de la plateforme, centrée sur les
  « derniers 50 m » jusqu'à la tranchée. Ce n'est pas un humanoïde qui remplacerait les UGV à roues.
- **Strictement non létal** : les objets déposés sont des capteurs, des relais radio, des balises, des kits médicaux ou du
  ravitaillement. Ni munitions ni mines.

---

## 2. Tableau de priorités

| # | Piste | Gain attendu sur nos métriques | Coût | Risque | Sources clés |
|---|---|---|---|---|---|
| 1 | Prolonger l'entraînement du Go1 (fait cette nuit) et l'affiner sur des tuiles de mission, avec épisodes de 40 à 60 s, curriculum par succès et randomisation boue | Chutes divisées par environ 2 (déjà −55 % sur 16 graines **[M]**) | 6–10 h + 2 à 3 nuits GPU | moyen | Playground 0.0.5, legged_gym, Singh 2504.13619 |
| 2 | Carte de capacité apprise, coût A* en temps + risque, limiteur de vitesse | Moins de blocages, moins de chutes en pente | 10–13 h | moyen | STATE-NAV 2506.01046, Feasibility 2602.07932 |
| 3 | Détecteur de blocage, machine à états de dégagement, mémoire des échecs, hystérésis | Une partie des 17 blocages devient des succès ; fin des 45 replanifications | 3–4 h | faible | TOP-Nav 2404.15256, SEA-Nav 2603.09460 |
| 4 | Coût de pente anisotrope (montée/descente et dévers distincts) | Moins de blocages | 3–5 h | faible | CAMIS 2103.03849, 2603.11963 |
| 5 | Relevage `Go1Getup` + superviseur de bascule | Une chute devient un retard (n'aide pas sur l'aléa de chute lui-même) | 4–6 h + environ 1 h GPU | moyen (scène à collisions complètes, charge) | Playground 2502.08844 |
| 6 | Perte de lien, bascule de canaux, store-and-forward, bouton brouillage | Démo de résilience face à la guerre électronique | 5–6 h | faible | ArduPilot SmartRTL, TenCore AI Kit, ACHORD |
| 7 | Copilote LLM local (outils + validateur) | Démo très forte ; ratio opérateur 1:N | 8–12 h | faible | ROSA (NASA-JPL, Apache-2.0), Ministral 3 |
| 8 | Guidage terminal par AprilTag ou réflecteur, et compte rendu de dépose | Dépose au centimètre | 6–9 h | faible | PhysHSI 2510.11072, Nav2 docking |
| 9 | Sortie CoT vers ATAK/WinTAK | Crédibilité OTAN / Ukraine | 2–3 h | faible | pytak 7.6.1 |
| 10 | Affinage de la pose par small_gicp après le filtre particulaire | Erreur de localisation de ≈ 1 m vers ≈ 0,3 m là où la carte est fidèle | 4–6 h | faible | small_gicp (MIT, wheel Windows) ; FGLoc6D 2409.16680 |
| 11 | Modèle d'énergie P(v, pente, terrain, T°) avec réserve | Chiffres honnêtes pour le jury | 2–3 h | faible | 2603.11963 ; fiches Unitree |
| 12 | VLM de praticabilité depuis la caméra, en mode consultatif | Démo IA | 10–16 h | moyen | AnyTraverse 2506.16826 ; Qwen3-VL |
| 13 | G1 de tiers (Holosoma, mjlab rough) et entraînement G1 dans mjlab ou Holosoma | Un G1 utilisable | 10–20 h | élevé | Holosoma (Apache-2.0), mjlab |

---

## 3. Marche robuste (Go1 / G1)

- **Pas de checkpoint public « prêt pour la mission ».**
  - Isaac Lab : rough Go1 / G1, mais avec un ancien G1 à 37 articulations.
  - Holosoma : G1 29 ddl, ONNX Apache-2.0, entraîné sur terrain mixte ; testé ce matin, § 9.
  - unitree_rl_mjlab et GR00T : aveugles, conçus pour des sols de type intérieur.
  - mjlab : tâches rough en code, mais sans poids publiés.
- **Pourquoi les politiques de tiers tombent dans nos missions**, d'après la vague 1 et nos tests :
  - hors distribution : le Go1 d'Isaac Lab est entraîné sur des pentes d'au plus environ 22°, des sous-terrains de 8 m, des
    épisodes de 20 s, une variation de masse de ±1,3 kg et un frottement fixe **[P]** ;
  - nos missions demandent des pentes continues, 5 à 10 min de marche et un relief au pas de 1 m ;
  - **trois hypothèses testées ce matin, sans effet [M]** :
    - le vrai réseau d'actionneurs, en remplacement du régulateur PD ;
    - une carte de hauteurs limitée au sol ;
    - l'absence de charge.

    Dans les trois cas, il tombe en 50 à 60 s. La cause reste ouverte : relief à 1 m, commandes de virage, ou intégration
    de la carte de hauteurs.
- **Recettes publiées**, reprises pour TALOS :
  - **Épisodes plus longs et terrain représentatif.** Playground : `episode_length` vaut 1000 pas par défaut, soit 20 s.
    Brax ignore proprement le pas tronqué, ce qui permet de passer à 2500 pas (50 s).
  - **Curriculum par succès** façon legged_gym : on monte d'un niveau si la distance parcourue dépasse la moitié de la
    tuile.
  - **Critique privilégié avec carte de hauteurs.** `mjx.ray` ne gère pas les heightfields, donc on échantillonne
    `hfield_data` par interpolation bilinéaire. Un code JAX prêt à l'emploi est en annexe A.
  - **Boue** : `solref` du pied tiré entre 0,02 et 0,4 et re-tiré toutes les ~0,5 s (Singh et al. 2504.13619, code ouvert),
    frottement entre 0,2 et 1,0. La succion au décollage reste un écart assumé : le modèle de boue 2604.12006 n'a pas de
    code.
  - **Charge** : randomiser de +0 à +5 kg avec un décalage du centre de masse.
- **Pistes pour le G1** :
  - Holosoma (FastSAC, environ 15 min sur une 4090 **[P]**) ;
  - mjlab rough avec capteur raycast (environ 3 h sur une A100 **[P]**) ;
  - **attention** : risques Blackwell sm_120 signalés dans les issues GitHub.
- **Références pour le pitch** :
  - RPL (G1 réel avec 2 kg sur des pentes de 20° **[P]**) ;
  - SOLO (1,5 km en continu **[P]**) ;
  - WMR (3,2 km de randonnée **[P]**) ;
  - LocoFormer.

## 4. Planification consciente des capacités

Diagnostic chiffré [E] :
- l'aléa de chute vaut λ ≈ ln2/140 m ≈ 5·10⁻³ par mètre ;
- la survie sur 250 m est alors d'environ 29 %, ce qui est cohérent avec 15/64 ;
- pour atteindre 80 % de réussite, il faut diviser λ par environ 5.

Le planificateur peut y contribuer de trois façons : choisir des itinéraires moins risqués, ralentir, et éviter les virages
en pente.

**Conception proposée** (d'après STATE-NAV, Feasibility-Net, TOP-Nav, SEA-Nav et VAMOS) :
- **Balayage de capacité.**
  - Plans inclinés avec rotation du cap et rugosité, tirés en hypercube latin.
  - Environ 6000 simulations de 20 s (≈ 3 h sur 12 processus).
  - Étiquettes par fenêtre de 1 s : chute ; blocage (déplacement inférieur à 0,3·v·1 s) ; suivi de vitesse.
- **Modèle** : `HistGradientBoostingRegressor(loss="poisson")`, pondéré par la distance, ce qui donne un taux λ par mètre.
  - Contraintes de monotonie sur |pente| et la vitesse.
  - Rejet hors distribution au-delà du 99ᵉ centile.
  - Table précalculée par [cellule, 8 caps, 4 vitesses].
- **Coût A\*** : `l/v* + K_fall·λ·l + K_stuck·p_stuck + M_fail`, avec K_fall ≈ 600 s.
  - Élagage si dévers > 0,30, |pente dans l'axe| > 0,35 ou risque hors distribution.
  - Le terme reste additif, donc compatible avec A\*, et revient à maximiser la survie e^{−Σλl}.
- **Limiteur de vitesse** : v* = vitesse maximale telle que la borne haute de λ reste sous λ_cible. Le robot tourne sur le
  plat.
- **Détecteur de blocage** :
  - moins de 0,4 m parcouru en 8 s ;
  - ou moins de 0,5 m de progression en 15 s ;
  - ou au moins 4 replanifications en 20 s avec un cap qui oscille.
- **Sortie de blocage** :
  - séquence : recul à −0,3 m/s pendant 1,5 s → rotation vers l'espace libre → marquage de la zone (disque de 2 m, coût
    +50 s) → nouvel itinéraire sans replanification pendant 6 s ;
  - après 3 blocages, détour global ;
  - après 6, abandon de la mission.
- **Hystérésis** : on ne change d'itinéraire que s'il coûte moins de 0,85 fois l'itinéraire actuel, avec un maintien de 4 s.
- **Évaluation A/B** : 64 graines appariées, test de McNemar et rapport de taux de Poisson. La puissance est d'environ 0,8
  pour un passage de 23 % à 45 % de réussite **[E]**.
- **Premier jeu de données gratuit** : les journaux des 64 missions déjà faites, avec un modèle de Poisson exposé à la
  distance (1 h).

## 5. Navigation sans GNSS

Notre filtre particulaire est au niveau de l'état de l'art pour un recalage sur carte aérienne. Les gains possibles sont
ailleurs :
- **Affinage fin.** small_gicp (MIT, `pip install small_gicp`, wheel Windows, CPU, `align(target, source,
  registration_type='GICP')`), avec un test de fitness et des inliers pour rejeter les mauvais recalages.
  FGLoc6D : 0,08 à 0,25 m en forêt **[P]**.
- **Relocalisation après une chute.**
  - TreeLoc (triangles de troncs) : 0,05 à 0,15 m sur les succès **[P]**, mais **sans licence**.
  - Une version maison suffit : centres de troncs → triangles → RANSAC 2D → injection des hypothèses comme particules.
- **Odométrie LiDAR-inertielle sur le vrai robot.**
  - Candidats : GLIM (MIT, testé sur Jetson Orin + MID-360) ou FAST-LIO2.
  - Il existe un patch pour le MID-360 monté à l'envers sur le G1 (deepglint).
  - À éviter en forêt : KISS-ICP **[P]**.
- **Cartes OSM et satellite** : ce sont des a priori à 3–6 m, valables pour un démarrage à froid, pas pour la précision.
  67,5 % de la distance parcourue hors route se trouve à plus de 5 m d'une route OSM **[P]**.
- **Navigation magnétique** : hors sujet (< 74 m en aéronautique **[P]**). En revanche, le compas reste conforme à la
  pratique du front (kits ComBat Vision pour les UGV ukrainiens).
- **Argument de pitch** : Farsight Vision (UGV ukrainien) recale un laser embarqué sur un modèle 3D construit par drone.
  **C'est notre architecture.**

## 6. IA et modèles de fondation

- **Les VLA de manipulation** (GR00T N1.7, π0.5, OpenVLA) ne sont pas réalistes en 4 jours sur 8 Go : GR00T demande au
  moins 16 Go à l'inférence **[P]**.
- **Contrainte Jetson** : le G1 EDU embarque un Orin NX sous JetPack 5. SONIC et Cosmos exigent JetPack 6, et **il ne faut
  pas reflasher le robot**. L'inférence se fera donc sur le portable ou le poste de commande.
- **Copilote LLM** : Ministral 3 (3B en Q4 ≈ 3 Go, outils + vision, Apache-2.0, **français**) ou Qwen3-VL-4B, via Ollama
  sous Windows.
  - On reprend le patron de ROSA (NASA-JPL) sans dépendre de LangChain : `ollama.chat(tools=…)`.
  - Outils : `set_waypoints`, `add_no_go_zone`, `set_payload`, `sitrep`.
  - Validation déterministe, puis validation par l'opérateur.
- **VLM de praticabilité** en mode consultatif, fusionné avec le LiDAR et la proprioception. Il faut dire honnêtement que
  les VLM sont incohérents sur l'eau **[P]** (2508.01715).
- **SONIC, BFM-Zero et Holosoma** : à garder pour une diapositive « feuille de route », sauf succès rapide.
  BFM-Zero est en CC BY-NC et peine aux vitesses lentes (issue #29).

## 7. Dépose précise et relais radio (deuxième mission)

- **Guidage en deux temps** : approche à environ 1 m, point d'attente à 1,5–2 m, acquisition AprilTag (`cv2.aruco`, 1,6 à
  3,4 cm à 2 m **[P]**), asservissement holonome (vx, vy, lacet) jusqu'à moins de 5 cm, puis dépose. Si le marqueur est
  perdu, on propage la dernière pose par odométrie.
  - Le code de PhysHSI **ne contient pas** ce module (vérifié en vague 2) : il faut l'écrire.
- **Réflecteur LiDAR** : moins de 2 cm d'écart-type au docking **[P]**. Il fonctionne de nuit et dans la fumée.
- **Relais radio façon DARPA SubT** :
  - précédents : CERBERUS (servo + vis), CoSTAR (2 radios par Spot, 6 par Husky **[P]**), CSIRO (redressement automatique
    des antennes) ;
  - dans MuJoCo : contrainte `weld` désactivée au largage, règle « RSSI simulé < seuil → larguer », maillage radio affiché
    dans l'interface de commande.
- **Confirmation de dépose** : capteur de contact MuJoCo, comparaison entre la position finale et la cible, photo
  avant/après, compte rendu « livré à X cm ».
- **Mines** : uniquement sous l'angle du cadre juridique, voir § 8. Hors périmètre de TALOS.

## 8. Défense, jury, droit (faits vérifiés en vague 2, deux sources)

- **Le hackathon** : AID et Artefact, Grand Palais, du 2 au 4/12/2026.
  - **Deux tracks** : navigation et mobilité en terrain hostile ; manipulation de précision et logistique.
  - **6 000 €**, soit 3 000 € par track. Équipes de 4 à 8.
  - Critères de la finale non publiés. G1 et MuJoCo imposés : **non confirmé publiquement**.
  - **TALOS couvre les deux tracks.**
- **Édition 2025 (Drone Defense)** : grilles sur 20 par défi. Critères : robustesse, pertinence et originalité du scénario,
  nombre de sous-défis réussis, UX, scalabilité, sécurité des données. Le Gal Baratz faisait partie du jury.
- **Ukraine** :
  - 31 398 missions UGV de logistique et d'évacuation en octobre 2026 (MoD) ;
  - environ 22 000 UGV sous contrat début 2026 ;
  - 3ᵉ brigade d'assaut : environ 95 % de logistique, 300 t/mois ;
  - « jusqu'à −30 % de pertes » selon un **modèle** de l'état-major ;
  - UGV à environ 16–18 k$, qui survit 7 à 8 missions (NV ; les fourchettes varient selon les sources).
- **Priorités ukrainiennes** : bascule automatique de canal, navigation sans GNSS, routage automatique, supervision de
  plusieurs robots (DELTA). Aujourd'hui, moins de 1 % des robots sont vraiment autonomes.
- **Pattes contre roues** : les quadrupèdes sont jugés « jouets » par la CSIS. Le Phantom MK-1 a été testé en Ukraine avec
  une aptitude limitée. **Il faut donc viser les derniers 50 m** et une flotte hétérogène.
- **Risque souveraineté** :
  - Unitree est sur la liste DoD 1260H depuis le 08/06/2026 ;
  - faille UniPwn par BLE (CVE-2025-35027 / 60250) ;
  - télémétrie MQTT toutes les 300 s.
  - À mettre en avant : G1 utilisé comme banc d'essai, BLE coupé, trafic filtré, pile portable vers des plateformes
    françaises ou européennes (Pendragon : première unité robotique en 2027).
- **Droit** :
  - **Ottawa** : la France y est toujours partie. Retraits : pays baltes (27/12/2025), Finlande (10/01/2026), Pologne
    (20/02/2026). Pour l'Ukraine, la « suspension » est contestée (art. 20(2)).
  - **CCW** : la 7ᵉ Conférence d'examen (11/2026) a donné un mandat au GGE LAWS pour 2027–2028, sans mandat de traité.
  - **ONU** : résolution A/RES/80/57 (164–6–7).
  - **France** : le Comité d'éthique de la défense (2021) refuse les SALA et accepte les SALIA, sous contrôle humain.
  - **Ligne à afficher dans le pitch** : « non létal, ni munitions ni mines, conforme à Ottawa, à la CCW et à la doctrine
    SALIA, avec validation humaine journalisée ».
- **Interface et guerre électronique** :
  - comportement de type TenCore AI Kit : demi-tour et retour sur la trace en cas de perte de lien ;
  - Lynx : reprise de liaison par Wi-Fi, manuelle ;
  - EMCON : émission par rafales sous couvert ;
  - interface 1:N : transparence « quoi / pourquoi / ensuite » (Chen, ARL), veto temporisé, journal d'audit chaîné SHA-256,
    NASA-TLX.

## 9. Ce que les tests de ce matin ont montré [M]

| Test | Résultat |
|---|---|
| Go1 prolongé (+150 M pas cette nuit), 16 missions | **9/16 réussites, 5 chutes** (contre 5/16 et 11 chutes) |
| Go1 NVIDIA Isaac Lab + vrai réseau d'actionneurs (poids lus comme données brutes dans le zip TorchScript, sans exécution) | 0/16, chute en médiane à 49 s |
| idem, carte de hauteurs limitée au sol | 0/16, 49 s |
| idem, sans charge | 0/16, 58 s |
| Analyse des 64 missions du Go1 de référence | Chutes après 140 m en médiane (aléa par mètre) ; blocages avec 45 replanifications en médiane |
| G1 Amazon Holosoma (FastSAC, ONNX Apache-2.0), pentes, 3 kg | Marche : 0,39 m/s à 0°, 0,21 à 10°, 0,10 à 15°, chute à 20° |
| Bug corrigé | Mission 120 : le planificateur ne trouvait aucun chemin, `vstack(None)` plantait ; repli en ligne droite pour le décor |
| G1 29 ddl maison prolongé (+150 M pas) | Récompense stable autour de 7,3 : pas de progrès net (non évalué en mission) |

### 9b. Résultats complémentaires
| Test | Résultat |
|---|---|
| **Go1 prolongé, 64 missions** | **21/64 = 33 % (IC95 23–45 %)**, 20 chutes, 19 blocages, 5 dépassements de temps, 1 erreur (`TypeError` sur `None`, à corriger). Référence : 15/64, 32 chutes, 17 blocages. **Les chutes baissent de 38 %, mais les blocages deviennent le premier mode d'échec** : la piste 2/3 (planificateur) devient prioritaire. |
| G1 Holosoma, 16 missions | 0/16 : 11 chutes, 5 blocages. Il marche plus longtemps que les autres humanoïdes (médiane 120 s, contre 49 s pour Isaac Go1). |

## 9c. Mise à jour de l'après-midi du 28/11 [M] sauf mention

Tout est CPU et reproductible dans `experiments/` ; rien de ceci n'est encore un résultat de mission du Go1 v3/v4.

- **Pourquoi le Go1 de NVIDIA tombe (cause immédiate)** : sur sol plat il s'effondre dès que la consigne vx est
  inférieure à environ 0,4 m/s (chute en 2-3 s), alors que notre Navigator commande souvent 0,24-0,40 m/s. Un plancher
  de consigne (`TALOS_ISAAC_VMIN=0.5`) et la suppression du `frictionloss` compté en double
  (`TALOS_ISAAC_NOFRICLOSS=1`) font passer ses missions de 0/16 à 5/16 avec 1800 s de limite. À refaire sur CPU libre
  avant de citer le chiffre. Cause racine non établie. Détail : `experiments/isaac_go1_diag.md`.
- **Notre Go1 n'a pas ce défaut** : `experiments/lowspeed_ours.py` (vx 0,1 à 0,7, 12 s, sol plat) : aucune chute pour
  `go1_terrain_ua` et `go1_terrain_ua_long`, vitesse atteinte environ 0,9 fois la consigne.
- **Coût de risque de pente dans A\*** (`Planner(risk_k=…)`, désactivé par défaut) : 16 missions, politique prolongée,
  témoin 9/16 ; risque 30/0,15 : 4/16 ; risque 60/0,10 : 5/16. Il rallonge les trajets : laissé désactivé.
- **Hypothèse de reward (code Playground, [C])** : le coût d'orientation `-5·||z_torse[:2]||²` est en repère monde et
  paie le robot pour rester à plat en pente ; les poussées sont désactivées par défaut. Non testé sur notre politique.
  Implémenté : `rl/slope_reward.py` (option `--slope-reward`, 4 tests), `rl/mission_tiles.py` (`--terrain mission`,
  graines 200-260 disjointes de 100-116, 5 tests), `--push`, `--orientation`, `--episode-s` dans `rl/train.py`.
  Runs lancés : `go1_terrain_ua_v3` (50 s, orientation -1, poussées 1,5 m/s) puis `go1_terrain_ua_v4` (v3 + tuiles de
  mission + coût relatif à la pente), évalués par `evaluate.py`. Il reste à les passer en missions.
- **Simulateurs** (`experiments/sim_availability.md`) : Isaac Sim non faisable (8 Go de VRAM contre 16 Go minimum
  officiels) ; gymnasium + MuJoCo disponibles ; `mujoco_warp` cassé dans le venv (à refaire dans un venv séparé) ;
  ne jamais installer `isaaclab` dans `~/talos_rl`.
- **Nouveaux modules démo** : `talos_app/linkloss.py` (machine à états de perte de liaison, file de messages) et
  `talos_app/cot.py` (export Cursor-on-Target), seuils et codes en ASSUMPTION ; 13 tests, endpoints `/api/linkloss/simulate`
  et `/api/cot` sans test automatique.
- **Nouvelle revue de la littérature** : `research/locomotion_2026.md` (10 pistes classées, papiers lus en partie au
  niveau du résumé).

## 9d. Résultats du 28/11 au soir au 30/11 matin [M]

Missions Go1 sous MuJoCo CPU, relief ×1,0, sans odométrie seule. « 16 » = graines 100-115, « 64 » = 100-163,
« 64 neuves » = 164-227 (jamais utilisées pour choisir quoi que ce soit).

| Politique / réglage | 16 | 64 | 64 neuves |
|---|---|---|---|
| `go1_terrain_ua_long` (référence) | 9/16 | 21/64 | 20/64 (24 chutes) |
| v3 : épisodes 50 s + orientation -1 + poussées 1,5 m/s | 0/16 | | |
| v4 : tuiles de mission + coût relatif à la pente, 50 s | 9/16 | 20/64 (30 chutes) | |
| v5a…e : v4 prolongé 5 × 200 M | 8, 7, 1, 4, 7 /16 | v5e 26/64 (14 chutes) | v5e 21/64 (23 chutes) |
| v6a/b : v5e + poussées 1 m/s (2 × 200 M) | | 13/64, 12/64 (39, 47 chutes) | |
| Plafond de rotation `TALOS_WZ_MAX` 0,3 / 0,15 (politique long) | 6/16, 3/16 | | |
| v5e, LiDAR 3D corrigé (scan + pente mesurés) | 8/16 | 23/64 (18 chutes) | 20/64 (16 chutes, 26 blocages) |
| v5hs_a … g (v5e + scan de hauteurs, LiDAR 3D) | 3, 6, 11, 8, 7, 11, 7 /16 | | v5hs_b 19/64 (27 chutes, 14 blocages) |
| **v5hs_c** (bloc retenu, politique Go1 par défaut) | 11/16 | 28/64 (22 chutes) | **32/64** (21 chutes, 12 blocages ; IC95 38–62 %) |
| v5hs_f (11/16 avec 2 chutes seulement) | 11/16 | | 21/64 (23 chutes, 17 blocages) : moins bon que c (16 missions réussies par c seul, 5 par f seul, p = 0,027) |
| v5hs_b + `TALOS_GO1_CLEAR=1` (couloir à la taille du Go1) | 7/16 (7 chutes, 2 blocages) | | |

Conclusions :
- **Le scan de hauteurs LiDAR dans la politique est le premier gain qui tient sur graines neuves** : v5hs_c 32/64
  contre v5e 20/64, même mode LiDAR 3D, mêmes graines 164-227. Appariées mission par mission : 17 missions réussies
  par c seul, 5 par v5e seul, McNemar exact p = 0,017. Les blocs suivants (d, e) redescendent sur 16 missions : on
  garde c, désormais politique par défaut de `quad.default_policy()`.
- **La marche aveugle plafonne vers 21/64.** L'avance de v5e sur 100-163 (26/64) disparaît sur des graines neuves
  (21/64 contre 20/64) : c'était du bruit de graines. Toujours valider sur 164-227 avant de conclure.
- **Poussées aléatoires** (v3, v6) : pires à chaque fois. Plafonner la rotation ou ajouter un coût de risque à A\* :
  pire aussi (plus de blocages).
- **LiDAR 3D** (`talos2/mujoco_g1/lidar3d.py`) : deux défauts corrigés. (1) Le relief qui monte était classé obstacle
  (précision 16 %) : filtre radial de sol aussi en champ proche, pente max 0,5 → précision 99 %, rappel 91 %
  (`experiments/lidar3d_fp.py`). (2) La pente du plan ajusté sur 6 m dégradait le recalage : plan sur 3 m, erreur
  médiane 0,009 au lieu de 0,017 (`experiments/lidar3d_slope.py`). Le 3D égale alors le 2D, qui, lui, utilise la vraie
  pente + bruit (hypothèse optimiste). Mode `--mode lidar3d_scan` = scan 3D + pente IMU, pour isoler.
- **Garde-fou** `talos2/mujoco_g1/safety.py` (`TALOS_GUARD=1`, IMU + rugosité LiDAR) : 0/16 contre 3/16 (plus de
  blocages). Détection de marche au LiDAR (`TALOS_STEPBLOCK=1`) : trop de fausses alertes. Les deux restent désactivés.
- **Scan de hauteurs dans la politique** (`rl/heightscan.py`, `--heightscan`, grille 9 × 5, ±0,4 m) : depuis zéro,
  500 M de pas → 0/16 (chutes en 8 à 40 s). Repris de v5e par chirurgie du réseau (`rl/expand_obs.py` : entrées
  nouvelles à poids nuls, la politique part identique à v5e) : `rl/nuit7.sh`, blocs `go1_v5hs_a…h`.
- **Le sol physique MuJoCo diffère de `World.height_at` de 1,5 à 6 cm** (écart-type, interpolation du hfield). Au
  déploiement, le scan vient donc de rayons LiDAR (`make_lidar_height_scan` dans `quad.py`, défaut ;
  `TALOS_HS_SOURCE=oracle` pour l'ancien), erreur < 1 cm contre le sol physique.
- Panne : la nuit du 30/11 vers 2 h 40, `CUDA_ERROR_ILLEGAL_ADDRESS` a arrêté l'entraînement ; les scripts reprennent
  désormais un bloc depuis son `checkpoint.pkl`.

## 9e. Passage au Unitree Go2 et validation DDS (30/11) [M]

Source : page « Matériel » du hackathon (Agorize, option 1 Innov8). Robots sur place : G1 (+ Dex3-1) et **Go2**.
Aucun code sur un vrai robot sans **validation préalable sur le simulateur MuJoCo fourni (unitree_mujoco, pont DDS)**
puis accord des experts Innov8. Les services SLAM/navigation officiels du Go2 exigent l'EDU avec dock et LiDAR
MID-360/XT16 achetés chez Unitree ; le Go2 de base porte le LiDAR 4D L1 (`point_lio_unilidar`).

- **Modèle Go2 pour nos outils** : `rl/go2_model.py` (paramètres Menagerie `unitree_go2`, BSD-3, au format du Go1
  Playground : mêmes noms, mêmes obs/actions). 15,2 kg. Couples gardés à 23,7 / 35,55 Nm (URDF Unitree) alors que
  le site et `unitree_mujoco/go2.xml` donnent ~45 Nm au genou : hypothèse prudente. Missions : `--robot go2` ;
  entraînement : `train.py --robot go2` (`rl/nuit8.sh`, reprise de go1_v5hs_c).
- **Go2 avec la politique Go1 v5hs_c, sans réentraînement** : 5/16 (10 chutes), contre 11/16 pour le Go1.
- **Modèle Go2 aligné sur le modèle officiel Unitree** (30/11 vers 13 h 30, `rl/go2_model.py`) : pied 0,022 m,
  genou 45,43 Nm, frottement articulaire 0,2 (valeurs de `unitree_mujoco/go2.xml`). Les blocs go2_hs_c et d
  s'entraînent sur ce modèle ; go2_hs_a et b sur l'ancien. Tous les benchs Go2 postérieurs utilisent le nouveau.
- **L1 plus bruité** (6 cm au lieu de 2 cm, `--l1-noise`), mission DDS graine 105 : erreur médiane 0,54 m (p95 4,9 m)
  jusqu'à la chute à 146 s : le recalage tient.
- **Politique Go1 v5hs_c sur le Go2 aligné** : 9/16 (6 chutes), contre 5/16 sur l'ancien modèle Go2 (pied 1,75 cm,
  genou 35,55 Nm) : la fidélité du modèle compte plus que le réentraînement. Validation 64 neuves en cours.
- **Go2 réentraîné, blocs go2_hs_a et b** (ancien modèle) : 0/16 chacun (13 et 15 chutes) alors que la récompense
  d'entraînement monte (48 → 56). Transfert MJX → MuJoCo CPU raté pour le Go2, cause non établie ; bloc c (modèle
  aligné) en test.
- **Go2 réentraîné, bloc go2_hs_a** (200 M, reprise de v5hs_c) : 0/16 (13 chutes, dont 15 s et 25 s sur 102 et 114) ; la série Go1 avait aussi commencé bas (a = 3/16) : blocs b à d en cours.
- **Mission complète en DDS** (`run_mission_dds.sh`) : graine 100, chute à 496 s après une dérive de localisation de ~20 m (le benchmark standard dérive aussi sur cette graine, 21 m max, et le Go2 y chute à 468 s) ; graine 105 sans détecteur de blocage : 200 s bloqué en rotation, puis dérive de 25 m ; **avec le détecteur porté dans le nœud** : erreur médiane 1,5 m (p95 3,9 m) mais chute à 260 s au même endroit. Le maillon faible en simulation est la marche (notre politique sur le modèle Go2 officiel), que le contrôleur Unitree remplace sur le robot.
- **Chaîne DDS** (`deploy/`) : `setup_dds_wsl.sh` (Python 3.11, CycloneDDS 0.10.2 compilé, unitree_sdk2_python),
  `go2_dds_controller.py` (notre politique lit `rt/lowstate`, publie `rt/lowcmd`, même code pour le robot réel),
  `sim_unitree_mujoco_headless.py` (unitree_mujoco sans fenêtre, modèle Go2 officiel), `run_dds_check.sh`.
  Premier essai, scène `go2/scene.xml`, consigne 0,5 m/s : 25 s debout, franchit les deux barres de 8 cm, s'arrête
  contre la marche de 17 cm (x = 2,1 m), sans chute (`results/dds/traj_scene_vx0.5.txt`).
- **Limites avant le robot réel** : (1) la vitesse linéaire de l'observation vient de `rt/sportmodestate`, publié par
  le simulateur mais pas par le robot en mode bas niveau : il faut un estimateur maison ou une politique sans vitesse
  (celle d'Unitree, `unitree_rl_mjlab`, n'en a pas) ; (2) le scan de hauteurs est à zéro dans le contrôleur DDS
  (pas encore de LiDAR L1 branché) ; (3) sur le vrai robot, l'alternative sûre est le contrôleur d'Unitree en mode
  sport (`SportClient.Move(vx, vy, wz)`), notre Navigator ne fournissant que la consigne.

### Architecture Go2 EDU retenue (même code en simulation et sur le robot)

- **Robot réel** : notre nœud `deploy/talos_go2_node.py` n'utilise que les services officiels du Go2 (SDK Unitree) :
  entrées `rt/sportmodestate` (odométrie + IMU du contrôleur Unitree) et `rt/utlidar/cloud` (LiDAR L1) ; sortie
  `SportClient.Move(vx, 0, wz)`. L'équilibre et la démarche restent au contrôleur d'Unitree. Options reprises des
  fonctions de l'appli Unitree, via le SDK : `--auto-recovery` (relevage automatique après chute,
  `AutoRecoverySet`), `--unitree-avoid` (évitement LiDAR d'Unitree sous notre planification, `ObstaclesAvoidClient`),
  `--camera-every N` (photo caméra frontale, `VideoClient`). Topics vus par d'autres utilisateurs sur Go2 (forums,
  à vérifier sur notre firmware) : `rt/utlidar/height_map_array` (HeightMap), `rt/utlidar/robot_odom` (parfois vide).
- **Simulation** : `deploy/sim_go2_mission.py` place le modèle Go2 officiel (`unitree_mujoco`) dans le monde TALOS et
  sert les mêmes services DDS (service RPC `sport` : Move/StopMove…, `rt/sportmodestate`, `rt/lowstate`,
  `rt/utlidar/cloud` simulé : 360 × 90°, 21 600 pts/s, 30 m, montage `radar_joint` de l'URDF). Seule différence avec le
  robot : la démarche est notre politique RL au lieu du contrôleur propriétaire d'Unitree.
- **Segmentation LiDAR** : le cœur de `Lidar3D` est extrait en `Lidar3D.segment(rel, az)` (sans simulateur), utilisé
  tel quel par le nœud ; mêmes métriques qu'avant sur une mission témoin (graine 101, 90 s) ;
  `tests/test_lidar_segment.py`.
- **Premier essai bout en bout** (`deploy/run_mission_dds.sh 100 2 60`) : 26,7 m en 60 s, 0 chute, 0 contact, erreur
  de localisation 0,17 à 0,59 m pendant la minute (pas de GNSS).

### Projets Go2 réutilisables (recherche du 30/11)

| Projet | Ce qu'il apporte | Licence / état | Usage chez nous |
|---|---|---|---|
| NVIDIA Isaac Lab `Isaac-Velocity-Rough-Unitree-Go2-v0` | Politique Go2 terrain accidenté avec carte de hauteurs 17 × 11, poids officiels | BSD-3, checkpoint public | Intégrée (`--robot isaac_go2_rough`) mais **0/16, 16 chutes** (souvent en 1 à 4 s, au premier virage sur place ; `TALOS_ISAAC_VMIN=0,45` n'y change rien) : même écart sim2sim que leur Go1. Écartée |
| CMU `jizhang-cmu/autonomy_stack_go2` (Guofei Chen, Botao He, Guanya Shi, Ji Zhang) | Pile complète Go2 EDU avec seulement le L1 + son IMU : SLAM Point-LIO, analyse de traversabilité, évitement, suivi de points, planificateur FAR ; tourne sur l'ordinateur embarqué (Ubuntu 20.04, ROS 2 Foxy) | **Pas de fichier LICENSE** dans le dépôt (sous-modules : Point-LIO, Autonomous Exploration Development Environment, FAR Planner) : à utiliser tel quel, cloné, crédité, sans copier son code | Option « robot réel » : leur pile fait la sécurité locale, TALOS envoie les points de passage (recalage sur carte embarquée, mission, C2). Non testé ici (ROS 2 + sudo absents de notre WSL) |
| Unitree `point_lio_unilidar` | SLAM LiDAR-inertiel adapté au L1 | Officiel Unitree | Odométrie LiDAR au lieu de l'odométrie de jambes |
| `fan-ziqi/rl_sar` | Déploiement sim2real, politique Go2 HIMLoco pré-entraînée | Poids `.pt` (TorchScript) | Non chargé (règle : pas de TorchScript non fiable) |
| `abizovnuralem/go2_ros2_sdk` | ROS 2 par WebRTC, marche aussi sur Air/Pro | Communauté | Plan de secours si le Go2 fourni n'est pas un EDU |

Enseignements du README CMU à reprendre : le **L1 est bruité** et ne distingue pas les obstacles de moins de 0,3 m (notre
L1 simulé à 2 cm de bruit est optimiste) ; dérive SLAM occasionnelle ; délais de données > 1 s avec Humble sur PC externe
(Foxy recommandé) ; IP Ethernet du robot 192.168.123.18, PC en 192.168.123.100.

## 10. Feuille de route proposée (29/11 → 02/12)

- **J1 (29/11)**
  - Fit de Poisson sur les journaux existants.
  - Détecteur de blocage, machine à états et hystérésis (piste 3).
  - Coût anisotrope et limiteur de vitesse (piste 4).
  - Lancer le **balayage de capacité** la nuit.
  - Lancer l'**affinage du Go1 sur tuiles de mission** avec épisodes de 50 s et randomisation boue et charge, sur GPU, la
    nuit.
- **J2 (30/11)**
  - Carte de capacité dans A\* (piste 2).
  - Perte de lien, bascule de canaux et bouton brouillage (piste 6).
  - Sortie CoT vers WinTAK (piste 9).
  - Relevage `Go1Getup`, entraînement d'environ 1 h.
- **J3 (01/12)**
  - Copilote LLM local (piste 7).
  - Guidage terminal AprilTag et compte rendu de dépose (piste 8).
  - Évaluation A/B sur 64 missions.
- **J4 (02/12, matin)**
  - Gel du code et dernières mesures.
  - Diapositives : besoin ukrainien sourcé, métriques mesurées, résilience EW en direct, derniers 50 m, éthique et
    souveraineté.

**À ne pas faire** : remplacer le filtre particulaire par une pile LIO en simulation, entraîner un modèle cross-view, faire
de la navigation magnétique, utiliser des VLA de manipulation, reflasher le Jetson du G1.

---

## Annexe A — Carte de hauteurs bilinéaire pour un hfield MJX

```python
class HeightScanner:  # hfield: size=(rx, ry, ez, base) ; data normalisée [0,1] ; ligne r <-> y, colonne c <-> x
    def __init__(self, mj, hf=0, geom="floor", nx=17, ny=11, dx=0.1, dy=0.1):
        nr, nc, a = mj.hfield_nrow[hf], mj.hfield_ncol[hf], mj.hfield_adr[hf]
        self.H = jnp.asarray(mj.hfield_data[a:a+nr*nc].reshape(nr, nc)); self.rx, self.ry, self.ez, _ = mj.hfield_size[hf]
        self.nr, self.nc = nr, nc; self.gpos = jnp.asarray(mj.geom(geom).pos)
        gx = (jnp.arange(nx) - (nx-1)/2) * dx; gy = (jnp.arange(ny) - (ny-1)/2) * dy
        self.off = jnp.stack(jnp.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    def height(self, xy):
        p = xy - self.gpos[:2]
        u = jnp.clip((p[..., 0] + self.rx) / (2*self.rx) * (self.nc-1), 0, self.nc-1-1e-4)
        v = jnp.clip((p[..., 1] + self.ry) / (2*self.ry) * (self.nr-1), 0, self.nr-1-1e-4)
        c0, r0 = jnp.floor(u).astype(int), jnp.floor(v).astype(int); fu, fv = u-c0, v-r0; H = self.H
        h = (1-fu)*(1-fv)*H[r0,c0] + fu*(1-fv)*H[r0,c0+1] + (1-fu)*fv*H[r0+1,c0] + fu*fv*H[r0+1,c0+1]
        return self.gpos[2] + self.ez * h
    def scan(self, base_pos, yaw):
        R = jnp.array([[jnp.cos(yaw), -jnp.sin(yaw)], [jnp.sin(yaw), jnp.cos(yaw)]])
        return jnp.clip(base_pos[2] - self.height(base_pos[:2] + self.off @ R.T) - 0.275, -1., 1.)
```

À vérifier : l'orientation ligne/y, à comparer à `mj_ray` CPU.

## Annexe B — Pièges techniques relevés

- **Playground 0.0.5**
  - `BraxAutoResetWrapper` recopie `first_state` au lieu de faire un vrai reset. Un curriculum doit donc téléporter le robot
    dans `step` quand `done`.
  - Le terrain rough d'origine ne fait que **5 cm** de relief.
  - `Go1Getup` (registre `Go1Getup`, 50 M pas, obs 42) a une **action relative à la pose courante** et charge une scène à
    collisions complètes. La scène Joystick ne fait collisionner que les pieds : un robot tombé y traverse le sol.
- **Isaac Lab → MuJoCo**
  - ordre des articulations en largeur d'abord ;
  - poses par défaut propres à Isaac ;
  - réseau d'actionneurs softsign 6 → 32 → 32 → 1 avec entrée −erreur (implémenté).
- **Holosoma**
  - observations triées **par ordre alphabétique** ;
  - phases [0, π] par pied, avec une période de 1 s ;
  - les gains sont dans les métadonnées ONNX ;
  - les pieds collisionnent par des paires `floor`, à remplacer.
- **G1 LocoClient (SDK)**
  - arrêt automatique après 1 s sans commande ;
  - **contrôle des bras exclusif de la commande de vitesse** ;
  - SDK Python lent sur Jetson (3,9 ms par cycle).
- **Matériel**
  - pas d'indice IP officiel pour le G1 ;
  - surchauffe au mont Tai (11/2026) ;
  - A1 avec 3 kg : protection thermique au bout de 7 min **[P]** ;
  - batterie G1 13S 9 Ah ≈ 421 Wh, soit environ 2 à 4 km réalistes en hiver **[E]**.

## Bibliographie principale

STATE-NAV https://arxiv.org/abs/2506.01046 · Feasibility-Guided https://arxiv.org/abs/2602.07932 ·
TOP-Nav https://arxiv.org/abs/2404.15256 · SEA-Nav https://arxiv.org/abs/2603.09460 · CAMIS https://arxiv.org/abs/2103.03849 ·
VAMOS https://arxiv.org/abs/2510.20818 · FDM https://github.com/leggedrobotics/fdm · Playground https://arxiv.org/abs/2502.08844 ·
Singh (sol mou) https://arxiv.org/abs/2504.13619 · Holosoma https://github.com/amazon-far/holosoma ·
mjlab https://github.com/mujocolab/mjlab · RPL https://rpl-humanoid.github.io · SOLO https://arxiv.org/abs/2608.26583 ·
FGLoc6D https://arxiv.org/abs/2409.16680 · small_gicp https://github.com/koide3/small_gicp · TreeLoc https://arxiv.org/abs/2602.01501 ·
GLIM https://github.com/koide3/glim · ForestLPR https://arxiv.org/abs/2503.04475 · PhysHSI https://arxiv.org/abs/2510.11072 ·
CERBERUS https://arxiv.org/abs/2201.07067 · ACHORD https://arxiv.org/abs/2206.02245 · ROSA https://github.com/nasa-jpl/rosa ·
Ministral 3 https://mistral.ai/news/mistral-3 · AnyTraverse https://arxiv.org/abs/2506.16826 · NaVILA https://navila-bot.github.io ·
GEAR-SONIC https://huggingface.co/nvidia/GEAR-SONIC · BFM-Zero https://github.com/LeCAR-Lab/BFM-Zero · pytak https://pypi.org/project/pytak/ ·
ArduPilot failsafes https://ardupilot.org/rover/docs/rover-failsafes.html ·
MoD Ukraine UGV https://mod.gov.ua/en/news/ukraine-ugv-missions-october-2026 ·
War on the Rocks https://warontherocks.com/ukraines-ground-robots-and-the-economics-of-survival/ ·
Phantom MK-1 https://militarnyi.com/en/news/ukraine-testing-shows-limited-suitability-of-phantom-mk-1-humanoid-robots-for-battlefield-use/ ·
1260H https://www.wilmerhale.com/en/insights/client-alerts/20260611-pentagon-adds-65-new-entities-to-the-1260h-list-of-chinese-military-companies ·
UniPwn https://spectrum.ieee.org/unitree-robot-exploit · CCW 2026 https://apils.org/2026/11/21/ccw-seventh-review-conference-a-new-mandate-on-autonomous-weapons-but-no-review/ ·
Hackathon https://hackathons-artefactadoptai.agorize.com/en/challenges/hackathon-robotique-defense1
