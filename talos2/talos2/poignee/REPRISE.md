# Reprise — traction à distance au crochet (branche `rendu/corde-physique`)

Note pour la prochaine IA ou le prochain humain qui reprend ce travail (4 déc. 2026).

## État
- Chaîne complète en simulation MuJoCo, G1 29 ddl avec la marche GR00T-WBC :
  - le robot pose le crochet ;
  - il recule à l'abri, à environ 1,5 m ;
  - le treuil-bloqueur de la cheville tire ;
  - l'enrouleur de hanche rembobine ;
  - le bras reprend le crochet au boîtier.
- Matériel fixé au robot (géométries avec masse, sans collision) : boîtier d'enrouleur sur la hanche droite, passe-corde
  arrière, passe-corde au tibia, treuil-bloqueur à la cheville. Voir `enrouleur.py`, `robot_spec_hanche()`.
- Résultats sur 15 portes à tirer jamais vues (graines 40000010 à 40000024, sans ferme-porte), commit 8b08bdb :

  | Indicateur | Résultat |
  |---|---|
  | Crochet posé | 15/15 |
  | Porte déverrouillée | 14/15 |
  | Porte ouverte sans chute | 9/15 |
  | Chutes | 0 |
  | Crochet revenu au boîtier puis en main | 13/15 |

- Lancer : `cd talos2 && python -m talos2.poignee.enrouleur --graine 40000020`. Sortie dans `results/poignee/...`.
- Vidéo de démo : `\\100.92.119.114\talos_shared\nuit\pitch\gif\traction_distance_complete.mp4`.

## Problème ouvert : « la poignée s'ouvre toute seule »
L'utilisateur trouve que la poignée et la porte bougent comme si personne n'agissait dessus.

Diagnostic sur la graine 40000020, avec une trace numérique et des gros plans :
- Avant la traction, la béquille ne bouge pas (−0,1°, contact du crochet 1,5 N) : rien ne s'ouvre sans force.
- Au départ de la traction, le crochet appuie vraiment sur la béquille (contact de 39 à 80 N, tension de 24 à 49 N).
- La béquille passe de 0° à 52° (butée) en **0,12 s** : c'est un à-coup, parce que le treuil démarre d'un coup à pleine
  vitesse (`V_TRACTION = 0,6 m/s`, limite `F_TRACTION = 150 N`). À l'écran, la béquille semble sauter toute seule.
- Le pêne rentre de 29 mm (couplage béquille → pêne par égalité articulaire) et la porte s'ouvre : c'est physique.
- Vers 73°, le crochet glisse hors de la béquille, car la corde tire de biais quand la porte tourne. Ensuite **la porte
  continue seule de 73° à 97°** sur son élan (environ 80°/s) : la charnière freine peu
  (`hinge_fric` 0,05 à 1,5 N.m, `hinge_damp` 0,5 à 4) et la porte n'a pas de ferme-porte.

## Pistes de correction (à faire, puis remesurer les 15 portes)
1. **Démarrage progressif du treuil** dans `RobotHanche._moteur`, mode « traction » : monter la vitesse de 0 à `V_TRACTION`
   en environ 0,8 s, ou la limite de force de `F_TENDU` à `F_TRACTION`. La béquille descendra alors en 0,3 à 0,5 s au lieu de 0,1 s.
2. **Vitesse de traction plus basse** au début (`ENR_V=0.3`), puis plus rapide une fois le pêne sorti de la gâche, quand
   la porte a dépassé 3°.
3. **Fin de traction propre** : relâcher le treuil (mode « libre ») dès que la porte a dépassé environ 60°, au lieu de
   continuer à tirer jusqu'à ce que le crochet glisse. Ou garder un frein de charnière réaliste : une porte intérieure
   réelle s'arrête vite. Vérifier `hinge_fric` et `hinge_damp` dans `Porte.tirer_varie` (scene.py).
4. Refaire la vidéo avec un **gros plan sur la poignée** (caméra libre centrée sur `handle`, azimut 25, élévation −25,
   distance 0,55), pour qu'on voie le crochet appuyer.

Règles : ne jamais publier un chiffre sans run reproductible ; ne pas toucher le Canva de l'équipe ; créditer les
tiers ; pas de push sur main.
