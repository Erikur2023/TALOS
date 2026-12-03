# TALOS Recon — consignes pour les agents (lu automatiquement)

Projet : reconnaissance de bâtiment par un humanoïde Unitree G1 avec détection d'objets, hackathon Humanoid Defense
Robot (Paris, 2–4 déc. 2026). Voir `README.md` (système, résultats, crédits) et `TEAM.md` (règles d'équipe).

## Règlement et règles du projet
- Validation sous MuJoCo obligatoire avant tout accès au robot réel (unitree_mujoco, DDS). Jamais d'accès au robot
  réel depuis un agent.
- Tout composant tiers est crédité dans `README.md`, sinon disqualification. Licences permissives uniquement pour ce
  qui est livré (pas d'AGPL : Ultralytics exclu ; GPL seulement en processus séparé non modifié).
- Jamais de pickle ou TorchScript non vérifié (`weights_only`, `.npz`, ONNX vérifié par SHA-256). Jamais de jeton,
  mot de passe ou clé dans le dépôt : il est public.
- Aucun chiffre sans run reproductible (commande + graines). Réglages sur une graine, mesure sur les autres.
- Physique stricte : gravité −9,81 m/s², pas de force parasite pendant les missions, pas de mouvement codé à la main.
- Une tâche = une branche (worktree) = une PR relue par un humain ; jamais de push sur `main`.

## Prochaines étapes (cahier des charges vérifié : `docs/validation_cahier_des_charges.md`)
1. SLAM sur LiDAR simulé (GLIM, MIT) à la place de la pose vraie ; refaire la campagne de missions.
2. Démo MuJoCo réduite : porte poussée, réplique d'arme, arrêt et alerte.
3. Détection armes / munitions / personnes (catégories « indéterminé » par défaut, l'humain décide).
4. G1 29 ddl + mains Dex3-1 : équilibre, escaliers 15–18 cm, porte à béquille ≤ 40 N.

## Rendus de présentation (images du pitch)
`talos2/presentation/` refait les images du pitch depuis les vraies scènes MuJoCo et les sorties de fouille
(`plans`, `nuage`, `carte_tactique`, `habillage` ; doc : `talos2/presentation/README.md`, skill
`.claude/skills/rendus-mujoco`). Scénario de la carte tactique = illustratif, toujours le dire. Images non commitées.
