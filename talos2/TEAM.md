# Travailler à plusieurs sur TALOS Recon

## Le dépôt
- `main` = ce qui marche. **Protégée** : on n'y pousse jamais directement, tout passe par une pull request approuvée
  par une autre personne ; envoi forcé et suppression interdits.
- Une tâche = une branche = une PR, petite et fusionnée vite. Préfixes : `recon/…`, `escaliers/…`, `portes/…`,
  `detection/…`, `slam/…`, `demo/…`, `docs/…`.
- Avant de fusionner : `python -m pytest -q` passe ; tout nouveau chiffre cite sa commande et ses graines ; tout
  composant tiers ajouté est crédité dans `README.md` (sinon disqualification).
- Dans git : code, configs, résumés JSON/MD, cartes PNG. **Hors git** : vidéos, poids, modèles téléchargés → dossier
  partagé.
- Agents IA (Claude, Antigravity…) : chacun dans son propre worktree (`git worktree add ../talos-<sujet> -b <branche>`),
  jamais deux sur les mêmes fichiers, jamais d'accès au robot réel. Lire `CLAUDE.md`.

## Le réseau
- Tailscale : un seul réseau d'équipe (invitation depuis la console d'administration, puis
  `tailscale switch <réseau>`). Test sans rien modifier : `tools\test_reseau.ps1`.
- PC 1 (GPU) : serveur SSH par clé (`tools\setup_pc1.ps1`), dossier partagé `\<PC 1>\talos_shared`
  (`checkpoints`, `videos`, `bench`), compte de partage dédié créé par `tools\partage_equipe.ps1`.
- Jamais de jeton, mot de passe ou clé dans le dépôt (il est public).

## Répartition (à ajuster au point du matin)
| Sujet | Contenu |
|---|---|
| Démo MuJoCo réduite | marche, porte poussée, réplique d'arme, arrêt et alerte (règlement : validation MuJoCo) |
| Localisation | SLAM GLIM (MIT) sur LiDAR simulé, à la place de la pose du simulateur |
| Détection | armes, munitions, personnes : D-FINE/DEIM (Apache-2.0) + Open Images V7 (CC BY) |
| Équilibre et mains | G1 29 ddl + Dex3-1, ouverture de porte (branche `g1-equilibre`) |
| Présentation | rendu présentation MuJoCo, rejeu photoréaliste Blender, pitch deck |
