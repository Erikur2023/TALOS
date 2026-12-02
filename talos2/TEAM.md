# Travailler à plusieurs sur TALOS (4 PC + agents IA)

Proposition pour le hackathon (2–4 déc. 2026). Rien n'est figé : on ajuste au point de 9 h.

## 1. Le dépôt

- Dépôt : `github.com/Erikur2023/TALOS`, code dans `talos2/`.
- **`main` = ce qui marche.** Personne ne pousse directement dessus (à protéger dans GitHub : Settings → Branches → règle sur `main`, pull request obligatoire).
- Une branche par sujet : `nav/…`, `rl/…`, `app/…`, `deploy/…`, `docs/…`. Petites PR, fusionnées le jour même.
- Avant de fusionner :
  1. `pytest` passe (`tests/` et `rl/test_*.py` hors GPU) ;
  2. une autre personne relit ;
  3. tout nouveau chiffre cite sa commande et ses graines (règle du projet : aucun chiffre sans run reproductible) ;
  4. tout composant tiers ajouté est crédité dans `README.md` (sinon disqualification).
- Dans git : code, configs, petits résultats JSON, `policy.npz`. **Hors git** : checkpoints `*.pkl`, vidéos `*.mp4`, données téléchargées (`data/`) → dossier partagé.

## 2. Les machines

| PC | Rôle machine | Ce qui y tourne |
|---|---|---|
| PC 1 (RTX 5060, WSL Ubuntu) | Serveur d'entraînement | `rl/run.sh train.py …`, balayages `rl/lab_night.sh`, nuit et jour |
| PC 2 | Évaluation | benchmarks MuJoCo CPU (une part des graines) |
| PC 3 | Intégration Go2 | DDS, `deploy/`, unitree_mujoco, puis le vrai robot sur place |
| PC 4 | IHM et démo | `talos_app/`, vidéos, présentation |

[À compléter : GPU, cœurs et OS des PC 2 à 4. Un 2e GPU NVIDIA = 2e serveur d'entraînement.]

Les rôles sont ceux des machines, pas des personnes : chacun peut changer de sujet.

### Réseau privé

**PC 1 en un script** : `powershell -ExecutionPolicy Bypass -File talos2\tools\setup_pc1.ps1` (demande les droits admin, explique chaque étape), puis `talos2\tools\test_reseau.ps1` pour vérifier (sans rien modifier, utilisable sur les 4 PC).

- Installer **Tailscale** sur les 4 PC (même compte d'équipe). Chaque PC a une adresse stable `100.x.y.z`.
- PC 1 : activer OpenSSH Server (Windows) pour que les autres lancent un job : `ssh pc1 "wsl -d Ubuntu bash …/rl/lab_night.sh …"`.
- Dossier partagé (partage Windows du PC 1 via Tailscale, ou Drive) : `talos_shared/checkpoints`, `talos_shared/videos`, `talos_shared/bench/<run>/`.

## 3. Répartir un benchmark entre plusieurs PC

Une évaluation de 32 missions prend 20–40 min sur un seul PC (goulot de la nuit du 1er déc.). On la coupe en parts :

```
# sur chaque PC k = 0..N-1 (même politique, mêmes graines, dossier de sortie partagé)
python -m talos2.mujoco_g1.benchmark --robot go2 --policy results/rl/<run>/policy.npz \
  --mode lidar3d --relief 1.0 --seeds 164 196 --no-dr --shard k/4 --out <partage>/bench/<run>
# puis une fois, n'importe où
python -m talos2.mujoco_g1.merge_shards <partage>/bench/<run>
```

La fusion refuse une part manquante ou des réglages différents. La part k prend une graine sur N (`seeds[k::N]`), donc chaque PC a des missions de difficulté mélangée.

## 4. Les agents IA (Claude Code)

**Un agent = une tâche, une branche, une preuve.**

1. Une issue GitHub décrit la tâche et sa « définition de terminé » (test qui passe, chiffre mesuré avec sa commande).
2. Une personne la confie à une session Claude Code, **dans son propre worktree** (`git worktree add ../talos-<sujet> -b <branche>`), pour que deux agents ne modifient jamais les mêmes fichiers.
3. L'agent code, teste, mesure, pousse sa branche et ouvre une PR.
4. Un humain relit, vérifie le chiffre, fusionne.

Contexte partagé, versionné dans le dépôt :
- `CLAUDE.md` : règlement, état, règles du projet (lu automatiquement par Claude Code) ;
- `.claude/skills/` : `talos-mission-bench`, `talos-rl-training`, `talos-ext-policies`, `talos-research-index` (commandes exactes) ;
- `RECHERCHE.md` : résultats mesurés et décisions.

Ce qu'un agent ne fait jamais : fusionner sur `main`, toucher au vrai robot, charger un pickle / TorchScript non vérifié, publier un chiffre non reproductible, écrire un secret (jeton git, clé) dans un fichier ou un message.

Les tâches longues (balayages RL, benchmarks) partent le soir sur le PC 1 et se lisent le matin dans `results/lab/summary.tsv`.

## 5. Le rythme des trois jours

- **9 h** : point de 10 min, qui prend quoi (issues).
- **14 h** : fusion des PR prêtes.
- **18 h** : `main` stable, démo qui tourne.
- **Nuit** : jobs GPU lancés sur PC 1.

| Jour | Objectif |
|---|---|
| J1 (2 déc.) | Chaîne TALOS dans unitree_mujoco sur DDS → validation Innov8 → premiers essais Go2 au sol (`SportClient.Move`) |
| J2 (3 déc.) | Mission courte sur le terrain réel, réglages localisation / vitesse ; nuit : meilleures politiques RL |
| J3 (4 déc.) | Gel du code à midi, démo IHM + vidéo de secours, pitch, crédits vérifiés |
