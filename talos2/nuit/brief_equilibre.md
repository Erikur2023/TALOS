# Brief : équilibre et mains (Antigravity, PC 1, branche `g1-equilibre`)

Déjà en cours dans le worktree `C:\Users\fredb\Documents\talos-equilibre` avec `BRIEF_EQUILIBRE.md` (mesurer, puis
améliorer une piste à la fois). Pour la nuit, en plus :

1. Terminer les mesures de référence et les écrire dans `NOTES_EQUILIBRE.md` (commande, graines, tableau).
2. Sur `g1_29dof_with_hand.xml` (mains Dex3-1) : politique de marche 29 ddl publique (voir les crédits du README),
   bras et doigts tenus en PD ; mesurer l'équilibre bras tendu et main serrée sur une poignée de porte articulée.
3. Une seule piste d'amélioration mesurée contre la référence (arrêt stable ou entraînement avec poussées sous WSL).
4. La branche `g1-equilibre` a été créée avant la réécriture de l'historique GitHub : avant de pousser, `git fetch origin`
   puis rebaser sur `origin/talos-recon`, et vérifier qu'aucun fichier sous `CVs/`, `Proposition_Projet/` ou
   `01_DEPOT_AGORIZE/` ne revient. Jamais d'envoi forcé.

Fichiers : `mujoco_g1/g1_policy.py`, `equilibre_*`, dossier `talos2/equilibre/`. Ne pas toucher `recon_g1/`.
