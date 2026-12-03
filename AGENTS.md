# TALOS — point d'entrée pour les agents IA (Claude Code, Codex, Cursor, Copilot…)

Le code est dans `talos2/`. **Lancer toutes les commandes depuis `talos2/`** (les modules s'importent en
`talos2.<module>`). Règles du projet, à respecter strictement : `talos2/CLAUDE.md`. Système, résultats, crédits :
`talos2/README.md`.

## Installation minimale (simulation MuJoCo)

```bash
git clone https://github.com/Erikur2023/TALOS.git && cd TALOS
git clone https://github.com/unitreerobotics/unitree_rl_gym.git     # modèle G1 + politique de marche (BSD-3)
cd talos2
pip install -r requirements.txt
python -m talos2.recon_g1.fetch                                      # mobilier, textures CC0, poids YOLOX (SHA-256)
python -m pytest -q -m "not slow"                                    # vérification rapide
```

## Tâches courantes

| Je veux… | Commande (depuis `talos2/`) | Doc |
|---|---|---|
| Fouiller une maison simulée (G1 autonome, SLAM, pièces, carte 3D, rapport) | `python -m talos2.fouille --maison 2 --out results/fouille/maison_2` | `README.md` § Fouille |
| Refaire les images du pitch (plans dans la maison, nuage LiDAR, carte tactique) | `python -m talos2.presentation.plans` puis `nuage`, `carte_tactique` | `talos2/presentation/README.md` |
| Créer un nouveau plan de caméra dans une maison | API `talos2.presentation.cine` (`combat_scene`, `walk_to`, `mood`, `cam`, `render`, `grade`) | idem |
| Vérifier les rendus | `python -m pytest -q tests/test_presentation.py` (les tests `slow` rendent vraiment) | — |

Skill Claude Code prête à l'emploi : `.claude/skills/rendus-mujoco/SKILL.md`.

## À ne jamais faire
- Pousser sur `main` (une tâche = une branche = une PR relue par un humain).
- Accéder au robot réel. Ajouter un composant AGPL. Commiter un secret, une vidéo ou un gros binaire
  (`results/presentation/`, `*.mp4` sont ignorés ; les images lourdes vont sur le dossier partagé de l'équipe).
- Annoncer un chiffre sans la commande et les graines qui le reproduisent. Présenter le scénario de la carte tactique
  (arme, personne, blessé, porte) comme détecté : il est placé à la main.
