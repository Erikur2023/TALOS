# Skills Claude Code du projet TALOS

Skills de projet (contenu en français, noms en anglais). Chacun est dans `<nom>/SKILL.md`.

| Skill | Rôle |
|---|---|
| `talos-rl-training` | Entraîner / reprendre / évaluer les politiques Go1 et G1 (GPU, WSL Ubuntu, `rl/run.sh`, `train.py`, `evaluate.py`, scripts `nuit*.sh`, pièges GPU et `pkill`). |
| `talos-mission-bench` | Missions et benchmarks MuJoCo CPU (`run.py`, `benchmark.py`, `rl/eval_cpu.py`), seuil de chute, variables `TALOS_*`, tableau des résultats [M], règle « aucun chiffre sans run reproductible ». |
| `talos-ext-policies` | Politiques tierces (Unitree mjlab, GR00T WBC, Isaac Lab Go1, Holosoma) dans `ext_policies.py` : poids dans `../ext`, conventions obs/action, chargement sûr, crédits. |
| `talos-research-index` | Index de RECHERCHE.md / NOTES_NUIT.md / experiments, journal de ce qui a échoué, contraintes du hackathon et gestion des secrets. |
