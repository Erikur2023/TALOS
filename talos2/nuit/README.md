# Nuit du 3 au 4 décembre 2026 : 4 agents, 3 PC, 6 heures

Chaque agent lit ce fichier, puis SON brief, puis `../CLAUDE.md` et `../README.md`. Personne n'est là pour répondre :
en cas de doute, choisir l'option la plus prudente, l'écrire dans ses notes et continuer.

| Agent | PC | Sujet | Branche | Brief |
|---|---|---|---|---|
| Claude | PC 1 « MATHIS » (RTX 5060) | démo MuJoCo réduite + rendu Blender + présentation | `demo/nuit` | [brief_demo.md](brief_demo.md) |
| Antigravity | PC 1 « MATHIS » | équilibre G1 29 ddl + mains Dex3-1, porte | `g1-equilibre` (déjà en cours) | [brief_equilibre.md](brief_equilibre.md) |
| Claude | PC Arlann | localisation sans pose du simulateur (LiDAR 3D simulé + odométrie LiDAR) | `slam/nuit` | [brief_slam.md](brief_slam.md) |
| Codex | PC Yurii | détection armes / munitions / personnes | `detection/nuit` | [brief_detection.md](brief_detection.md) |

## Qui touche à quoi (jamais deux agents sur le même fichier)

| Fichiers | Propriétaire cette nuit |
|---|---|
| `recon_g1/building.py`, `housegen.py`, `demo_render.py`, nouveaux `demo_*.py`, `talos2/blender/` | Claude PC 1 |
| `recon_g1/mission.py`, `explore.py`, nouveaux `slam.py`, `lidar3d_sim.py` | Claude PC Arlann |
| `recon_g1/perception.py`, `tracker.py`, `fetch.py`, nouveau dossier `talos2/detection/` | Codex PC Yurii |
| `mujoco_g1/g1_policy.py`, fichiers `equilibre_*`, nouveau dossier `talos2/equilibre/` | Antigravity |
| `README.md`, `tests/test_recon_g1.py` | chacun ajoute SA section ou SES tests à la fin, sans modifier ceux des autres |

Besoin de changer un fichier qui n'est pas à soi : l'écrire dans ses notes comme demande, ne pas le modifier.

## Règles de la nuit

1. Partir de la branche `talos-recon` (ou de `main` si la PR #2 est fusionnée) : `git switch -c <ta branche> origin/talos-recon`.
2. **Toutes les heures** : `python -m pytest -q` doit passer, puis commit et `git push origin <ta branche>`. Jamais sur `main`,
   jamais d'envoi forcé, jamais de fusion de PR. À la fin : ouvrir une PR en brouillon vers `main`, sans la fusionner.
3. Notes : `talos2/nuit/NOTES_<sujet>.md` dans ta branche (ce qui est fait, chiffres avec commande et graines, échecs,
   questions pour le matin). Fichiers lourds (vidéos, poids, jeux de données) : hors git, dans
   `\\100.92.119.114\talos_shared\nuit\<sujet>\` (compte `MATHIS\talos_equipe`) ou en local.
4. Interdits : accès au robot réel ; jetons, mots de passe ou clés dans le dépôt (il est public) ; Ultralytics et tout code
   AGPL ; pickle / TorchScript non vérifié ; jeu de données ou modèle 3D dont la licence n'est pas lue et notée.
5. Tout composant tiers ajouté : crédité dans `README.md` (section Crédits) avec sa licence et son lien.
6. Aucun chiffre sans commande reproductible. Régler sur une graine, mesurer sur les autres.
7. Ne pas installer de logiciel système ni modifier les réglages Windows. `pip install` d'un paquet sous licence
   permissive : oui, noté dans les notes et dans `requirements.txt` s'il est requis.
8. Arrêt : au bout de 6 h, ou si un objectif est atteint et vérifié, ou si 3 tentatives d'affilée échouent sur le même
   problème : écrire l'état dans les notes, pousser, s'arrêter.

## Le matin (point de 9 h)

Chaque PR brouillon est relue par une autre personne. On garde ce qui est mesuré et testé, on fusionne une à une.
