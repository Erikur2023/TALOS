---
name: talos-research-index
description: Index de la documentation et du journal de décisions de TALOS (RECHERCHE.md, NOTES_NUIT.md, README.md, experiments/, talos2/research/ s'ils existent), liste de ce qui a été essayé et a échoué, et contraintes du hackathon (MuJoCo obligatoire, crédits, secrets). À utiliser en début de session, avant de proposer une piste déjà testée, ou pour retrouver où est documenté un résultat.
---

# Index de recherche et journal de décisions

Racine : `C:\Users\fredb\Documents\Hackathon\talos2` (le dépôt git a aussi `../` avec d'anciens projets : ne pas réutiliser leurs chiffres).

## Où lire quoi
- `CLAUDE.md` : contexte de passation, règlement, plan initial en 7 étapes (chargé automatiquement).
- `README.md` : architecture, résultats publics, § « Entraînement des politiques de marche (RL) », comparatif politiques tierces, § Limites (à annoncer au jury), § Utilisation, § « Sources, crédits et licences ».
- `RECHERCHE.md` (grande recherche du 28/11/2026, légende [P] papier, [M] mesuré chez nous, [E] estimation) : §1 synthèse (le goulot est la marche, pas la navigation), §2 tableau de priorités (13 pistes), §3 marche robuste, §4 planification consciente des capacités, §5 navigation sans GNSS, §6 IA/modèles de fondation, §7 dépose précise et relais radio, §8 défense/jury/droit, §9-9b résultats mesurés, §10 feuille de route 29/11 -> 02/12, annexe A (hfield bilinéaire MJX), annexe B (pièges techniques), bibliographie.
- `NOTES_NUIT.md` : journal chronologique des choix et mesures (navigator, pont MuJoCo, OSM, LiDAR 3D, thermique, RL).
- `experiments/` : scripts d'expérience isolés (`isaac_diag_run.py`, `out/`) ; ils ne font pas partie du paquet `talos2/`.
- `results/` : sorties brutes (`results/rl/<run>/`, `results/robots/`, `results/mujoco_step*`, `results/final_*`, `results/hf_release/README.md`).
- `talos2/research/` : **n'existait pas au moment de l'écriture** (des agents y écrivent). Lister avec `ls talos2/research experiments` avant de s'y fier, et lire le plus récent.
- Skills voisins : `talos-rl-training`, `talos-mission-bench`, `talos-ext-policies`.

## Journal de décisions : ce qui a été essayé
Mesures [M] (graines 100-115, relief ×1,0 sauf mention). Source : README.md, RECHERCHE.md §9-9b.
- Marche G1 12 ddl Unitree pré-entraîné (sol plat) : 0/16 missions (14 chutes). Retenu seulement pour relief atténué ×0,4 : 13/16 (LiDAR 2D), 10/16 (3D).
- G1 29 ddl **entraîné par nous** (Playground, sol plat 100 M -> doux 40 M -> UA 60 M, puis +150 M) : plateau de récompense ~7,3, 24-100 % de chutes dès le sol plat, 64/512 réussites en terrain UA (Go1 : 265/512). **Abandonné pour la mission**. Divergences NaN réglées par `nan_guard`.
- Entraînement sans mise en forme de récompense : converge vers « rester debout » ; d'où `SHAPING` dans `rl/train.py`.
- Go1 maison : sol plat -> curriculum UA 5/16 (11 chutes) -> prolongé +150 M pas 9/16 (5 chutes) ; 64 missions : 21/64 (réf. 15/64) ; les blocages deviennent le premier mode d'échec (19). Essayé et rejeté : pas de physique 2 ms (1/16, car politique entraînée à 4 ms) ; réduction de vitesse en montée (2/16, catastrophique) ; trois hypothèses du matin du 28/11 sans effet.
- Politiques tierces rejouées dans notre banc : G1 mjlab 0/16, GR00T 0/16, **Isaac Lab Go1 0/16** (meilleur en pente, mais chute après 60-90 s, médiane 49 s avec réseau d'actionneurs ; idem sans charge 58 s, idem scan limité au sol), **Holosoma 0/16** (11 chutes, 5 blocages, médiane 120 s). Isaac G1 (37 ddl, mains Dex3) écarté : pas de modèle MuJoCo fidèle. Walk These Ways non intégré (pickle/TorchScript).
- Carte « réelle » style OSM : 4/16 contre 15/16 pour la carte arbre par arbre : dégradation à annoncer au jury.
- Quadrupède vs humanoïde : un quadrupède est intrinsèquement plus stable ; le goulot est la marche robuste en terrain accidenté.
- Pistes ouvertes (priorités RECHERCHE.md §2) : affinage Go1 sur tuiles de mission avec épisodes 50 s (`go1_terrain_ua_ep50` : entraînement lancé via `rl/nuit2.sh`, vérifier `results/rl/go1_terrain_ua_ep50/eval.json` avant de citer quoi que ce soit), détecteur de blocage / machine à états, coût de pente anisotrope.

## Contraintes du hackathon (CLAUDE.md)
- Hackathon « Humanoid Defense Robot », Grand Palais, Paris, 2-4 déc. 2026, Track 1 barrière B ; robot G1 sans GNSS, ravitaillement d'une tranchée.
- **MuJoCo obligatoire** avant tout accès au robot réel (unitree_mujoco, DDS, CycloneDDS 0.10.2, unitree_sdk2_python) ; Windows = MuJoCo uniquement.
- **Tout contenu tiers doit être crédité**, sinon disqualification (README § Sources, crédits et licences). Dépôts Unitree BSD-3 : réutilisables avec crédit. Holosoma et Isaac Lab Go1 ne figurent pas encore dans les crédits README : à ajouter.
- Résultats publics ; présence sur place les 3 jours. Ne jamais publier un chiffre hors run reproductible (skill `talos-mission-bench`).
- **Secrets** : l'URL du remote git `origin` contient un jeton. Ne jamais afficher la sortie brute de `git remote -v` ni `.git/config` ; si besoin, masquer : `git remote -v | sed 's#//[^@]*@#//***@#'`. Ne rien committer qui contienne clés/jetons ; pas de commit sans demande explicite de l'utilisateur.

## Ajouts du 28/11 après-midi
- `research/locomotion_2026.md` : 10 pistes de marche robuste (reward relatif à la pente, poussées, friction, Getup).
- `experiments/` : `isaac_go1_diag.md` (cause immédiate des chutes du Go1 NVIDIA : consigne vx < 0,4 m/s), `sim_availability.md`
  (Isaac Sim non faisable, gymnasium OK), `lowspeed_ours.py` (notre Go1 n'a pas ce défaut).
- `RECHERCHE.md` § 9c : synthèse de ces résultats, dont l'échec du coût de risque A\* (9/16 témoin, 4-5/16 avec risque).
- Runs `go1_terrain_ua_v3` / `_v4` (`rl/nuit2.sh`, `rl/nuit3.sh`) : résultats à lire dans `results/rl/<run>/` et `evaluate.py`.
- Modules prêts mais non évalués en mission : `rl/slope_reward.py`, `rl/mission_tiles.py`, `talos_app/linkloss.py`, `talos_app/cot.py`.

## Ajouts du 29-30/11
- Lire d'abord `RECHERCHE.md` §9d : tableau v3…v6, LiDAR 3D corrigé, garde-fou, scan de hauteurs.
- Règle : un gain sur 100-163 doit être confirmé sur les graines neuves 164-227 (v5e : 26/64 puis 21/64).
- Échecs à ne pas refaire : poussées aléatoires, plafond de rotation, coût de risque A\*, scan de hauteurs depuis zéro.
- En cours : `rl/nuit7.sh` (scan de hauteurs repris de v5e), bancs dans `results/v5hs/`.
