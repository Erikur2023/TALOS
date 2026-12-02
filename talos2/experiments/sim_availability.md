# Disponibilite des simulateurs pour TALOS (28/11/2026, ~12:40)

Convention : [M] = mesure par une commande lancee ici ; [W] = lu sur la doc officielle (web) ; [I] = inference.
Contrainte : le GPU (RTX 5060 Laptop 8 GB) est occupe par l'entrainement de nuit (7150/8151 MiB, 99 % util [M] nvidia-smi). Aucun test GPU n'a ete lance ; tout le reste est CPU.

## 1. Machine [M]
- GPU : RTX 5060 Laptop, 8151 MiB, driver 595.95 (Windows, WDDM), CUDA 13.2 affichee. WSL2 expose libcuda (`/usr/lib/wsl/lib/libcuda.so.1`), disque WSL : 935 GB libres.
- Venv WSL `~/talos_rl` (cree avec uv, pas de pip ; utiliser `uv pip list -p ~/talos_rl/bin/python`), Python 3.12.3 :
  torch 2.13.0+cu130 (arch list contient sm_120 = Blackwell OK), jax 0.6.2 + jax-cuda12-plugin 0.6.2, jaxlib 0.6.2, warp-lang 1.18.0,
  mujoco 3.3.3, mujoco-mjx 3.3.3, mujoco-core 4.0.1, mujoco-warp 4.0.1, brax 0.12.4, playground 0.0.5, gymnasium 1.4.0, numpy 2.5.5.
  Absents : gymnasium-robotics, mjlab, newton, genesis, isaaclab, stable-baselines3.
- Python Windows 3.12.7 : torch 2.11.0+cu128 (sm_120 OK), isaacsim-core + isaacsim-kernel 6.2.0.0 (installes le 19/11, 205 MB ; ni isaaclab, ni extscache, ni app complete), newton 1.6.1, mujoco 3.12.0, mujoco-warp 3.12.0, warp-lang 1.19.0, rsl_rl 1.0.2. Pas de gymnasium ni jax cote Windows.

## 2. Isaac Sim / Isaac Lab
- Installe ? Partiellement, cote Windows seulement : paquets pip `isaacsim-core/kernel 6.2.0.0` (licence NVIDIA proprietaire, EULA acceptee dans VERSION) [M]. Pas de dossier `C:\isaac-sim`, pas d'isaaclab [M]. Rien dans WSL [M].
- Faisable ici ? Tres improbable pour un usage utile :
  - [W] Exigences Isaac Sim 6.0 (docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html) : minimum RTX 4080 / 16 GB VRAM, 32 GB RAM, 50 GB SSD ; driver 580.95 Linux / 581.42 Windows (notre 595.95 convient). La page previent que moins de 16 GB VRAM est problematique. Notre carte a 8 GB (dont ~7 occupes la nuit) : sous le minimum.
  - [W] Pas de mention WSL2 dans les pages requirements ni installation Isaac Lab : plateformes officielles = Ubuntu 22.04+/Windows 11/DGX Spark. Le conteneur est Linux uniquement. Donc Windows natif serait la voie, pas WSL.
  - [W] Isaac Lab 3.0.0 : Python 3.12, torch 2.11.0 cu130, `uv pip install isaaclab==3.0.0 --index https://pypi.nvidia.com --torch-backend cu130`, et `isaacsim[all,extscache]==6.2.0.0` pour Isaac Sim. Aucune mention de Blackwell serie 50 (seulement RTX 5080 "good" et PRO 6000 Blackwell "ideal").
  - [M] `pip index versions` : isaacsim 6.2.0.0 / 6.1 / 6.0.1 dispo ; isaaclab 3.0.0 dispo. Pas de `--dry-run` dans pip Windows ; en WSL `uv pip install --dry-run isaaclab` = 112 paquets a telecharger, 13 desinstalles, **downgrade torch 2.13->2.11, warp 1.18->1.17, mujoco 3.3.3->3.12, mujoco-warp 4.0.1->3.12 : ne jamais l'installer dans `~/talos_rl`** (casserait l'entrainement).
  - [I] Cout disque : `isaacsim[all,extscache]` ~ plusieurs dizaines de GB (ordre de grandeur, non verifie) + assets en ligne (S3). Licence : Isaac Sim = licence NVIDIA/Omniverse (gratuit dev, non open-source) ; Isaac Lab = BSD-3.
  - PROPOSITION (rien lance) : si on veut Isaac Lab, venv dedie Windows ou WSL separe, apres la fin de l'entrainement, 4-8 h, avec risque eleve d'OOM VRAM. Gain TALOS faible par rapport a MuJoCo.

## 3. gymnasium + MuJoCo (CPU) [M]
- gymnasium 1.4.0 + mujoco 3.3.3 deja dans le venv WSL : rien a installer. gymnasium-robotics absent (dry-run : +gymnasium-robotics 1.4.2, +pettingzoo ; sans effet sur torch/jax, installable si besoin).
- Smoke test aleatoire, CPU (`CUDA_VISIBLE_DEVICES=`), 12 s par env :
  - `Ant-v5` : 44427 steps, ~3700 steps/s, obs (105,)
  - `Humanoid-v5` : 26751 steps, ~2230 steps/s, obs (348,)
- MuJoCo Playground Go1 (JAX CPU, `JAX_PLATFORMS=cpu`) : `registry.load("Go1JoystickFlatTerrain")` OK (envs Go1 : JoystickFlatTerrain, JoystickRoughTerrain, Getup, Handstand, Footstand) ; jit compile 11.2 s ; 200 steps (1 env, politique aleatoire) en 10.0 s, obs {state:(48,), privileged_state:(123,)}. Note : un message "CUDA_ERROR_NO_DEVICE" du plugin jax-cuda apparait mais JAX retombe bien sur CpuDevice (benin, du a `CUDA_VISIBLE_DEVICES` vide).

## 4. mujoco_warp / mjlab / newton / genesis
- mujoco_warp (WSL) : **casse** a l'import : `AttributeError: module 'mujoco' has no attribute 'mjMINAWAKE'` [M]. Cause : mujoco-warp 4.0.1 exige mujoco >= 4 alors que mujoco python = 3.3.3 (mujoco-core 4.0.1 est la, incoherent). Correctif possible : mettre a jour `mujoco` (et mjx) a 4.x, mais cela peut casser playground 0.0.5/mjx pins : a tester dans un venv jetable, pas dans `~/talos_rl` pendant l'entrainement. warp 1.18.0 s'importe bien [M].
- mujoco_warp (Windows) : mujoco 3.12.0 + mujoco-warp 3.12.0 + warp 1.19 coherents (installes avec isaacsim) ; non execute (GPU occupe) [M pip list].
- newton : 1.8.0 installable en WSL (dry-run, 1 paquet, +newton) [M] ; Windows a deja newton 1.6.1 [M]. Non execute.
- mjlab : dry-run = 51 paquets, remplace mujoco 3.3.3->3.11.0 et mujoco-warp 4.0.1->3.11.0, torchvision 0.28 [M] : a mettre dans un venv separe.
- genesis-world : dry-run = 40 paquets, 1 desinstalle [M] ; non teste.
- Blackwell : torch cu130 (WSL) et cu128 (Windows) listent sm_120 [M] ; warp/jax-cuda12 supportent sm_120 en principe [I] mais non verifie sans GPU libre. Driver 595.95 OK pour CUDA 13.

## 5. Tableau recapitulatif
| Simulateur | Installe | Marche ici | Preuve | Apport pour TALOS | Cout |
|---|---|---|---|---|---|
| MuJoCo 3.3.3 + gymnasium (WSL) | oui | oui (CPU) | Ant ~3700 sps, Humanoid ~2230 sps [M] | verite terrain sim2sim, tests friction/terrain/masse sur modele MJCF | 0 h (fait) ; 1-2 h pour brancher la nav |
| MuJoCo Playground / MJX Go1 (CPU) | oui | oui (CPU, lent) | compile 11 s, 200 steps/10 s [M] | comparer notre politique a une reference Go1 ; domain randomization (friction, terrain rugueux) | 0 h CPU ; GPU a tester apres l'entrainement (~1 h) |
| gymnasium-robotics | non | installable (+2 paquets) | dry-run [M] | peu utile (manipulation) | 0,2 h |
| mujoco_warp (WSL) | oui mais casse | non | AttributeError mjMINAWAKE [M] | simulation GPU massive | 1-2 h (venv separe, mujoco 4.x) |
| mujoco_warp + newton (Windows) | oui | non teste | pip list [M] | idem, plus moteurs Newton | 1 h apres l'entrainement |
| newton (WSL) | non | non teste | dry-run 1 paquet [M] | solveurs differentiables/contact alternatifs | 1 h |
| mjlab | non | non teste | dry-run 51 paquets, change mujoco [M] | RL manager-based sur mujoco_warp | 3-4 h, venv separe |
| genesis | non | non teste | dry-run 40 paquets [M] | simu rapide, terrains | 3-4 h, incertain Blackwell |
| Isaac Sim 6.2 (pip core Windows) | partiel (core/kernel) | non (8 GB < 16 GB min, WSL non supporte [W]) | pip list, doc [M][W] | rendu photoreel, capteurs ; peu necessaire | 6-10 h, risque eleve |
| Isaac Lab 3.0 | non | non (idem + downgrade torch) | dry-run 112 paquets [M] | RL GPU NVIDIA reference | 6-10 h, deconseille |

## 6. Resume (10 lignes) et recommandation
1. Aucun simulateur lourd n'a ete installe ; seul pip `isaacsim-core/kernel 6.2` existe cote Windows (inutilisable seul).
2. gymnasium 1.4.0 + mujoco 3.3.3 sont deja dans le venv WSL : Ant/Humanoid tournent a 2-4k steps/s en CPU [M].
3. MuJoCo Playground Go1 (JAX CPU) fonctionne : 200 steps en 10 s apres 11 s de compilation [M].
4. mujoco_warp WSL est casse par incoherence mujoco 3.3.3 / mujoco-warp 4.0.1 [M] ; corrige seulement dans un venv jetable.
5. Isaac Sim/Lab : minimum officiel 16 GB VRAM [W], pas de support WSL2 documente [W], notre carte 8 GB occupee la nuit [M] : ne pas installer.
6. Installer isaaclab dans `~/talos_rl` downgraderait torch/warp/mujoco [M] : interdit.
7. Blackwell sm_120 present dans les builds torch des deux Python [M] ; aucun test GPU fait (entrainement en cours).
8. A faire maintenant (CPU, sans risque) : tests sim2sim de friction/terrain avec MuJoCo + gymnasium sur le modele TALOS (verite terrain pour la navigation).
9. A faire apres l'entrainement : un venv separe (`uv venv ~/sim_mjw`) avec mujoco 4.x + mujoco-warp + newton, test GPU sm_120 de 5 minutes.
10. Recommandation : MuJoCo CPU (+ Playground Go1 en reference) ; repousser Isaac/mjlab/genesis, a ne reconsiderer qu'avec un GPU >= 16 GB.
