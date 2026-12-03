# NOTES_EQUILIBRE.md — Journal des mesures et décisions (`g1-equilibre`)

Miroir versionné dans `talos2/nuit/` du journal complet des expériences d'équilibre (`g1_12dof` + `g1_29dof_with_hand`).

## Règles respectées
- Gravité $g = -9{,}81\text{ m/s}^2$, `xfrc_applied = 0` hors fenêtre calibrée de poussée $0{,}1\text{ s}$, vérification $F_N/(mg) \approx 1{,}00$, semelles capsules $18{,}6 \times 5{,}4\text{ cm}$ sur `g1_29dof_with_hand.xml`, aucune trajectoire sinusoïdale codée à la main.
- `talos2/talos2/recon_g1/` inchangé.

## 1. Mode « arrêt stable » 12 ddl (`talos2/mujoco_g1/g1_policy.py`)

`G1Walker(stable_stand=True)` (défaut, désactivable via `TALOS_G1_STAND=0`) coupe le piétinement à vide (`1,25 Hz`) lorsque `cmd = [0, 0, 0]` est maintenu et stabilise le robot par asservissement PI aux chevilles avec réflexe immédiat de sortie vers `motion.pt` sur perturbation.

Commande reproductible (`97,8 s` sur 8 cœurs -> `talos2/results/equilibre_bench.json`) :
```bash
cd talos2
python -m talos2.equilibre.bench --procs 8 --out results/equilibre_bench.json
```

| Métrique (12 ddl `motion.pt`) | `stable_stand=False` | **`stable_stand=True`** | Gain |
|---|---:|---:|---|
| Plat $0^\circ$ ($30\text{ s}, n=5$) | `0,0249 m/s` (`1,25 Hz`, 10 % DA) | **`0,0005 m/s`** (`0,00 Hz`, 100 % DA, $F_N/mg=0{,}9998$) | **50×** (`< 0,02 m/s`) |
| Pente $3^\circ / 5^\circ / 8^\circ$ ($n=5$) | `0,0607 / 0,1085 / 0,1901 m/s` | **`0,0012 / 0,0020 / 0,0033 m/s`** (`0/5` chute) | **51×–58×** |
| Charge rigide `2 kg arms_down` ($0^\circ / 5^\circ$) | `0,0235 / 0,1304 m/s` | **`0,0006 / 0,0030 m/s`** | **39×–43×** |
| Arrêt net plat $0^\circ$ (`d_2s` / overshoot, $n=3$) | `0,193 / 0,208 m` | **`0,171 / 0,176 m`** | `-15 %` overshoot |
| Arrêt net descente $-5^\circ$ ($n=3$) | `0,468 / 0,734 m` | **`0,245 / 0,259 m`** (`0/3` chute) | **2,8×** moins d'overshoot |
| Poussées arrêt `25 / 35 / 40 N·s` (`n=24`) | `1/24 · 4/24 · 10/24` | `1/24 · 3/24 · 9/24` | Limite latérale `motion.pt` |
| Poussées marche `25 / 35 / 40 N·s` (`n=24`) | `2/24 · 4/24 · 9/24` | `3/24 · 3/24 · 11/24` | `motion.pt` inchangée en marche |

## 2. Non-régression sur 30 missions `recon_g1` (`--no-video`)

Consolidation dans `talos2/results/recon_g1_equilibre_check.json` :

| Suite (`python -m talos2.recon_g1.mission --no-video ...`) | Missions | Trouvés / posés | Rappel | Précision | Chutes | Contacts | Blocages |
|---|---:|---:|---:|---:|---:|---:|---:|
| Réf. `origin/main` plan fixe YOLOX-S (`0..5`) | 6 | 109 / 129 | 84,5 % | 64,1 % | 0 | 2 | 2 |
| **Actuel** plan fixe YOLOX-S (`0..5`) | 6 | **112 / 129** | **86,8 %** | **64,7 %** | **0** | 7 | **0** |
| Réf. `origin/main` plan fixe YOLOX-M (`0..5`) | 6 | 122 / 129 | 94,6 % | 65,9 % | 0 | 2 | 2 |
| **Actuel** plan fixe YOLOX-M (`0..5`) | 6 | 121 / 129 | 93,8 % | 64,7 % | **0** | 7 | **0** |
| Réf. `origin/main` maisons (`0..11`) | 12 | 301 / 330 | 91,2 % | 68,3 % | 0 | 15 | 1 |
| **Actuel** maisons (`0..11`) | 12 | 292 / 330 | 88,5 % | 65,6 % | **0** | **5** | **0** |
| **Actuel** maisons étendu (`0..17`) | 18 | 442 / 494 | 89,5 % | 64,3 % | **0** | 13 | **0** |
| **Total vérifié (`6 + 6 + 18`)** | **30** | **675 / 752** | **89,8 %** | **64,4 %** | **0 / 30** | **27** | **0 / 30** |

## 3. G1 29 ddl + mains Dex3-1 & banc porte articulée (`talos2/equilibre/`)

- Poussées `45 N·s` (8 dirs, arrêt et marche, capsules) : **0/8 chute** pour `unitree_mjlab`, `holo_g1` et `gr00t_wbc`.
- **Banc porte articulée bimanuelle** (6 scénarios `door_x ∈ [0,40..0,44]`, `door_yaw ∈ [-3°..+3°]`, `k_h ∈ {2,5, 4,0} Nm/rad`) :
  - `unitree_mjlab` et `holo_g1` (couplées corps entier) : **6/6 chutes** dès la prise en PD des bras.
  - **`gr00t_wbc` (découplée)** : **0/6 chute**, **5/6 ouvertures `85,1°–90,4°`** (rétractation du pêne `-33,6 .. -40,5 mm`) ; butée honnête sur ressort raide `4,0 Nm/rad, 8 kg` (`-26,3 mm`, `0,3°`).

## 4. Tests unitaires
```bash
cd talos2 && python -m pytest -q
```
Résultat : **10 passed in 33.17s** (`tests/test_recon_g1.py` + `tests/test_equilibre.py`).
