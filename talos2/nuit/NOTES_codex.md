# Notes Codex — pièces et interface

Branche `codex/nuit`, base origin/main. Les fichiers réservés aux autres agents n'ont pas été modifiés.

- Segmentation par distance, noyaux et propagation géodésique. Les portes sont des candidats
  aux interfaces étroites. Inconnu traité comme non libre ; fragmentation possible sur carte partielle
  ou encombrée. API indépendante de MuJoCo, adaptable à GridMap via `segment_grid`.
- `python -m talos2.recon_g1.eval_rooms --out results/rooms` depuis talos2 : plan fixe et
  graines 0 à 11 de random_plan, cartes idéales de murs sans mobilier. 7/7 pièces sur le plan
  fixe ; nombre de pièces correct sur les 12 graines ; fractions appariées dans evaluation.json.
  Ce résultat ne valide pas les cartes LiDAR ou la détection des portes en conditions réelles.
  Les images et le JSON sont enregistrés dans results/rooms.
- Rapport HTML autonome `python ihm/generate.py results/recon_g1/seed_0`. Les images de détection
  ne sont pas présentes dans cet exemple du dépôt ; le rapport affiche leur absence.
- Tests : `..\.venv\Scripts\python -m pytest -q` depuis talos2 : 6 réussis, 4 ignorés car les
  modèles et poids ne sont pas présents. L'installation complète a manqué de place ; pytest et
  MuJoCo installés localement, bibliothèques existantes réutilisées. Aucun nouveau composant tiers.
- À demander à l'équipe : exporter une grille GridMap de mission (états libre/occupé/inconnu,
  résolution et origine) pour mesurer la segmentation sur observations réelles ; conserver ou
  exporter les images de preuves pour que le rapport puisse les intégrer.
