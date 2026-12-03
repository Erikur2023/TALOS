"""Construit un rapport HTML autonome : python ihm/generate.py DOSSIER_MISSION."""
import argparse
import base64
import html
import json
import mimetypes
from pathlib import Path


def esc(value):
    return html.escape(str(value))


def image_data(base, name):
    if not name:
        return None
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        return None
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in ('image/png', 'image/jpeg', 'image/gif', 'image/webp'):
        return None
    return 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def generate(mission, output):
    mission = Path(mission)
    data = json.loads((mission / 'detections.json').read_text(encoding='utf-8'))
    metrics = data.get('metriques', {})
    cards = []
    for room, objects in data.get('objets_par_piece', {}).items():
        entries = []
        for obj in objects:
            img = image_data(mission, obj.get('image'))
            picture = f'<img src="{img}" alt="Vue de {esc(obj.get("classe", "objet"))}">' if img else '<div class="placeholder">Image indisponible</div>'
            entries.append(f'<article>{picture}<div><strong>{esc(obj.get("classe", "Objet"))}</strong><p>Position : {esc(obj.get("x", "—"))}, {esc(obj.get("y", "—"))} m</p><p>Score : {esc(obj.get("score_moyen", "—"))}</p></div></article>')
        cards.append(f'<section><h3>{esc(room)}</h3><div class="objects">{"".join(entries) or "Aucun objet"}</div></section>')
    metric_labels = {'objets_trouves':'Objets trouvés', 'objets_poses':'Objets posés', 'rappel':'Rappel', 'precision':'Précision', 'faux_positifs':'Faux positifs', 'duree_s':'Durée (s)', 'chutes':'Chutes', 'contacts_murs_meubles':'Contacts'}
    values = ''.join(f'<div><span>{esc(label)}</span><strong>{esc(metrics[key])}</strong></div>' for key, label in metric_labels.items() if key in metrics and not isinstance(metrics[key], (dict,list)))
    mapdata = image_data(mission, 'carte.png')
    maphtml = f'<img class="map" src="{mapdata}" alt="Carte de mission et trajectoire">' if mapdata else '<p>Carte indisponible.</p>'
    events = data.get('evenements', [])
    alerts = [e for e in events if any(word in str(e.get('evenement', '')).lower() for word in ('alerte', 'chute', 'contact'))]
    alert_html = ''.join(f'<li>{esc(e.get("evenement"))} — {esc(e.get("t", "?"))} s</li>' for e in alerts) or '<li>Aucune alerte enregistrée.</li>'
    trajectory = data.get('trajectoire', [])
    # La carte de mission intègre déjà la trajectoire ; son nombre de points rend sa présence explicite.
    page = f'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Rapport de mission TALOS</title><style>
    *{{box-sizing:border-box}} body{{margin:0;background:#f2f5f6;color:#172c35;font:16px system-ui,sans-serif}} header{{background:#163b49;color:white;padding:2rem max(5vw,1rem)}} main{{max-width:1200px;margin:auto;padding:1rem}} h1{{margin:.2rem 0}} h2{{margin-top:2rem}} .metrics,.objects{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem}} .metrics>div,article,section.panel{{background:white;border:1px solid #d5e0e3;border-radius:10px;padding:1rem}} .metrics span{{display:block;color:#52666d;font-size:.85rem}} .metrics strong{{font-size:1.5rem}} .map{{max-width:100%;height:auto;background:white}} article img,.placeholder{{width:100%;height:130px;object-fit:cover;border-radius:6px;background:#e4ecee}} article p{{margin:.4rem 0;font-size:.88rem}} .placeholder{{display:grid;place-items:center;color:#53656a}} </style></head><body><header><small>TALOS · RECONNAISSANCE</small><h1>Rapport de mission</h1><p>{esc(mission.name)}</p></header><main><h2>Métriques</h2><div class="metrics">{values}</div><h2>Carte et trajectoire</h2><p>{len(trajectory)} points de trajectoire enregistrés. La trajectoire est superposée à la carte lorsque celle-ci est disponible.</p>{maphtml}<h2>Alertes et événements</h2><ul>{alert_html}</ul><h2>Objets par pièce</h2>{''.join(cards) or '<p>Aucun objet enregistré.</p>'}</main></body></html>'''
    Path(output).write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mission', type=Path)
    parser.add_argument('-o', '--output', type=Path, help='Fichier HTML (défaut : rapport.html dans la mission)')
    args = parser.parse_args()
    generate(args.mission, args.output or args.mission / 'rapport.html')


if __name__ == '__main__':
    main()
